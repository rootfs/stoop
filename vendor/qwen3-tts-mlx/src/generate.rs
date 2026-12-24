//! Frames of speech, one after another.
//!
//! What the model is given first: how to speak, then who speaks and in which
//! language, then the whole text, then the mark where speech starts. Each frame
//! is 16 codes for 80 ms of sound, and goes back in for the next one.

use mlx_rs::{module::Module, ops::indexing::IndexOp, Array};

use crate::config::{GenerationConfig, Qwen3TtsConfig, TalkerConfig};
use crate::error::Result;
use crate::sampling::{sample_later, build_eos_suppression_mask, build_eos_unit_mask, build_suppression_mask, compute_eos_steering_bias, SamplingKey};
use crate::talker::Talker;

// ── Repetition loop detection constants ─────────────────────────────────────
/// Window size (in codec frames) for repetition detection. ~2s at 12Hz.
const REPEAT_WINDOW: usize = 24;
/// If this many frames in the window share the same token0, it's a loop.
const REPEAT_THRESHOLD: usize = 20;

/// Frames that a piece of text takes, at an even pace.
const FRAMES_PER_TEXT_TOKEN: usize = 4;

/// Build the codec prefix for CustomVoice mode with specified language.
/// Returns [think, think_bos, lang_id, think_eos, spk_id]
pub fn build_codec_prefix(talker_config: &TalkerConfig, language: &str, speaker: &str) -> Result<Vec<u32>> {
    // Left to the model, which tells from the text.
    let lang_id = if language == "auto" { None } else { Some(resolve_language_id(talker_config, language)?) };

    let spk_id = speaker_id(talker_config, speaker)?;
    let Some(lang_id) = lang_id else {
        let mut prefix = build_codec_prefix_nothink(talker_config);
        prefix.push(spk_id);
        return Ok(prefix);
    };
    Ok(vec![
        talker_config.codec_think_id,
        talker_config.codec_think_bos_id,
        lang_id,
        talker_config.codec_think_eos_id,
        spk_id,
    ])
}

/// Without a language: the model tells it from the text.
fn build_codec_prefix_nothink(talker_config: &TalkerConfig) -> Vec<u32> {
    vec![
        talker_config.codec_nothink_id,    // 2155
        talker_config.codec_think_bos_id,  // 2156
        talker_config.codec_think_eos_id,  // 2157
    ]
}

pub fn speaker_id(talker_config: &TalkerConfig, speaker: &str) -> Result<u32> {
    talker_config.spk_id.get(speaker).copied().ok_or_else(|| {
        crate::error::Error::Config(format!("Unknown speaker '{speaker}'. Available: {:?}", talker_config.spk_id.keys().collect::<Vec<_>>()))
    })
}

fn resolve_language_id(talker_config: &TalkerConfig, language: &str) -> Result<u32> {
    talker_config
        .codec_language_id
        .get(language)
        .copied()
        .ok_or_else(|| {
            crate::error::Error::Config(format!(
                "Unknown language '{}'. Available: {:?}",
                language,
                talker_config.codec_language_id.keys().collect::<Vec<_>>()
            ))
        })
}


/// Where the speech is, between two frames.
pub struct GenerationState {
    logits: Array,
    hidden: Array,
    step: usize,
    max_steps: usize,
    min_new_tokens: usize,
    tts_pad_embed: Array,
    suppress_mask: Array,
    combined_mask: Array,
    eos_token: u32,
    rng_key: Option<SamplingKey>,
    gen_config: GenerationConfig,
    finished: bool,
    /// Recent token0 values for repetition loop detection
    recent_tokens: Vec<u32>,
    /// All frames that were spoken.
    said: Vec<[i32; 16]>,
    /// The last tokens, for the repetition penalty.
    recent: Option<Array>,
    /// Past this many frames it is pressed to end.
    long: usize,
    /// Unit mask for EOS logit steering
    eos_unit_mask: Array,
    /// GPU memory guard — adaptive cache clearing
    mem_guard: mlx_rs_core::memory::MemoryGuard,
}

impl GenerationState {
    /// Perform prefill and create the generation state, ready for step-by-step generation.
    pub fn new(
        talker: &mut Talker,
        text_token_ids: &[u32],
        instruct_token_ids: &[u32],
        codec_prefix: &[u32],
        speakers: &[u32],
        said: &[[i32; 16]],
        gen_config: &GenerationConfig,
        tts_config: &Qwen3TtsConfig,
        seed: Option<u64>,
    ) -> Result<Self> {
        let eos_token = tts_config.talker_config.codec_eos_token_id;

        let rng_key = seed.map(|s| SamplingKey::new(s)).transpose()?;

        let tts_pad_embed = talker.build_text_only_embedding(tts_config.tts_pad_token_id)?;
        talker.reset_caches();

        // The model reads the whole text before it speaks, and so knows how a
        // word goes on and where the sentence is going.
        let input_embed = talker.build_whole_text_embedding(instruct_token_ids, text_token_ids, codec_prefix, speakers, said, tts_config)?;
        let (prefill_logits, prefill_hidden) = talker.forward_step(input_embed)?;
        let logits = prefill_logits.index((.., -1.., ..));
        let hidden = prefill_hidden.index((.., -1.., ..));
        mlx_rs::transforms::async_eval([&logits, &hidden])?;

        // Pre-build masks
        let vocab_size = tts_config.talker_config.vocab_size as usize;
        let suppress_mask = build_suppression_mask(vocab_size, eos_token);
        let eos_suppress_mask = build_eos_suppression_mask(vocab_size, eos_token);
        let combined_mask = suppress_mask.add(&eos_suppress_mask)?;

        // Speech may be slow, and is let go on; far past the text it is lost.
        let long = text_token_ids.len() * FRAMES_PER_TEXT_TOKEN * 3 + 40;
        let eos_unit_mask = build_eos_unit_mask(vocab_size, eos_token);
        // What was said counts as said before.
        let lately: Vec<i32> = said[said.len().saturating_sub(64)..].iter().map(|f| f[0]).collect();
        let recent = (!lately.is_empty()).then(|| Array::from_slice(&lately, &[lately.len() as i32]));

        Ok(Self {
            logits,
            hidden,
            step: 0,
            max_steps: gen_config.max_new_tokens as usize,
            min_new_tokens: 2,
            tts_pad_embed,
            suppress_mask,
            combined_mask,
            eos_token,
            rng_key,
            gen_config: gen_config.clone(),
            finished: false,
            recent_tokens: Vec::new(),
            said: said.to_vec(),
            recent,
            long: long.saturating_sub(said.len()).max(24),
            eos_unit_mask,
            mem_guard: mlx_rs_core::memory::MemoryGuard::default_guard(),
        })
    }

    /// Works out one more frame `[16]` without waiting for the GPU.
    pub fn frame_later(&mut self, talker: &mut Talker) -> Result<Array> {
        let c = &self.gen_config;
        let config = (c.temperature, c.top_k, c.top_p, c.repetition_penalty);
        let mask = if self.step < self.min_new_tokens { &self.combined_mask } else { &self.suppress_mask };
        let push = compute_eos_steering_bias(self.step, self.long);
        let steered = if push > 0.01 { Some(mask.add(&self.eos_unit_mask.multiply(mlx_rs::array!(push))?)?) } else { None };
        let token0 = sample_later(&self.logits, config, self.rng_key.as_mut(), Some(steered.as_ref().unwrap_or(mask)), self.recent.as_ref())?.reshape(&[1])?;
        self.recent = Some(match self.recent.take() {
            Some(before) => {
                let from = (before.dim(0) as i32 + 1 - 64).max(0);
                mlx_rs::ops::concatenate_axis(&[&before.index(from..), &token0], 0)?
            }
            None => token0.clone(),
        });

        let code0_embed = talker.codec_embedding.forward(&token0.reshape(&[1, 1])?)?;
        let sub = (c.temperature, c.top_k, c.top_p, 1.0);
        let codes = talker.code_predictor.codes_later(&self.hidden.index((.., -1.., ..)), &code0_embed, sub, self.rng_key.as_mut())?;
        let codes: Vec<Array> = codes.iter().map(|c| c.reshape(&[1])).collect::<std::result::Result<_, _>>()?;
        let codes = mlx_rs::ops::concatenate_axis(&codes, 0)?;

        let input = talker.frame_embedding(&code0_embed, &codes, &self.tts_pad_embed)?;
        (self.logits, self.hidden) = talker.forward_step(input)?;
        self.step += 1;
        self.mem_guard.step();
        Ok(mlx_rs::ops::concatenate_axis(&[&token0, &codes], 0)?)
    }

    /// Starts the GPU on what the next frame needs, and on `also`.
    pub fn start<'a>(&'a self, also: impl IntoIterator<Item = &'a Array>) -> Result<()> {
        mlx_rs::transforms::async_eval([&self.logits, &self.hidden].into_iter().chain(also))?;
        Ok(())
    }

    /// How many of `frames` are speech. Notes the end, and a voice that hangs.
    pub fn speech_in(&mut self, frames: &[[i32; 16]]) -> usize {
        for (i, f) in frames.iter().enumerate() {
            self.recent_tokens.push(f[0] as u32);
            let from = self.recent_tokens.len().saturating_sub(REPEAT_WINDOW);
            let last = &self.recent_tokens[from..];
            let hangs = last.len() == REPEAT_WINDOW && last.iter().filter(|t| **t == f[0] as u32).count() >= REPEAT_THRESHOLD;
            if f[0] as u32 == self.eos_token || hangs || self.recent_tokens.len() >= self.max_steps {
                self.finished = true;
                return i;
            }
            self.said.push(*f);
        }
        frames.len()
    }

    pub fn said(&self) -> &[[i32; 16]] {
        &self.said
    }

    /// Returns true if generation has finished (EOS or max tokens).
    pub fn is_finished(&self) -> bool {
        self.finished
    }
}
