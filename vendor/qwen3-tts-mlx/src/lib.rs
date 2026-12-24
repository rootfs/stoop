//! Qwen3-TTS (CustomVoice) with MLX. See README.md for where this is from and
//! what is different here.

pub mod config;
pub mod error;
pub mod generate;
pub mod metal_kernels;
pub mod sampling;
pub mod speech_tokenizer;
pub mod talker;

use std::path::Path;

use config::{GenerationConfig, Qwen3TtsConfig, SpeechTokenizerConfig};
pub use error::{Error, Result};
use generate::{build_codec_prefix, GenerationState};
use speech_tokenizer::SpeechTokenizerDecoder;
use talker::Talker;

/// The model, ready to speak.
pub struct Synthesizer {
    talker: Talker,
    decoder: SpeechTokenizerDecoder,
    tts_config: Qwen3TtsConfig,
    gen_config: GenerationConfig,
    tokenizer: tokenizers::Tokenizer,
    sample_rate: u32,
}

/// Who speaks, and how.
#[derive(Debug, Clone, Copy)]
pub struct Manner<'a> {
    /// A name, or several with `+` between them for a voice that is between
    /// theirs.
    pub speaker: &'a str,
    /// Such as `english`; `auto` lets the model tell from the text.
    pub language: &'a str,
    /// In plain words, such as "warm and calm". May be empty.
    pub style: &'a str,
    /// The same seed speaks the same text the same way.
    pub seed: Option<u64>,
}

/// Speech that is there already, for what follows to go on from.
#[derive(Debug, Clone, Default)]
pub struct Said {
    pub text: String,
    /// 80 ms each.
    pub frames: Vec<[i32; 16]>,
}

/// Frames that the decoder hears again before it goes on, so that the sound
/// has no seam.
const RUN_UP: usize = 25;

impl Synthesizer {
    /// Loads the folder of a CustomVoice model as `mlx-community` publishes it.
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let tts_config = Qwen3TtsConfig::load(model_dir)?;
        let gen_config = GenerationConfig::load(model_dir)?;
        let st_config = SpeechTokenizerConfig::load(model_dir)?;
        let quant = tts_config.quant_config().cloned();
        let tokenizer = load_bpe_tokenizer(model_dir)?;
        let talker = talker::load_talker(model_dir, &tts_config.talker_config, quant.as_ref(), tts_config.tts_pad_token_id)?;
        let decoder = speech_tokenizer::load_speech_tokenizer(model_dir, &st_config.decoder_config)?;
        Ok(Self { talker, decoder, tts_config, gen_config, tokenizer, sample_rate: st_config.output_sample_rate })
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The names of the voices.
    pub fn speakers(&self) -> Vec<&str> {
        let mut all: Vec<&str> = self.tts_config.talker_config.spk_id.keys().map(String::as_str).collect();
        all.sort_unstable();
        all
    }

    /// Starts to speak. The sound comes from [`Speech::next`]. It goes on from
    /// what was `said`: the voice, its pace and its mood stay what they were.
    /// Of a sentence that was only begun, `said` has the frames and no text,
    /// and `text` is all of it; that way the rest of it can be in another
    /// manner.
    pub fn speak(&mut self, text: &str, manner: Manner<'_>, said: &Said) -> Result<Speech<'_>> {
        let whole = if said.text.is_empty() { text.to_owned() } else { format!("{} {text}", said.text) };
        let words = |t: &str| self.tokenizer.encode(t, false).map(|e| e.get_ids().to_vec()).map_err(|e| Error::Model(e.to_string()));
        let text = words(&whole)?;
        let mut style = Vec::new();
        if !manner.style.is_empty() {
            // The marks are no words of this tokenizer; their numbers are given.
            style.push(self.tts_config.im_start_token_id);
            style.extend(words(&format!("user\n{}", manner.style))?);
            style.push(self.tts_config.im_end_token_id);
            style.extend(words("\n")?);
        }
        let config = &self.tts_config.talker_config;
        let speakers = manner.speaker.split('+').map(|s| generate::speaker_id(config, s.trim())).collect::<Result<Vec<_>>>()?;
        let first = manner.speaker.split('+').next().unwrap_or_default().trim();
        let prefix = build_codec_prefix(config, manner.language, first)?;
        let state = GenerationState::new(&mut self.talker, &text, &style, &prefix, &speakers, &said.frames, &self.gen_config, &self.tts_config, manner.seed)?;
        self.decoder.begin();
        let run_up = &said.frames[said.frames.len().saturating_sub(RUN_UP)..];
        if !run_up.is_empty() {
            self.decoder.decode_later(&mlx_rs::Array::from_slice(&run_up.concat(), &[run_up.len() as i32, 16]))?;
            mlx_rs::transforms::async_eval(self.decoder.state())?;
        }
        Ok(Speech { state, talker: &mut self.talker, decoder: &mut self.decoder, ahead: None, text: whole })
    }
}

/// Speech under way.
pub struct Speech<'a> {
    state: GenerationState,
    talker: &'a mut Talker,
    decoder: &'a mut SpeechTokenizerDecoder,
    /// A frame that the GPU works on already.
    ahead: Option<mlx_rs::Array>,
    text: String,
}

impl Speech<'_> {
    /// All that was said until now, for the next to go on from.
    pub fn said(&self) -> Said {
        Said { text: self.text.clone(), frames: self.state.said().to_vec() }
    }

    /// The next `frames` of 80 ms, or fewer at the end; `None` after it.
    ///
    /// The frames, their sound and the first frame of what follows go to the
    /// GPU without a wait between them.
    pub fn next(&mut self, frames: usize) -> Result<Option<Vec<f32>>> {
        if self.state.is_finished() {
            return Ok(None);
        }
        let mut all = Vec::with_capacity(frames.max(1));
        all.extend(self.ahead.take());
        while all.len() < frames.max(1) {
            let frame = self.state.frame_later(self.talker)?;
            self.state.start([&frame])?;
            all.push(frame);
        }
        let codes = mlx_rs::ops::stack_axis(&all, 0)?;
        let sound = self.decoder.decode_later(&codes)?;
        mlx_rs::transforms::async_eval(self.decoder.state().into_iter().chain([&codes, &sound]))?;
        let next = self.state.frame_later(self.talker)?;
        self.state.start([&next])?;
        self.ahead = Some(next);

        let mlx = |e: mlx_rs::error::AsSliceError| Error::Model(e.to_string());
        let codes: Vec<[i32; 16]> = codes.try_as_slice::<i32>().map_err(mlx)?.chunks_exact(16).filter_map(|f| f.try_into().ok()).collect();
        let speech = self.state.speech_in(&codes);
        if speech == 0 {
            return Ok(None);
        }
        let sound = sound.try_as_slice::<f32>().map_err(mlx)?;
        Ok(Some(sound[..sound.len() / codes.len() * speech].to_vec()))
    }
}

/// Load a BPE tokenizer from vocab.json + merges.txt (Qwen2 format).
fn load_bpe_tokenizer(model_dir: &Path) -> Result<tokenizers::Tokenizer> {
    use tokenizers::models::bpe::BPE;
    use tokenizers::Tokenizer;

    let vocab_path = model_dir.join("vocab.json");
    let merges_path = model_dir.join("merges.txt");

    if !vocab_path.exists() || !merges_path.exists() {
        return Err(Error::Config(
            "vocab.json and merges.txt required for BPE tokenizer".to_string(),
        ));
    }

    let bpe = BPE::from_file(
        &vocab_path.to_string_lossy(),
        &merges_path.to_string_lossy(),
    )
    .build()
    .map_err(|e| Error::Model(format!("BPE build error: {e}")))?;

    let mut tokenizer = Tokenizer::new(bpe);

    // Add byte-level pre-tokenizer (matches Qwen2 tokenizer)
    use tokenizers::pre_tokenizers::byte_level::ByteLevel;
    let split = tokenizers::pre_tokenizers::split::Split::new(
        tokenizers::pre_tokenizers::split::SplitPattern::Regex(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+".into(),
        ),
        tokenizers::SplitDelimiterBehavior::Isolated,
        false,
    ).map_err(|e| Error::Model(e.to_string()))?;
    tokenizer.with_normalizer(Some(tokenizers::normalizers::NFC));
    tokenizer.with_pre_tokenizer(Some(tokenizers::pre_tokenizers::sequence::Sequence::new(vec![
        split.into(),
        ByteLevel::new(false, false, false).into(),
    ])));

    // Add byte-level decoder
    use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
    tokenizer.with_decoder(Some(ByteLevelDecoder::new(false, true, false)));

    Ok(tokenizer)
}

