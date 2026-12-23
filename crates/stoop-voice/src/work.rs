//! One thread that has the models and does one thing at a time, as MLX wants
//! it. Speech is made a piece at a time, and between two pieces it hears: who
//! cuts in is understood while the assistant still speaks.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::mpsc;
use std::time::Instant;

use qwen3_asr_mlx::Qwen3ASR;
use qwen3_tts_mlx::Synthesizer;
use tokio::sync::{mpsc as channel, oneshot};

use crate::{Error, HEARING_RATE, Heard, Manner, Result, VOICES};

/// Frames of 80 ms in each piece of speech. It starts with little, to be heard
/// soon; larger pieces are made faster, which leaves time to spare.
const PIECES: [usize; 3] = [1, 2, 4];
/// The least there is to hear: a tenth of a second.
const SHORTEST: usize = HEARING_RATE as usize / 10;
/// Memory kept at hand between two uses.
const SPARE_MEMORY: usize = 512 << 20;

pub struct Hear {
    pub sound: Vec<f32>,
    pub context: String,
    pub answer: oneshot::Sender<Result<Heard>>,
}

pub struct Say {
    pub text: String,
    pub manner: Manner,
    pub out: channel::UnboundedSender<Result<Vec<f32>>>,
}

pub enum Job {
    Hear(Hear),
    Say(Say),
}

pub struct Models {
    ears: Qwen3ASR,
    mouth: Synthesizer,
}

fn failed(e: impl std::fmt::Display) -> Error {
    Error::Model(e.to_string())
}

/// Loads both models and has each do something once: the first use is slow.
pub fn load(hearing: &Path, speaking: &Path) -> Result<Models> {
    let start = Instant::now();
    mlx_rs_core::memory::set_cache_limit(SPARE_MEMORY);
    let mut ears = Qwen3ASR::load(hearing).map_err(failed)?;
    let mut mouth = Synthesizer::load(speaking).map_err(failed)?;
    ears.hear(&[0.0; HEARING_RATE as usize], "", None).map_err(failed)?;
    let mut warm = mouth.speak("Hello there.", manner(&Manner::default())).map_err(failed)?;
    for frames in PIECES {
        warm.next(frames).map_err(failed)?;
    }
    drop(warm);
    tracing::info!(ms = start.elapsed().as_millis(), "voice engine loaded");
    Ok(Models { ears, mouth })
}

fn manner(m: &Manner) -> qwen3_tts_mlx::Manner<'_> {
    let speaker = VOICES.into_iter().find(|v| v.eq_ignore_ascii_case(&m.voice)).unwrap_or(VOICES[0]);
    qwen3_tts_mlx::Manner { speaker, language: m.language.as_deref().unwrap_or("auto"), style: &m.style, seed: m.seed }
}

fn hear(ears: &mut Qwen3ASR, h: &Hear) -> Result<Heard> {
    let mut heard = ears.hear(&h.sound, &h.context, None).map_err(failed)?;
    // After much context the model may take a single word, such as "stop", for
    // nothing.
    if heard.text.is_empty() && !h.context.is_empty() {
        heard = ears.hear(&h.sound, "", None).map_err(failed)?;
    }
    Ok(Heard { text: heard.text, language: heard.language })
}

/// Hears what there is to hear; speech waits its turn.
fn take(job: Job, ears: &mut Qwen3ASR, waiting: &mut VecDeque<Say>) {
    match job {
        // Nobody waits for the words of a turn that has gone on since.
        Job::Hear(h) if h.answer.is_closed() => {}
        Job::Hear(h) if h.sound.len() < SHORTEST => {
            let _ = h.answer.send(Ok(Heard::default()));
        }
        Job::Hear(h) => {
            let heard = hear(ears, &h);
            let _ = h.answer.send(heard);
        }
        Job::Say(say) => waiting.push_back(say),
    }
}

impl Models {
    /// Works until nobody has a job for it any more.
    pub fn work(mut self, todo: &mpsc::Receiver<Job>) {
        let mut waiting = VecDeque::new();
        loop {
            if waiting.is_empty() {
                let Ok(job) = todo.recv() else { return };
                take(job, &mut self.ears, &mut waiting);
            }
            while let Ok(job) = todo.try_recv() {
                take(job, &mut self.ears, &mut waiting);
            }
            let Some(say) = waiting.pop_front() else { continue };
            if let Err(e) = self.say(&say, todo, &mut waiting) {
                let _ = say.out.send(Err(e));
            }
        }
    }

    fn say(&mut self, say: &Say, todo: &mpsc::Receiver<Job>, waiting: &mut VecDeque<Say>) -> Result<()> {
        if say.out.is_closed() {
            return Ok(());
        }
        let mut speech = self.mouth.speak(&say.text, manner(&say.manner)).map_err(failed)?;
        for &frames in PIECES.iter().chain(PIECES.last().into_iter().cycle()) {
            while let Ok(job) = todo.try_recv() {
                take(job, &mut self.ears, waiting);
            }
            if say.out.is_closed() {
                break;
            }
            let Some(sound) = speech.next(frames).map_err(failed)? else { break };
            let _ = say.out.send(Ok(sound));
        }
        Ok(())
    }
}
