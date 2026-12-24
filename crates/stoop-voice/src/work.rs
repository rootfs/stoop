//! One thread that has the models and does one thing at a time, as MLX wants
//! it. Speech is made a piece at a time, and between two pieces it hears: who
//! cuts in is understood while the assistant still speaks.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, Once, PoisonError, mpsc};
use std::time::Instant;

use qwen3_asr_mlx::Qwen3ASR;
use qwen3_tts_mlx::{Said, Synthesizer};
use tokio::sync::{mpsc as channel, oneshot};

use crate::{Error, HEARING_RATE, Heard, Manner, Result, VOICES, Word};

/// Frames in each piece of speech. It starts with little, to be heard soon;
/// larger pieces are made faster, which leaves time to spare.
const PIECES: [usize; 3] = [1, 2, 4];
/// The least there is to hear: a tenth of a second.
const SHORTEST: usize = HEARING_RATE as usize / 10;
/// Memory kept at hand between two uses.
const SPARE_MEMORY: usize = 512 << 20;
/// So many frames of what was said before are enough to go on from.
const LOOK_BACK: usize = 120;

/// Less than this may be heard in a language nobody spoke.
const A_FEW_WORDS: usize = 2 * HEARING_RATE as usize;
/// This much tells the language well.
const A_SENTENCE: usize = 3 * HEARING_RATE as usize;
/// How much surer another language has to be.
const SURER: f32 = 0.05;
/// So many languages are tried.
const LANGUAGES: usize = 3;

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
    /// Languages that somebody speaks.
    Languages(Vec<String>),
    Hear(Hear),
    Say(Say),
    Rest,
    Wake,
}

fn failed(e: impl std::fmt::Display) -> Error {
    Error::Model(e.to_string())
}

fn manner<'a>(m: &'a Manner, voice: &'a str) -> qwen3_tts_mlx::Manner<'a> {
    qwen3_tts_mlx::Manner { speaker: voice, language: m.language.as_deref().unwrap_or("auto"), style: &m.style, seed: m.seed }
}

/// The voices that there are of those that were asked for.
fn voice(asked: &str) -> String {
    let known = asked.split('+').filter_map(|n| VOICES.into_iter().find(|v| v.eq_ignore_ascii_case(n.trim())));
    let known: Vec<&str> = known.collect();
    if known.is_empty() { VOICES[0].into() } else { known.join("+") }
}

pub struct Models {
    ears: Qwen3ASR,
    mouth: Synthesizer,
}

impl Models {
    /// Loads both and has each do something once: the first use is slow.
    pub fn load(hearing: &Path, speaking: &Path) -> Result<Self> {
        let start = Instant::now();
        mlx_rs_core::memory::set_cache_limit(SPARE_MEMORY);
        let mut ears = Qwen3ASR::load(hearing).map_err(failed)?;
        let mut mouth = Synthesizer::load(speaking).map_err(failed)?;
        ears.hear(&[0.0; HEARING_RATE as usize], "", None, &[]).map_err(failed)?;
        let mut warm = mouth.speak("Hello there.", manner(&Manner::default(), VOICES[0]), &Said::default()).map_err(failed)?;
        for frames in PIECES {
            warm.next(frames).map_err(failed)?;
        }
        drop(warm);
        tracing::info!(ms = start.elapsed().as_millis(), "voice engine loaded");
        Ok(Self { ears, mouth })
    }
}

/// What was heard last, for when more of the same is to be heard.
#[derive(Default)]
struct Before {
    start: Vec<f32>,
    tokens: Vec<i32>,
}

/// What was said last.
struct Last {
    said: Said,
    /// The frames of each text in `said`; the last is the one said last.
    parts: Vec<(String, usize)>,
    voice: String,
    style: String,
    /// It was said to the end.
    whole: bool,
}

/// Held while the models work.
static BUSY: Mutex<()> = Mutex::new(());

fn busy() -> MutexGuard<'static, ()> {
    BUSY.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A program that exits takes MLX apart while this thread may be in the middle
/// of a word, and crashes. So at the exit it ends its step, and starts no other.
#[allow(unsafe_code)]
fn halt_at_exit() {
    extern "C" fn halt() {
        std::mem::forget(busy());
    }
    unsafe extern "C" {
        fn atexit(f: extern "C" fn()) -> std::ffi::c_int;
    }
    static ONCE: Once = Once::new();
    // What is set up last is taken apart first: the models are loaded by now.
    ONCE.call_once(|| {
        // SAFETY: `halt` is a function of the program itself and does not unwind.
        let _ = unsafe { atexit(halt) };
    });
}

pub struct Worker {
    /// `None` while they rest.
    models: Option<Models>,
    folders: (PathBuf, PathBuf),
    before: Before,
    last: Option<Last>,
    waiting: VecDeque<Say>,
    spoken: Spoken,
}

/// The languages somebody speaks, the latest last.
#[derive(Default)]
struct Spoken(Vec<String>);

impl Spoken {
    fn add(&mut self, language: &str) {
        self.0.retain(|l| l != language);
        self.0.push(language.to_owned());
        if self.0.len() > LANGUAGES {
            self.0.remove(0);
        }
    }

    /// Those to try if `language` was heard in so much sound: a word or two
    /// may sound like any language, and seldom are in a new one.
    fn instead_of(&self, language: &str, samples: usize) -> &[String] {
        if samples < A_FEW_WORDS && !self.0.iter().any(|l| l == language) { &self.0 } else { &[] }
    }
}

fn sure(h: &qwen3_asr_mlx::Heard) -> f32 {
    h.words.iter().map(|w| w.sure).sum::<f32>() / h.words.len().max(1) as f32
}

fn hear(ears: &mut Qwen3ASR, before: &mut Before, spoken: &mut Spoken, h: &Hear) -> Result<Heard> {
    // More of the same begins with the same sound.
    let start = &h.sound[..SHORTEST];
    let guess = if before.start == start { std::mem::take(&mut before.tokens) } else { Vec::new() };
    let mut heard = ears.hear(&h.sound, &h.context, None, &guess).map_err(failed)?;
    // After much context the model may take a single word, such as "stop", for
    // nothing.
    if heard.text.is_empty() && !h.context.is_empty() {
        heard = ears.hear(&h.sound, "", None, &[]).map_err(failed)?;
    }
    if let Some(language) = heard.language.clone().filter(|_| !heard.text.is_empty()) {
        let mut least = sure(&heard) + SURER;
        for l in spoken.instead_of(&language, h.sound.len()) {
            let again = ears.hear(&h.sound, &h.context, Some(l), &[]).map_err(failed)?;
            if sure(&again) > least {
                least = sure(&again);
                heard = again;
            }
        }
        if h.sound.len() >= A_SENTENCE {
            spoken.add(&language);
        }
    }
    *before = Before { start: start.to_vec(), tokens: heard.tokens };
    let words = heard.words.into_iter().map(|w| Word { text: w.text, sure: w.sure }).collect();
    Ok(Heard { text: heard.text, language: heard.language, words })
}

impl Worker {
    pub fn new(models: Models, hearing: PathBuf, speaking: PathBuf) -> Self {
        Self { models: Some(models), folders: (hearing, speaking), before: Before::default(), last: None, waiting: VecDeque::new(), spoken: Spoken::default() }
    }

    fn models(&mut self) -> Result<&mut Models> {
        if self.models.is_none() {
            self.models = Some(Models::load(&self.folders.0, &self.folders.1)?);
        }
        self.models.as_mut().ok_or(Error::Stopped)
    }

    /// Hears what there is to hear; speech waits its turn.
    fn take(&mut self, job: Job) {
        match job {
            // Nobody waits for the words of a turn that has gone on since.
            Job::Hear(h) if h.answer.is_closed() => {}
            Job::Hear(h) if h.sound.len() < SHORTEST => {
                let _ = h.answer.send(Ok(Heard::default()));
            }
            Job::Hear(h) => {
                let (mut before, mut spoken) = (std::mem::take(&mut self.before), std::mem::take(&mut self.spoken));
                let heard = self.models().and_then(|m| hear(&mut m.ears, &mut before, &mut spoken, &h));
                (self.before, self.spoken) = (before, spoken);
                let _ = h.answer.send(heard);
            }
            Job::Say(say) => self.waiting.push_back(say),
            Job::Languages(l) => l.iter().for_each(|l| self.spoken.add(l)),
            Job::Rest if self.waiting.is_empty() => {
                self.models = None;
                mlx_rs_core::memory::clear_cache();
            }
            // It is about to speak.
            Job::Rest => {}
            Job::Wake => {
                if let Err(e) = self.models() {
                    tracing::warn!(error = %e, "the voice engine does not wake");
                }
            }
        }
    }

    /// Works until nobody has a job for it any more.
    pub fn work(mut self, todo: &mpsc::Receiver<Job>) {
        halt_at_exit();
        loop {
            if self.waiting.is_empty() {
                let Ok(job) = todo.recv() else { return };
                let _busy = busy();
                self.take(job);
            }
            while let Ok(job) = todo.try_recv() {
                let _busy = busy();
                self.take(job);
            }
            let Some(say) = self.waiting.pop_front() else { continue };
            if let Err(e) = self.say(&say, todo) {
                let _ = say.out.send(Err(e));
            }
        }
    }

    /// What there is for this to go on from, and the parts of it.
    fn past(&mut self, say: &Say, voice: &str) -> (Said, Vec<(String, usize)>) {
        let Some(last) = self.last.take() else { return Default::default() };
        // The sound so far weighs more than a new manner: a whisper would come
        // out as it was before.
        if !say.manner.goes_on || !last.whole || last.voice != voice || last.style != say.manner.style {
            return Default::default();
        }
        // Only whole texts, and not more than it takes.
        let (mut from, mut frames) = (last.parts.len(), 0);
        while from > 0 && frames + last.parts[from - 1].1 <= LOOK_BACK {
            from -= 1;
            frames += last.parts[from].1;
        }
        let parts = last.parts[from..].to_vec();
        let text = parts.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join(" ");
        (Said { text, frames: last.said.frames[last.said.frames.len() - frames..].to_vec() }, parts)
    }

    fn say(&mut self, say: &Say, todo: &mpsc::Receiver<Job>) -> Result<()> {
        if say.out.is_closed() {
            return Ok(());
        }
        let voice = voice(&say.manner.voice);
        let (past, mut parts) = self.past(say, &voice);
        // The models are lent to the speech, and so is the rest to hearing.
        self.models()?;
        let Some(mut models) = self.models.take() else { return Err(Error::Stopped) };
        let made = self.speak(&mut models, say, &voice, &past, todo);
        self.models = Some(models);
        let (said, whole) = made?;
        let earlier: usize = parts.iter().map(|(_, n)| n).sum();
        parts.push((say.text.clone(), said.frames.len() - earlier));
        self.last = Some(Last { said, parts, voice, style: say.manner.style.clone(), whole });
        Ok(())
    }

    /// Everything that was said, and whether it was said to the end.
    fn speak(&mut self, models: &mut Models, say: &Say, voice: &str, past: &Said, todo: &mpsc::Receiver<Job>) -> Result<(Said, bool)> {
        let Models { ears, mouth } = models;
        let mut turn = busy();
        let mut speech = mouth.speak(&say.text, manner(&say.manner, voice), past).map_err(failed)?;
        for &frames in PIECES.iter().chain(PIECES.last().into_iter().cycle()) {
            drop(turn);
            turn = busy();
            while let Ok(job) = todo.try_recv() {
                match job {
                    Job::Hear(h) if h.answer.is_closed() || h.sound.len() < SHORTEST => self.take(Job::Hear(h)),
                    Job::Hear(h) => {
                        let heard = hear(ears, &mut self.before, &mut self.spoken, &h);
                        let _ = h.answer.send(heard);
                    }
                    Job::Say(say) => self.waiting.push_back(say),
                    Job::Languages(l) => l.iter().for_each(|l| self.spoken.add(l)),
                    // It is awake, and has no time to rest.
                    Job::Rest | Job::Wake => {}
                }
            }
            if say.out.is_closed() {
                return Ok((speech.said(), false));
            }
            let Some(sound) = speech.next(frames).map_err(failed)? else { break };
            let _ = say.out.send(Ok(sound));
        }
        Ok((speech.said(), true))
    }
}

#[cfg(test)]
mod tests {
    use super::{A_FEW_WORDS, A_SENTENCE, Spoken, voice};

    #[test]
    fn a_word_or_two_is_tried_in_the_languages_somebody_speaks() {
        let mut s = Spoken::default();
        assert!(s.instead_of("Dutch", 9_000).is_empty(), "nothing to go by");
        ["English", "Chinese", "German", "English", "French"].iter().for_each(|l| s.add(l));
        assert_eq!(s.instead_of("Dutch", 9_000), ["German", "English", "French"]);
        assert!(s.instead_of("English", 9_000).is_empty());
        assert!(s.instead_of("Dutch", A_FEW_WORDS).is_empty() && s.instead_of("Dutch", A_SENTENCE).is_empty());
    }

    #[test]
    fn unknown_voices_are_left_out() {
        assert_eq!(voice("Vivian"), "vivian");
        assert_eq!(voice("vivian + Ryan"), "vivian+ryan");
        assert_eq!(voice("marin+ryan"), "ryan");
        assert_eq!([voice("marin"), voice("")], ["vivian", "vivian"]);
    }
}
