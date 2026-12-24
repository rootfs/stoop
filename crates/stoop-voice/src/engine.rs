//! The engine as others see it: a handle that sends jobs to its thread.

use std::path::Path;
use std::pin::Pin;
use std::sync::mpsc;
use std::task::{Context, Poll};

use futures_core::Stream;
use tokio::sync::{mpsc as channel, oneshot};

use crate::work::{self, Hear, Job, Say};
use crate::place::place;
use crate::{Error, Heard, Manner, Result, SPEAKING_RATE};

/// Hears and speaks. Clones share the models, which are freed with the last
/// of them. It needs no particular async runtime.
#[derive(Debug, Clone)]
pub struct Engine {
    jobs: mpsc::Sender<Job>,
}

impl Engine {
    /// Loads the models from the folders that hold them, as `mlx-community`
    /// publishes Qwen3-ASR and Qwen3-TTS CustomVoice. The folders are only read.
    pub async fn load(hearing: impl AsRef<Path>, speaking: impl AsRef<Path>) -> Result<Self> {
        if !crate::has_kernels() {
            return Err(Error::NoKernels);
        }
        let (hearing, speaking) = (hearing.as_ref().to_owned(), speaking.as_ref().to_owned());
        let (jobs, todo) = mpsc::channel();
        let (ready, loaded) = oneshot::channel();
        std::thread::Builder::new()
            .name("voice".into())
            .spawn(move || match work::Models::load(&hearing, &speaking) {
                Ok(models) => {
                    if ready.send(Ok(())).is_ok() {
                        work::Worker::new(models, hearing, speaking).work(&todo);
                    }
                }
                Err(e) => {
                    let _ = ready.send(Err(e));
                }
            })
            .map_err(|e| Error::Model(e.to_string()))?;
        loaded.await.map_err(|_| Error::Stopped)??;
        Ok(Self { jobs })
    }

    /// Turns speech into words: mono, at [`HEARING_RATE`](crate::HEARING_RATE).
    /// `context` is what was said before, or names that may come up; it helps
    /// with words that sound alike. Speech that is being made waits for it.
    ///
    /// Call it again and again with all that was said so far while somebody
    /// speaks: what it wrote the last time makes the next time short.
    pub async fn hear(&self, sound: &[f32], context: &str) -> Result<Heard> {
        let (answer, heard) = oneshot::channel();
        let job = Hear { sound: sound.to_vec(), context: context.into(), answer };
        self.jobs.send(Job::Hear(job)).map_err(|_| Error::Stopped)?;
        heard.await.map_err(|_| Error::Stopped)?
    }

    /// Starts to say a text, best a sentence at a time. Several are said one
    /// after the other.
    #[must_use]
    pub fn say(&self, text: &str, manner: &Manner) -> Saying {
        let (out, sound) = channel::unbounded_channel();
        // If the thread is gone, so is the sender, and `Saying` ends with it.
        let sent = self.jobs.send(Job::Say(Say { text: text.into(), manner: manner.clone(), out })).is_ok();
        Saying { sound, stopped: !sent }
    }

    /// Turns to another manner in the middle of a text. `sound` is what was
    /// made of the text until now, and `from` the sample from where on it may
    /// change, such as what was not played yet. Gives the sample where the old
    /// sound is to end, in the next pause between two words, and the speech
    /// that follows there.
    pub async fn say_rest(&self, text: &str, sound: &[f32], from: usize, manner: &Manner) -> Result<(usize, Saying)> {
        let mut found = (sound.len(), "");
        for (i, end) in quiet(sound, from).into_iter().enumerate() {
            let heard = self.hear(&lower(&sound[..end]), "").await?;
            let (at, between_words) = place(text, &heard.text);
            if i == 0 || between_words {
                found = (end, text[at..].trim_start());
            }
            // Some sounds within a word are as quiet as a pause.
            if between_words {
                break;
            }
        }
        Ok((found.0, self.say(found.1, manner)))
    }

    /// Languages that whoever speaks is known to use, in English, such as
    /// `Chinese`. A word or two alone may sound like any language; then these
    /// are tried too, and those that were heard in longer speech.
    pub fn expect_languages(&self, languages: impl IntoIterator<Item = impl Into<String>>) {
        let _ = self.jobs.send(Job::Languages(languages.into_iter().map(Into::into).collect()));
    }

    /// Frees the memory of the models, once what was asked for is done. They
    /// are loaded again when they are next needed, which takes about half a
    /// second; [`wake`](Self::wake) does so beforehand.
    pub fn rest(&self) {
        let _ = self.jobs.send(Job::Rest);
    }

    /// Has the models ready again.
    pub fn wake(&self) {
        let _ = self.jobs.send(Job::Wake);
    }
}

/// The quietest places in the second after `from`, the best first, and apart
/// from each other.
fn quiet(sound: &[f32], from: usize) -> Vec<usize> {
    const STEP: usize = SPEAKING_RATE as usize / 100;
    let from = from.min(sound.len());
    let next = &sound[from..(from + SPEAKING_RATE as usize).min(sound.len())];
    // Four steps are 40 ms: longer than the gap within a "t", shorter than a
    // pause.
    let loud = |w: &[f32]| w.iter().map(|s| s * s).sum::<f32>();
    let mut all: Vec<(f32, usize)> =
        next.windows(4 * STEP).step_by(STEP).enumerate().map(|(i, w)| (loud(w), from + (i + 2) * STEP)).collect();
    all.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut places: Vec<usize> = Vec::new();
    for (_, at) in all {
        if places.len() < 4 && places.iter().all(|p| p.abs_diff(at) > 10 * STEP) {
            places.push(at);
        }
    }
    if places.is_empty() { vec![sound.len()] } else { places }
}

/// From the rate of speaking to that of hearing: two samples of three.
fn lower(sound: &[f32]) -> Vec<f32> {
    // A little smoothing keeps what is too high for it from sounding low.
    let at = |i: usize| sound.get(i).copied().unwrap_or(0.0);
    let smooth = |i: usize| (at(i.wrapping_sub(1)) + 2.0 * at(i) + at(i + 1)) / 4.0;
    (0..sound.len() / 3).flat_map(|i| [smooth(3 * i), f32::midpoint(smooth(3 * i + 1), smooth(3 * i + 2))]).collect()
}

/// Speech as it is made: pieces of mono sound at
/// [`SPEAKING_RATE`](crate::SPEAKING_RATE). Dropping it stops the speech.
#[derive(Debug)]
pub struct Saying {
    sound: channel::UnboundedReceiver<Result<Vec<f32>>>,
    stopped: bool,
}

impl Stream for Saying {
    type Item = Result<Vec<f32>>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if std::mem::take(&mut self.stopped) {
            return Poll::Ready(Some(Err(Error::Stopped)));
        }
        self.sound.poll_recv(cx)
    }
}

#[cfg(test)]
mod tests {
    use super::{lower, quiet};

    #[test]
    fn a_cut_is_made_in_the_pause() {
        let mut sound = vec![0.5; 24_000];
        sound[9_600..12_000].fill(0.0);
        let places = quiet(&sound, 4_800);
        assert!((9_600..12_000).contains(&places[0]) && places.len() > 1, "{places:?}");
        assert_eq!((quiet(&sound, 30_000), quiet(&[], 0)), (vec![24_000], vec![0]), "past the end");
        assert_eq!(lower(&[0.5; 2_400]).len(), 1_600);
    }
}
