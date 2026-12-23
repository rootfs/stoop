//! The engine as others see it: a handle that sends jobs to its thread.

use std::path::Path;
use std::pin::Pin;
use std::sync::mpsc;
use std::task::{Context, Poll};

use futures_core::Stream;
use tokio::sync::{mpsc as channel, oneshot};

use crate::work::{self, Hear, Job, Say};
use crate::{Error, Heard, Manner, Result};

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
            .spawn(move || match work::load(&hearing, &speaking) {
                Ok(models) => {
                    if ready.send(Ok(())).is_ok() {
                        models.work(&todo);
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
