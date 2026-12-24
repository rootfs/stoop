//! Runs the conversation behind the panel: opens the microphone when it is
//! woken, closes it when it is put to sleep, and keeps the conversation
//! across both.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use stoop_core::model::Transcribe;
use stoop_app::stack::Stack;
use stoop_app::talk::{self, TalkEvent, TalkOptions};
use stoop_app::permissions;
use stoop_app::wake::Doze;
use stoop_app::whose::Follower;

use stoop_core::safety::Checks;

use crate::assistant::{Assistant, prepare};
use crate::boundary::Boundary;
use crate::config::{self, Config};
use crate::doing::Watch;
use crate::level::{Levels, Metered};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// Have everything ready, without listening.
    Prepare,
    Wake,
    /// Doze until it is called, or, without a wake phrase, close the
    /// microphone.
    Sleep,
    /// Close the microphone.
    Deafen,
    /// Stop what is being said or done, of which the user heard this.
    Stop(String),
    /// How much to check from now on.
    Safety(Checks),
    /// Forget the conversation and begin another.
    Anew,
    Quit,
}

#[derive(Debug)]
pub enum Event {
    Awake,
    /// `true` if it can still be woken by voice.
    Asleep(bool),
    Talk(TalkEvent),
    Failed(String),
    /// The conversation has ended, as asked by [`Command::Quit`].
    Done,
}

/// How long the conversation may take to wind down.
/// Asleep for so long, it may stay so. The speech models have 6 GB, and are back
/// in half a second, before the first word is said.
const GIVE_BACK: Duration = Duration::from_secs(5 * 60);
const WIND_DOWN: Duration = Duration::from_secs(4);

struct Talking {
    run: JoinHandle<Result<()>>,
    cancel: CancellationToken,
}

/// Tells the main thread, which may be idle.
#[derive(Clone)]
struct Out(UnboundedSender<Event>);

impl Out {
    fn send(&self, e: Event) {
        let _ = self.0.send(e);
        super::ring();
    }
}

struct Session {
    config: Config,
    watch: Arc<Watch>,
    levels: Arc<Levels>,
    out: Out,
    made: Option<(Stack, Arc<Boundary>)>,
    assistant: Option<Arc<Assistant>>,
    talking: Option<Talking>,
    doze: Arc<Doze>,
    /// It is asleep, and at this time gives back what memory it can.
    idle: Option<tokio::time::Instant>,
    /// Tells the user's voice from others.
    follower: Option<Arc<Follower>>,
}

impl Session {
    /// Loads what is needed, once, so that it can listen at once.
    async fn ready(&mut self) -> Result<(Stack, Arc<Assistant>)> {
        if self.made.is_none() {
            self.made = Some(prepare(&self.config).await.context("Stoop is not ready")?);
            self.follower = match Follower::load().await {
                Ok(l) => Some(Arc::new(l)),
                Err(e) => {
                    tracing::warn!(error = %format!("{e:#}"), "everyone is taken for the user");
                    None
                }
            };
        }
        let (stack, boundary) = self.made.clone().context("nothing was made")?;
        let assistant = match &self.assistant {
            Some(a) => a.clone(),
            None => {
                let a = Arc::new(Assistant::new(stack.clone(), self.config.clone(), boundary).watched(self.watch.clone()));
                a.warm_up(stack.platform.clone()).await?;
                self.config.resume = a.session();
                config::keep_conversation(self.config.resume.as_deref());
                self.assistant = Some(a.clone());
                a
            }
        };
        Ok((stack, assistant))
    }

    /// Starts listening.
    async fn wake(&mut self) -> Result<()> {
        self.out.send(Event::Awake);
        self.idle = None;
        if let Some((s, _)) = &self.made {
            s.speech.hearing.wake();
        }
        self.doze.set(false);
        if self.talking.is_some() {
            self.out.send(Event::Talk(TalkEvent::Ready));
            return Ok(());
        }
        let (stack, assistant) = self.ready().await?;
        let inner = stack.platform.audio().context("this Mac has no audio")?;
        let audio = Arc::new(Metered { inner, levels: self.levels.clone() });
        let (tx, mut rx) = unbounded_channel();
        let out = self.out.clone();
        tokio::spawn(async move {
            while let Some(e) = rx.recv().await {
                // Only for who asks for it: it is what the user says.
                tracing::debug!(event = ?e, "talk");
                out.send(Event::Talk(e));
            }
        });
        let cancel = CancellationToken::new();
        let opts = TalkOptions { captions: true, voice: self.config.voice.clone(), style: self.config.voice_style.clone(), doze: Some(self.doze.clone()), follower: self.follower.clone(), ..TalkOptions::default() };
        let run = tokio::spawn(talk::run(stack, audio, assistant, opts, Some(tx), cancel.clone()));
        self.talking = Some(Talking { run, cancel });
        Ok(())
    }

    /// Closes the microphone and stops whatever was going on.
    async fn hush(&mut self) {
        if let Some(a) = &self.assistant {
            a.stop_helpers();
        }
        if let Some(mut t) = self.talking.take() {
            t.cancel.cancel();
            if tokio::time::timeout(WIND_DOWN, &mut t.run).await.is_err() {
                tracing::warn!("the conversation did not stop in time");
                // The microphone is not to stay open whatever happens.
                t.run.abort();
            }
        }
    }

    fn failed(&mut self, e: &anyhow::Error) {
        tracing::warn!(error = %format!("{e:#}"), "the conversation failed");
        // The next try starts afresh, whatever it was.
        self.assistant = None;
        let missing = permissions::missing_summary().map(|m| format!(" Stoop may also need {m}.")).unwrap_or_default();
        self.out.send(Event::Failed(format!("{e:#}.{missing}")));
    }

    /// Waits for the conversation to end by itself.
    async fn ended(&mut self) -> Result<()> {
        let r = match &mut self.talking {
            Some(t) => (&mut t.run).await,
            None => std::future::pending().await,
        };
        self.talking = None;
        r?
    }

    async fn run(mut self, mut commands: UnboundedReceiver<Command>) {
        loop {
            let idle = self.idle;
            let next = tokio::select! {
                c = commands.recv() => c,
                () = async { tokio::time::sleep_until(idle.unwrap_or_else(tokio::time::Instant::now)).await }, if idle.is_some() => {
                    self.idle = None;
                    if let Some((s, _)) = &self.made {
                        tracing::info!("asleep for a while; the speech models give back their memory");
                        s.speech.hearing.rest();
                    }
                    continue;
                }
                r = self.ended() => {
                    match r {
                        Ok(()) => { self.out.send(Event::Asleep(false)); }
                        Err(e) => self.failed(&e),
                    }
                    continue;
                }
            };
            let done = match next {
                Some(Command::Prepare) => {
                    // Whatever is wrong is told when it is wanted.
                    if let Err(e) = self.ready().await {
                        tracing::warn!(error = %format!("{e:#}"), "not ready yet");
                    }
                    Ok(())
                }
                Some(Command::Wake) => self.wake().await,
                Some(Command::Sleep) if self.talking.is_some() && !self.doze.phrase().is_empty() => {
                    self.doze.set(true);
                    self.out.send(Event::Asleep(true));
                    Ok(())
                }
                Some(Command::Sleep | Command::Deafen) => {
                    self.hush().await;
                    self.idle = Some(tokio::time::Instant::now() + GIVE_BACK);
                    self.out.send(Event::Asleep(false));
                    Ok(())
                }
                Some(Command::Stop(heard)) => {
                    if let Some(a) = &self.assistant {
                        talk::Brain::interrupted(a.as_ref(), &heard);
                    }
                    let was = self.talking.is_some();
                    self.hush().await;
                    if was { self.wake().await } else { Ok(()) }
                }
                Some(Command::Safety(c)) => {
                    self.config.safety = c;
                    if let Some((s, _)) = &self.made {
                        s.gate.set_checks(c);
                    }
                    Ok(())
                }
                Some(Command::Anew) => {
                    self.hush().await;
                    self.config.resume = None;
                    config::keep_conversation(None);
                    self.assistant = None;
                    self.wake().await
                }
                Some(Command::Quit) | None => {
                    self.hush().await;
                    self.assistant = None;
                    self.out.send(Event::Done);
                    return;
                }
            };
            if let Err(e) = done {
                self.failed(&e);
            }
        }
    }
}

/// Starts it, asleep. It carries on the last conversation.
pub fn start(mut config: Config, watch: Arc<Watch>, levels: Arc<Levels>, out: UnboundedSender<Event>, commands: UnboundedReceiver<Command>) {
    config.resume = config.resume.or_else(config::last_conversation);
    let doze = Arc::new(Doze::new(config.wake_phrase.trim(), false));
    let s = Session { config, watch, levels, out: Out(out), made: None, assistant: None, talking: None, doze, idle: None, follower: None };
    tokio::spawn(s.run(commands));
}
