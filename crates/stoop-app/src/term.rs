//! A terminal stand-in for the voice and overlay: replies stream to stdout,
//! progress goes to stderr, and Return stops a pending action.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::io::Write;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::{Mutex as AsyncMutex, mpsc};
use tokio_util::sync::CancellationToken;
use stoop_core::agent::{AgentEvent, AgentUi, CountdownEnd};
use stoop_core::model::Usage;

/// Lines typed by the user, shared by the conversation and countdowns.
#[derive(Debug)]
pub struct Input(AsyncMutex<mpsc::Receiver<String>>);

impl Input {
    pub fn stdin() -> Self {
        let (tx, rx) = mpsc::channel(16);
        tokio::spawn(async move {
            let mut lines = BufReader::new(tokio::io::stdin()).lines();
            while let Ok(Some(l)) = lines.next_line().await {
                if tx.send(l).await.is_err() {
                    break;
                }
            }
        });
        Self(AsyncMutex::new(rx))
    }

    /// The next line, or `None` at end of input.
    pub async fn line(&self) -> Option<String> {
        self.0.lock().await.recv().await
    }

    /// Whether anything was typed since the last read; consumes it.
    async fn typed(&self) -> bool {
        let mut rx = self.0.lock().await;
        let mut any = false;
        while rx.try_recv().is_ok() {
            any = true;
        }
        any
    }
}

#[derive(Debug)]
pub struct TerminalUi {
    input: std::sync::Arc<Input>,
    /// What was spoken this turn, for the conversation history.
    spoken: Mutex<String>,
    usage: Mutex<Option<Usage>>,
}

impl TerminalUi {
    pub fn new(input: std::sync::Arc<Input>) -> Self {
        Self { input, spoken: Mutex::default(), usage: Mutex::default() }
    }

    /// Takes the text spoken and the last usage report since the last call.
    pub fn take_turn(&self) -> (String, Option<Usage>) {
        let spoken = std::mem::take(&mut *self.spoken.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        let usage = self.usage.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
        (spoken, usage)
    }

    fn note(&self, text: &str) {
        let mut s = self.spoken.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if !s.is_empty() && !s.ends_with(char::is_whitespace) && !text.starts_with(char::is_whitespace) {
            s.push(' ');
        }
        s.push_str(text);
    }
}

fn status(s: &str) {
    eprintln!("\x1b[2m{s}\x1b[0m");
}

#[async_trait]
impl AgentUi for TerminalUi {
    async fn say(&self, text: &str) {
        let (_, text) = stoop_speech::voice::tone(text);
        println!("{text}");
        self.note(text);
    }

    fn speak_delta(&self, delta: &str) -> bool {
        print!("{delta}");
        let _ = std::io::stdout().flush();
        self.note(delta);
        true
    }

    fn speak_end(&self) {
        println!();
    }

    async fn countdown(&self, summary: &str, seconds: u32, cancel: CancellationToken) -> CountdownEnd {
        // Anything typed while the task ran counts as wanting to intervene.
        if self.input.typed().await {
            status("Stopped: you typed while I was working.");
            return CountdownEnd::Stopped;
        }
        eprintln!("\x1b[1m{summary}\x1b[0m in {seconds} s. Press Return to stop.");
        tokio::select! {
            () = tokio::time::sleep(Duration::from_secs(u64::from(seconds))) => CountdownEnd::Elapsed,
            _ = self.input.line() => { status("Stopped."); CountdownEnd::Stopped }
            () = cancel.cancelled() => CountdownEnd::Stopped,
        }
    }

    fn event(&self, e: AgentEvent) {
        match e {
            AgentEvent::Observing | AgentEvent::Thinking | AgentEvent::Checking => {}
            AgentEvent::Acting { summary } => status(&format!("→ {summary}")),
            AgentEvent::Pointing { label, .. } => status(&format!("↗ {label}")),
            AgentEvent::HandsOff(true) => status("⏸ waiting until you let go of the mouse and keyboard"),
            AgentEvent::HandsOff(false) => {}
            AgentEvent::Held { summary, reason } => status(&format!("⏸ {summary}: {reason}")),
            AgentEvent::Blocked { reason } => status(&format!("⛔ {reason}")),
            AgentEvent::Limited { reason } => status(&format!("ℹ {reason}")),
            AgentEvent::Usage(u) => *self.usage.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(u),
        }
    }
}
