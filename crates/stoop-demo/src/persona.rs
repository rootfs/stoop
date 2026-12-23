//! The demo's picky content creator: a [`Reviewer`] that speaks.
//!
//! It hears the assistant through the playback tap (transcribed, cut where
//! playback stopped), sees the windows through [`Eyes`], and says its
//! opening request, critiques and approval with a TTS voice into the virtual
//! microphone. Nothing is scripted: every line comes from the reviewer
//! model judging real perception, and every decision is logged with its
//! evidence.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use futures::StreamExt;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use stoop_core::model::{TextToSpeech, Voice};

use crate::DemoError;
use crate::captions::CaptionEvent;
use crate::eyes::Eyes;
use crate::mic::VoiceQueue;
use crate::reviewer::{Decision, EndReason, Heard, Reviewer, Verdict};
use crate::tap::Speaker;

pub const TTS_MODEL: &str = "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit";
pub const EARS_MODEL: &str = "Qwen3-ASR-1.7B-8bit";

/// The persona's voice: Qwen3-TTS "aiden" (the assistant speaks as "ryan").
pub fn persona_voice() -> Voice {
    Voice { model: TTS_MODEL.into(), voice: Some("aiden".into()), language: "en".into(), expressive_tags: false }
}

/// The persona's ears and its voice, on a local OpenAI-compatible server.
pub fn voices(endpoint: &stoop_models::Endpoint) -> (stoop_models::OpenAiStt, Arc<dyn TextToSpeech>) {
    (
        stoop_models::OpenAiStt::new(endpoint.clone(), EARS_MODEL, None),
        Arc::new(stoop_models::OpenAiTts::new(endpoint.clone())),
    )
}

#[derive(Debug, Clone)]
pub struct PersonaConfig {
    pub voice: Voice,
    /// How often the windows are looked at.
    pub look_every: Duration,
    /// Minimum time between two reviews.
    pub review_gap: Duration,
    /// The assistant counts as paused after this much silence.
    pub pause: Duration,
    /// A non-urgent remark waits at most this long for a pause.
    pub max_wait_for_pause: Duration,
    /// After approving, how long to let the assistant answer before ending.
    pub linger: Duration,
}

impl Default for PersonaConfig {
    fn default() -> Self {
        Self {
            voice: persona_voice(),
            look_every: Duration::from_secs(6),
            review_gap: Duration::from_secs(5),
            pause: Duration::from_millis(1200),
            max_wait_for_pause: Duration::from_secs(40),
            linger: Duration::from_secs(8),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum PersonaEnd {
    Ended(EndReason),
    Cancelled,
}

#[derive(Debug)]
pub struct PersonaReport {
    pub end: PersonaEnd,
    pub decisions: Vec<Decision>,
    /// Everything the persona said, with when (since the origin).
    pub said: Vec<(Duration, String)>,
}

/// Inputs from the rig.
pub struct Senses {
    /// Assistant speech as heard (see [`crate::hearing::listen`]).
    pub heard: mpsc::UnboundedReceiver<Heard>,
    /// Whether the assistant's voice is playing now.
    pub assistant_speaking: Arc<AtomicBool>,
    pub eyes: Arc<dyn Eyes>,
}

impl std::fmt::Debug for Senses {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Senses").finish_non_exhaustive()
    }
}

pub struct Persona {
    reviewer: Reviewer,
    tts: Arc<dyn TextToSpeech>,
    mouth: Arc<VoiceQueue>,
    cfg: PersonaConfig,
    origin: Instant,
    captions: Option<mpsc::UnboundedSender<CaptionEvent>>,
}

impl std::fmt::Debug for Persona {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Persona").field("reviewer", &self.reviewer).field("cfg", &self.cfg).finish_non_exhaustive()
    }
}

/// Splits text into sentences for streaming synthesis.
pub(crate) fn sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        cur.push(*c);
        let end = matches!(c, '.' | '!' | '?') && chars.get(i + 1).is_none_or(|n| n.is_whitespace());
        if end && cur.trim().len() > 1 {
            out.push(cur.trim().to_owned());
            cur.clear();
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_owned());
    }
    out
}

impl Persona {
    /// `origin` is time zero for evidence and captions (the recording start).
    pub fn new(reviewer: Reviewer, tts: Arc<dyn TextToSpeech>, mouth: Arc<VoiceQueue>, cfg: PersonaConfig, origin: Instant) -> Self {
        Self { reviewer, tts, mouth, cfg, origin, captions: None }
    }

    #[must_use]
    pub fn with_captions(mut self, tx: mpsc::UnboundedSender<CaptionEvent>) -> Self {
        self.captions = Some(tx);
        self
    }

    fn now(&self) -> Duration {
        self.origin.elapsed()
    }

    fn caption(&self, e: CaptionEvent) {
        if let Some(tx) = &self.captions {
            let _ = tx.send(e);
        }
    }

    /// Says `text` into the microphone and returns once it has been heard.
    pub async fn say(&self, text: &str, cancel: &CancellationToken) -> Result<(), DemoError> {
        let mut start = None;
        for s in sentences(text) {
            let mut pcm = self
                .tts
                .speak(&s, &self.cfg.voice, cancel.clone())
                .await
                .map_err(|e| DemoError::Model(format!("persona voice: {e}")))?;
            while let Some(chunk) = tokio::select! {
                () = cancel.cancelled() => None,
                c = pcm.next() => c,
            } {
                let chunk = chunk.map_err(|e| DemoError::Model(format!("persona voice: {e}")))?;
                if start.is_none() {
                    start = Some(self.now());
                }
                self.mouth.push(chunk.sample_rate, &chunk.samples);
            }
            if cancel.is_cancelled() {
                self.mouth.clear();
                return Ok(());
            }
        }
        tokio::select! {
            () = cancel.cancelled() => self.mouth.clear(),
            () = self.mouth.finished() => {}
        }
        let end = self.now();
        self.caption(CaptionEvent::Said { speaker: Speaker::Persona, start: start.unwrap_or(end), end, text: text.trim().to_owned() });
        Ok(())
    }

    /// Waits until the assistant has been silent for the pause length (or
    /// the bound is reached).
    async fn wait_for_pause(&self, speaking: &AtomicBool, cancel: &CancellationToken) {
        let deadline = Instant::now() + self.cfg.max_wait_for_pause;
        let mut quiet_since: Option<Instant> = None;
        while Instant::now() < deadline && !cancel.is_cancelled() {
            if speaking.load(Ordering::SeqCst) {
                quiet_since = None;
            } else if quiet_since.get_or_insert_with(Instant::now).elapsed() >= self.cfg.pause {
                return;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// Runs the persona until it ends the session or `cancel` fires.
    pub async fn run(mut self, mut senses: Senses, cancel: CancellationToken) -> Result<PersonaReport, DemoError> {
        let mut decisions = Vec::new();
        let mut said = Vec::new();
        let opening = self
            .reviewer
            .opening(self.now(), cancel.clone())
            .await
            .map_err(|e| DemoError::Model(e.to_string()))?;
        said.push((self.now(), opening.clone()));
        self.say(&opening, &cancel).await?;

        let mut look = tokio::time::interval(self.cfg.look_every);
        look.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        let mut last_review: Option<Instant> = None;
        let mut fresh = false;
        let mut last_seen: Vec<(String, String)> = Vec::new();
        let end = loop {
            tokio::select! {
                () = cancel.cancelled() => break PersonaEnd::Cancelled,
                h = senses.heard.recv() => match h {
                    Some(h) => {
                        self.reviewer.observe_heard(h);
                        fresh = true;
                    }
                    None => break PersonaEnd::Cancelled,
                },
                _ = look.tick() => {
                    match senses.eyes.look(self.now()).await {
                        Ok(shots) => for s in shots {
                            let sha = s.sha256();
                            if last_seen.iter().any(|(w, h)| *w == s.window && *h == sha) {
                                continue;
                            }
                            last_seen.retain(|(w, _)| *w != s.window);
                            last_seen.push((s.window.clone(), sha));
                            self.reviewer.observe_screen(s);
                            fresh = true;
                        },
                        Err(e) => tracing::warn!("persona could not look: {e}"),
                    }
                }
            }
            if !fresh || last_review.is_some_and(|t| t.elapsed() < self.cfg.review_gap) {
                continue;
            }
            fresh = false;
            last_review = Some(Instant::now());
            let speaking = senses.assistant_speaking.load(Ordering::SeqCst);
            let d = match self.reviewer.review(self.now(), speaking, cancel.clone()).await {
                Ok(d) => d,
                Err(e) => {
                    tracing::warn!("review failed: {e}");
                    continue;
                }
            };
            tracing::info!(verdict = ?d.verdict, interrupt = d.interrupt, notes = ?d.notes, "persona decision");
            decisions.push(d.clone());
            match d.verdict {
                Verdict::Wait => {}
                Verdict::Critique(c) => {
                    if d.interrupt {
                        if senses.assistant_speaking.load(Ordering::SeqCst) {
                            self.caption(CaptionEvent::Interruption { at: self.now(), by: Speaker::Persona });
                        }
                    } else {
                        self.wait_for_pause(&senses.assistant_speaking, &cancel).await;
                    }
                    said.push((self.now(), c.spoken.clone()));
                    self.say(&c.spoken, &cancel).await?;
                }
                Verdict::Approve { spoken, .. } => {
                    self.wait_for_pause(&senses.assistant_speaking, &cancel).await;
                    said.push((self.now(), spoken.clone()));
                    self.say(&spoken, &cancel).await?;
                    tokio::select! {
                        () = cancel.cancelled() => {}
                        () = tokio::time::sleep(self.cfg.linger) => {}
                    }
                    self.wait_for_pause(&senses.assistant_speaking, &cancel).await;
                    break PersonaEnd::Ended(EndReason::Approved);
                }
                Verdict::End { spoken, reason } => {
                    if !spoken.is_empty() {
                        self.wait_for_pause(&senses.assistant_speaking, &cancel).await;
                        said.push((self.now(), spoken.clone()));
                        self.say(&spoken, &cancel).await?;
                    }
                    break PersonaEnd::Ended(reason);
                }
            }
        };
        Ok(PersonaReport { end, decisions, said })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_without_breaking_decimals() {
        assert_eq!(
            sentences("Stop. The angle is 3.5 degrees! Really? ok"),
            vec!["Stop.", "The angle is 3.5 degrees!", "Really?", "ok"]
        );
        assert!(sentences("  ").is_empty());
    }
}
