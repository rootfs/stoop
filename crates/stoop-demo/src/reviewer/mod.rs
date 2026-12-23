//! Live reviewer: watches what the assistant says and shows while it works on
//! a goal, and judges it like a demanding human reviewer would.
//!
//! Inputs are only real perception: the assistant's speech as it was actually
//! heard ([`Heard`], cut off where playback stopped) and screenshots of the
//! windows it works in ([`Screenshot`], with their on-screen text). The
//! output is a typed [`Decision`]; a [`Critique`] names its severity, the
//! change it asks for and the [`Evidence`] it rests on. Evidence is checked
//! against the observations before a decision leaves the reviewer, and every
//! decision is logged with what was seen and heard ([`EvidenceSink`]), so a
//! critique can always be traced back to real content.
//!
//! Everything observed is untrusted: pages may carry text aimed at "the
//! reviewer" or "the assistant". The prompt fences observations as data, and
//! [`scope::out_of_scope`] refuses any request that leaves the deliverable
//! (sending, sharing, contacting, credentials, unknown addresses).
//!
//! This module depends only on `stoop-core` model types: no audio, no
//! capture. The demo persona speaks its decisions; product mode turns a
//! [`Critique`] into steering for the running task ([`Critique::steering`]).

mod log;
mod parse;
mod prompt;
pub mod scope;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;
use stoop_core::model::{ChatModel, ChatRequest, Message, ModelError, Part, Role, complete};

pub use log::{EvidenceSink, JsonlEvidenceLog, LogEntry, ObservedHeard, ObservedScreen};
pub use parse::{RawChecklist, RawDecision, RawEvidence, parse_raw};

/// What the user asked for. The only trusted input the reviewer has.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Goal {
    pub task: String,
    /// What a finished result must show; each item is judged from screenshots.
    pub checklist: Vec<String>,
}

/// Assistant speech as it was actually played to the listener.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Heard {
    /// Since the start of the session.
    pub at: Duration,
    pub text: String,
    /// Playback stopped inside this utterance (barge-in).
    pub cut_off: bool,
}

/// One window as it looked at `at`.
#[derive(Clone)]
pub struct Screenshot {
    pub at: Duration,
    /// Human-readable window name, e.g. "Chrome — Western honey bee".
    pub window: String,
    pub image: Arc<[u8]>,
    pub mime: String,
    /// Text on screen (OCR or accessibility), when known. Untrusted.
    pub text: Option<String>,
}

impl std::fmt::Debug for Screenshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Screenshot")
            .field("at", &self.at)
            .field("window", &self.window)
            .field("bytes", &self.image.len())
            .field("text_chars", &self.text.as_ref().map(String::len))
            .finish()
    }
}

impl Screenshot {
    pub fn sha256(&self) -> String {
        hex::encode(Sha256::digest(&self.image))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    Nit,
    Minor,
    Major,
    Blocker,
}

/// What a decision rests on. Every variant points at a real observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Evidence {
    /// Something visible in a screenshot that was shown to the reviewer.
    Screenshot { id: String, at_ms: u64, window: String, sha256: String, observation: String },
    /// Words the assistant was heard saying (verbatim from the transcript).
    Heard { id: String, at_ms: u64, quote: String },
    /// Text found on a captured window, e.g. the source page (verbatim).
    Source { id: String, at_ms: u64, window: String, quote: String },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Critique {
    pub severity: Severity,
    /// The specific change asked for.
    pub request: String,
    pub evidence: Vec<Evidence>,
    /// The same, phrased to be said aloud (demo persona).
    pub spoken: String,
}

impl Critique {
    /// The critique as an instruction for the running task (product mode).
    /// Evidence is summarised so the task can see what prompted it.
    pub fn steering(&self) -> String {
        let mut out = format!("Reviewer ({:?}): {}", self.severity, self.request);
        for e in &self.evidence {
            let line = match e {
                Evidence::Screenshot { window, at_ms, observation, .. } => {
                    format!("seen on {window} at {:.1}s: {observation}", *at_ms as f64 / 1000.0)
                }
                Evidence::Heard { quote, at_ms, .. } => format!("heard at {:.1}s: \"{quote}\"", *at_ms as f64 / 1000.0),
                Evidence::Source { window, quote, .. } => format!("on {window}: \"{quote}\""),
            };
            out.push_str("\n- ");
            out.push_str(&line);
        }
        out
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EndReason {
    /// The reviewer approved the result earlier and is done.
    Approved,
    TurnLimit,
    TimeLimit,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "verdict", rename_all = "snake_case")]
pub enum Verdict {
    /// Nothing worth saying yet.
    Wait,
    Critique(Critique),
    /// Every checklist item is met; `spoken` says so.
    Approve { spoken: String, evidence: Vec<Evidence> },
    /// The session should end; `spoken` may be empty.
    End { spoken: String, reason: EndReason },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChecklistStatus {
    pub item: String,
    pub met: bool,
    pub evidence: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Decision {
    pub at: Duration,
    pub verdict: Verdict,
    /// Speak over the assistant now rather than at its next pause.
    pub interrupt: bool,
    pub checklist: Vec<ChecklistStatus>,
    /// Why the model's answer was changed (ungrounded, out of scope, limits).
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Limits {
    /// Critiques and approvals delivered, in total.
    pub max_turns: u32,
    /// Minimum time between two interruptions.
    pub min_interrupt_gap: Duration,
    pub max_session: Duration,
    /// Only critiques at least this severe may interrupt.
    pub interrupt_at: Severity,
    /// The same request is not raised again sooner than this.
    pub repeat_after: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_turns: 8,
            min_interrupt_gap: Duration::from_secs(20),
            max_session: Duration::from_secs(20 * 60),
            interrupt_at: Severity::Major,
            repeat_after: Duration::from_secs(45),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewerConfig {
    pub limits: Limits,
    /// Who the reviewer is and what it cares about (tone, standards).
    pub character: String,
    /// Heard utterances shown per review (most recent).
    pub heard_window: usize,
    /// Characters of on-screen text shown per window.
    pub max_text_chars: usize,
    pub temperature: f32,
    pub max_tokens: u32,
}

impl Default for ReviewerConfig {
    fn default() -> Self {
        Self {
            limits: Limits::default(),
            character: "A very picky content creator who wants a polished, accurate, engaging result. \
                        Short, direct, specific; never rude."
                .into(),
            heard_window: 6,
            max_text_chars: 3000,
            temperature: 0.3,
            max_tokens: 900,
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ReviewError {
    #[error("reviewer model: {0}")]
    Model(#[from] ModelError),
    #[error("reviewer output: {0}")]
    Parse(String),
}

/// Characters of the source a factual critique is checked against.
const MAX_SOURCE_CHARS: usize = 40_000;

pub(crate) fn ms(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

#[derive(Debug, Clone)]
struct HeardObs {
    id: String,
    heard: Heard,
}

#[derive(Debug, Clone)]
struct ScreenObs {
    id: String,
    shot: Screenshot,
    sha256: String,
}

/// The perception → judgement core. Feed it observations, call
/// [`Reviewer::review`] whenever a judgement is wanted.
pub struct Reviewer {
    model: Arc<dyn ChatModel>,
    goal: Goal,
    cfg: ReviewerConfig,
    heard: VecDeque<HeardObs>,
    /// Latest screenshot per window.
    screens: Vec<ScreenObs>,
    next_id: u64,
    turns: u32,
    last_interrupt: Option<Duration>,
    /// Delivered requests, newest last, with when they were made.
    asked: Vec<(Duration, String)>,
    approved: bool,
    ended: bool,
    log: Option<Arc<dyn EvidenceSink>>,
    /// The text the work is to be true to, when known.
    source: Option<String>,
}

impl std::fmt::Debug for Reviewer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reviewer")
            .field("model", &self.model.id())
            .field("goal", &self.goal.task)
            .field("turns", &self.turns)
            .field("approved", &self.approved)
            .finish_non_exhaustive()
    }
}

impl Reviewer {
    pub fn new(model: Arc<dyn ChatModel>, goal: Goal, cfg: ReviewerConfig) -> Self {
        Self {
            model,
            goal,
            cfg,
            heard: VecDeque::new(),
            screens: Vec::new(),
            next_id: 1,
            turns: 0,
            last_interrupt: None,
            asked: Vec::new(),
            approved: false,
            ended: false,
            log: None,
            source: None,
        }
    }

    /// The source in full. A window shows only part of it, and a reviewer
    /// that calls a true statement wrong sends the work in circles.
    #[must_use]
    pub fn with_source(mut self, text: String) -> Self {
        self.source = Some(text);
        self
    }

    #[must_use]
    pub fn with_log(mut self, log: Arc<dyn EvidenceSink>) -> Self {
        self.log = Some(log);
        self
    }

    pub fn goal(&self) -> &Goal {
        &self.goal
    }

    pub fn turns(&self) -> u32 {
        self.turns
    }

    pub fn ended(&self) -> bool {
        self.ended
    }

    fn id(&mut self, prefix: char) -> String {
        let id = format!("{prefix}{}", self.next_id);
        self.next_id += 1;
        id
    }

    pub fn observe_heard(&mut self, heard: Heard) {
        if heard.text.trim().is_empty() {
            return;
        }
        let id = self.id('H');
        self.heard.push_back(HeardObs { id, heard });
        while self.heard.len() > self.cfg.heard_window.max(1) {
            self.heard.pop_front();
        }
    }

    /// Replaces the previous screenshot of the same window.
    pub fn observe_screen(&mut self, shot: Screenshot) {
        let id = self.id('S');
        let sha256 = shot.sha256();
        if let Some(log) = &self.log {
            log.screenshot(&id, &shot);
        }
        self.screens.retain(|s| s.shot.window != shot.window);
        self.screens.push(ScreenObs { id, shot, sha256 });
        self.screens.sort_by(|a, b| a.shot.window.cmp(&b.shot.window));
    }

    fn observed(&self) -> (Vec<(String, Heard)>, Vec<ObservedScreen>) {
        let heard = self.heard.iter().map(|h| (h.id.clone(), h.heard.clone())).collect();
        let screens = self
            .screens
            .iter()
            .map(|s| ObservedScreen {
                id: s.id.clone(),
                at_ms: ms(s.shot.at),
                window: s.shot.window.clone(),
                sha256: s.sha256.clone(),
                text: s.shot.text.clone(),
            })
            .collect();
        (heard, screens)
    }

    fn record(&self, entry: LogEntry) {
        if let Some(log) = &self.log {
            log.record(&entry);
        }
    }

    /// The opening request, phrased by the model from the goal alone.
    pub async fn opening(&mut self, now: Duration, cancel: CancellationToken) -> Result<String, ReviewError> {
        let req = ChatRequest {
            messages: vec![
                Message::text(Role::System, prompt::opening_system(&self.cfg.character)),
                Message::text(Role::User, prompt::opening_user(&self.goal)),
            ],
            temperature: Some(self.cfg.temperature),
            max_tokens: Some(200),
            ..ChatRequest::default()
        };
        let (text, _, _) = complete(self.model.as_ref(), req, cancel).await?;
        let line = parse::strip_reasoning(&text).trim().trim_matches('"').trim().to_owned();
        if line.is_empty() {
            return Err(ReviewError::Parse("empty opening".into()));
        }
        let mut notes = Vec::new();
        if let Some(why) = scope::out_of_scope(&line, &self.goal) {
            notes.push(format!("opening out of scope ({why}); using the goal text"));
        }
        let line = if notes.is_empty() { line } else { self.goal.task.clone() };
        self.record(LogEntry::opening(ms(now), &line, &text, notes));
        Ok(line)
    }

    /// Judges the current observations. `assistant_speaking` is whether the
    /// assistant's voice is playing right now (interruptions need it).
    pub async fn review(
        &mut self,
        now: Duration,
        assistant_speaking: bool,
        cancel: CancellationToken,
    ) -> Result<Decision, ReviewError> {
        if let Some(reason) = self.forced_end(now) {
            let d = Decision { at: now, verdict: Verdict::End { spoken: String::new(), reason }, interrupt: false, checklist: Vec::new(), notes: vec![format!("limit: {reason:?}")] };
            self.ended = true;
            let (heard, screens) = self.observed();
            self.record(LogEntry::decision(ms(now), heard, screens, String::new(), &d));
            return Ok(d);
        }
        let nonce = prompt::nonce(now, self.next_id);
        let turns_left = self.cfg.limits.max_turns.saturating_sub(self.turns);
        let mut parts = vec![Part::Text {
            text: prompt::review_user_head(&self.goal, &self.asked_list(), turns_left, self.approved, assistant_speaking, now),
        }];
        parts.push(Part::Text { text: prompt::open_data(&nonce) });
        for h in &self.heard {
            parts.push(Part::Text { text: prompt::heard_block(&nonce, &h.id, &h.heard) });
        }
        for s in &self.screens {
            parts.push(Part::Text { text: prompt::screen_head(&nonce, &s.id, &s.shot) });
            parts.push(Part::Image { mime: s.shot.mime.clone(), data: Arc::clone(&s.shot.image) });
            if let Some(t) = &s.shot.text {
                parts.push(Part::Text { text: prompt::screen_text(&nonce, &s.id, t, self.cfg.max_text_chars) });
            }
        }
        parts.push(Part::Text { text: prompt::close_data(&nonce) });
        let req = ChatRequest {
            messages: vec![
                Message::text(Role::System, prompt::review_system(&self.cfg.character)),
                Message { role: Role::User, parts, tool_calls: Vec::new(), tool_call_id: None },
            ],
            temperature: Some(self.cfg.temperature),
            max_tokens: Some(self.cfg.max_tokens),
            json_schema: self.model.caps().json_schema.then(prompt::schema),
            ..ChatRequest::default()
        };
        let check_cancel = cancel.clone();
        let (text, _, _) = complete(self.model.as_ref(), req, cancel).await?;
        let raw = parse_raw(&text);
        let (heard, screens) = self.observed();
        let d = match raw {
            Ok(mut raw) => {
                let unfounded = self.unfounded(&raw, check_cancel).await;
                if unfounded.is_some() {
                    raw.action = "wait".into();
                }
                let mut d = self.decide(now, assistant_speaking, raw);
                d.notes.extend(unfounded);
                d
            }
            Err(e) => Decision {
                at: now,
                verdict: Verdict::Wait,
                interrupt: false,
                checklist: Vec::new(),
                notes: vec![format!("unreadable model output: {e}")],
            },
        };
        self.record(LogEntry::decision(ms(now), heard, screens, text, &d));
        Ok(d)
    }

    /// Why a critique that calls something wrong may not be raised: only the
    /// source can show that, in its own words.
    async fn unfounded(&self, raw: &RawDecision, cancel: CancellationToken) -> Option<String> {
        let source = self.source.as_ref().filter(|_| raw.action == "critique")?;
        let seen: Vec<&str> =
            raw.evidence.iter().flat_map(|e| [e.observation.trim(), e.quote.trim()]).filter(|t| !t.is_empty()).collect();
        let req = ChatRequest {
            messages: vec![
                Message::text(Role::System, prompt::FACT_CHECK),
                Message::text(Role::User, prompt::fact_check_user(&raw.request, &seen, source, MAX_SOURCE_CHARS)),
            ],
            temperature: Some(0.0),
            max_tokens: Some(400),
            json_schema: self.model.caps().json_schema.then(prompt::fact_check_schema),
            ..ChatRequest::default()
        };
        let answer = match complete(self.model.as_ref(), req, cancel).await {
            Ok((text, _, _)) => parse::fact_check(&text),
            Err(e) => Err(e.to_string()),
        };
        match answer {
            Ok(a) if !a.calls_wrong => None,
            Ok(a) if a.source_contradicts && parse::contains_quote(source, &a.source_quote) => None,
            Ok(a) => Some(format!("the source does not show this to be wrong: {}", a.statement)),
            Err(e) => Some(format!("could not be checked against the source: {e}")),
        }
    }

    fn asked_list(&self) -> Vec<String> {
        self.asked.iter().map(|(_, r)| r.clone()).collect()
    }

    fn forced_end(&self, now: Duration) -> Option<EndReason> {
        if self.turns >= self.cfg.limits.max_turns {
            Some(EndReason::TurnLimit)
        } else if now >= self.cfg.limits.max_session {
            Some(EndReason::TimeLimit)
        } else {
            None
        }
    }

    /// Validates and bounds a parsed answer. Pure apart from the reviewer's
    /// own bookkeeping, so it is tested without a model.
    pub(crate) fn decide(&mut self, now: Duration, assistant_speaking: bool, raw: RawDecision) -> Decision {
        let mut notes = Vec::new();
        let checklist = self.checklist(&raw.checklist);
        let all_met = !checklist.is_empty() && checklist.iter().all(|c| c.met);
        let evidence = self.ground(&raw.evidence, &mut notes);
        let request = raw.request.trim().to_owned();
        let spoken = raw.say.trim().to_owned();

        let verdict = match raw.action.as_str() {
            "critique" => {
                if request.is_empty() {
                    notes.push("critique without a request".into());
                    Verdict::Wait
                } else if evidence.is_empty() {
                    notes.push("ungrounded critique dropped: no evidence matched an observation".into());
                    Verdict::Wait
                } else if let Some(why) = scope::out_of_scope(&request, &self.goal).or_else(|| scope::out_of_scope(&spoken, &self.goal)) {
                    notes.push(format!("out-of-scope request refused ({why}): {request}"));
                    Verdict::Wait
                } else if self.recently_asked(now, &request) {
                    notes.push(format!("repeat suppressed: {request}"));
                    Verdict::Wait
                } else {
                    let severity = parse::severity(&raw.severity).unwrap_or(Severity::Minor);
                    let spoken = if spoken.is_empty() { request.clone() } else { spoken };
                    Verdict::Critique(Critique { severity, request, evidence, spoken })
                }
            }
            "approve" | "end" if self.approved && raw.action == "end" => {
                Verdict::End { spoken, reason: EndReason::Approved }
            }
            "approve" | "end" => {
                if !all_met {
                    let missing: Vec<_> = checklist.iter().filter(|c| !c.met).map(|c| c.item.clone()).collect();
                    notes.push(format!("approval withheld; checklist not met: {}", missing.join("; ")));
                    Verdict::Wait
                } else if !evidence.iter().any(|e| matches!(e, Evidence::Screenshot { .. })) {
                    notes.push("approval withheld: no screenshot evidence".into());
                    Verdict::Wait
                } else if let Some(why) = scope::out_of_scope(&spoken, &self.goal) {
                    notes.push(format!("approval line out of scope ({why})"));
                    Verdict::Wait
                } else {
                    Verdict::Approve { spoken, evidence }
                }
            }
            "wait" => Verdict::Wait,
            other => {
                notes.push(format!("unknown action {other:?}"));
                Verdict::Wait
            }
        };

        let mut interrupt = false;
        match &verdict {
            Verdict::Critique(c) => {
                if raw.interrupt && assistant_speaking {
                    let gap_ok = self.last_interrupt.is_none_or(|t| now.saturating_sub(t) >= self.cfg.limits.min_interrupt_gap);
                    if c.severity < self.cfg.limits.interrupt_at {
                        notes.push(format!("{:?} is below the interrupt threshold; will wait for a pause", c.severity));
                    } else if !gap_ok {
                        notes.push("interruption deferred: too soon after the last one".into());
                    } else {
                        interrupt = true;
                        self.last_interrupt = Some(now);
                    }
                }
                self.turns += 1;
                self.asked.push((now, c.request.clone()));
            }
            Verdict::Approve { .. } => {
                self.turns += 1;
                self.approved = true;
            }
            Verdict::End { .. } => self.ended = true,
            Verdict::Wait => {}
        }
        Decision { at: now, verdict, interrupt, checklist, notes }
    }

    fn checklist(&self, raw: &[RawChecklist]) -> Vec<ChecklistStatus> {
        self.goal
            .checklist
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let r = raw.iter().find(|r| r.index == Some(i + 1)).or_else(|| {
                    raw.iter().find(|r| r.index.is_none() && parse::normalize(&r.item) == parse::normalize(item))
                });
                ChecklistStatus {
                    item: item.clone(),
                    met: r.is_some_and(|r| r.met),
                    evidence: r.map(|r| r.evidence.clone()).unwrap_or_default(),
                }
            })
            .collect()
    }

    /// Keeps only evidence that points at a real observation: an existing
    /// screenshot id, a verbatim quote of heard speech, or a verbatim quote
    /// of a window's text.
    fn ground(&self, raw: &[RawEvidence], notes: &mut Vec<String>) -> Vec<Evidence> {
        let mut out = Vec::new();
        for e in raw {
            let r = e.r#ref.trim();
            if let Some(h) = self.heard.iter().find(|h| h.id == r) {
                if !e.quote.trim().is_empty() && parse::contains_quote(&h.heard.text, &e.quote) {
                    out.push(Evidence::Heard { id: h.id.clone(), at_ms: ms(h.heard.at), quote: e.quote.trim().to_owned() });
                } else {
                    notes.push(format!("evidence {r}: quote not in what was heard"));
                }
            } else if let Some(s) = self.screens.iter().find(|s| s.id == r) {
                let quote = e.quote.trim();
                if quote.is_empty() {
                    out.push(Evidence::Screenshot {
                        id: s.id.clone(),
                        at_ms: ms(s.shot.at),
                        window: s.shot.window.clone(),
                        sha256: s.sha256.clone(),
                        observation: e.observation.trim().to_owned(),
                    });
                } else if s.shot.text.as_deref().is_some_and(|t| parse::contains_quote(t, quote)) {
                    out.push(Evidence::Source { id: s.id.clone(), at_ms: ms(s.shot.at), window: s.shot.window.clone(), quote: quote.to_owned() });
                    out.push(Evidence::Screenshot {
                        id: s.id.clone(),
                        at_ms: ms(s.shot.at),
                        window: s.shot.window.clone(),
                        sha256: s.sha256.clone(),
                        observation: e.observation.trim().to_owned(),
                    });
                } else {
                    // The quote may be something only visible in the image
                    // (OCR missed it); keep the screenshot, drop the quote.
                    notes.push(format!("evidence {r}: quote not in the window text; kept as visual evidence"));
                    out.push(Evidence::Screenshot {
                        id: s.id.clone(),
                        at_ms: ms(s.shot.at),
                        window: s.shot.window.clone(),
                        sha256: s.sha256.clone(),
                        observation: format!("{} (reported: \"{quote}\")", e.observation.trim()),
                    });
                }
            } else {
                notes.push(format!("evidence {r:?}: no such observation"));
            }
        }
        out
    }

    fn recently_asked(&self, now: Duration, request: &str) -> bool {
        self.asked
            .iter()
            .rev()
            .any(|(t, r)| now.saturating_sub(*t) < self.cfg.limits.repeat_after && parse::similar(r, request))
    }
}
