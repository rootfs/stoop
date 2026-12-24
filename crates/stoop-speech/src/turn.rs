//! Turn-taking as a pure state machine (design §5.2).
//!
//! [`TurnManager`] owns no audio and no clocks. The driver feeds it
//! [`TurnEvent`]s stamped with stream time and executes the
//! [`TurnAction`]s it returns, which makes every decision reproducible in a
//! test:
//!
//! - **End of turn** is decided by the turn model. A VAD pause only *asks*
//!   for a prediction; resumed speech invalidates it. A long max-silence
//!   backstop covers a model that never answers or never says "done".
//! - **Barge-in** needs a short confirmation window of speech that is not
//!   explained by echo of the assistant's own playback (calibrated echo
//!   return loss). A confirmed barge-in flushes playback at once, cancels
//!   the reply, and truncates it to what the user actually heard.
//! - **Backchannels** ("mm-hm" while the assistant talks) are not
//!   interruptions. Whether speech is one is delegated to a model (see
//!   [`crate::judge`]): the manager asks with [`TurnAction::JudgeInterruption`]
//!   and waits for a [`TurnEvent::Verdict`]. Long speech takes the floor
//!   without waiting for the verdict.
//! - **Strangers** (a television, other people) do not have the floor. Whose
//!   voice it is takes a second of speech to tell, so at first everyone is
//!   taken for the user, and the floor is taken back from a stranger. Once
//!   one has been heard, speech is weighed before it interrupts anything.

use std::collections::VecDeque;
use std::time::Duration;

use crate::judge::{Interruption, JudgeContext};
use crate::vad::{SpeechEdge, VAD_FRAME_DURATION, VadFrame};

/// Tuning of [`TurnManager`].
#[derive(Debug, Clone, PartialEq)]
pub struct TurnConfig {
    /// End-of-turn probability at or above which the user is done.
    pub end_threshold: f32,
    /// A user turn shorter than this is a click or a cough and is dropped.
    pub min_speech: Duration,
    /// Safety backstop: silence this long ends the turn even if the turn
    /// model never says so. Not the end-of-turn decider.
    pub max_silence: Duration,
    /// While paused and the model said "not done", ask again this often:
    /// the model sees the growing silence.
    pub recheck_every: Option<Duration>,
    /// Barge-in confirmation window. Calibration lengthens it when echo
    /// cancellation is weak (design §9).
    pub confirm_window: Duration,
    /// Fraction of the window's frames that must be speech not explained by
    /// echo.
    pub confirm_ratio: f32,
    /// Per-frame speech probability counted by the confirmation window.
    pub confirm_prob: f32,
    /// Calibrated echo return loss in dB: how much quieter the residual echo
    /// of playback is at the (echo-cancelled) microphone than the playback
    /// itself, ERL plus ERLE. `None` means there is no acoustic echo path
    /// (a headset).
    pub echo_return_loss_db: Option<f32>,
    /// Headroom over the predicted echo level before a frame counts as the
    /// user rather than echo.
    pub echo_margin_db: f32,
    /// Ask an interruption judge before barging in over audible speech.
    /// Without one, every confirmed barge-in interrupts.
    pub use_judge: bool,
    /// Speech over the assistant that lasts this long takes the floor
    /// without waiting for the judge: backchannels are short.
    pub takeover_after: Duration,
    /// After the user stops, a verdict that takes longer than this counts as
    /// a backchannel, so the assistant just keeps talking.
    pub judge_timeout: Duration,
    /// Sample rate of the playback positions in reply events.
    pub playback_rate: u32,
    /// Ask whose voice it is ([`TurnAction::Weigh`]).
    pub weigh_voices: bool,
    /// How much speech that takes, and how often it is asked again.
    pub weigh_after: Duration,
    /// How much will do when that was all.
    pub weigh_least: Duration,
    pub weigh_every: Duration,
    /// A few words that cut in, too few to tell whose they are, are answered
    /// only after this much silence: a stranger mostly goes on.
    pub weigh_silence: Duration,
    /// How long after a stranger was heard speech is weighed first.
    pub wary_for: Duration,
}

impl Default for TurnConfig {
    fn default() -> Self {
        Self {
            end_threshold: 0.5,
            min_speech: Duration::from_millis(160),
            // Longer than people pause in a sentence. Who goes on after all is
            // heard as going on, and answered once.
            max_silence: Duration::from_millis(1800),
            recheck_every: Some(Duration::from_millis(400)),
            confirm_window: Duration::from_millis(128),
            confirm_ratio: 0.75,
            confirm_prob: 0.5,
            echo_return_loss_db: Some(20.0),
            echo_margin_db: 6.0,
            use_judge: true,
            takeover_after: Duration::from_millis(1200),
            judge_timeout: Duration::from_millis(1500),
            playback_rate: stoop_core::model::REALTIME_SAMPLE_RATE,
            weigh_voices: false,
            weigh_after: Duration::from_millis(1000),
            weigh_least: Duration::from_millis(800),
            weigh_every: Duration::from_millis(500),
            weigh_silence: Duration::from_millis(800),
            wary_for: Duration::from_secs(20),
        }
    }
}

/// Whose voice speech is in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Whose {
    User,
    /// Too little to tell. Taken for the user's, but no proof that it is.
    Unclear,
    Stranger,
}

/// Inputs to [`TurnManager::handle`].
#[derive(Debug, Clone, PartialEq)]
pub enum TurnEvent {
    /// One VAD frame of the echo-cancelled microphone, with the level of the
    /// assistant audio that could be echoing in it (`None`: nothing playing).
    Frame {
        vad: VadFrame,
        echo_ref_dbfs: Option<f32>,
    },
    /// A timer tick without audio.
    Tick,
    /// Answer to [`TurnAction::PredictEndOfTurn`].
    EndProbability {
        id: u64,
        probability: f32,
    },
    EndPredictionFailed {
        id: u64,
    },
    /// Recognised text of the user's speech requested by
    /// [`TurnAction::Transcribe`].
    Transcript {
        text: String,
        is_final: bool,
    },
    /// Answer to [`TurnAction::JudgeInterruption`]; failures should be sent
    /// as [`Interruption::Interrupt`].
    Verdict {
        id: u64,
        verdict: Interruption,
    },
    /// Answer to [`TurnAction::Weigh`].
    Weighed {
        id: u64,
        whose: Whose,
    },
    /// The assistant began a reply.
    ReplyStarted,
    /// Text of the reply. It belongs to the audio pushed after it.
    ReplyText(String),
    /// Reply audio was queued for playback at absolute sink sample `start`.
    ReplyAudio {
        start: u64,
        samples: u64,
    },
    /// Absolute sink samples played so far.
    Played(u64),
    /// The reply has been generated completely (it may still be playing).
    ReplyDone,
}

/// Outputs of [`TurnManager::handle`], to be executed in order.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnAction {
    /// The user has the floor: stream their audio from stream time `from`
    /// to the model.
    BeginUserAudio {
        from: Duration,
    },
    /// Someone else has taken over from the user: what was said after `to` is
    /// not theirs. The end of the turn follows.
    TrimUserAudio {
        to: Duration,
    },
    /// The user finished: commit the audio and ask for a reply.
    EndUserTurn,
    /// The "turn" was noise: drop the audio streamed since `BeginUserAudio`.
    DiscardUserAudio,
    /// Run the turn model on the recent audio and answer with `id`.
    PredictEndOfTurn {
        id: u64,
    },
    /// Start recognising the user's speech from stream time `from`.
    Transcribe {
        from: Duration,
    },
    StopTranscribing,
    /// Decide whether the user is interrupting; answer with `id`.
    JudgeInterruption {
        id: u64,
        context: JudgeContext,
    },
    /// Tell whether the speech from stream time `from` is a stranger's;
    /// answer with `id`. `wary`: one was heard not long ago.
    Weigh {
        id: u64,
        from: Duration,
        wary: bool,
    },
    /// A stranger, who spoke from `from`, has paused.
    Overheard {
        from: Duration,
    },
    /// Barge-in: stop playback now, dropping queued audio.
    FlushPlayback,
    /// Barge-in: stop generating the reply.
    CancelReply,
    /// Barge-in: keep only the part of the reply the user heard.
    TruncateReply {
        audio_end_ms: u32,
        heard_text: String,
    },
}

/// Who holds the floor on the user side.
#[derive(Debug, Clone, PartialEq)]
enum User {
    Idle,
    /// Speech over an active reply, not yet confirmed as the user.
    Candidate {
        window: VecDeque<(Duration, bool)>,
    },
    /// Confirmed speech over audible playback, waiting for the judge.
    Judging(Judging),
    /// Backchannel or echo: ignored until the VAD pauses.
    Ignoring,
    /// Speech soon after a stranger's, not yet known to be the user's.
    Unsure {
        start: Duration,
    },
    /// The same, once they have paused: it hangs on whose it was.
    Over {
        start: Duration,
    },
    Stranger {
        start: Duration,
    },
    Speaking {
        start: Duration,
    },
    Paused {
        start: Duration,
        since: Duration,
        pending: Option<u64>,
        next_check: Option<Duration>,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct Judging {
    start: Duration,
    text: String,
    final_text: bool,
    /// The request in flight, if any.
    pending: Option<u64>,
    /// Text the last request was asked about.
    asked: Option<String>,
    /// When the VAD paused.
    stopped: Option<Duration>,
}

#[derive(Debug, Clone, PartialEq)]
struct Segment {
    text: String,
    start: u64,
    end: u64,
}

#[derive(Debug, Clone, PartialEq, Default)]
struct Reply {
    segments: Vec<Segment>,
    /// Text not yet followed by audio.
    unvoiced: String,
    first_start: Option<u64>,
    end: u64,
    played: u64,
    generated: bool,
}

impl Reply {
    fn heard(&self) -> u64 {
        self.first_start
            .map_or(0, |s| self.played.clamp(s, self.end.max(s)) - s)
    }

    /// Whether audio is still queued or playing.
    fn audible(&self) -> bool {
        self.first_start.is_some() && self.played < self.end
    }

    fn finished(&self) -> bool {
        self.generated && !self.audible()
    }

    fn heard_text(&self) -> String {
        let mut out = String::new();
        for seg in &self.segments {
            if self.played >= seg.end {
                out.push_str(&seg.text);
            } else {
                if self.played > seg.start && seg.end > seg.start {
                    let frac = (self.played - seg.start) as f64 / (seg.end - seg.start) as f64;
                    out.push_str(cut_at_word(&seg.text, frac));
                }
                break;
            }
        }
        out
    }

    fn all_text(&self) -> String {
        let mut s: String = self.segments.iter().map(|g| g.text.as_str()).collect();
        s.push_str(&self.unvoiced);
        s
    }
}

/// Whether `c` is part of a space-delimited word (not Han or Kana, whose
/// characters stand alone).
fn joins(c: char) -> bool {
    use unicode_script::{Script, UnicodeScript};
    c.is_alphanumeric()
        && !matches!(
            c.script(),
            Script::Han | Script::Hiragana | Script::Katakana
        )
}

/// The first `frac` of `text`, never ending inside a space-delimited word.
fn cut_at_word(text: &str, frac: f64) -> &str {
    let chars = text.chars().count();
    let keep = ((chars as f64) * frac.clamp(0.0, 1.0)).floor() as usize;
    let cut = text.char_indices().nth(keep).map_or(text.len(), |(i, _)| i);
    let mut head = &text[..cut];
    if text[cut..].chars().next().is_some_and(joins) {
        head = head.trim_end_matches(joins);
    }
    head.trim_end()
}

/// The turn-taking state machine. See the module documentation.
#[derive(Debug)]
pub struct TurnManager {
    config: TurnConfig,
    user: User,
    reply: Option<Reply>,
    next_id: u64,
    now: Duration,
    /// The question whose voice it is, if one is open, and when the next is due.
    weighing: Option<u64>,
    weigh_at: Duration,
    /// When this turn was last known to be the user's.
    theirs_at: Option<Duration>,
    /// This turn cut the assistant off.
    cut_in: bool,
    /// When the assistant last finished saying something.
    said_at: Option<Duration>,
    /// A stranger was heard not long before this.
    wary_until: Duration,
}

impl TurnManager {
    pub fn new(config: TurnConfig) -> Self {
        Self {
            config,
            user: User::Idle,
            reply: None,
            next_id: 1,
            now: Duration::ZERO,
            weighing: None,
            weigh_at: Duration::ZERO,
            theirs_at: None,
            cut_in: false,
            said_at: None,
            wary_until: Duration::ZERO,
        }
    }

    pub fn config(&self) -> &TurnConfig {
        &self.config
    }

    /// Applies new calibration (echo loss, confirmation window).
    pub fn set_config(&mut self, config: TurnConfig) {
        self.config = config;
    }

    /// Whether the user holds the floor (their audio is being streamed).
    pub fn user_has_floor(&self) -> bool {
        matches!(self.user, User::Speaking { .. } | User::Paused { .. })
    }

    /// Whether a reply is being generated or played.
    pub fn reply_active(&self) -> bool {
        self.reply.is_some()
    }

    fn id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn handle(&mut self, now: Duration, event: TurnEvent) -> Vec<TurnAction> {
        let mut out = Vec::new();
        self.now = now;
        match event {
            TurnEvent::Weighed { id, whose } => self.on_weighed(id, whose, &mut out),
            TurnEvent::Frame { vad, echo_ref_dbfs } => self.on_frame(&vad, echo_ref_dbfs, &mut out),
            TurnEvent::Tick => {}
            TurnEvent::EndProbability { id, probability } => {
                self.on_probability(now, id, Some(probability), &mut out)
            }
            TurnEvent::EndPredictionFailed { id } => self.on_probability(now, id, None, &mut out),
            TurnEvent::Transcript { text, is_final } => {
                self.on_transcript(text, is_final, &mut out)
            }
            TurnEvent::Verdict { id, verdict } => self.on_verdict(now, id, verdict, &mut out),
            TurnEvent::ReplyStarted => {
                if self.user_has_floor() {
                    // The user took the floor back before the reply began.
                    out.push(TurnAction::CancelReply);
                } else {
                    self.reply = Some(Reply::default());
                }
            }
            TurnEvent::ReplyText(text) => {
                if let Some(r) = &mut self.reply {
                    r.unvoiced.push_str(&text);
                }
            }
            TurnEvent::ReplyAudio { start, samples } => {
                if let Some(r) = &mut self.reply {
                    let end = start + samples;
                    r.first_start.get_or_insert(start);
                    r.end = r.end.max(end);
                    if !r.unvoiced.is_empty() || r.segments.is_empty() {
                        let text = std::mem::take(&mut r.unvoiced);
                        r.segments.push(Segment { text, start, end });
                    } else if let Some(last) = r.segments.last_mut() {
                        last.end = end;
                    }
                }
            }
            TurnEvent::Played(n) => {
                if let Some(r) = &mut self.reply {
                    r.played = r.played.max(n);
                }
            }
            TurnEvent::ReplyDone => {
                if let Some(r) = &mut self.reply {
                    r.generated = true;
                }
            }
        }
        self.after(now, &mut out);
        out
    }

    /// Time-driven transitions, run after every event.
    fn after(&mut self, now: Duration, out: &mut Vec<TurnAction>) {
        if self.reply.as_ref().is_some_and(Reply::finished) {
            self.reply = None;
            self.said_at = Some(now);
            self.on_reply_finished(now, out);
        }
        match &mut self.user {
            User::Paused {
                since,
                pending,
                next_check,
                ..
            } => {
                if now.saturating_sub(*since) >= self.config.max_silence {
                    tracing::debug!(silence = ?now.saturating_sub(*since), "max-silence backstop ended the turn");
                    self.user = User::Idle;
                    out.push(TurnAction::EndUserTurn);
                } else if pending.is_none() && next_check.is_some_and(|t| now >= t) {
                    let id = self.next_id;
                    self.next_id += 1;
                    *pending = Some(id);
                    *next_check = None;
                    out.push(TurnAction::PredictEndOfTurn { id });
                }
            }
            User::Judging(j) => {
                if j.stopped.is_none() && now.saturating_sub(j.start) >= self.config.takeover_after
                {
                    tracing::debug!("long speech over the assistant takes the floor");
                    let start = j.start;
                    self.barge_in(start, out);
                } else if let Some(stopped) = j.stopped
                    && now.saturating_sub(stopped) >= self.config.judge_timeout
                {
                    // Transcription already stopped when the speech did.
                    tracing::debug!("no interruption verdict in time; treating as a backchannel");
                    self.user = User::Idle;
                }
            }
            _ => {}
        }
        self.weigh(out);
    }

    /// Asks whose voice it is, when enough was said to tell.
    fn weigh(&mut self, out: &mut Vec<TurnAction>) {
        if !self.config.weigh_voices || self.weighing.is_some() || self.now < self.weigh_at {
            return;
        }
        let from = match self.user {
            // Someone else may have gone on where they stopped.
            User::Speaking { start } if self.theirs_at.is_some() => start.max(self.lately()),
            User::Speaking { start } | User::Unsure { start } if self.now >= start + self.config.weigh_after => start,
            // The user may have begun to talk over them.
            User::Stranger { start } => start.max(self.lately()),
            _ => return,
        };
        let id = self.id();
        self.weighing = Some(id);
        out.push(TurnAction::Weigh { id, from, wary: self.wary() });
    }

    /// Enough speech to tell whose it is, up to now.
    fn lately(&self) -> Duration {
        self.now.saturating_sub(self.config.weigh_after * 3 / 2)
    }

    fn on_weighed(&mut self, id: u64, whose: Whose, out: &mut Vec<TurnAction>) {
        if self.weighing != Some(id) {
            return;
        }
        self.weighing = None;
        self.weigh_at = self.now + self.config.weigh_every;
        let stranger = match whose {
            Whose::User => false,
            Whose::Stranger => true,
            Whose::Unclear if matches!(self.user, User::Over { .. }) => false,
            // Asked again when they have said more. It proves nothing.
            Whose::Unclear => return,
        };
        if stranger {
            self.wary_until = self.now + self.config.wary_for;
        }
        match (self.user.clone(), stranger) {
            (User::Speaking { .. } | User::Paused { .. }, true) if self.theirs_at.is_some() => {
                let to = self.theirs_at.take().unwrap_or(self.now);
                self.user = if matches!(self.user, User::Paused { .. }) { User::Idle } else { User::Stranger { start: to } };
                out.push(TurnAction::TrimUserAudio { to });
                out.push(TurnAction::EndUserTurn);
            }
            (User::Speaking { .. } | User::Paused { .. }, false) => self.theirs_at = Some(self.now),
            (User::Speaking { start }, true) => {
                self.user = User::Stranger { start };
                out.push(TurnAction::DiscardUserAudio);
            }
            (User::Paused { start, .. }, true) => {
                self.user = User::Idle;
                out.push(TurnAction::DiscardUserAudio);
                out.push(TurnAction::Overheard { from: start });
            }
            (User::Unsure { start }, true) => self.user = User::Stranger { start },
            (User::Over { start }, true) => {
                self.user = User::Idle;
                out.push(TurnAction::Overheard { from: start });
            }
            (User::Over { start }, false) => {
                self.barge_in(start, out);
                self.theirs_at = (whose == Whose::User).then_some(self.now);
            }
            (User::Unsure { start }, false) => {
                self.barge_in(start, out);
                self.theirs_at = Some(self.now);
            }
            (User::Stranger { start }, false) => {
                self.barge_in(start.max(self.lately()), out);
                self.theirs_at = Some(self.now);
            }
            _ => {}
        }
    }

    /// Speech from here on is a new stretch, of whoever.
    fn weigh_anew(&mut self) {
        self.weighing = None;
        self.weigh_at = Duration::ZERO;
        self.theirs_at = None;
        // Between two sentences counts too.
        self.cut_in = self.said_at.is_some_and(|t| self.now.saturating_sub(t) < Duration::from_secs(1));
    }

    fn wary(&self) -> bool {
        self.config.weigh_voices && self.now < self.wary_until
    }

    fn on_reply_finished(&mut self, _now: Duration, out: &mut Vec<TurnAction>) {
        match std::mem::replace(&mut self.user, User::Idle) {
            // Nothing left to interrupt: speech that was waiting for a verdict
            // or confirmation is now simply the user's turn.
            User::Candidate { window } => {
                let start = window
                    .iter()
                    .find(|(_, good)| *good)
                    .map_or(Duration::ZERO, |(t, _)| *t);
                if window.iter().any(|(_, good)| *good) {
                    self.user = User::Speaking { start };
                    out.push(TurnAction::BeginUserAudio { from: start });
                }
            }
            User::Judging(j) => {
                out.push(TurnAction::StopTranscribing);
                out.push(TurnAction::BeginUserAudio { from: j.start });
                match j.stopped {
                    None => self.user = User::Speaking { start: j.start },
                    Some(since) => {
                        let id = self.id();
                        self.user = User::Paused {
                            start: j.start,
                            since,
                            pending: Some(id),
                            next_check: None,
                        };
                        out.push(TurnAction::PredictEndOfTurn { id });
                    }
                }
            }
            other => self.user = other,
        }
    }

    fn is_echo(&self, level_dbfs: f32, echo_ref_dbfs: Option<f32>) -> bool {
        match (self.config.echo_return_loss_db, echo_ref_dbfs) {
            (Some(erl), Some(reference)) => {
                level_dbfs < reference - erl + self.config.echo_margin_db
            }
            _ => false,
        }
    }

    fn window_frames(&self) -> usize {
        let frame = VAD_FRAME_DURATION.as_micros().max(1);
        (self.config.confirm_window.as_micros().div_ceil(frame) as usize).max(1)
    }

    fn on_frame(&mut self, vad: &VadFrame, echo_ref_dbfs: Option<f32>, out: &mut Vec<TurnAction>) {
        let good =
            vad.prob >= self.config.confirm_prob && !self.is_echo(vad.level_dbfs, echo_ref_dbfs);
        let started = match vad.edge {
            Some(SpeechEdge::Start(t)) => t,
            _ => vad.at,
        };
        let stopped = match vad.edge {
            Some(SpeechEdge::Stop(t)) => t,
            _ => vad.at,
        };
        let n = self.window_frames();
        match &mut self.user {
            User::Idle if vad.voiced => {
                if self.reply.is_some() {
                    let mut window = VecDeque::with_capacity(n + 1);
                    window.push_back((vad.at, good));
                    self.user = User::Candidate { window };
                    self.check_candidate(out);
                } else if self.wary() {
                    self.weigh_anew();
                    self.user = User::Unsure { start: started };
                } else {
                    self.weigh_anew();
                    self.user = User::Speaking { start: started };
                    out.push(TurnAction::BeginUserAudio { from: started });
                }
            }
            User::Idle => {}
            User::Unsure { start } => {
                if !vad.voiced {
                    let start = *start;
                    if stopped.saturating_sub(start) >= self.config.weigh_least {
                        let id = self.id();
                        self.weighing = Some(id);
                        self.user = User::Over { start };
                        out.push(TurnAction::Weigh { id, from: start, wary: self.wary() });
                    } else {
                        // Too short to tell. "Stop" has to work, whoever says it.
                        self.barge_in(start, out);
                    }
                }
            }
            User::Over { start } => {
                if vad.voiced {
                    self.user = User::Unsure { start: *start };
                }
            }
            User::Stranger { start } => {
                if !vad.voiced {
                    let from = *start;
                    self.user = User::Idle;
                    out.push(TurnAction::Overheard { from });
                }
            }
            User::Candidate { window } => {
                if vad.voiced {
                    window.push_back((vad.at, good));
                    if window.len() > n {
                        window.pop_front();
                    }
                    self.check_candidate(out);
                } else {
                    let clear = window.iter().filter(|(_, good)| *good).count();
                    tracing::debug!(clear, of = window.len(), needed = n, ?echo_ref_dbfs, "a sound over the assistant did not count as speech");
                    self.user = User::Idle;
                }
            }
            User::Judging(j) => {
                if vad.voiced {
                    j.stopped = None;
                } else if j.stopped.is_none() {
                    j.stopped = Some(stopped);
                    if !j.final_text {
                        out.push(TurnAction::StopTranscribing);
                    }
                }
            }
            User::Ignoring => {
                if !vad.voiced {
                    self.user = User::Idle;
                }
            }
            User::Speaking { start } => {
                if !vad.voiced {
                    let start = *start;
                    if stopped.saturating_sub(start) < self.config.min_speech {
                        self.user = User::Idle;
                        out.push(TurnAction::DiscardUserAudio);
                    } else {
                        let id = self.id();
                        self.user = User::Paused {
                            start,
                            since: stopped,
                            pending: Some(id),
                            next_check: None,
                        };
                        // Before the turn is taken for over.
                        if self.config.weigh_voices && self.weighing.is_none() && self.weigh_at == Duration::ZERO && stopped.saturating_sub(start) >= self.config.weigh_least {
                            let id = self.id();
                            self.weighing = Some(id);
                            out.push(TurnAction::Weigh { id, from: start, wary: self.wary() });
                        }
                        out.push(TurnAction::PredictEndOfTurn { id });
                    }
                }
            }
            User::Paused { start, .. } => {
                if vad.voiced {
                    // Resumed: any prediction in flight is stale.
                    self.user = User::Speaking { start: *start };
                }
            }
        }
    }

    fn check_candidate(&mut self, out: &mut Vec<TurnAction>) {
        let n = self.window_frames();
        let User::Candidate { window } = &self.user else {
            return;
        };
        if window.len() < n {
            return;
        }
        let good = window.iter().filter(|(_, g)| *g).count();
        if (good as f32) < self.config.confirm_ratio * n as f32 {
            return;
        }
        let start = window
            .iter()
            .find(|(_, g)| *g)
            .map_or(Duration::ZERO, |(t, _)| *t);
        let heard = self.reply.as_ref().map_or(0, Reply::heard);
        self.weigh_anew();
        if self.wary() {
            self.user = User::Unsure { start };
        } else if !self.config.use_judge || heard == 0 {
            // Nothing audible to backchannel to: the user simply speaks.
            self.barge_in(start, out);
        } else {
            self.user = User::Judging(Judging {
                start,
                text: String::new(),
                final_text: false,
                pending: None,
                asked: None,
                stopped: None,
            });
            out.push(TurnAction::Transcribe { from: start });
        }
    }

    /// Hands the floor to the user: stops the reply where the user heard it.
    fn barge_in(&mut self, start: Duration, out: &mut Vec<TurnAction>) {
        if matches!(self.user, User::Judging(_)) {
            out.push(TurnAction::StopTranscribing);
        }
        if let Some(r) = self.reply.take() {
            self.cut_in = true;
            out.push(TurnAction::FlushPlayback);
            if !r.generated {
                out.push(TurnAction::CancelReply);
            }
            if let Some(first) = r.first_start {
                let heard = r.played.clamp(first, r.end.max(first)) - first;
                let ms = heard.saturating_mul(1000) / u64::from(self.config.playback_rate.max(1));
                out.push(TurnAction::TruncateReply {
                    audio_end_ms: u32::try_from(ms).unwrap_or(u32::MAX),
                    heard_text: r.heard_text(),
                });
            }
        }
        self.user = User::Speaking { start };
        out.push(TurnAction::BeginUserAudio { from: start });
    }

    fn on_probability(
        &mut self,
        now: Duration,
        id: u64,
        p: Option<f32>,
        out: &mut Vec<TurnAction>,
    ) {
        let User::Paused {
            start,
            since,
            pending,
            next_check,
        } = &mut self.user
        else {
            return;
        };
        if *pending != Some(id) {
            return;
        }
        *pending = None;
        let proven = !self.config.weigh_voices || self.theirs_at.is_some() || since.saturating_sub(*start) >= self.config.weigh_after;
        let answer_at = *since + self.config.weigh_silence;
        match p {
            Some(p) if p >= self.config.end_threshold && self.cut_in && !proven && now < answer_at => *next_check = Some(answer_at),
            Some(p) if p >= self.config.end_threshold => {
                self.user = User::Idle;
                out.push(TurnAction::EndUserTurn);
            }
            // Not done (or the model failed): ask again later; the backstop
            // still applies.
            _ => *next_check = self.config.recheck_every.map(|d| now + d),
        }
    }

    fn on_transcript(&mut self, text: String, is_final: bool, out: &mut Vec<TurnAction>) {
        let User::Judging(j) = &mut self.user else {
            return;
        };
        j.text = text;
        j.final_text |= is_final;
        if j.final_text && j.text.trim().is_empty() {
            // Speech without words (a cough, a laugh): keep talking.
            self.user = User::Ignoring;
            return;
        }
        self.request_verdict(out);
    }

    fn request_verdict(&mut self, out: &mut Vec<TurnAction>) {
        let id = self.next_id;
        let assistant_said = self
            .reply
            .as_ref()
            .map(Reply::heard_text)
            .unwrap_or_default();
        let reply_text = self.reply.as_ref().map(Reply::all_text).unwrap_or_default();
        let User::Judging(j) = &mut self.user else {
            return;
        };
        let text = j.text.trim();
        if j.pending.is_some() || text.is_empty() || j.asked.as_deref() == Some(text) {
            return;
        }
        self.next_id += 1;
        j.pending = Some(id);
        j.asked = Some(text.to_owned());
        let context = JudgeContext {
            user_said: text.to_owned(),
            user_finished: j.final_text,
            assistant_said: if assistant_said.is_empty() {
                reply_text
            } else {
                assistant_said
            },
        };
        out.push(TurnAction::JudgeInterruption { id, context });
    }

    fn on_verdict(
        &mut self,
        _now: Duration,
        id: u64,
        verdict: Interruption,
        out: &mut Vec<TurnAction>,
    ) {
        let User::Judging(j) = &mut self.user else {
            return;
        };
        if j.pending != Some(id) {
            return;
        }
        j.pending = None;
        match verdict {
            Interruption::Interrupt => {
                let start = j.start;
                self.barge_in(start, out);
            }
            Interruption::Backchannel if j.final_text => {
                self.user = if j.stopped.is_some() {
                    User::Idle
                } else {
                    User::Ignoring
                };
            }
            // Judged on partial text: ask again when more words arrive.
            Interruption::Backchannel => self.request_verdict(out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u64 = 24_000;

    fn ms(n: u64) -> Duration {
        Duration::from_millis(n)
    }

    /// Drives a manager with 16 ms frames on a simulated clock.
    struct Sim {
        tm: TurnManager,
        now: Duration,
        voiced: bool,
        log: Vec<TurnAction>,
    }

    impl Sim {
        fn new(config: TurnConfig) -> Self {
            Self {
                tm: TurnManager::new(config),
                now: Duration::ZERO,
                voiced: false,
                log: Vec::new(),
            }
        }

        fn event(&mut self, e: TurnEvent) -> Vec<TurnAction> {
            let a = self.tm.handle(self.now, e);
            self.log.extend(a.iter().cloned());
            a
        }

        /// One frame with speech probability `prob` at `level` dBFS while
        /// playback at `echo` dBFS could be echoing. The voiced flag follows
        /// `prob` immediately (VAD hysteresis is tested in `vad`).
        fn frame(&mut self, prob: f32, level: f32, echo: Option<f32>) -> Vec<TurnAction> {
            let voiced = prob >= 0.5;
            let edge = match (self.voiced, voiced) {
                (false, true) => Some(SpeechEdge::Start(self.now)),
                (true, false) => Some(SpeechEdge::Stop(self.now)),
                _ => None,
            };
            self.voiced = voiced;
            let vad = VadFrame {
                at: self.now,
                raw: prob,
                prob,
                level_dbfs: level,
                voiced,
                edge,
            };
            self.now += VAD_FRAME_DURATION;
            self.event(TurnEvent::Frame {
                vad,
                echo_ref_dbfs: echo,
            })
        }

        fn frames(
            &mut self,
            dur: Duration,
            prob: f32,
            level: f32,
            echo: Option<f32>,
        ) -> Vec<TurnAction> {
            let mut out = Vec::new();
            let end = self.now + dur;
            while self.now < end {
                out.extend(self.frame(prob, level, echo));
            }
            out
        }

        fn speak(&mut self, dur: Duration) -> Vec<TurnAction> {
            self.frames(dur, 0.95, -25.0, None)
        }

        fn silence(&mut self, dur: Duration) -> Vec<TurnAction> {
            self.frames(dur, 0.02, -70.0, None)
        }

        /// Starts a reply with `parts` of (text, seconds of audio), all
        /// queued at once from sink sample `at`.
        fn reply(&mut self, at: u64, parts: &[(&str, f64)]) {
            self.event(TurnEvent::ReplyStarted);
            let mut pos = at;
            for (text, secs) in parts {
                self.event(TurnEvent::ReplyText((*text).to_owned()));
                let n = (secs * RATE as f64) as u64;
                self.event(TurnEvent::ReplyAudio {
                    start: pos,
                    samples: n,
                });
                pos += n;
            }
        }

        fn played(&mut self, n: u64) {
            self.event(TurnEvent::Played(n));
        }

        fn predicted(actions: &[TurnAction]) -> Option<u64> {
            actions.iter().find_map(|a| match a {
                TurnAction::PredictEndOfTurn { id } => Some(*id),
                _ => None,
            })
        }

        fn judged(actions: &[TurnAction]) -> Option<(u64, JudgeContext)> {
            actions.iter().find_map(|a| match a {
                TurnAction::JudgeInterruption { id, context } => Some((*id, context.clone())),
                _ => None,
            })
        }
    }

    fn has(actions: &[TurnAction], f: impl Fn(&TurnAction) -> bool) -> bool {
        actions.iter().any(f)
    }

    fn barged(actions: &[TurnAction]) -> bool {
        has(actions, |a| matches!(a, TurnAction::FlushPlayback))
    }

    fn truncation(actions: &[TurnAction]) -> Option<(u32, String)> {
        actions.iter().find_map(|a| match a {
            TurnAction::TruncateReply {
                audio_end_ms,
                heard_text,
            } => Some((*audio_end_ms, heard_text.clone())),
            _ => None,
        })
    }

    fn no_judge() -> TurnConfig {
        TurnConfig {
            use_judge: false,
            ..TurnConfig::default()
        }
    }

    // ---- end of turn ----

    #[test]
    fn the_turn_model_ends_the_turn_not_a_silence_timer() {
        let mut s = Sim::new(TurnConfig::default());
        s.silence(ms(100));
        let a = s.speak(ms(800));
        assert_eq!(a, vec![TurnAction::BeginUserAudio { from: ms(112) }]);
        let a = s.silence(ms(16));
        let id = Sim::predicted(&a).expect("a pause asks the turn model");
        // A long pause alone does not end the turn while the model is out.
        let a = s.silence(ms(1500));
        assert!(!has(&a, |a| *a == TurnAction::EndUserTurn), "{a:?}");
        let a = s.event(TurnEvent::EndProbability {
            id,
            probability: 0.93,
        });
        assert_eq!(a, vec![TurnAction::EndUserTurn]);
        assert!(!s.tm.user_has_floor());
    }

    #[test]
    fn a_confident_prediction_ends_the_turn_immediately() {
        let mut s = Sim::new(TurnConfig::default());
        s.speak(ms(600));
        let id = Sim::predicted(&s.silence(ms(16))).unwrap();
        let t = s.now;
        assert_eq!(
            s.event(TurnEvent::EndProbability {
                id,
                probability: 0.5
            }),
            vec![TurnAction::EndUserTurn]
        );
        assert_eq!(s.now, t, "decided within the pause frame, no hang time");
    }

    #[test]
    fn an_incomplete_turn_waits_and_rechecks() {
        let mut s = Sim::new(TurnConfig::default());
        s.speak(ms(600));
        let id = Sim::predicted(&s.silence(ms(16))).unwrap();
        assert!(
            s.event(TurnEvent::EndProbability {
                id,
                probability: 0.2
            })
            .is_empty()
        );
        let a = s.silence(ms(300));
        assert!(
            Sim::predicted(&a).is_none(),
            "recheck waits for its interval"
        );
        let a = s.silence(ms(120));
        let id2 = Sim::predicted(&a).expect("recheck after the interval");
        assert_ne!(id, id2);
        assert_eq!(
            s.event(TurnEvent::EndProbability {
                id: id2,
                probability: 0.8
            }),
            vec![TurnAction::EndUserTurn]
        );
    }

    #[test]
    fn resumed_speech_makes_a_pending_prediction_stale() {
        let mut s = Sim::new(TurnConfig::default());
        s.speak(ms(600));
        let id = Sim::predicted(&s.silence(ms(16))).unwrap();
        s.speak(ms(200));
        assert!(
            s.event(TurnEvent::EndProbability {
                id,
                probability: 0.99
            })
            .is_empty()
        );
        assert!(s.tm.user_has_floor());
        // The next pause asks again with a fresh id.
        let id2 = Sim::predicted(&s.silence(ms(16))).unwrap();
        assert!(id2 > id);
        // A late answer to the old request must not decide the new pause.
        assert!(
            s.event(TurnEvent::EndProbability {
                id,
                probability: 0.99
            })
            .is_empty()
        );
        assert!(s.tm.user_has_floor());
        assert_eq!(
            s.event(TurnEvent::EndProbability {
                id: id2,
                probability: 0.9
            }),
            vec![TurnAction::EndUserTurn]
        );
    }

    #[test]
    fn max_silence_backstop_ends_a_turn_the_model_never_finishes() {
        let mut s = Sim::new(TurnConfig {
            recheck_every: None,
            ..TurnConfig::default()
        });
        s.speak(ms(600));
        let paused_at = s.now;
        let id = Sim::predicted(&s.silence(ms(16))).unwrap();
        s.event(TurnEvent::EndProbability {
            id,
            probability: 0.1,
        });
        assert!(s.silence(ms(1700)).is_empty());
        let fired = loop {
            if s.frame(0.02, -70.0, None) == vec![TurnAction::EndUserTurn] {
                break s.now - paused_at;
            }
            assert!(s.now - paused_at < ms(1900), "backstop never fired");
        };
        assert!(
            fired >= ms(1800) && fired < ms(1800) + VAD_FRAME_DURATION,
            "{fired:?}"
        );
    }

    #[test]
    fn backstop_also_covers_a_failed_model() {
        let mut s = Sim::new(TurnConfig {
            recheck_every: None,
            ..TurnConfig::default()
        });
        s.speak(ms(600));
        let id = Sim::predicted(&s.silence(ms(16))).unwrap();
        assert!(s.event(TurnEvent::EndPredictionFailed { id }).is_empty());
        assert!(has(&s.silence(ms(3100)), |a| *a == TurnAction::EndUserTurn));
    }

    #[test]
    fn a_short_blip_is_discarded() {
        let mut s = Sim::new(TurnConfig::default());
        assert!(has(&s.speak(ms(96)), |a| matches!(
            a,
            TurnAction::BeginUserAudio { .. }
        )));
        assert_eq!(s.silence(ms(16)), vec![TurnAction::DiscardUserAudio]);
        assert!(!s.tm.user_has_floor());
    }

    // ---- barge-in ----

    #[test]
    fn barge_in_flushes_cancels_and_truncates_to_what_was_heard() {
        let mut s = Sim::new(no_judge());
        s.reply(
            1000,
            &[
                ("Hello there. ", 1.0),
                ("The weather today is sunny and warm. ", 2.0),
            ],
        );
        // 1.625 s heard: all of the first sentence and "The weather".
        s.played(1000 + 39_000);
        let a = s.frames(ms(200), 0.95, -20.0, Some(-30.0));
        assert!(barged(&a), "{a:?}");
        let pos = |f: fn(&TurnAction) -> bool| a.iter().position(f).unwrap();
        // Order matters: stop the sound first.
        assert!(
            pos(|a| matches!(a, TurnAction::FlushPlayback))
                < pos(|a| matches!(a, TurnAction::CancelReply))
        );
        let (end_ms, text) = truncation(&a).unwrap();
        assert_eq!(end_ms, 1625);
        assert_eq!(text, "Hello there. The weather");
        assert!(s.tm.user_has_floor());
        assert!(!s.tm.reply_active());
    }

    fn weighing() -> TurnConfig {
        TurnConfig { weigh_voices: true, ..no_judge() }
    }
    fn weighs(actions: &[TurnAction]) -> Option<u64> {
        actions.iter().find_map(|a| match a {
            TurnAction::Weigh { id, .. } => Some(*id),
            _ => None,
        })
    }
    fn begins(actions: &[TurnAction]) -> bool {
        has(actions, |a| matches!(a, TurnAction::BeginUserAudio { .. }))
    }

    #[test]
    fn a_stranger_loses_the_floor_and_is_overheard() {
        let mut s = Sim::new(weighing());
        let a = s.speak(ms(900));
        assert!(begins(&a) && weighs(&a).is_none(), "too little to tell: {a:?}");
        let id = weighs(&s.speak(ms(200))).expect("asked");
        let a = s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
        assert_eq!(a, [TurnAction::DiscardUserAudio]);
        assert!(!s.tm.user_has_floor());
        // It can speak meanwhile, and is not cut off by them.
        s.reply(0, &[("An answer. ", 5.0)]);
        s.played(24_000);
        let a = s.frames(ms(400), 0.95, -20.0, Some(-30.0));
        assert!(!barged(&a), "{a:?}");
        let a = s.silence(ms(100));
        assert!(has(&a, |a| matches!(a, TurnAction::Overheard { .. })) && !has(&a, |a| *a == TurnAction::EndUserTurn), "{a:?}");
        assert!(s.tm.reply_active());
    }

    #[test]
    fn after_a_stranger_the_voice_is_weighed_before_it_interrupts() {
        let mut s = Sim::new(weighing());
        let id = weighs(&s.speak(ms(1100))).unwrap();
        s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
        s.silence(ms(300));
        s.reply(0, &[("A long answer. ", 30.0)]);
        s.played(24_000);
        // They go on: nothing happens.
        let a = s.frames(ms(1100), 0.95, -20.0, Some(-30.0));
        assert!(!barged(&a) && !begins(&a), "{a:?}");
        let id = weighs(&a).unwrap();
        assert!(s.event(TurnEvent::Weighed { id, whose: Whose::Stranger }).is_empty());
        s.silence(ms(300));
        // The user cuts in: a second later it is theirs, from their first word.
        let from = s.now;
        let id = weighs(&s.frames(ms(1100), 0.95, -20.0, Some(-30.0))).unwrap();
        let a = s.event(TurnEvent::Weighed { id, whose: Whose::User });
        assert!(barged(&a) && has(&a, |a| *a == TurnAction::BeginUserAudio { from }), "{a:?}");
        // Later on, cutting in is as quick as ever.
        s.silence(ms(2000));
        s.silence(Duration::from_secs(20));
        s.reply(0, &[("Another. ", 30.0)]);
        s.played(24_000);
        assert!(barged(&s.frames(ms(200), 0.95, -20.0, Some(-30.0))));
    }

    #[test]
    fn a_stranger_who_goes_on_where_the_user_stopped_ends_the_users_turn() {
        let mut s = Sim::new(weighing());
        let id = weighs(&s.speak(ms(1100))).unwrap();
        assert!(s.event(TurnEvent::Weighed { id, whose: Whose::User }).is_empty());
        let to = s.now;
        let id = weighs(&s.speak(ms(600))).expect("asked again");
        let a = s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
        assert_eq!(a, [TurnAction::TrimUserAudio { to }, TurnAction::EndUserTurn], "what they said is kept");
        assert!(!s.tm.user_has_floor());
        assert!(has(&s.silence(ms(50)), |a| matches!(a, TurnAction::Overheard { .. })));
    }

    #[test]
    fn a_few_words_that_cut_in_are_answered_once_it_is_clear_that_no_more_follow() {
        for (goes_on, cut_in) in [(true, true), (false, true), (false, false)] {
            let mut s = Sim::new(weighing());
            s.speak(ms(100));
            s.silence(Duration::from_secs(5));
            if cut_in {
                s.reply(0, &[("A long answer. ", 30.0)]);
                s.played(24_000);
            }
            let a = s.frames(ms(600), 0.95, -20.0, Some(-30.0));
            assert_eq!(barged(&a), cut_in, "silent at once");
            let id = Sim::predicted(&s.silence(ms(50))).unwrap();
            let a = s.event(TurnEvent::EndProbability { id, probability: 0.9 });
            assert_eq!(a.contains(&TurnAction::EndUserTurn), !cut_in, "{a:?}");
            if goes_on {
                s.silence(ms(200));
                let id = weighs(&s.speak(ms(600))).expect("it is all one stretch");
                assert_eq!(s.event(TurnEvent::Weighed { id, whose: Whose::Stranger }), [TurnAction::DiscardUserAudio]);
            } else if cut_in {
                let id = Sim::predicted(&s.silence(ms(800))).expect("asked again");
                assert!(s.event(TurnEvent::EndProbability { id, probability: 0.9 }).contains(&TurnAction::EndUserTurn));
            }
        }
    }

    #[test]
    fn when_wary_a_phrase_is_weighed_whole_before_it_cuts_in() {
        for (whose, cuts) in [(Whose::Stranger, false), (Whose::Unclear, true), (Whose::User, true)] {
            let mut s = Sim::new(weighing());
            let id = weighs(&s.speak(ms(1100))).unwrap();
            s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
            s.silence(ms(300));
            s.reply(0, &[("A long answer. ", 30.0)]);
            s.played(24_000);
            let id = weighs(&s.frames(ms(1200), 0.95, -20.0, Some(-30.0))).unwrap();
            s.event(TurnEvent::Weighed { id, whose: Whose::Unclear });
            let a = s.frames(ms(50), 0.02, -70.0, Some(-30.0));
            assert!(!barged(&a), "{a:?}");
            let id = weighs(&a).expect("asked about all of it");
            assert_eq!(barged(&s.event(TurnEvent::Weighed { id, whose })), cuts, "{whose:?}");
        }
    }

    #[test]
    fn a_voice_that_is_not_clear_yet_is_no_proof_of_the_user() {
        let mut s = Sim::new(weighing());
        let id = weighs(&s.speak(ms(1100))).unwrap();
        s.event(TurnEvent::Weighed { id, whose: Whose::Unclear });
        let id = weighs(&s.speak(ms(600))).unwrap();
        let a = s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
        assert_eq!(a, [TurnAction::DiscardUserAudio], "nothing of it is kept");
    }

    #[test]
    fn a_few_words_are_weighed_once_they_are_over() {
        let mut s = Sim::new(weighing());
        s.speak(ms(900));
        let a = s.silence(ms(50));
        let id = weighs(&a).expect("asked");
        assert!(matches!(a[..], [TurnAction::Weigh { .. }, TurnAction::PredictEndOfTurn { .. }]), "before the end is: {a:?}");
        let a = s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
        assert!(matches!(a[..], [TurnAction::DiscardUserAudio, TurnAction::Overheard { .. }]), "{a:?}");
        let mut s = Sim::new(weighing());
        s.speak(ms(500));
        assert_eq!(weighs(&s.silence(ms(50))), None, "\"stop\"");
    }

    #[test]
    fn a_short_word_interrupts_even_when_wary() {
        let mut s = Sim::new(weighing());
        let id = weighs(&s.speak(ms(1100))).unwrap();
        s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
        s.silence(ms(300));
        s.reply(0, &[("A long answer. ", 30.0)]);
        s.played(24_000);
        s.frames(ms(450), 0.95, -20.0, Some(-30.0));
        assert!(barged(&s.frames(ms(50), 0.02, -70.0, Some(-30.0))), "\"stop\"");
    }

    #[test]
    fn the_user_is_heard_when_they_talk_over_a_stranger() {
        let mut s = Sim::new(weighing());
        let id = weighs(&s.speak(ms(1100))).unwrap();
        s.event(TurnEvent::Weighed { id, whose: Whose::Stranger });
        let id = weighs(&s.speak(ms(1000))).expect("asked again without a pause");
        assert!(begins(&s.event(TurnEvent::Weighed { id, whose: Whose::User })));
        assert!(s.tm.user_has_floor());
    }

    #[test]
    fn barge_in_is_confirmed_within_the_window() {
        let mut s = Sim::new(no_judge());
        s.reply(0, &[("Some reply. ", 5.0)]);
        s.played(24_000);
        let start = s.now;
        let mut confirmed = None;
        for _ in 0..40 {
            if barged(&s.frame(0.95, -20.0, Some(-30.0))) {
                confirmed = Some(s.now - start);
                break;
            }
        }
        let after = confirmed.expect("barged in");
        assert!(
            after <= TurnConfig::default().confirm_window + VAD_FRAME_DURATION,
            "{after:?}"
        );
        assert!(has(&s.log, |a| *a == TurnAction::BeginUserAudio { from: start }));
    }

    #[test]
    fn residual_echo_does_not_barge_in() {
        let mut s = Sim::new(no_judge());
        s.reply(0, &[("A long answer. ", 10.0)]);
        s.played(24_000);
        // The VAD hears the assistant's own voice: playback at -12 dBFS,
        // echo 20 dB down at -32 dBFS (within the 6 dB margin of -32).
        let a = s.frames(ms(2000), 0.9, -30.0, Some(-12.0));
        assert!(!barged(&a), "{a:?}");
        assert!(s.tm.reply_active());
        // The user speaks up over the echo: clearly louder than echo can be.
        let a = s.frames(ms(300), 0.95, -18.0, Some(-12.0));
        assert!(barged(&a), "{a:?}");
    }

    #[test]
    fn echo_rejection_follows_the_calibrated_loss() {
        // Weak echo cancellation (8 dB): -22 dBFS against -12 dBFS playback
        // is plausibly echo.
        let mut s = Sim::new(TurnConfig {
            echo_return_loss_db: Some(8.0),
            ..no_judge()
        });
        s.reply(0, &[("Answer. ", 10.0)]);
        s.played(24_000);
        assert!(!barged(&s.frames(ms(500), 0.9, -22.0, Some(-12.0))));
        // A headset has no echo path: the same frames are the user.
        let mut s = Sim::new(TurnConfig {
            echo_return_loss_db: None,
            ..no_judge()
        });
        s.reply(0, &[("Answer. ", 10.0)]);
        s.played(24_000);
        assert!(barged(&s.frames(ms(500), 0.9, -22.0, Some(-12.0))));
    }

    #[test]
    fn echo_mixed_with_speech_needs_the_confirmation_ratio() {
        let mut s = Sim::new(no_judge());
        s.reply(0, &[("Answer. ", 10.0)]);
        s.played(24_000);
        // Every other frame is echo: 50% < 75%.
        let mut out = Vec::new();
        for i in 0..60 {
            let level = if i % 2 == 0 { -18.0 } else { -30.0 };
            out.extend(s.frame(0.9, level, Some(-12.0)));
        }
        assert!(!barged(&out));
    }

    #[test]
    fn echo_before_real_speech_does_not_hide_it() {
        let mut s = Sim::new(no_judge());
        s.reply(0, &[("Answer. ", 10.0)]);
        s.played(24_000);
        s.frames(ms(400), 0.9, -30.0, Some(-12.0));
        let user_at = s.now;
        let a = s.frames(ms(200), 0.95, -16.0, Some(-12.0));
        assert!(barged(&a));
        assert!(
            has(&a, |a| *a == TurnAction::BeginUserAudio { from: user_at }),
            "{a:?}"
        );
    }

    #[test]
    fn speech_before_any_audio_is_heard_cancels_without_judging() {
        let mut s = Sim::new(TurnConfig::default());
        s.event(TurnEvent::ReplyStarted);
        let a = s.speak(ms(200));
        assert!(has(&a, |a| *a == TurnAction::CancelReply));
        assert!(truncation(&a).is_none(), "no audio, nothing to truncate");
        assert!(Sim::judged(&a).is_none());
        assert!(s.tm.user_has_floor());
    }

    #[test]
    fn a_reply_that_starts_while_the_user_speaks_is_cancelled() {
        let mut s = Sim::new(TurnConfig::default());
        s.speak(ms(400));
        assert_eq!(
            s.event(TurnEvent::ReplyStarted),
            vec![TurnAction::CancelReply]
        );
        assert!(!s.tm.reply_active());
        // Its stale audio is ignored.
        s.event(TurnEvent::ReplyAudio {
            start: 0,
            samples: 48_000,
        });
        assert!(!s.tm.reply_active());
    }

    #[test]
    fn a_generated_reply_is_flushed_but_not_cancelled() {
        let mut s = Sim::new(no_judge());
        s.reply(0, &[("Done. ", 3.0)]);
        s.event(TurnEvent::ReplyDone);
        s.played(48_000);
        let a = s.speak(ms(200));
        assert!(barged(&a));
        assert!(!has(&a, |a| *a == TurnAction::CancelReply));
        assert_eq!(truncation(&a).unwrap().0, 2000);
    }

    #[test]
    fn speech_after_the_reply_has_played_is_a_normal_turn() {
        let mut s = Sim::new(TurnConfig::default());
        s.reply(0, &[("Done. ", 1.0)]);
        s.event(TurnEvent::ReplyDone);
        s.played(24_000);
        assert!(!s.tm.reply_active());
        let a = s.speak(ms(200));
        assert_eq!(a.len(), 1);
        assert!(matches!(a[0], TurnAction::BeginUserAudio { .. }));
    }

    // ---- backchannels ----

    /// A reply heard for one second, user speech confirmed over it.
    fn judging() -> (Sim, Duration) {
        let mut s = Sim::new(TurnConfig::default());
        s.reply(
            0,
            &[
                ("Let me explain how this works. ", 3.0),
                ("First you open the file. ", 3.0),
            ],
        );
        s.played(24_000);
        let start = s.now;
        let a = s.speak(ms(160));
        assert!(
            !barged(&a),
            "with a judge, confirmation does not interrupt yet: {a:?}"
        );
        assert!(
            has(&a, |a| *a == TurnAction::Transcribe { from: start }),
            "{a:?}"
        );
        (s, start)
    }

    #[test]
    fn a_backchannel_does_not_interrupt() {
        let (mut s, _) = judging();
        let a = s.silence(ms(16));
        assert_eq!(a, vec![TurnAction::StopTranscribing]);
        let a = s.event(TurnEvent::Transcript {
            text: "mm-hm".into(),
            is_final: true,
        });
        let (id, ctx) = Sim::judged(&a).unwrap();
        assert_eq!(ctx.user_said, "mm-hm");
        assert!(ctx.user_finished);
        assert_eq!(ctx.assistant_said, "Let me");
        assert!(
            s.event(TurnEvent::Verdict {
                id,
                verdict: Interruption::Backchannel
            })
            .is_empty()
        );
        assert!(s.tm.reply_active());
        assert!(!s.tm.user_has_floor());
        assert!(!barged(&s.log));
        // The assistant keeps talking and the next real speech is judged
        // afresh.
        s.silence(ms(500));
        assert!(Sim::judged(&s.speak(ms(160))).is_none());
        assert!(has(&s.log, |a| matches!(a, TurnAction::Transcribe { .. })));
    }

    #[test]
    fn an_interruption_verdict_barges_in() {
        let (mut s, start) = judging();
        s.speak(ms(100));
        let a = s.event(TurnEvent::Transcript {
            text: "wait".into(),
            is_final: false,
        });
        let (id, ctx) = Sim::judged(&a).unwrap();
        assert!(!ctx.user_finished);
        s.played(36_000);
        let a = s.event(TurnEvent::Verdict {
            id,
            verdict: Interruption::Interrupt,
        });
        assert!(barged(&a));
        assert!(has(&a, |a| *a == TurnAction::StopTranscribing));
        assert!(has(&a, |a| *a == TurnAction::BeginUserAudio { from: start }));
        assert_eq!(truncation(&a).unwrap(), (1500, "Let me explain".into()));
    }

    #[test]
    fn a_backchannel_on_partial_text_is_rejudged_with_more_words() {
        let (mut s, _) = judging();
        let (id, _) = Sim::judged(&s.event(TurnEvent::Transcript {
            text: "yeah".into(),
            is_final: false,
        }))
        .unwrap();
        // More words arrive while the first verdict is out: not asked yet.
        assert!(
            Sim::judged(&s.event(TurnEvent::Transcript {
                text: "yeah but".into(),
                is_final: false
            }))
            .is_none()
        );
        let a = s.event(TurnEvent::Verdict {
            id,
            verdict: Interruption::Backchannel,
        });
        let (id2, ctx) = Sim::judged(&a).expect("re-asked about the longer text");
        assert_eq!(ctx.user_said, "yeah but");
        assert!(!barged(&a));
        assert!(barged(&s.event(TurnEvent::Verdict {
            id: id2,
            verdict: Interruption::Interrupt
        })));
    }

    #[test]
    fn stale_verdicts_are_ignored() {
        let (mut s, _) = judging();
        let (id, _) = Sim::judged(&s.event(TurnEvent::Transcript {
            text: "ok".into(),
            is_final: false,
        }))
        .unwrap();
        assert!(
            s.event(TurnEvent::Verdict {
                id: id + 7,
                verdict: Interruption::Interrupt
            })
            .is_empty()
        );
        assert!(s.tm.reply_active());
    }

    #[test]
    fn long_speech_takes_the_floor_without_a_verdict() {
        let (mut s, start) = judging();
        let took = loop {
            let a = s.frame(0.95, -25.0, None);
            if barged(&a) {
                assert!(has(&a, |a| *a == TurnAction::BeginUserAudio { from: start }));
                break s.now - start;
            }
            assert!(s.now - start < ms(2000), "never took the floor");
        };
        let limit = TurnConfig::default().takeover_after;
        assert!(
            took >= limit && took <= limit + VAD_FRAME_DURATION,
            "{took:?}"
        );
    }

    #[test]
    fn wordless_speech_is_not_an_interruption() {
        let (mut s, _) = judging();
        s.silence(ms(16));
        let a = s.event(TurnEvent::Transcript {
            text: " ".into(),
            is_final: true,
        });
        assert!(a.is_empty());
        assert!(s.tm.reply_active());
        assert!(!s.tm.user_has_floor());
    }

    #[test]
    fn an_unanswered_judge_lets_the_assistant_continue() {
        let (mut s, _) = judging();
        s.silence(ms(16));
        s.event(TurnEvent::Transcript {
            text: "uh huh".into(),
            is_final: true,
        });
        let a = s.silence(ms(1600));
        assert_eq!(a, vec![]);
        assert!(!barged(&s.log));
        assert!(!s.tm.user_has_floor());
        assert!(s.tm.reply_active());
    }

    #[test]
    fn speech_still_judged_when_the_reply_ends_becomes_the_users_turn() {
        let (mut s, start) = judging();
        s.event(TurnEvent::ReplyDone);
        let a = s.event(TurnEvent::Played(6 * 24_000));
        assert!(
            has(&a, |a| *a == TurnAction::BeginUserAudio { from: start }),
            "{a:?}"
        );
        assert!(!barged(&a));
        assert!(s.tm.user_has_floor());
        assert!(Sim::predicted(&s.silence(ms(16))).is_some());
    }

    // ---- heard text ----

    #[test]
    fn cut_at_word_keeps_whole_words_and_handles_cjk() {
        assert_eq!(cut_at_word("hello wonderful world", 0.5), "hello");
        assert_eq!(
            cut_at_word("hello wonderful world", 0.75),
            "hello wonderful"
        );
        assert_eq!(cut_at_word("hello world", 1.0), "hello world");
        assert_eq!(cut_at_word("hello", 0.5), "");
        assert_eq!(cut_at_word("今天天气很好", 0.5), "今天天");
        assert_eq!(cut_at_word("", 0.5), "");
    }

    #[test]
    fn text_without_audio_yet_was_not_heard() {
        let mut s = Sim::new(no_judge());
        s.reply(0, &[("One. ", 1.0)]);
        s.event(TurnEvent::ReplyText("Two three.".into()));
        s.played(30_000);
        let (ms_, text) = truncation(&s.speak(ms(200))).unwrap();
        assert_eq!((ms_, text.as_str()), (1000, "One. "));
    }

    #[test]
    fn audio_deltas_extend_the_current_segment() {
        let mut s = Sim::new(no_judge());
        s.event(TurnEvent::ReplyStarted);
        s.event(TurnEvent::ReplyText("alpha beta gamma delta".into()));
        for i in 0..4 {
            s.event(TurnEvent::ReplyAudio {
                start: 100 + i * 6000,
                samples: 6000,
            });
        }
        s.played(100 + 12_000);
        let (ms_, text) = truncation(&s.speak(ms(200))).unwrap();
        assert_eq!((ms_, text.as_str()), (500, "alpha beta"));
    }
}
