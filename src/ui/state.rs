//! What the panel shows, as a function of what has happened. No drawing here.

use std::time::{Duration, Instant};

use stoop_app::talk::{ConfirmKind, NEWS, Speaker, TalkEvent};
use stoop_core::agent::{Outcome, StopReason};

/// What the user would say it is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// The microphone is closed.
    Off,
    /// It waits to be called.
    Asleep,
    Starting,
    Listening,
    /// The user is talking.
    Hearing,
    Thinking,
    Speaking,
    Working,
    /// Something waits for the user's approval.
    Asking,
    Failed,
}

/// A sentence of the reply.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Said {
    pub text: String,
    /// It has been, or is being, spoken.
    pub spoken: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asking {
    pub what: String,
    /// It goes ahead at this time; `None` waits for Touch ID.
    pub until: Option<(Instant, Duration)>,
}

/// Sentences of the reply before the one being spoken that stay in view.
const BEFORE: usize = 1;

#[derive(Debug)]
pub struct State {
    awake: bool,
    /// It can be woken by voice.
    callable: bool,
    ready: bool,
    hearing: bool,
    speaking: bool,
    task: Option<u64>,
    acted: bool,
    /// What is being heard has words in it. A noise has none, and is not
    /// shown.
    words: bool,
    pub heard: String,
    /// What was in its place before the turn that goes on now.
    heard_before: String,
    /// `heard` is final.
    pub settled: bool,
    pub said: Vec<Said>,
    pub doing: String,
    /// What helpers are at, beside the conversation.
    pub beside: String,
    pub asking: Option<Asking>,
    pub problem: Option<String>,
    /// A short word about the listening itself.
    pub hint: &'static str,
    /// It has asked something, or was cut off in its work: the matter is open.
    open: bool,
    /// When something was heard that had no words in it.
    unclear: Option<Instant>,
    /// The last thing that happened, for fading.
    last: Instant,
}

/// Whoever has just called it may still be thinking of what to say.
const FIRST_WORD: Duration = Duration::from_secs(30);
/// With a question of its own unanswered, or work left undone, it stays.
const OPEN: Duration = Duration::from_secs(300);
/// It says so this long before it goes to sleep.
const NOTICE: Duration = Duration::from_secs(5);
const UNCLEAR: Duration = Duration::from_secs(4);

impl State {
    pub fn new(now: Instant) -> Self {
        Self {
            awake: false,
            callable: false,
            ready: false,
            hearing: false,
            speaking: false,
            task: None,
            acted: false,
            words: false,
            heard: String::new(),
            heard_before: String::new(),
            settled: true,
            said: Vec::new(),
            doing: String::new(),
            beside: String::new(),
            asking: None,
            problem: None,
            hint: "",
            open: false,
            unclear: None,
            last: now,
        }
    }

    pub fn phase(&self) -> Phase {
        if self.problem.is_some() {
            Phase::Failed
        } else if !self.awake {
            if self.callable { Phase::Asleep } else { Phase::Off }
        } else if !self.ready {
            Phase::Starting
        } else if self.hearing && self.words {
            Phase::Hearing
        } else if self.asking.is_some() {
            Phase::Asking
        } else if self.speaking {
            Phase::Speaking
        } else if self.task.is_some() {
            if self.acted { Phase::Working } else { Phase::Thinking }
        } else {
            Phase::Listening
        }
    }

    /// There is something a stop would stop.
    pub fn can_stop(&self) -> bool {
        self.awake && (self.task.is_some() || self.speaking || self.asking.is_some())
    }

    /// Nothing is going on and nothing is left to read: the orb alone will do.
    pub fn at_rest(&self) -> bool {
        match self.phase() {
            Phase::Off | Phase::Asleep => true,
            Phase::Listening => self.heard.is_empty() && self.said.is_empty() && self.beside.is_empty(),
            _ => false,
        }
    }

    /// How long nothing has happened that was meant for it.
    pub fn quiet_for(&self, now: Instant) -> Duration {
        if self.phase() == Phase::Listening && self.beside.is_empty() { now.saturating_duration_since(self.last) } else { Duration::ZERO }
    }

    /// Whether it has been quiet for long enough to go to sleep, which it does
    /// after `sleep_after`, and never while anything is going on. Keeps the hint up to date.
    pub fn drowsy(&mut self, sleep_after: Option<Duration>, now: Instant) -> bool {
        let first = self.heard.is_empty() && self.said.is_empty();
        let quiet = self.quiet_for(now);
        let least = match (first, self.open) {
            (_, true) => OPEN,
            (true, _) => FIRST_WORD,
            _ => Duration::ZERO,
        };
        let left = sleep_after.map(|t| t.max(least).saturating_sub(quiet));
        self.hint = if self.phase() != Phase::Listening {
            ""
        } else if left.is_some_and(|l| l <= NOTICE) {
            "Going to sleep. ⌥Space wakes me."
        } else if first && self.unclear.is_some_and(|t| now.saturating_duration_since(t) < UNCLEAR) {
            "I didn’t catch that. Say it again?"
        } else {
            ""
        };
        left.is_some_and(|l| l.is_zero())
    }

    pub fn wake(&mut self, now: Instant) {
        *self = Self { awake: true, ..Self::new(now) };
    }

    /// `callable`: it can still be woken by voice.
    pub fn sleep(&mut self, callable: bool, now: Instant) {
        *self = Self { callable, ..Self::new(now) };
    }

    pub fn fail(&mut self, why: String, now: Instant) {
        *self = Self { problem: Some(why), ..Self::new(now) };
    }

    /// This is what helpers are at now.
    pub fn is_beside(&mut self, what: String, now: Instant) {
        if self.beside != what {
            self.beside = what;
            self.last = now;
        }
    }

    /// A tool was used.
    pub fn does(&mut self, what: String, now: Instant) {
        if self.task.is_some() {
            self.acted = true;
            self.doing = what;
            self.last = now;
        }
    }

    /// The user is saying something, and it is words.
    pub fn user_talks(&self) -> bool {
        self.hearing && self.words
    }

    /// The user pressed stop.
    pub fn stop(&mut self, now: Instant) {
        self.said.retain(|s| s.spoken);
        (self.task, self.speaking, self.asking, self.acted) = (None, false, None, false);
        self.open = false;
        self.doing.clear();
        self.last = now;
    }

    pub fn take(&mut self, e: TalkEvent, now: Instant) {
        // Noise comes and goes, and keeps nobody awake.
        let noise = match &e {
            TalkEvent::UserTurnStarted { .. } | TalkEvent::UserTurnEnded { .. } | TalkEvent::UserTurnDropped { .. } | TalkEvent::AssistantFinished { source: Speaker::Reply } => true,
            TalkEvent::UserPartial { text, .. } | TalkEvent::UserTranscript { text, .. } => text.trim().is_empty(),
            TalkEvent::TaskStarted { instruction, .. } => instruction.trim().is_empty(),
            TalkEvent::TaskFinished { task, .. } => self.task != Some(*task),
            _ => false,
        };
        if !noise {
            self.last = now;
        }
        match e {
            TalkEvent::Ready => self.ready = true,
            TalkEvent::Woken => {
                self.wake(now);
                self.ready = true;
            }
            TalkEvent::UserTurnStarted { .. } => {
                self.hearing = true;
                self.words = false;
                self.heard_before.clone_from(&self.heard);
                self.settled = false;
            }
            TalkEvent::UserPartial { text, .. } if !self.settled && !text.trim().is_empty() => {
                self.words = true;
                self.heard = text;
            }
            TalkEvent::UserPartial { .. } => {}
            TalkEvent::UserTurnEnded { .. } => self.hearing = false,
            TalkEvent::UserTurnDropped { .. } => {
                (self.hearing, self.words, self.settled) = (false, false, true);
                self.heard = std::mem::take(&mut self.heard_before);
            }
            TalkEvent::UserTranscript { text, .. } => {
                self.heard = text;
                self.settled = true;
            }
            TalkEvent::TaskStarted { instruction, .. } if instruction.trim().is_empty() => self.unclear = Some(now),
            TalkEvent::TaskStarted { task, instruction } => {
                self.task = Some(task);
                self.acted = false;
                self.said.clear();
                self.doing.clear();
                self.speaking = false;
                // All of what it answers, where a pause had split it.
                self.heard = if instruction == NEWS { String::new() } else { instruction };
                self.settled = true;
            }
            TalkEvent::TaskProgress { text, spoken: true, .. } => {
                // It has something to say about what it did, so that is over.
                self.doing.clear();
                self.said.push(Said { text, spoken: false });
            }
            // Told in better words by `does`.
            TalkEvent::TaskProgress { spoken: false, .. } => {}
            TalkEvent::AssistantSpeaking { text, .. } => {
                self.speaking = true;
                let again = self.said.last().is_some_and(|s| s.text.trim() == text.trim());
                match self.said.iter_mut().find(|s| !s.spoken && s.text.trim() == text.trim()) {
                    Some(s) => s.spoken = true,
                    // Said once more, after it was cut off by no one.
                    None if again => {}
                    // An announcement of its own, such as "Stopped."
                    None => self.said.push(Said { text, spoken: true }),
                }
            }
            TalkEvent::AssistantFinished { .. } => self.speaking = false,
            TalkEvent::Interrupted { .. } => {
                self.speaking = false;
                self.said.retain(|s| s.spoken);
            }
            TalkEvent::ConfirmationRequested { summary, kind, .. } => {
                let until = match kind {
                    ConfirmKind::Countdown { seconds } => {
                        let wait = Duration::from_secs(u64::from(seconds));
                        Some((now + wait, wait))
                    }
                    ConfirmKind::Presence => None,
                };
                self.asking = Some(Asking { what: summary, until });
            }
            TalkEvent::ConfirmationResolved { .. } => self.asking = None,
            TalkEvent::TaskFinished { task, outcome } => {
                if self.task == Some(task) {
                    self.open = match &outcome {
                        Outcome::Done(said) | Outcome::Replied(said) | Outcome::Asked(said) => said.trim_end().ends_with(['?', '？']),
                        Outcome::Stopped(why) => !matches!(why, StopReason::Declined),
                    };
                    self.task = None;
                    self.asking = None;
                    self.doing.clear();
                    if let Outcome::Stopped(StopReason::Model(why) | StopReason::Platform(why)) = outcome {
                        self.doing = why;
                    }
                }
            }
            TalkEvent::TaskSteered { text, .. } => {
                self.heard = text;
                self.settled = true;
            }
            TalkEvent::HandsOff { waiting } => {
                self.doing = if waiting { "Waiting for you to let go of the mouse".into() } else { "Going on".into() };
            }
            TalkEvent::ReviewerCritique { .. } => {}
            TalkEvent::Error(e) => self.doing = e,
        }
    }

    /// The part of the reply to show: what is being spoken, a little before
    /// it, and what comes next.
    pub fn in_view(&self) -> &[Said] {
        let now = self.said.iter().rposition(|s| s.spoken).unwrap_or(0);
        self.said.get(now.saturating_sub(BEFORE)..).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn after(events: Vec<TalkEvent>) -> State {
        let now = Instant::now();
        let mut s = State::new(now);
        s.wake(now);
        for e in std::iter::once(TalkEvent::Ready).chain(events) {
            s.take(e, now);
        }
        s
    }
    fn says(text: &str) -> TalkEvent {
        TalkEvent::TaskProgress { task: 1, text: text.into(), spoken: true }
    }
    fn speaks(text: &str) -> TalkEvent {
        TalkEvent::AssistantSpeaking { text: text.into(), source: Speaker::Task }
    }
    fn asked(text: &str) -> TalkEvent {
        TalkEvent::TaskStarted { task: 1, instruction: text.into() }
    }

    #[test]
    fn words_appear_while_they_are_said_and_a_late_guess_does_not_undo_them() {
        let mut s = after(vec![TalkEvent::UserTurnStarted { turn: 1 }, TalkEvent::UserPartial { turn: 1, text: "What is the".into() }]);
        assert_eq!((s.phase(), s.heard.as_str(), s.settled), (Phase::Hearing, "What is the", false));
        let now = Instant::now();
        s.take(TalkEvent::UserTurnEnded { turn: 1 }, now);
        s.take(TalkEvent::UserTranscript { turn: 1, text: "What is the time?".into() }, now);
        s.take(TalkEvent::UserPartial { turn: 1, text: "What is the tie".into() }, now);
        assert_eq!(s.heard, "What is the time?");
    }

    #[test]
    fn a_reply_is_lit_as_it_is_spoken_and_scrolls() {
        let mut s = after(vec![asked("tell me a story"), says("One."), says("Two."), says("Three."), says("Four.")]);
        assert_eq!(s.phase(), Phase::Thinking);
        assert_eq!(s.in_view().len(), 4);
        for t in ["One.", "Two.", "Three."] {
            s.take(speaks(t), Instant::now());
        }
        let v: Vec<_> = s.in_view().iter().map(|x| (x.text.as_str(), x.spoken)).collect();
        assert_eq!(v, [("Two.", true), ("Three.", true), ("Four.", false)]);
        assert_eq!(s.phase(), Phase::Speaking);
        s.take(TalkEvent::Interrupted { heard_text: "Three".into(), source: Speaker::Task }, Instant::now());
        assert!(s.said.iter().all(|x| x.spoken), "what was not said is gone");
    }

    #[test]
    fn work_shows_what_it_does_and_can_be_stopped() {
        let mut s = after(vec![asked("add milk")]);
        s.does("Typing “milk”".into(), Instant::now());
        assert_eq!((s.phase(), s.doing.as_str(), s.can_stop()), (Phase::Working, "Typing “milk”", true));
        s.take(says("Added."), Instant::now());
        assert_eq!(s.doing, "", "it is done with that");
        s.stop(Instant::now());
        assert_eq!((s.phase(), s.can_stop()), (Phase::Listening, false));
        s.does("Clicking".into(), Instant::now());
        assert_eq!(s.doing, "", "a call that was under way says nothing after the stop");
    }

    #[test]
    fn an_approval_comes_before_everything_but_the_user() {
        let ask = |kind| TalkEvent::ConfirmationRequested { task: 1, summary: "send it".into(), kind };
        let mut s = after(vec![asked("send it"), speaks("About to send it."), ask(ConfirmKind::Countdown { seconds: 3 })]);
        assert_eq!(s.phase(), Phase::Asking);
        assert!(s.asking.as_ref().is_some_and(|a| a.until.is_some()));
        s.take(TalkEvent::UserTurnStarted { turn: 2 }, Instant::now());
        assert_eq!(s.phase(), Phase::Asking, "a cough is no answer");
        s.take(TalkEvent::UserPartial { turn: 2, text: "no".into() }, Instant::now());
        assert_eq!(s.phase(), Phase::Hearing);
        s.take(TalkEvent::ConfirmationResolved { task: 1, approved: false }, Instant::now());
        assert!(s.asking.is_none());
        let s = after(vec![asked("pay"), ask(ConfirmKind::Presence)]);
        assert!(s.asking.is_some_and(|a| a.until.is_none()));
    }

    #[test]
    fn it_opens_when_it_is_called() {
        let now = Instant::now();
        let mut s = after(vec![asked("hi")]);
        s.sleep(true, now);
        assert_eq!((s.phase(), s.at_rest()), (Phase::Asleep, true));
        s.take(TalkEvent::Woken, now);
        assert_eq!(s.phase(), Phase::Listening);
        s.take(TalkEvent::UserTurnStarted { turn: 2 }, now);
        s.take(TalkEvent::UserPartial { turn: 2, text: "what time".into() }, now);
        assert_eq!((s.phase(), s.heard.as_str()), (Phase::Hearing, "what time"));
        s.sleep(false, now);
        assert_eq!(s.phase(), Phase::Off);
    }

    #[test]
    fn it_gives_time_for_the_first_word_and_says_before_it_goes() {
        let mut s = after(vec![]);
        let start = Instant::now();
        let at = |s: &mut State, secs: u64| (s.drowsy(Some(Duration::from_secs(10)), start + Duration::from_secs(secs)), s.hint);
        assert_eq!(at(&mut s, 12), (false, ""), "nothing has been said to it yet");
        s.take(TalkEvent::TaskStarted { task: 1, instruction: String::new() }, start + Duration::from_secs(12));
        assert!(at(&mut s, 13).1.contains("didn’t catch"));
        assert_eq!(at(&mut s, 20), (false, ""));
        assert!(at(&mut s, 27).1.contains("⌥Space"));
        assert!(at(&mut s, 31).0);

        let mut s = after(vec![asked("hi"), says("Hello."), TalkEvent::TaskFinished { task: 1, outcome: Outcome::Replied("Hello.".into()) }]);
        assert!(at(&mut s, 7).1.contains("⌥Space"), "after a conversation it goes sooner");
        assert!(at(&mut s, 11).0);
        assert!(!s.drowsy(None, start + Duration::from_secs(999)) && s.hint.is_empty(), "never");
    }

    #[test]
    fn what_someone_else_says_leaves_no_trace() {
        let mut s = after(vec![asked("tell me a story"), says("Once upon a time."), speaks("Once upon a time.")]);
        let now = Instant::now();
        for e in [
            TalkEvent::UserTurnStarted { turn: 2 },
            TalkEvent::UserPartial { turn: 2, text: "and now the weather".into() },
            TalkEvent::Interrupted { heard_text: "Once".into(), source: Speaker::Task },
        ] {
            s.take(e, now);
        }
        assert_eq!(s.phase(), Phase::Hearing);
        s.take(TalkEvent::UserTurnDropped { turn: 2 }, now);
        s.take(speaks("Once upon a time."), now);
        assert_eq!((s.phase(), s.heard.as_str(), s.said.len()), (Phase::Speaking, "tell me a story", 1));
    }

    #[test]
    fn it_never_goes_to_sleep_with_something_unfinished() {
        let ten = Some(Duration::from_secs(10));
        let later = |s: u64| Instant::now() + Duration::from_secs(s);
        let mut s = after(vec![asked("is the library open?")]);
        s.does("Opening library.example".into(), Instant::now());
        // Noise, and another task's end, while it works.
        s.take(TalkEvent::UserTurnStarted { turn: 2 }, Instant::now());
        s.take(TalkEvent::UserTurnEnded { turn: 2 }, Instant::now());
        s.take(TalkEvent::TaskStarted { task: 2, instruction: String::new() }, Instant::now());
        s.take(TalkEvent::TaskFinished { task: 2, outcome: Outcome::Replied(String::new()) }, Instant::now());
        assert!(!s.drowsy(ten, later(3600)) && s.hint.is_empty(), "an hour of work");

        s.take(TalkEvent::TaskFinished { task: 1, outcome: Outcome::Stopped(StopReason::Cancelled) }, Instant::now());
        assert!(!s.drowsy(ten, later(120)), "it was cut off, not done");
        for (answer, stays) in [("Which branch?", true), ("是红色还是蓝色？", true), ("It is open.", false)] {
            let mut s = after(vec![asked("hi"), TalkEvent::TaskFinished { task: 1, outcome: Outcome::Replied(answer.into()) }]);
            assert_eq!(!s.drowsy(ten, later(120)), stays, "{answer}");
            assert!(s.drowsy(ten, later(400)));
        }
    }

    #[test]
    fn noise_shows_nothing_and_keeps_nobody_awake() {
        let mut s = after(vec![asked("hi"), says("Hello."), speaks("Hello."), TalkEvent::AssistantFinished { source: Speaker::Task },
            TalkEvent::TaskFinished { task: 1, outcome: Outcome::Replied("Hello.".into()) }]);
        let start = Instant::now();
        assert!(!s.at_rest(), "the answer can still be read");
        for i in 0..20 {
            let now = start + Duration::from_secs(i);
            s.take(TalkEvent::UserTurnStarted { turn: 2 + i }, now);
            assert_eq!(s.phase(), Phase::Listening);
            s.take(TalkEvent::UserPartial { turn: 2 + i, text: String::new() }, now);
            s.take(TalkEvent::UserTurnEnded { turn: 2 + i }, now);
            s.take(TalkEvent::TaskStarted { task: 2 + i, instruction: String::new() }, now);
            s.take(TalkEvent::TaskFinished { task: 2 + i, outcome: Outcome::Replied(String::new()) }, now);
            assert_eq!((s.phase(), s.heard.as_str()), (Phase::Listening, "hi"), "what was asked stays in view");
        }
        assert!(s.quiet_for(start + Duration::from_secs(20)) >= Duration::from_secs(19));
        assert_eq!(after(vec![asked("hi")]).quiet_for(start + Duration::from_secs(99)), Duration::ZERO, "it is still thinking");
    }
}
