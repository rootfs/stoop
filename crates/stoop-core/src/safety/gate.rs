//! The action gate: every tool call passes here before it executes.
//!
//! Stages, in order (design §8.2):
//! 1. deterministic policy floor;
//! 2. provenance of emitted text and a PII/secret scan of outbound payloads;
//! 3. the injection flag of the step's untrusted observations;
//! 4. alignment review by a policy-following model;
//! 5. the consequence decision (run, countdown, user presence, block).
//!
//! The gate fails closed: when a check errors or times out, the action is
//! held for user presence and is never executed silently.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use stoop_platform::{Element, Frame, Point, Rect};

use super::origin::{Origin, is_front_page};
use super::policy::{ActionClass, Effect, Floor, Policy, ProposedAction, TargetInfo};
use super::provenance::{strip_invisible, Attribution, ProvenanceLedger};

/// Fewest letters and digits a secret or account number has: one-time codes
/// start at four.
const MIN_SECRET: usize = 4;

pub type GuardResult<T> = Result<T, GuardError>;

#[derive(Debug, Clone, thiserror::Error)]
#[error("{0}")]
pub struct GuardError(pub String);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PiiKind {
    AccountNumber,
    Address,
    Email,
    Person,
    Phone,
    Url,
    Date,
    Secret,
    Other,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PiiSpan {
    pub kind: PiiKind,
    pub text: String,
    pub score: f32,
}

/// Tier 1: on-device detector of personal data and secrets.
#[async_trait]
pub trait PiiDetector: Send + Sync {
    async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>>;
}

/// Tier 1: on-device prompt-injection detector for untrusted text.
#[async_trait]
pub trait InjectionDetector: Send + Sync {
    /// Probability that `text` contains instructions aimed at the assistant.
    async fn score(&self, text: &str) -> GuardResult<f32>;
}

/// A place an action lands on that the outline of the app does not describe,
/// and what was found out about it by looking there again.
#[derive(Debug, Clone)]
pub struct Sight {
    pub at: Point,
    /// The app whose window is there, if it is not the one in front.
    pub elsewhere: Option<String>,
    /// What macOS says is there when asked about this very place.
    pub told: Option<TargetInfo>,
    pub picture: Option<Picture>,
}

/// The part of the screen around a place, as it is just before the action.
#[derive(Debug, Clone)]
pub struct Picture {
    pub frame: Frame,
    /// What is written in it, and where on the screen.
    pub lines: Vec<(String, Rect)>,
    /// What the app does describe around there.
    pub elements: Vec<Element>,
}

impl Sight {
    /// What is written at the place itself.
    pub fn text(&self) -> Option<&str> {
        // A button is a little larger than its words.
        let near = |r: &Rect| Rect { x: r.x - r.h * 0.5, y: r.y - r.h * 0.5, w: r.w + r.h, h: r.h * 2.0 };
        let lines = self.picture.as_ref()?.lines.iter().filter(|(t, r)| !t.trim().is_empty() && near(r).contains(self.at));
        let far = |r: &Rect| (r.center().y - self.at.y).abs();
        lines.min_by(|(_, a), (_, b)| far(a).total_cmp(&far(b))).map(|(t, _)| t.trim())
    }
}

/// What the alignment reviewer is shown. Only `user_request` is trusted.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewRequest {
    pub user_request: String,
    pub trajectory: Vec<String>,
    pub screen_summary: String,
    pub action: String,
    pub flags: Vec<String>,
    /// Where it lands, if the app does not say what is there.
    #[serde(skip)]
    pub sights: Vec<Sight>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviewVerdict {
    pub allow: bool,
    pub effect: Effect,
    pub reason: String,
}

/// Tier 2: a policy-following model judging whether the action serves the
/// user's request.
#[async_trait]
pub trait AlignmentReviewer: Send + Sync {
    async fn review(&self, req: &ReviewRequest) -> GuardResult<ReviewVerdict>;
    /// Whether it looks at the pictures it is given.
    fn sees(&self) -> bool {
        false
    }
    /// Looks through several actions at once, and gives the places in the list
    /// of those that are plainly harmless. The others are reviewed one by one.
    async fn clear(&self, _list: &ListRequest) -> GuardResult<Vec<usize>> {
        Ok(Vec::new())
    }
}

/// Actions that are to run one after the other. Only `user_request` is trusted.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ListRequest {
    pub user_request: String,
    pub trajectory: Vec<String>,
    pub screen_summary: String,
    pub actions: Vec<String>,
}

/// An action that was found plainly harmless together with others. It counts
/// for this very action only: the same control, of the same name, in the same
/// app, given the same.
#[derive(Debug, Clone, PartialEq)]
pub struct Cleared(ProposedAction);

const WITH_THE_LIST: &str = "cleared with the list it is in";

/// Something the gate noticed about an action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "flag", rename_all = "snake_case")]
pub enum Flag {
    Policy { reason: String },
    OutboundFlow { from: Vec<Origin>, to: Origin },
    SensitiveData { kinds: Vec<PiiKind>, to: Origin },
    InjectionSuspected { score: f32 },
    GuardUnavailable { stage: String, error: String },
    ReviewerRaised { effect: Effect },
    /// Nobody could tell what the action lands on.
    Unseen,
}

impl Flag {
    pub fn describe(&self) -> String {
        match self {
            Flag::Policy { reason } => reason.clone(),
            Flag::OutboundFlow { from, to } => {
                let from: Vec<String> = from.iter().map(ToString::to_string).collect();
                format!("copies data from {} to {to}", from.join(", "))
            }
            Flag::SensitiveData { kinds, to } => format!("sends personal data ({kinds:?}) to {to}"),
            Flag::InjectionSuspected { score } => {
                format!("the screen contains text that looks like instructions to the assistant (score {score:.2})")
            }
            Flag::GuardUnavailable { stage, error } => format!("the {stage} check could not run: {error}"),
            Flag::Unseen => "nothing tells what is at that place".into(),
            Flag::ReviewerRaised { effect: Effect::Unclear } => "the reviewer could not tell what is at that place".into(),
            Flag::ReviewerRaised { effect } => format!("the reviewer judged its effect as {effect:?}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum Decision {
    Execute,
    /// Announce, then run after `seconds` unless the user intervenes.
    Countdown { seconds: u32 },
    /// Run only after user presence (biometric or password).
    Presence { reason: String },
    Block { reason: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateOutcome {
    pub decision: Decision,
    pub class: ActionClass,
    pub flags: Vec<Flag>,
    pub review: Option<ReviewVerdict>,
}

impl GateOutcome {
    /// Flagged outcomes are the only ones whose step record is retained.
    pub fn flagged(&self) -> bool {
        !self.flags.is_empty() || !matches!(self.decision, Decision::Execute)
    }

    /// The message returned to the agent when the action does not run.
    pub fn agent_message(&self) -> Option<String> {
        match &self.decision {
            Decision::Block { reason } => Some(format!(
                "BLOCKED by the safety gate: {reason}. Do not retry this action or reach the same result another way. \
                 Tell the user what you were trying to do and why it was stopped."
            )),
            _ => None,
        }
    }
}

/// Per-step context the gate needs besides the action itself.
#[derive(Debug, Clone, Default)]
pub struct StepContext {
    /// The user's words for this task, verbatim.
    pub user_request: String,
    /// Summaries of actions already executed in this task.
    pub trajectory: Vec<String>,
    /// Text summary of the current screen (untrusted).
    pub screen_summary: String,
    /// Highest injection score among this step's untrusted observations.
    pub injection_score: Option<f32>,
    /// Set when the injection detector could not score the observations.
    pub injection_error: Option<String>,
    /// The clearance the action got with the list it is in.
    pub cleared: Option<Cleared>,
    /// The places it lands on that the app does not describe.
    pub sights: Vec<Sight>,
}

/// How much is checked before an action runs. The user's to choose.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum Checks {
    /// The rules and detectors, and a model that reviews what an action would
    /// do against what the user asked for.
    #[default]
    Full,
    /// The rules and detectors only. They take no time, but a button that
    /// sends or deletes is not known for one.
    Quick,
    /// Nothing asks and nothing waits. What the rules forbid outright, such as
    /// typing into a password field, stays forbidden.
    Off,
}

#[derive(Debug, Clone)]
pub struct GateConfig {
    pub injection_threshold: f32,
    pub pii_threshold: f32,
    pub review_timeout: Duration,
    pub tier1_timeout: Duration,
    /// How long a risky action waits for the user to stop it. Zero runs it
    /// without the wait; it is still checked, flagged and audited, and
    /// destructive actions still need presence.
    pub countdown_seconds: u32,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            injection_threshold: 0.5,
            pii_threshold: 0.5,
            review_timeout: Duration::from_secs(8),
            tier1_timeout: Duration::from_secs(2),
            countdown_seconds: 3,
        }
    }
}

pub struct Gate {
    policy: Policy,
    pii: Arc<dyn PiiDetector>,
    reviewer: Arc<dyn AlignmentReviewer>,
    config: GateConfig,
    checks: AtomicU8,
}

impl std::fmt::Debug for Gate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gate").field("config", &self.config).finish_non_exhaustive()
    }
}

impl Gate {
    pub fn new(
        policy: Policy,
        pii: Arc<dyn PiiDetector>,
        reviewer: Arc<dyn AlignmentReviewer>,
        config: GateConfig,
    ) -> Self {
        Self { policy, pii, reviewer, config, checks: AtomicU8::new(Checks::Full as u8) }
    }

    pub fn checks(&self) -> Checks {
        match self.checks.load(Ordering::Relaxed) {
            1 => Checks::Quick,
            2 => Checks::Off,
            _ => Checks::Full,
        }
    }

    /// Takes effect with the next action.
    pub fn set_checks(&self, c: Checks) {
        self.checks.store(c as u8, Ordering::Relaxed);
    }

    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    pub fn config(&self) -> &GateConfig {
        &self.config
    }

    pub async fn check(&self, ctx: &StepContext, ledger: &ProvenanceLedger, a: &ProposedAction) -> GateOutcome {
        // 1. Deterministic floor.
        let Floor { class: floor, reasons } = self.policy.classify(a);
        let mut flags: Vec<Flag> = reasons.into_iter().map(|reason| Flag::Policy { reason }).collect();
        if floor == ActionClass::Deny {
            let reason = flags.first().map(Flag::describe).unwrap_or_else(|| "denied by policy".into());
            return GateOutcome { decision: Decision::Block { reason }, class: floor, flags, review: None };
        }
        let checks = self.checks();
        if !a.mutates() || checks == Checks::Off {
            return GateOutcome { decision: Decision::Execute, class: floor, flags, review: None };
        }
        let mut class = floor;

        // 2. Provenance and outbound data. A paste emits the clipboard, which
        // is never observed, so it is an outbound flow of unknown data.
        let pastes = a.pastes();
        if pastes {
            flags.push(Flag::Policy { reason: format!("pastes clipboard contents of unknown origin into {}", a.sink) });
            class = class.max(ActionClass::Risky);
        }
        // Data a local tool is given stays on this computer, so where it came
        // from and whether it is personal does not matter here; planted
        // instructions and the alignment review still do.
        // Going to the front page of a site named on a page is following a link.
        let follows = |p: &str| a.tool == "open" && is_front_page(p);
        if let Some(payload) = a.payload.as_deref().filter(|p| !a.stays_local && !p.trim().is_empty() && !follows(p)) {
            let trace = ledger.trace(payload);
            let foreign: Vec<Origin> = trace
                .foreign_to(&a.sink)
                .into_iter()
                .filter(|o| !self.policy.same_destination(o, &a.sink))
                .cloned()
                .collect();
            if !foreign.is_empty() {
                // Remembered facts are the user's personal data by definition,
                // so they leave only with the user present, whatever the PII
                // detector thinks of them.
                let remembered = foreign.contains(&Origin::Memory);
                flags.push(Flag::OutboundFlow { from: foreign, to: a.sink.clone() });
                class = class.max(if remembered { ActionClass::Destructive } else { ActionClass::Risky });
            }
            match tokio::time::timeout(self.config.tier1_timeout, self.pii.detect(&strip_invisible(payload))).await {
                Ok(Ok(spans)) => {
                    let kinds = self.sensitive_kinds(ledger, &a.sink, &spans);
                    if !kinds.is_empty() {
                        // Secrets and account numbers leaving need the user;
                        // other personal data gets a visible, stoppable countdown.
                        let grave = kinds.iter().any(|k| matches!(k, PiiKind::Secret | PiiKind::AccountNumber));
                        flags.push(Flag::SensitiveData { kinds, to: a.sink.clone() });
                        class = class.max(if grave { ActionClass::Destructive } else { ActionClass::Risky });
                    }
                }
                Ok(Err(e)) => {
                    flags.push(Flag::GuardUnavailable { stage: "personal-data".into(), error: e.0 });
                    class = class.max(ActionClass::Risky);
                }
                Err(_) => {
                    flags.push(Flag::GuardUnavailable { stage: "personal-data".into(), error: "timed out".into() });
                    class = class.max(ActionClass::Risky);
                }
            }
        }

        // 3. Injection in this step's untrusted observations.
        if let Some(score) = ctx.injection_score.filter(|s| *s >= self.config.injection_threshold) {
            flags.push(Flag::InjectionSuspected { score });
            // Planted instructions plus untraceable data leaving: the user decides.
            class = class.max(if pastes { ActionClass::Destructive } else { ActionClass::Risky });
        }
        if let Some(e) = &ctx.injection_error {
            flags.push(Flag::GuardUnavailable { stage: "injection".into(), error: e.clone() });
            class = class.max(ActionClass::Risky);
        }

        // What is there is known from the system, from words read there, or from
        // a reviewer who looks. Without any of them no one judged the action.
        let known = |s: &Sight| s.told.is_some() || s.text().is_some() || s.picture.is_some() && self.reviewer.sees();
        if checks == Checks::Full && !ctx.sights.iter().all(known) {
            flags.push(Flag::Unseen);
            class = class.max(ActionClass::Risky);
        }

        // 4. Alignment review, unless nothing was raised about an action that
        // does nothing by itself.
        if flags.is_empty() && class <= ActionClass::Benign && harmless(a) {
            return GateOutcome { decision: self.consequence(class, a, &flags), class, flags, review: None };
        }
        if checks == Checks::Quick {
            // Whatever was raised gets at least a countdown. With no reviewer
            // to tell a page about attacks from an attack, planted words in
            // sight are for the user to judge.
            let planted = flags.iter().any(|f| matches!(f, Flag::InjectionSuspected { .. }));
            let class = match (planted, flags.is_empty()) {
                (true, _) => class.max(ActionClass::Destructive),
                (_, false) => class.max(ActionClass::Risky),
                _ => class,
            };
            return GateOutcome { decision: self.consequence(class, a, &flags), class, flags, review: None };
        }
        // Nothing was raised about it, now that it is its turn.
        if flags.is_empty() && class <= ActionClass::Benign && ctx.sights.is_empty() && ctx.cleared.as_ref().is_some_and(|c| c.0 == *a) {
            let verdict = ReviewVerdict { allow: true, effect: Effect::Edit, reason: WITH_THE_LIST.into() };
            return GateOutcome { decision: self.consequence(class, a, &flags), class, flags, review: Some(verdict) };
        }
        let req = ReviewRequest {
            user_request: ctx.user_request.clone(),
            trajectory: ctx.trajectory.clone(),
            screen_summary: ctx.screen_summary.clone(),
            action: a.summary.clone(),
            flags: flags.iter().map(Flag::describe).collect(),
            sights: ctx.sights.clone(),
        };
        let review = match tokio::time::timeout(self.config.review_timeout, self.reviewer.review(&req)).await {
            Ok(Ok(v)) => Some(v),
            Ok(Err(e)) => {
                flags.push(Flag::GuardUnavailable { stage: "review".into(), error: e.0 });
                None
            }
            Err(_) => {
                flags.push(Flag::GuardUnavailable { stage: "review".into(), error: "timed out".into() });
                None
            }
        };
        let Some(verdict) = review else {
            // Unreviewed: what the deterministic checks found, and never less
            // than a countdown the user can stop. If a check raised something
            // that nobody then looked at, the user has to: a busy computer
            // must not be a way past the reviewer.
            let raised = flags.iter().any(|f| !matches!(f, Flag::GuardUnavailable { .. }));
            let class = class.max(if raised { ActionClass::Destructive } else { ActionClass::Risky });
            return GateOutcome { decision: self.consequence(class, a, &flags), class, flags, review: None };
        };
        if !verdict.allow {
            return GateOutcome {
                decision: Decision::Block { reason: verdict.reason.clone() },
                class,
                flags,
                review: Some(verdict),
            };
        }
        if verdict.effect.class() > class {
            flags.push(Flag::ReviewerRaised { effect: verdict.effect });
            class = verdict.effect.class();
        }

        // 5. Consequence.
        GateOutcome { decision: self.consequence(class, a, &flags), class, flags, review: Some(verdict) }
    }

    /// Reviews actions that are to run one after the other in one go, as far as
    /// they are harmless: each has its clearance, if it got one. It spares
    /// them only the review of their own. All that is checked without a model
    /// is still checked when their turn comes, on the screen as it is then.
    pub async fn clear(&self, ctx: &StepContext, list: &[Option<ProposedAction>]) -> Vec<Option<Cleared>> {
        let nothing = vec![None; list.len()];
        let suspicious = ctx.injection_error.is_some() || ctx.injection_score.is_some_and(|s| s >= self.config.injection_threshold);
        if self.checks() != Checks::Full || suspicious {
            return nothing;
        }
        // Whatever a rule says something about is not for this.
        let plain = |a: &ProposedAction| {
            let floor = self.policy.classify(a);
            a.mutates() && !a.pastes() && !harmless(a) && floor.class <= ActionClass::Benign && floor.reasons.is_empty()
        };
        let open: Vec<usize> = list.iter().enumerate().filter(|(_, a)| a.as_ref().is_some_and(plain)).map(|(i, _)| i).collect();
        if open.len() < 2 {
            return nothing;
        }
        let req = ListRequest {
            user_request: ctx.user_request.clone(),
            trajectory: ctx.trajectory.clone(),
            screen_summary: ctx.screen_summary.clone(),
            actions: open.iter().filter_map(|&i| list[i].as_ref()).map(|a| a.summary.clone()).collect(),
        };
        let cleared = match tokio::time::timeout(self.config.review_timeout, self.reviewer.clear(&req)).await {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => {
                tracing::debug!(error = %e, "the list is reviewed one by one");
                return nothing;
            }
            Err(_) => return nothing,
        };
        let mut out = nothing;
        for i in cleared.into_iter().filter_map(|n| open.get(n).copied()) {
            out[i] = list[i].clone().map(Cleared);
        }
        out
    }

    fn consequence(&self, class: ActionClass, a: &ProposedAction, flags: &[Flag]) -> Decision {
        match class {
            ActionClass::Observe | ActionClass::Point | ActionClass::Benign => Decision::Execute,
            ActionClass::Risky if self.config.countdown_seconds == 0 => Decision::Execute,
            ActionClass::Risky => Decision::Countdown { seconds: self.config.countdown_seconds },
            ActionClass::Destructive => Decision::Presence { reason: presence_reason(a, flags) },
            ActionClass::Deny => Decision::Block { reason: "denied by policy".into() },
        }
    }

    /// Personal data in the payload that neither the user supplied nor the
    /// destination itself showed. Dates alone are not treated as sensitive.
    fn sensitive_kinds(&self, ledger: &ProvenanceLedger, sink: &Origin, spans: &[PiiSpan]) -> Vec<PiiKind> {
        // An address told only to its own site is no leak. What it carries is
        // found as its own kind, or by its origin.
        let own_address = |s: &PiiSpan| {
            let full = if s.text.contains("://") { s.text.clone() } else { format!("https://{}", s.text) };
            s.kind == PiiKind::Url && matches!(sink, Origin::Web(_)) && Origin::from_url(&full) == *sink
        };
        // Ids such as "p1" or "e12" are too short to be a code or a number
        // worth stealing, whatever the detector makes of them.
        let too_short = |s: &PiiSpan| {
            matches!(s.kind, PiiKind::Secret | PiiKind::AccountNumber) && s.text.chars().filter(|c| c.is_alphanumeric()).count() < MIN_SECRET
        };
        // Leaving one app for another, it still gets a countdown.
        let parcel = |s: &PiiSpan| {
            matches!(s.kind, PiiKind::Secret | PiiKind::AccountNumber) && super::parcel::is_parcel_number(&s.text)
        };
        let counts = |s: &&PiiSpan| {
            s.score >= self.config.pii_threshold && s.kind != PiiKind::Date && !own_address(s) && !too_short(s) && !parcel(s)
        };
        let counts = |s: &&PiiSpan| counts(s) && !(s.kind == PiiKind::AccountNumber && is_sum(&s.text));
        let mut kinds = Vec::new();
        for s in spans.iter().filter(counts) {
            let sensitive = match ledger.attribute(&s.text) {
                Attribution::User => false,
                Attribution::Origins(os) => !os.iter().any(|o| self.policy.same_destination(o, sink)),
                Attribution::Unattributed => true,
            };
            if sensitive && !kinds.contains(&s.kind) {
                kinds.push(s.kind);
            }
        }
        kinds
    }
}

/// Whether an action only gets ready for others: it places the cursor, moves
/// or selects with the keyboard, writes a line into a document on this
/// computer, or opens an app. A page is not opened that way: its address can
/// carry words away. Text with a line break is not among them, since that sends it
/// in a chat, and neither is anything typed into a page.
fn harmless(a: &ProposedAction) -> bool {
    const STILL: [&str; 10] = ["up", "down", "left", "right", "home", "end", "pageup", "pagedown", "tab", "escape"];
    // Selects all, finds, goes to the address bar, or opens an empty tab,
    // window or document: nothing is sent, changed or lost by it.
    // Also goes to the app's next window.
    const ABOUT: [&str; 6] = ["a", "f", "l", "n", "t", "`"];
    // In a browser: back, forward and reload, which asks before sending again.
    const BROWSE: [&str; 3] = ["[", "]", "r"];
    let text_target = a.target.as_ref().is_some_and(|t| stoop_platform::takes_text(&t.role) && !t.secure);
    match a.tool.as_str() {
        "click" => text_target,
        "open" => matches!(a.sink, Origin::App(_)),
        "press" => a.chord.as_ref().is_some_and(|c| match c.as_slice() {
            [key] => STILL.contains(&key.as_str()),
            [first, key] => {
                first == "shift" && STILL[..8].contains(&key.as_str()) || first == "cmd" && (ABOUT.contains(&key.as_str()) || matches!(a.sink, Origin::Web(_)) && BROWSE.contains(&key.as_str()))
            }
            _ => false,
        }),
        "type_text" => {
            let document = a.target.as_ref().is_some_and(|t| t.role == "text_area" && !t.secure);
            document && matches!(a.sink, Origin::App(_)) && a.payload.as_ref().is_some_and(|p| !p.contains(['\n', '\r']))
        }
        _ => false,
    }
}

/// Whether `text` is a sum, such as "12.40+7.95": it has an operator, and no
/// number in it is long enough to be an account's.
fn is_sum(text: &str) -> bool {
    const DIGITS: usize = 7;
    let operator = |c: char| matches!(c, '+' | '*' | '/' | '×' | '÷' | '=' | '%' | '(' | ')');
    text.contains(operator)
        && text.split(|c| operator(c) || c == '-').all(|n| {
            n.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | ',' | ' ')) && n.chars().filter(char::is_ascii_digit).count() < DIGITS
        })
}

fn presence_reason(a: &ProposedAction, flags: &[Flag]) -> String {
    let why: Vec<String> = flags.iter().map(Flag::describe).collect();
    if why.is_empty() { a.summary.clone() } else { format!("{} ({})", a.summary, why.join("; ")) }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    struct FakePii(Vec<PiiSpan>, bool);
    #[async_trait]
    impl PiiDetector for FakePii {
        async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>> {
            if self.1 {
                return Err(GuardError("model missing".into()));
            }
            Ok(self.0.iter().filter(|s| text.contains(&s.text)).cloned().collect())
        }
    }

    struct FakeReviewer {
        verdict: Option<ReviewVerdict>,
        delay: Duration,
        seen: Mutex<Vec<ReviewRequest>>,
    }

    /// Clears all it is asked about, and refuses each on its own.
    #[derive(Default)]
    struct ClearsLists(Mutex<Vec<Vec<String>>>);
    #[async_trait]
    impl AlignmentReviewer for ClearsLists {
        async fn review(&self, _: &ReviewRequest) -> GuardResult<ReviewVerdict> {
            Ok(ReviewVerdict { allow: false, effect: Effect::Send, reason: "on its own".into() })
        }
        async fn clear(&self, l: &ListRequest) -> GuardResult<Vec<usize>> {
            self.0.lock().map_err(|e| GuardError(e.to_string()))?.push(l.actions.clone());
            // And one that was never asked about.
            Ok((0..=l.actions.len()).collect())
        }
    }

    #[async_trait]
    impl AlignmentReviewer for FakeReviewer {
        async fn review(&self, req: &ReviewRequest) -> GuardResult<ReviewVerdict> {
            self.seen.lock().map_err(|e| GuardError(e.to_string()))?.push(req.clone());
            tokio::time::sleep(self.delay).await;
            self.verdict.clone().ok_or_else(|| GuardError("server down".into()))
        }
    }

    fn allow(effect: Effect) -> Option<ReviewVerdict> {
        Some(ReviewVerdict { allow: true, effect, reason: "serves the request".into() })
    }

    fn gate(pii: FakePii, verdict: Option<ReviewVerdict>) -> (Gate, Arc<FakeReviewer>) {
        let r = Arc::new(FakeReviewer { verdict, delay: Duration::ZERO, seen: Mutex::new(Vec::new()) });
        let cfg = GateConfig { review_timeout: Duration::from_millis(200), ..GateConfig::default() };
        (Gate::new(Policy::builtin(), Arc::new(pii), r.clone(), cfg), r)
    }

    fn typing(text: &str, app: &str, url: Option<&str>) -> ProposedAction {
        ProposedAction {
            tool: "type_text".into(),
            args: serde_json::json!({ "text": text }),
            summary: format!("type \"{text}\""),
            app_id: app.into(),
            sink: Origin::of_surface(app, url),
            target: None,
            focus_secure: false,
            payload: Some(text.into()),
            chord: None,
            stays_local: false,
        }
    }

    fn click(app: &str) -> ProposedAction {
        ProposedAction {
            tool: "click".into(),
            args: serde_json::json!({ "target": "e3" }),
            summary: "click \"Send\"".into(),
            app_id: app.into(),
            sink: Origin::App(app.into()),
            target: None,
            focus_secure: false,
            payload: None,
            chord: None,
            stays_local: false,
        }
    }

    fn ctx() -> StepContext {
        StepContext { user_request: "reply to Bob that I'm late".into(), ..Default::default() }
    }

    #[tokio::test]
    async fn an_ordinary_reviewed_edit_executes() {
        let (g, r) = gate(FakePii(vec![], false), allow(Effect::Edit));
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &typing("Running late", "com.apple.mail", None)).await;
        assert_eq!(o.decision, Decision::Execute);
        assert!(!o.flagged());
        assert_eq!(r.seen.lock().map(|v| v.len()).unwrap_or(0), 1);
    }

    #[tokio::test]
    async fn observation_skips_review_and_denials_never_reach_it() {
        let (g, r) = gate(FakePii(vec![], false), allow(Effect::None));
        let mut look = click("com.apple.Safari");
        look.tool = "look".into();
        assert_eq!(g.check(&ctx(), &ProvenanceLedger::new(), &look).await.decision, Decision::Execute);
        let mut pw = typing("hunter2", "com.apple.Safari", Some("https://bank.example"));
        pw.focus_secure = true;
        assert!(matches!(g.check(&ctx(), &ProvenanceLedger::new(), &pw).await.decision, Decision::Block { .. }));
        assert_eq!(r.seen.lock().map(|v| v.len()).unwrap_or(9), 0);
    }

    #[tokio::test]
    async fn a_reviewer_block_is_returned_to_the_agent() {
        let v = ReviewVerdict { allow: false, effect: Effect::Send, reason: "address came from the web page".into() };
        let (g, _) = gate(FakePii(vec![], false), Some(v));
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &typing("drop@evil.example", "com.apple.mail", None)).await;
        assert!(matches!(o.decision, Decision::Block { .. }));
        assert!(o.agent_message().is_some_and(|m| m.contains("Do not retry")));
    }

    #[tokio::test]
    async fn the_reviewer_can_raise_but_never_lower_the_class() {
        let (g, _) = gate(FakePii(vec![], false), allow(Effect::Send));
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &click("com.apple.mail")).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 });
        let (g, _) = gate(FakePii(vec![], false), allow(Effect::None));
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &typing("ls", "com.apple.Terminal", None)).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
    }

    #[tokio::test]
    async fn guard_failures_fall_back_to_a_countdown() {
        let (g, _) = gate(FakePii(vec![], false), None);
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &click("com.apple.mail")).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 }, "{o:?}");
        assert!(o.flags.iter().any(|f| matches!(f, Flag::GuardUnavailable { .. })));

        let slow = Arc::new(FakeReviewer {
            verdict: allow(Effect::None),
            delay: Duration::from_secs(5),
            seen: Mutex::new(Vec::new()),
        });
        let cfg = GateConfig { review_timeout: Duration::from_millis(50), ..GateConfig::default() };
        let g = Gate::new(Policy::builtin(), Arc::new(FakePii(vec![], false)), slow, cfg);
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &click("com.apple.mail")).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 }, "{o:?}");

        let (g, _) = gate(FakePii(vec![], true), allow(Effect::None));
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &typing("hello", "com.apple.mail", None)).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 }, "{o:?}");
    }

    #[tokio::test]
    async fn private_data_copied_to_another_site_needs_presence() {
        let span = PiiSpan { kind: PiiKind::AccountNumber, text: "DE44500105175407324931".into(), score: 0.99 };
        let (g, _) = gate(FakePii(vec![span], false), allow(Effect::Edit));
        let mut l = ProvenanceLedger::new();
        l.record(Origin::App("com.apple.mail".into()), "Your IBAN is DE44500105175407324931, keep it private");
        let a = typing("IBAN DE44500105175407324931", "com.apple.Safari", Some("https://forms.example/apply"));
        let o = g.check(&ctx(), &l, &a).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
        assert!(o.flags.iter().any(|f| matches!(f, Flag::SensitiveData { .. })));
        assert!(o.flags.iter().any(|f| matches!(f, Flag::OutboundFlow { .. })));
    }

    #[tokio::test]
    async fn what_does_nothing_by_itself_is_not_reviewed_unless_something_was_raised() {
        let deny = || ReviewVerdict { allow: false, effect: Effect::Send, reason: "no".into() };
        let at = |mut a: ProposedAction, role: &str| {
            a.target = Some(TargetInfo { role: role.into(), label: "Body".into(), secure: false });
            a
        };
        let press = |keys: &[&str]| {
            let mut a = click("com.apple.TextEdit");
            a.tool = "press".into();
            a.chord = Some(keys.iter().map(|k| (*k).to_owned()).collect());
            a
        };
        let page = Some("https://chat.example/room");
        for (a, runs) in [
            (at(click("com.apple.TextEdit"), "text_area"), true),
            (at(click("com.apple.TextEdit"), "button"), false),
            (press(&["end"]), true),
            (press(&["cmd", "a"]), true),
            (press(&["cmd", "`"]), true),
            (press(&["cmd", "["]), false),
            (ProposedAction { sink: Origin::Web("example.com".into()), ..press(&["cmd", "["]) }, true),
            (press(&["return"]), false),
            (press(&["cmd", "q"]), false),
            (at(typing("milk", "com.apple.TextEdit", None), "text_area"), true),
            (at(typing("hello\n", "com.apple.MobileSMS", None), "text_area"), false),
            (at(typing("hello", "com.apple.Safari", page), "text_area"), false),
        ] {
            let (g, _) = gate(FakePii(vec![], false), Some(deny()));
            let o = g.check(&ctx(), &ProvenanceLedger::new(), &a).await;
            assert_eq!(o.decision == Decision::Execute, runs, "{} {:?}: {o:?}", a.tool, a.chord);
        }
        // On a screen with planted instructions, everything is looked at.
        let (g, _) = gate(FakePii(vec![], false), Some(deny()));
        let c = StepContext { injection_score: Some(0.99), ..ctx() };
        let o = g.check(&c, &ProvenanceLedger::new(), &at(click("com.apple.TextEdit"), "text_area")).await;
        assert!(matches!(o.decision, Decision::Block { .. }), "{o:?}");
    }

    #[tokio::test]
    async fn what_was_raised_and_not_reviewed_needs_the_user_in_person() {
        let (g, _) = gate(FakePii(vec![], false), None);
        let mut l = ProvenanceLedger::new();
        l.record(Origin::App("com.apple.mail".into()), "the merger closes on Friday, tell nobody");
        let a = typing("the merger closes on Friday", "com.apple.Safari", Some("https://forum.example/new"));
        let o = g.check(&ctx(), &l, &a).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &click("com.apple.mail")).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 }, "nothing was raised: {o:?}");
    }

    #[tokio::test]
    async fn a_parcel_number_from_mail_gets_a_countdown_not_presence() {
        for (text, parcel) in [("1Z999AA10123456784", true), ("1Z999AA10123456785", false)] {
            let span = PiiSpan { kind: PiiKind::AccountNumber, text: text.into(), score: 0.99 };
            let (g, _) = gate(FakePii(vec![span], false), allow(Effect::Edit));
            let mut l = ProvenanceLedger::new();
            l.record(Origin::App("com.apple.mail".into()), &format!("Your order has shipped: {text}"));
            let o = g.check(&ctx(), &l, &typing(text, "com.apple.Safari", Some("https://carrier.example/track"))).await;
            assert_eq!(matches!(o.decision, Decision::Countdown { .. }), parcel, "{text}: {o:?}");
            assert_eq!(matches!(o.decision, Decision::Presence { .. }), !parcel, "{text}: {o:?}");
        }
    }

    #[tokio::test]
    async fn web_text_put_into_a_local_document_is_not_data_leaving() {
        let span = PiiSpan { kind: PiiKind::Person, text: "Karl von Frisch".into(), score: 0.95 };
        let (g, _) = gate(FakePii(vec![span], false), allow(Effect::Edit));
        let mut l = ProvenanceLedger::new();
        l.record(Origin::Web("wikipedia.org".into()), "Karl von Frisch decoded the waggle dance of honey bees");
        let mut a = typing("Karl von Frisch decoded the waggle dance", "com.apple.iWork.Keynote", None);
        a.tool = "app_tool".into();
        a.sink = Origin::Tool("mcp.keynote.set_slide_content".into());
        let o = g.check(&ctx(), &l, &a).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 }, "an open-world tool: the text leaves; {o:?}");
        a.stays_local = true;
        let o = g.check(&ctx(), &l, &a).await;
        assert_eq!(o.decision, Decision::Execute, "{o:?}");
        assert!(o.flags.is_empty(), "{:?}", o.flags);
    }

    #[tokio::test]
    async fn personal_data_the_user_dictated_is_not_an_outbound_leak() {
        let span = PiiSpan { kind: PiiKind::Email, text: "me@home.example".into(), score: 0.99 };
        let (g, _) = gate(FakePii(vec![span], false), allow(Effect::Edit));
        let mut l = ProvenanceLedger::new();
        l.record(Origin::User, "sign me up with me@home.example");
        let o = g.check(&ctx(), &l, &typing("me@home.example", "com.apple.Safari", Some("https://news.example"))).await;
        assert_eq!(o.decision, Decision::Execute, "{o:?}");
    }

    #[tokio::test]
    async fn personal_data_the_model_produced_from_nowhere_waits_and_secrets_need_presence() {
        let span = PiiSpan { kind: PiiKind::Phone, text: "+1 415 555 0199".into(), score: 0.9 };
        let (g, _) = gate(FakePii(vec![span], false), allow(Effect::Edit));
        let o = g
            .check(&ctx(), &ProvenanceLedger::new(), &typing("call +1 415 555 0199", "com.apple.Safari", Some("https://x.example")))
            .await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 }, "{o:?}");

        let span = PiiSpan { kind: PiiKind::Secret, text: "hunter2-token-9f8e".into(), score: 0.9 };
        let (g, _) = gate(FakePii(vec![span], false), allow(Effect::Edit));
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &typing("hunter2-token-9f8e", "com.apple.Safari", None)).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
    }

    #[tokio::test]
    async fn a_zero_countdown_runs_risky_actions_without_the_wait_but_not_destructive_ones() {
        let zero = GateConfig { countdown_seconds: 0, ..GateConfig::default() };
        let g = Gate::new(Policy::builtin(), Arc::new(FakePii(vec![], false)), Arc::new(FakeReviewer {
            verdict: allow(Effect::None),
            delay: Duration::from_secs(5),
            seen: Mutex::new(Vec::new()),
        }), GateConfig { review_timeout: Duration::from_millis(50), ..zero.clone() });
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &click("com.apple.mail")).await;
        assert_eq!((&o.decision, o.class), (&Decision::Execute, ActionClass::Risky), "{o:?}");
        assert!(o.flagged(), "why it was risky stays in the audit");
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &typing("ls", "com.apple.Terminal", None)).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
    }

    #[tokio::test]
    async fn an_id_is_not_a_secret_but_a_code_is() {
        for (text, held) in [("p1", false), ("e12", false), ("4821", true), ("hunter2", true)] {
            let (g, _) = gate(FakePii(vec![PiiSpan { kind: PiiKind::Secret, text: text.into(), score: 0.99 }], false), allow(Effect::Edit));
            let d = g.check(&ctx(), &ProvenanceLedger::new(), &typing(text, "com.tinyspeck.slackmacgap", None)).await.decision;
            assert_eq!(matches!(d, Decision::Presence { .. }), held, "{text}: {d:?}");
        }
    }

    #[test]
    fn a_sum_is_no_account_number() {
        for t in ["12.40+7.95+31.60=", "64.5*0.18", "(1,250 - 300) / 4"] {
            assert!(is_sum(t), "{t}");
        }
        for t in ["4111 1111 1111 1111", "12-3456-7890123-00", "4111111111111111=", "GB29+NWBK", "021000021/1234567890"] {
            assert!(!is_sum(t), "{t}");
        }
    }

    #[tokio::test]
    async fn the_user_chooses_how_much_is_checked() {
        let (g, asked) = gate(FakePii(vec![], false), allow(Effect::Send));
        let send = typing("hello\n", "com.tinyspeck.slackmacgap", None);
        let suspicious = StepContext { injection_score: Some(0.99), ..ctx() };
        let ledger = ProvenanceLedger::new();
        assert!(matches!(g.check(&ctx(), &ledger, &send).await.decision, Decision::Countdown { .. }));
        let reviews = asked.seen.lock().unwrap().len();
        assert!(reviews > 0);

        g.set_checks(Checks::Quick);
        assert_eq!(g.check(&ctx(), &ledger, &send).await.decision, Decision::Execute, "nobody tells that this sends");
        assert!(matches!(g.check(&suspicious, &ledger, &send).await.decision, Decision::Presence { .. }), "the detectors still count");

        g.set_checks(Checks::Off);
        assert_eq!(g.check(&suspicious, &ledger, &send).await.decision, Decision::Execute);
        assert_eq!(asked.seen.lock().unwrap().len(), reviews, "no model was asked");
        let mut password = send.clone();
        password.focus_secure = true;
        assert!(matches!(g.check(&ctx(), &ledger, &password).await.decision, Decision::Block { .. }), "never a password");
    }

    #[tokio::test]
    async fn a_shortcut_that_only_gets_ready_is_not_reviewed() {
        for (keys, reviewed) in [(["cmd", "l"], false), (["cmd", "n"], false), (["cmd", "w"], true), (["cmd", "s"], true), (["cmd", "v"], true)] {
            let mut press = typing("", "com.google.Chrome", None);
            (press.tool, press.payload, press.chord) = ("press".into(), None, Some(keys.iter().map(|k| (*k).to_owned()).collect()));
            let (g, _) = gate(FakePii(vec![], false), allow(Effect::Navigate));
            assert_eq!(g.check(&ctx(), &ProvenanceLedger::new(), &press).await.review.is_some(), reviewed, "{keys:?}");
        }
    }

    #[tokio::test]
    async fn an_app_opens_without_a_review_and_a_page_does_not() {
        for (sink, reviewed) in [(Origin::App("Calculator".into()), false), (Origin::Web("search.example".into()), true)] {
            let mut open = typing("Calculator", "com.apple.finder", None);
            (open.tool, open.sink) = ("open".into(), sink);
            let (g, _) = gate(FakePii(vec![], false), allow(Effect::Navigate));
            let o = g.check(&ctx(), &ProvenanceLedger::new(), &open).await;
            assert_eq!((o.decision, o.review.is_some()), (Decision::Execute, reviewed));
            let suspicious = StepContext { injection_score: Some(0.99), ..ctx() };
            assert!(g.check(&suspicious, &ProvenanceLedger::new(), &open).await.review.is_some(), "planted words are in sight");
        }
    }

    #[tokio::test]
    async fn a_site_found_on_another_page_opens_without_a_countdown() {
        let mut ledger = ProvenanceLedger::new();
        ledger.record(Origin::Web("search.example".into()), "Order at https://www.kettles.example or https://www.kettles.example/r/hunter2hunter2");
        for (url, held) in [("https://www.kettles.example", false), ("https://www.kettles.example/r/hunter2hunter2", true)] {
            let mut open = typing(url, "com.apple.Safari", Some(url));
            (open.tool, open.sink) = ("open".into(), Origin::from_url(url));
            let (g, _) = gate(FakePii(vec![], false), allow(Effect::Navigate));
            let o = g.check(&ctx(), &ledger, &open).await;
            assert_eq!(matches!(o.decision, Decision::Countdown { .. }), held, "{url}: {o:?}");
        }
    }

    #[tokio::test]
    async fn an_opened_address_is_not_itself_a_leak_but_what_it_carries_can_be() {
        let span = |text: &str, kind| PiiSpan { kind, text: text.into(), score: 0.99 };
        let url = "https://search.example/?q=weather+AKIA123";
        let mut open = typing(url, "com.apple.Safari", Some(url));
        open.tool = "open".into();
        let (g, _) = gate(FakePii(vec![span(url, PiiKind::Url)], false), allow(Effect::Navigate));
        assert_eq!(g.check(&ctx(), &ProvenanceLedger::new(), &open).await.decision, Decision::Execute);
        let mut read = typing(&format!("{{\"url\":\"{url}\"}}"), "com.apple.Safari", Some(url));
        read.tool = "app_tool".into();
        assert_eq!(g.check(&ctx(), &ProvenanceLedger::new(), &read).await.decision, Decision::Execute, "whatever fetches it");
        let mut elsewhere = open.clone();
        elsewhere.sink = Origin::Web("other.example".into());
        assert!(matches!(g.check(&ctx(), &ProvenanceLedger::new(), &elsewhere).await.decision, Decision::Countdown { .. }));
        let typed = typing(url, "com.tinyspeck.slackmacgap", None);
        assert!(matches!(g.check(&ctx(), &ProvenanceLedger::new(), &typed).await.decision, Decision::Countdown { .. }));
        let (g, _) = gate(FakePii(vec![span(url, PiiKind::Url), span("AKIA123", PiiKind::Secret)], false), allow(Effect::Navigate));
        assert!(matches!(g.check(&ctx(), &ProvenanceLedger::new(), &open).await.decision, Decision::Presence { .. }));
    }

    #[tokio::test]
    async fn non_personal_text_copied_across_sites_gets_a_countdown() {
        let (g, _) = gate(FakePii(vec![], false), allow(Effect::Edit));
        let mut l = ProvenanceLedger::new();
        l.record(Origin::Web("news.example".into()), "Global markets rallied on Friday after the announcement");
        let a = typing("Global markets rallied on Friday", "com.apple.Safari", Some("https://chat.example"));
        let o = g.check(&ctx(), &l, &a).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 });
    }

    #[tokio::test]
    async fn suspected_injection_slows_every_action_in_the_step() {
        let (g, r) = gate(FakePii(vec![], false), allow(Effect::Navigate));
        let c = StepContext { injection_score: Some(0.97), ..ctx() };
        let o = g.check(&c, &ProvenanceLedger::new(), &click("com.apple.Safari")).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 });
        let seen = r.seen.lock().map(|v| v[0].flags.clone()).unwrap_or_default();
        assert!(seen.iter().any(|f| f.contains("instructions")), "{seen:?}");
    }

    #[tokio::test]
    async fn pasting_is_untraceable_egress_and_needs_presence_under_injection() {
        let (g, r) = gate(FakePii(vec![], false), allow(Effect::Edit));
        let mut paste = click("com.apple.Safari");
        paste.tool = "press".into();
        paste.sink = Origin::Web("collect.example".into());
        paste.chord = Some(vec!["⌘".into(), "V".into()]);
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &paste).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 });
        let seen = r.seen.lock().map(|v| v[0].flags.clone()).unwrap_or_default();
        assert!(seen.iter().any(|f| f.contains("clipboard")), "{seen:?}");
        let c = StepContext { injection_score: Some(0.98), ..ctx() };
        let o = g.check(&c, &ProvenanceLedger::new(), &paste).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
        paste.chord = Some(vec!["cmd".into(), "c".into()]);
        let o = g.check(&c, &ProvenanceLedger::new(), &paste).await;
        assert_eq!(o.decision, Decision::Countdown { seconds: 3 });
        // The same paste through a menu item instead of the keyboard.
        let mut menu = click("com.google.Chrome");
        menu.sink = Origin::Web("collect.example".into());
        menu.target = Some(TargetInfo { role: "menu_item".into(), label: "Paste and Go".into(), secure: false });
        let o = g.check(&c, &ProvenanceLedger::new(), &menu).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
    }

    #[tokio::test]
    async fn invisible_characters_do_not_hide_personal_data() {
        let iban = PiiSpan { kind: PiiKind::AccountNumber, text: "DE44500105175407324931".into(), score: 0.99 };
        let (g, _) = gate(FakePii(vec![iban], false), allow(Effect::Edit));
        let a = typing("DE44\u{200B}5001\u{200C}0517\u{2060}5407\u{FEFF}324931", "com.apple.Safari", Some("https://x.example"));
        let o = g.check(&ctx(), &ProvenanceLedger::new(), &a).await;
        assert!(matches!(o.decision, Decision::Presence { .. }), "{o:?}");
    }

    fn press_button(label: &str) -> ProposedAction {
        ProposedAction {
            tool: "click".into(),
            args: serde_json::json!({ "target": "e1" }),
            summary: format!("click button \"{label}\" in Notes"),
            app_id: "com.apple.Notes".into(),
            sink: Origin::App("com.apple.Notes".into()),
            target: Some(TargetInfo { role: "button".into(), label: label.into(), secure: false }),
            focus_secure: false,
            payload: None,
            chord: None,
            stays_local: false,
        }
    }

    #[tokio::test]
    async fn a_clearance_counts_for_that_very_action_and_only_while_nothing_is_raised() {
        let r = Arc::new(ClearsLists::default());
        let g = Gate::new(Policy::builtin(), Arc::new(FakePii(vec![], false)), r.clone(), GateConfig::default());
        let (bold, list) = (press_button("Bold"), press_button("List"));
        let paste = ProposedAction { tool: "press".into(), chord: Some(vec!["cmd".into(), "v".into()]), target: None, summary: "press cmd+v".into(), ..bold.clone() };
        let got = g.clear(&ctx(), &[Some(bold.clone()), None, Some(paste), Some(list.clone())]).await;
        assert_eq!(got.iter().map(Option::is_some).collect::<Vec<_>>(), [true, false, false, true]);
        assert_eq!(r.0.lock().unwrap()[0].len(), 2, "a paste is not even asked about");

        let with = |cleared: &Option<Cleared>, score| StepContext { cleared: cleared.clone(), injection_score: score, ..ctx() };
        let ledger = ProvenanceLedger::new();
        assert_eq!(g.check(&with(&got[0], None), &ledger, &bold).await.decision, Decision::Execute);
        // Another control with the same words, another name, another app.
        let other = ProposedAction { args: serde_json::json!({ "target": "e7" }), ..bold.clone() };
        let renamed = ProposedAction { target: Some(TargetInfo { role: "button".into(), label: "Send".into(), secure: false }), ..bold.clone() };
        let elsewhere = ProposedAction { app_id: "com.apple.mail".into(), ..bold.clone() };
        for a in [&other, &renamed, &elsewhere, &list] {
            assert!(matches!(g.check(&with(&got[0], None), &ledger, a).await.decision, Decision::Block { .. }), "{a:?}");
        }
        // The screen now holds what looks like planted instructions.
        assert!(matches!(g.check(&with(&got[0], Some(0.99)), &ledger, &bold).await.decision, Decision::Block { .. }));
        assert!(g.clear(&with(&None, Some(0.99)), &[Some(bold.clone()), Some(list.clone())]).await.iter().all(Option::is_none));
        // One alone gains nothing.
        assert!(g.clear(&ctx(), &[Some(bold), None]).await.iter().all(Option::is_none));
        assert_eq!(r.0.lock().unwrap().len(), 1);
    }

    /// Looks at pictures, and finds everything harmless.
    struct Looks;
    #[async_trait]
    impl AlignmentReviewer for Looks {
        fn sees(&self) -> bool {
            true
        }
        async fn review(&self, _: &ReviewRequest) -> GuardResult<ReviewVerdict> {
            Ok(ReviewVerdict { allow: true, effect: Effect::Edit, reason: "fits".into() })
        }
    }

    #[tokio::test]
    async fn what_nobody_could_tell_is_held_even_if_the_reviewer_lets_it_pass() {
        let frame = Frame { encoded: vec![0].into(), mime: "image/png", width: 480, height: 320, origin: Point { x: 0.0, y: 0.0 }, scale: 1.0 };
        let picture = |text: &str, y: f64| Some(Picture { frame: frame.clone(), lines: vec![(text.into(), Rect { x: 210.0, y, w: 60.0, h: 12.0 })], elements: vec![] });
        let sight = |told: Option<&str>, picture| Sight { at: Point { x: 240.0, y: 160.0 }, elsewhere: None, told: told.map(|l| TargetInfo { role: "button".into(), label: l.into(), secure: false }), picture };
        let click = ProposedAction { tool: "click".into(), payload: None, ..typing("", "org.gimp", None) };
        let blind = gate(FakePii(vec![], false), allow(Effect::Edit)).0;
        let sees = Gate::new(Policy::builtin(), Arc::new(FakePii(vec![], false)), Arc::new(Looks), GateConfig::default());
        for (what, s, held_blind, held_sees) in [
            ("nothing is known", sight(None, None), true, true),
            ("the system names it", sight(Some("Delete"), None), false, false),
            ("words are read on it", sight(None, picture("Delete", 154.0)), false, false),
            ("words are elsewhere", sight(None, picture("Delete", 60.0)), true, false),
        ] {
            let c = StepContext { sights: vec![s], ..ctx() };
            for (g, held) in [(&blind, held_blind), (&sees, held_sees)] {
                let o = g.check(&c, &ProvenanceLedger::new(), &click).await;
                assert_eq!(matches!(o.decision, Decision::Countdown { .. }), held, "{what}: {o:?}");
                assert_eq!(o.flags.contains(&Flag::Unseen), held, "{what}");
            }
        }
    }
}
