//! Eyes and hands for a model whose loop runs somewhere else, such as an
//! agent that speaks MCP.
//!
//! Every action goes the way [`Agent`]'s own do: resolved against the screen
//! it was planned on, judged by the gate, held or approved where needed, and
//! never while the user has the mouse. What is different is who asks: here a
//! call comes in, runs, and its result says what the screen shows after it,
//! which saves the caller a look.

use std::collections::HashMap;
use std::sync::Arc;

use futures::{FutureExt, StreamExt};
use tokio_util::sync::CancellationToken;
use stoop_platform::{AppInfo, AppWindow, CaptureTarget, Dialog, Element, Frame, NoScreen, Platform, PlatformError, Rect, UserInputActivity};

use super::names;
use super::observe::SeenScreen;
use super::tools::{self, ToolSet};
use super::offscreen::OffScreen;
use super::{Agent, AgentUi, Observation, Outcome, StepResult, TaskState, UNTRUSTED_NOTE, general_tools, is_browser, is_screen_action, needs_screen, tool_apps};
use crate::model::{ToolCall, ToolSpec};
use crate::safety::{Cleared, Origin, ProvenanceLedger, StepContext};

/// Tools of the loop itself; whoever runs the loop has its own.
const LOOPS_OWN: [&str; 5] = ["plan", "ask", "done", "recall", "app_action"];
const SECURE_INPUT: &str = "A password prompt is open, so the screen is not looked at or touched. Tell the user, and wait for them.";

/// How often, and how long apart, a page that has not changed is looked at.
const PAGE_LOOKS: usize = 4;
/// How long a thing or words that are asked for may take to come.
const NAME_WAIT: std::time::Duration = std::time::Duration::from_secs(4);
const WORDS_WAIT: std::time::Duration = std::time::Duration::from_secs(10);
const PAGE_WAIT: std::time::Duration = std::time::Duration::from_millis(250);
/// Words that are still to come show as something that moves: a page that
/// fills, a bar, a wheel. Where nothing did for this long, they are not coming.
const STILL_WAIT: std::time::Duration = std::time::Duration::from_millis(if cfg!(test) { 600 } else { 4000 });
/// How often, and how long apart, it is checked whether an action that shows
/// nothing brings up a panel.
const PANEL_LOOKS: usize = 8;
/// How soon it is looked whether a step shows already.
const SOON: std::time::Duration = std::time::Duration::from_millis(80);
const PANEL_WAIT: std::time::Duration = std::time::Duration::from_millis(50);
/// Longest side of a picture that is read here: all there is of most screens.
const READ_SIDE: u32 = 3456;
const READ_WAIT: std::time::Duration = std::time::Duration::from_secs(4);
/// The user waits for the picture they gave, and macOS may first have to get
/// ready to read.
const GIVEN_WAIT: std::time::Duration = std::time::Duration::from_secs(60);
/// Shows messages as they come, of whichever app.
pub(super) const NOTIFICATIONS: &str = "com.apple.notificationcenterui";

/// How a call went, as far as can be told.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Went {
    #[default]
    Well,
    /// It was not let run, or could not be as it was put.
    NotRun,
    /// It ran, and nothing came of it that shows.
    Unseen,
    Badly,
}

/// What a call led to.
#[derive(Debug, Clone, PartialEq)]
pub struct Acted {
    /// For the model.
    pub text: String,
    /// The task must end here, for this reason: the user stopped it or took
    /// over.
    pub ended: Option<Outcome>,
    pub went: Went,
    /// Something is over the windows now that was not before, and only a
    /// picture shows what is in it.
    pub came_over: bool,
    /// What it changed on the screen, in a few words.
    change: Option<String>,
}

const SCREEN: [&str; 2] = ["\n\nThe screen now:\n", " It shows, with new ids:\n"];

/// What the text of an [`Acted`] says, and the outline of the screen in it.
pub fn says_and_shows(text: &str) -> (&str, Option<&str>) {
    let at = SCREEN.iter().filter_map(|m| text.find(m).map(|i| (i, i + m.len()))).min();
    match at {
        Some((end, start)) => (&text[..end], Some(text[start..].trim_end_matches(UNTRUSTED_NOTE))),
        None => (text, None),
    }
}

impl Acted {
    fn new(text: String, ended: Option<Outcome>, went: Went) -> Self {
        Self { text, ended, went, came_over: false, change: None }
    }
}

/// All there is on a display, but for what is private.
#[derive(Debug)]
pub struct WholeScreen {
    /// As large as the screen, to be read here.
    pub frame: Frame,
    /// What is written in it, and where on the screen.
    pub lines: Vec<(String, Rect)>,
}

pub struct Hands {
    agent: Agent,
    set: ToolSet,
    specs: Vec<ToolSpec>,
    native: HashMap<String, String>,
    takeover: futures::stream::BoxStream<'static, UserInputActivity>,
    state: TaskState,
    ledger: ProvenanceLedger,
    /// What of it others know, for hands that work beside others.
    shared: u64,
    request: String,
    trajectory: Vec<String>,
    /// Tool output not yet screened for injection.
    tool_text: Vec<String>,
    blocks: usize,
    obs: Option<Observation>,
    screened: (Option<f32>, Option<String>),
    withheld: Option<Withheld>,
    private: Option<PrivateApp>,
    /// What the next call was cleared for with the list it is in.
    cleared: Option<Cleared>,
    /// Another step follows, planned on what is seen already.
    goes_on: bool,
}

/// Where a list of steps was reviewed. Anywhere else, or with something new
/// in the way, the same button can mean another thing.
#[derive(PartialEq)]
struct Place {
    window: String,
    page: Option<String>,
    dialogs: Vec<Dialog>,
    over: Vec<u64>,
}

impl Place {
    fn of(obs: &Observation) -> Self {
        Self {
            window: obs.front_window(),
            page: obs.document_url().map(str::to_owned),
            dialogs: obs.dialogs.clone(),
            over: obs.over.iter().map(|w| w.id).collect(),
        }
    }
}

/// Whether what is on this screen is not to be shown to any model.
pub type Withheld = Arc<dyn Fn(&Observation) -> bool + Send + Sync>;
/// Whether the user keeps this app private.
pub type PrivateApp = Arc<dyn Fn(&AppInfo) -> bool + Send + Sync>;

impl std::fmt::Debug for Hands {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hands").field("request", &self.request).finish_non_exhaustive()
    }
}

/// Whether a call goes on to the next part of something long.
fn turns_a_page(call: &ToolCall) -> bool {
    let key = || serde_json::from_str::<serde_json::Value>(&call.arguments).ok().and_then(|a| match a["keys"].as_array()?.as_slice() {
        [one] => Some(one.as_str()?.to_lowercase().replace(['_', ' '], "")),
        _ => None,
    });
    call.name == "scroll" || call.name == "press" && key().is_some_and(|k| matches!(k.as_str(), "pagedown" | "pageup"))
}

impl Hands {
    /// `agent`'s model is not used.
    pub async fn new(agent: Agent) -> Self {
        let (takeover, can_take_over) = match agent.platform.kill_switch().map(|k| k.user_input()) {
            Some(Ok(s)) => (s, true),
            Some(Err(_)) | None => (futures::stream::pending().boxed(), false),
        };
        let actions = agent.app_action_list().await;
        let mut set = agent.tool_set(can_take_over);
        set.results = !actions.is_empty();
        let mut specs: Vec<ToolSpec> = tools::specs(set).into_iter().filter(|s| !LOOPS_OWN.contains(&s.name.as_str())).collect();
        let mut native = HashMap::new();
        for a in &actions {
            let Some(schema) = &a.input_schema else { continue };
            let name = tools::native_name(&a.id);
            if !set.offers(&name) || native.contains_key(&name) {
                continue;
            }
            native.insert(name.clone(), a.id.clone());
            specs.push(ToolSpec { name, description: a.description.clone(), parameters: schema.clone() });
        }
        let state = TaskState {
            actions: actions.iter().map(|a| a.id.clone()).collect(),
            tool_apps: tool_apps(&actions, &native),
            general_tools: general_tools(&actions, &native),
            ..TaskState::default()
        };
        Self {
            agent,
            set,
            specs,
            native,
            takeover,
            state,
            ledger: ProvenanceLedger::new(),
            shared: 0,
            request: String::new(),
            trajectory: Vec::new(),
            tool_text: Vec::new(),
            blocks: 0,
            obs: None,
            screened: (None, None),
            withheld: None,
            private: None,
            cleared: None,
            goes_on: false,
        }
    }

    /// Hands for a job that goes on beside this one, for the same request.
    /// They have every tool that needs no screen, whatever it works on. They
    /// know where all that was read so far came from.
    pub async fn beside(&mut self, platform: Arc<dyn Platform>, ui: Arc<dyn AgentUi>) -> Self {
        let a = &self.agent;
        let agent = Agent {
            platform: Arc::new(OffScreen(platform)),
            model: a.model.clone(),
            gate: a.gate.clone(),
            injection: a.injection.clone(),
            audit: a.audit.clone(),
            memory: a.memory.clone(),
            ui,
            config: a.config.clone(),
        };
        let mut hands = Self::new(agent).await;
        hands.specs.retain(|s| !needs_screen(&s.name));
        (hands.withheld, hands.private) = (self.withheld.clone(), self.private.clone());
        hands.begin(&self.request);
        hands.catch_up(self);
        hands
    }

    /// Judges what a tool just read, before anything acts on it.
    pub async fn screen_read(&mut self) {
        if self.tool_text.is_empty() {
            return;
        }
        let text = std::mem::take(&mut self.tool_text);
        let (score, error) = self.agent.screen_injection(&[&text]).await;
        let worst = [self.screened.0, score].into_iter().flatten().reduce(f32::max);
        self.screened = (worst, error.or(self.screened.1.take()));
    }

    /// Whether a call of `tool` changes nothing and works on no app, so that
    /// any number can run at once.
    pub fn only_reads(&self, tool: &str) -> bool {
        let actions = self.agent.platform.app_actions();
        self.works_on(tool).is_none() && self.native.get(tool).is_some_and(|id| actions.is_some_and(|a| a.read_only(id)))
    }

    /// Takes the place of `main` for one call.
    pub fn stand_in_for(&mut self, main: &Self) {
        self.begin("");
        self.request.clone_from(&main.request);
        self.trajectory.clone_from(&main.trajectory);
        self.ledger = main.ledger.clone();
        self.shared = self.ledger.mark();
        // Its own was passed on, and is judged there.
        self.tool_text.clear();
        self.is_warned_like(main);
    }

    /// What was read by `main` may try to give orders here as well.
    fn is_warned_like(&mut self, main: &Self) {
        self.screened.clone_from(&main.screened);
        self.tool_text.extend(main.tool_text.iter().cloned());
    }

    /// Learns what `main` has read since. For hands beside it.
    pub fn catch_up(&mut self, main: &Self) {
        let mut all = main.ledger.clone();
        let mark = all.mark();
        all.take_in(&self.ledger, self.shared);
        (self.ledger, self.shared) = (all, mark);
        self.is_warned_like(main);
        if self.request != main.request {
            self.request.push_str("\nLater: ");
            self.request.push_str(&main.request);
        }
    }

    /// Takes in what `beside` has read, and this that is told of it.
    pub fn learn(&mut self, beside: &mut Self, told: &str) {
        self.ledger.take_in(&beside.ledger, beside.shared);
        beside.shared = beside.ledger.mark();
        self.blocks += std::mem::take(&mut beside.blocks);
        if let Some(rest) = beside.state.reading.take() {
            self.state.reading = Some(rest);
        }
        self.tool_text.push(told.to_owned());
    }

    #[cfg(test)]
    pub(super) fn source_of(&self, words: &str) -> crate::safety::Attribution {
        self.ledger.attribute(words)
    }

    /// What the user asked for.
    pub fn request(&self) -> &str {
        &self.request
    }

    /// Tells the reviewer nothing of the screens that `w` picks out.
    pub fn withhold(&mut self, w: Withheld) {
        self.withheld = Some(w);
    }

    /// Tells no model the titles of the windows of such apps, nor what their
    /// dialogs say.
    pub fn keep_private(&mut self, p: PrivateApp) {
        self.private = Some(p);
    }

    /// Brings the app a tool of its own works on to the front, to see how it
    /// is there. Nothing if it has no window or is private.
    pub async fn show_app_of(&mut self, tool: &str) {
        let Some(id) = self.works_on(tool).map(str::to_owned) else { return };
        let apps = self.agent.platform.apps();
        if apps.frontmost().is_ok_and(|a| a.id == id) {
            return;
        }
        let window = apps.windows().unwrap_or_default().into_iter().find(|w| w.app.id == id);
        if let Some(w) = window.filter(|w| self.private.as_ref().is_none_or(|p| !p(&w.app)))
            && apps.raise(&w).is_ok()
        {
            self.agent.wait_until_front(w.app.pid).await;
            self.state.scope = Some(w.app);
        }
    }

    /// Asks for the user's approval through `platform` from now on: each
    /// conversation has its own way to. The Mac behind it is the same.
    pub fn ask_through(&mut self, platform: Arc<dyn Platform>) {
        self.agent.platform = platform;
    }

    /// The tools to offer, besides looking.
    pub fn specs(&self) -> &[ToolSpec] {
        &self.specs
    }

    /// The app a tool of its own works on, if it is one of an app's.
    pub fn works_on(&self, tool: &str) -> Option<&str> {
        self.state.tool_apps.iter().find(|(_, names)| names.iter().any(|n| n == tool)).map(|(app, _)| app.as_str())
    }

    /// The user asked for something new. What earlier tasks read stays known
    /// as theirs, so it cannot leave unnoticed in this one.
    pub fn begin(&mut self, request: &str) {
        self.ledger.record(Origin::User, request);
        request.clone_into(&mut self.request);
        self.trajectory.clear();
        self.blocks = 0;
        self.state = TaskState {
            // Said once, it is known; again with each request it only delays.
            pointed_to_tools: std::mem::take(&mut self.state.pointed_to_tools),
            actions: std::mem::take(&mut self.state.actions),
            tool_apps: std::mem::take(&mut self.state.tool_apps),
            general_tools: std::mem::take(&mut self.state.general_tools),
            ..TaskState::default()
        };
    }

    /// The user added to what they asked for.
    pub fn also(&mut self, words: &str) {
        self.ledger.record(Origin::User, words);
        self.request.push_str("\nThen, while it was being done: ");
        self.request.push_str(words);
    }

    /// Why the screen is of no use, and what is.
    fn without_screen(&self, why: NoScreen) -> String {
        let mut tools: Vec<&str> = self.native.keys().map(String::as_str).collect();
        tools.sort_unstable();
        let left = if tools.is_empty() { "No tool works without it.".to_owned() } else { format!("These tools need no screen: {}.", tools.join(", ")) };
        format!("the screen cannot be seen or used now, since {}. {left}", why.why())
    }

    /// The same, before anything is tried; `None` while there is a screen. A
    /// display that only sleeps is lit first.
    pub async fn blind(&mut self) -> Option<String> {
        let platform = self.agent.platform.clone();
        if platform.no_screen() == Some(NoScreen::Asleep) {
            platform.wake_display();
            for _ in 0..10 {
                if platform.no_screen() != Some(NoScreen::Asleep) {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(150)).await;
            }
        }
        platform.no_screen().map(|why| self.without_screen(why))
    }

    /// The screen last looked at.
    pub fn observation(&self) -> Option<&Observation> {
        self.obs.as_ref()
    }

    /// Looks at the screen: what [`Hands::act`] resolves its targets on.
    pub async fn look(&mut self, cancel: &CancellationToken) -> Result<&Observation, PlatformError> {
        if let Some(why) = self.agent.platform.no_screen() {
            self.obs = None;
            return Err(PlatformError::Refused(self.without_screen(why)));
        }
        if self.agent.platform.secure_input_active() {
            return Err(PlatformError::Refused(SECURE_INPUT.into()));
        }
        let note = self.agent.bring_forward(&mut self.state.scope, cancel).await;
        if let Some(n) = note {
            tracing::debug!(note = %n, "looking");
        }
        // What is in the picture has to be checked for personal data first,
        // and only the app in front says all that it shows.
        let pictured = match (&self.private, self.agent.platform.apps().frontmost()) {
            (Some(private), Ok(front)) => {
                let waiting = match self.agent.platform.accessibility() {
                    Some(ax) => ax.dialogs().await.unwrap_or_default(),
                    None => Vec::new(),
                };
                let waiting = waiting.into_iter().filter(|d| !private(&d.app)).map(|d| d.app.pid);
                Some(std::iter::once(front.pid).chain(waiting).collect::<Vec<_>>())
            }
            _ => None,
        };
        let start = std::time::Instant::now();
        let mut obs = self.agent.observe_apps(pictured.as_deref()).await?;
        let seen = start.elapsed().as_millis();
        if let Some(p) = &self.private {
            obs.untold = obs.windows.iter().filter(|w| p(&w.app)).map(|w| w.id).collect();
            obs.dialogs.retain(|d| !p(&d.app));
            obs.unnamed = obs.over.iter().filter(|w| p(&w.app)).map(|w| w.app.pid).collect();
            obs.over.retain(|w| !p(&w.app));
        }
        for _ in 0..4096 {
            if !matches!(self.takeover.next().now_or_never(), Some(Some(_))) {
                break;
            }
        }
        let mut text = obs.screen_text();
        for t in &text {
            self.ledger.record(obs.origin(), t);
        }
        for w in obs.listed() {
            if let Some(t) = &w.title {
                self.ledger.record(Origin::of_surface(&w.app.id, None), t);
            }
        }
        text.extend(obs.window_titles());
        for d in &obs.dialogs {
            self.ledger.record(Origin::App(d.app.id.clone()), &d.text);
            text.push(d.text.clone());
        }
        text.append(&mut self.tool_text);
        self.screened = self.agent.screen_injection(&[&text]).await;
        tracing::debug!(seen, screened = start.elapsed().as_millis() - seen, bytes = text.len(), "a look");
        self.state.seen.push(obs.seen());
        Ok(self.obs.insert(obs))
    }

    /// A picture of everything on the display, whoever it belongs to, for when
    /// the app in front does not explain what is going on. What the user keeps
    /// private is not in it, nor what could be: messages that come in, and web
    /// pages other than the one in front, whose addresses are not known. It
    /// goes with the screen last looked at.
    pub async fn whole_screen(&mut self) -> Result<WholeScreen, PlatformError> {
        let obs = self.obs.as_ref().ok_or(PlatformError::Unsupported("looking"))?;
        let screen = self.agent.platform.screen().ok_or(PlatformError::Unsupported("pictures"))?;
        let front = obs.app().map(|a| a.pid);
        let top = obs.windows.iter().find(|w| Some(w.app.pid) == front).map(|w| w.id);
        let others: Vec<u64> = obs.windows.iter().map(|w| w.id).filter(|id| Some(*id) != top).collect();
        let withheld = self.withheld.as_ref().is_some_and(|w| w(obs));
        let private = self.private.clone();
        let leave_out = move |w: &AppWindow| {
            let in_front = Some(w.app.pid) == front;
            w.app.id == NOTIFICATIONS
                || private.as_ref().is_some_and(|p| p(&w.app))
                || in_front && withheld
                || is_browser(&w.app.id) && (!in_front || others.contains(&w.id))
        };
        let start = std::time::Instant::now();
        let frame = screen.capture_except(CaptureTarget::FrontmostDisplay, READ_SIDE, Arc::new(leave_out)).await?;
        let taken = start.elapsed().as_millis();
        let lines = tokio::time::timeout(READ_WAIT, screen.read_text(&frame)).await.map_err(|_| PlatformError::Unsupported("reading pictures until macOS is ready for it"))??;
        tracing::debug!(taken, read = start.elapsed().as_millis() - taken, lines = lines.len(), "all of the screen");
        for (text, at) in &lines {
            let at = at.center();
            let panel = obs.over.iter().find(|w| w.frame.contains(at));
            let from = match panel.or_else(|| obs.windows.iter().find(|w| w.frame.contains(at))) {
                Some(w) if Some(w.app.pid) == front => obs.origin(),
                Some(w) => Origin::App(w.app.id.clone()),
                None => Origin::Unknown,
            };
            self.ledger.record(from, text);
        }
        self.tool_text.push(lines.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n"));
        Ok(WholeScreen { frame, lines })
    }

    /// The picture last taken, with what is written in it, for a window that
    /// does not say what it shows.
    pub async fn read_picture(&mut self) -> Result<WholeScreen, PlatformError> {
        let obs = self.obs.as_ref().ok_or(PlatformError::Unsupported("looking"))?;
        let screen = self.agent.platform.screen().ok_or(PlatformError::Unsupported("pictures"))?;
        let frame = obs.frame.clone().ok_or(PlatformError::Unsupported("pictures"))?;
        let start = std::time::Instant::now();
        let lines = tokio::time::timeout(READ_WAIT, screen.read_text(&frame)).await.map_err(|_| PlatformError::Unsupported("reading pictures until macOS is ready for it"))??;
        tracing::debug!(ms = start.elapsed().as_millis(), lines = lines.len(), "read the picture");
        let from = obs.origin();
        for (text, _) in &lines {
            self.ledger.record(from.clone(), text);
        }
        self.tool_text.push(lines.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n"));
        Ok(WholeScreen { frame, lines })
    }

    /// Reads a picture the user gave. They chose to show it, but did not write
    /// what is in it: nothing there is an instruction.
    pub async fn read_given(&mut self, frame: Frame) -> Result<WholeScreen, PlatformError> {
        let screen = self.agent.platform.screen().ok_or(PlatformError::Unsupported("reading pictures"))?;
        let lines = tokio::time::timeout(GIVEN_WAIT, screen.read_text(&frame)).await.map_err(|_| PlatformError::Unsupported("reading pictures until macOS is ready for it"))??;
        for (text, _) in &lines {
            self.ledger.record(Origin::File("the picture you gave".into()), text);
        }
        self.tool_text.push(lines.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join("\n"));
        Ok(WholeScreen { frame, lines })
    }

    /// Looks once more. A page that still shows what it did when last looked
    /// at is usually loading, and waiting for it here is far quicker than
    /// being asked again.
    pub async fn look_again(&mut self, cancel: &CancellationToken) -> Result<&Observation, PlatformError> {
        let was = self.obs.as_ref().map(Observation::seen);
        self.look(cancel).await?;
        if let Some(was) = was {
            self.wait_for_page(&was, cancel).await?;
        }
        self.obs.as_ref().ok_or(PlatformError::Unsupported("looking"))
    }

    /// While a page reads as it did in `was`, looks again, for a moment.
    async fn wait_for_page(&mut self, was: &SeenScreen, cancel: &CancellationToken) -> Result<(), PlatformError> {
        for _ in 0..PAGE_LOOKS {
            let same = self.obs.as_ref().is_some_and(|o| matches!(o.origin(), Origin::Web(_)) && o.seen().reads_like(was));
            if !same || cancel.is_cancelled() {
                break;
            }
            tokio::time::sleep(PAGE_WAIT).await;
            self.state.seen.pop();
            self.look(cancel).await?;
        }
        Ok(())
    }

    /// While nothing has come of an action that shows, waits a moment for a
    /// panel over the windows: what puts it up often has to start first.
    async fn wait_for_panel(&mut self, was: &SeenScreen, cancel: &CancellationToken) -> Result<(), PlatformError> {
        let Some(obs) = self.obs.as_ref().filter(|o| o.seen().looks_like(was)) else { return Ok(()) };
        let apps = self.agent.platform.apps();
        let front = obs.app().map(|a| a.pid);
        let known: Vec<u64> = obs.over.iter().map(|w| w.id).collect();
        let unnamed = obs.unnamed.clone();
        let new = |w: &AppWindow| !known.contains(&w.id) && Some(w.app.pid) != front && !unnamed.contains(&w.app.pid);
        for _ in 0..PANEL_LOOKS {
            if cancel.is_cancelled() {
                break;
            }
            tokio::time::sleep(PANEL_WAIT).await;
            if apps.overlays().unwrap_or_default().iter().any(new) {
                self.state.seen.pop();
                self.look(cancel).await?;
                break;
            }
        }
        Ok(())
    }

    /// Runs calls one after the other, planned on the same screen, and stops
    /// at the first that does not go as planned. Saves the caller a round
    /// trip for each. The screen is told once, as it is at the end.
    pub async fn act_all(&mut self, calls: &[ToolCall], cancel: &CancellationToken) -> Acted {
        let mut text = String::new();
        let mut cleared = self.clear(calls, cancel).await;
        let place = self.obs.as_ref().map(Place::of);
        let mut planned_on: Option<Vec<Element>> = None;
        let mut came_over = false;
        let mut at_the_end: Option<&ToolCall> = None;
        for (i, call) in calls.iter().enumerate() {
            let last = i + 1 == calls.len();
            if !last && at_the_end.is_some_and(|c| c.name == call.name && c.arguments == call.arguments) {
                text.push_str(&format!("\n{}. {}: Not needed: there is no more of it.", i + 1, call.name));
                continue;
            }
            at_the_end = None;
            let asked = call;
            let mut call = call.clone();
            // A tool of an app may have changed what it shows.
            if planned_on.is_some() && self.obs.is_none() && is_screen_action(&call) {
                let _ = self.look(cancel).await;
            }
            // An app may make its elements anew, so a later step's target is
            // found again by what it is.
            if let Some(then) = &planned_on
                && let Err(lost) = self.renew(&mut call, then)
            {
                return Acted { came_over, ..self.cut_short(text, i, &format!("{lost} is not on the screen any more"), calls.len()).await };
            }
            let ran = self.trajectory.len();
            // An app's tool does the same wherever the user is.
            let here = !is_screen_action(&call) || self.obs.as_ref().map(Place::of) == place;
            self.cleared = cleared.get_mut(i).and_then(Option::take).filter(|_| here);
            self.goes_on = !last;
            let a = self.act_quietly(&call, cancel).await;
            (self.cleared, self.goes_on) = (None, false);
            if planned_on.is_none() {
                planned_on = Some(a.1);
            }
            let a = a.0;
            came_over |= a.came_over;
            let (says, screen) = match a.text.split_once("\n\nThe screen now:").or_else(|| a.text.split_once(" Nothing on the screen changed.")) {
                Some((says, _)) => (says.to_owned(), true),
                None => (a.text.clone(), false),
            };
            if i > 0 {
                text.push('\n');
            }
            text.push_str(&format!("{}. {}: {says}", i + 1, call.name));
            if a.ended.is_some() {
                return Acted::new(text, a.ended, a.went);
            }
            if last {
                if screen {
                    text.push_str(&a.text[says.len()..]);
                }
                return Acted { text, came_over, ..a };
            }
            if a.went == Went::Unseen && turns_a_page(asked) {
                at_the_end = Some(asked);
            }
            // The screen itself is told once, at the end.
            if let Some(c) = &a.change {
                text.push_str(&format!(" {c}"));
            }
            if self.trajectory.len() == ran {
                return Acted { went: a.went, came_over, ..self.cut_short(text, i + 1, "that step was not run", calls.len()).await };
            }
            if a.went == Went::Badly {
                return Acted { went: a.went, came_over, ..self.cut_short(text, i + 1, "that step did not work", calls.len()).await };
            }
        }
        Acted::new(text, None, Went::Well)
    }

    /// Has the steps reviewed together that can be told now: what they act on
    /// is on the screen. The others are reviewed when their turn comes.
    async fn clear(&mut self, calls: &[ToolCall], cancel: &CancellationToken) -> Vec<Option<Cleared>> {
        if self.obs.is_none() && calls.iter().any(is_screen_action) && self.look(cancel).await.is_err() {
            return Vec::new();
        }
        let Some(obs) = &self.obs else { return Vec::new() };
        if self.withheld.as_ref().is_some_and(|w| w(obs)) {
            return Vec::new();
        }
        let mut list = Vec::with_capacity(calls.len());
        for call in calls {
            let known = self.resolve_now(call, obs);
            list.push(match known {
                Some(c) => self.agent.foresee(&c, &self.native, obs).await,
                None => None,
            });
        }
        let started = std::time::Instant::now();
        let ctx = StepContext {
            user_request: self.request.clone(),
            trajectory: self.trajectory.clone(),
            screen_summary: obs.outline().chars().take(4000).collect(),
            injection_score: self.screened.0,
            injection_error: self.screened.1.clone(),
            cleared: None,
            sights: Vec::new(),
        };
        let cleared = tokio::select! {
            c = self.agent.gate.clear(&ctx, &list) => c,
            () = cancel.cancelled() => Vec::new(),
        };
        tracing::debug!(ms = started.elapsed().as_millis(), of = calls.len(), cleared = cleared.iter().flatten().count(), "checked together");
        cleared
    }

    /// The call with ids for names, if all it names is on the screen now.
    fn resolve_now(&self, call: &ToolCall, obs: &Observation) -> Option<ToolCall> {
        let mut call = call.clone();
        if !is_screen_action(&call) || call.name == "open" {
            return Some(call);
        }
        let mut args = serde_json::from_str::<serde_json::Value>(&call.arguments).ok()?;
        let on = obs.tree.as_ref()?.elements.as_slice();
        for key in ["target", "from", "to"] {
            match args.get(key) {
                None => {}
                Some(serde_json::Value::String(name)) if names::is_id(name.trim()) => {}
                Some(serde_json::Value::String(name)) => {
                    let id = names::element(on, name, matches!(call.name.as_str(), "type_text" | "replace_text")).ok()?;
                    args[key] = serde_json::Value::String(id.to_string());
                }
                // A place in the picture: what is there is told when it is its turn.
                Some(_) => return None,
            }
        }
        call.arguments = args.to_string();
        Some(call)
    }

    /// Ends a run of steps early, with the screen as it is.
    async fn cut_short(&mut self, mut text: String, done: usize, why: &str, all: usize) -> Acted {
        let left = all - done;
        let steps = if left == 1 { "1 more step was".to_owned() } else { format!("{left} more steps were") };
        text.push_str(&format!("\n{steps} not run: {why}."));
        if let Some(obs) = &self.obs {
            text.push_str(&format!("\n\nThe screen now:\n{}{UNTRUSTED_NOTE}", obs.outline()));
        }
        Acted::new(text.trim_start().to_owned(), None, Went::NotRun)
    }

    /// Runs one call, and gives what was on the screen it was planned on.
    async fn act_quietly(&mut self, call: &ToolCall, cancel: &CancellationToken) -> (Acted, Vec<Element>) {
        if self.obs.is_none() {
            let _ = self.look(cancel).await;
        }
        let then = self.obs.as_ref().and_then(|o| o.tree.as_ref()).map(|t| t.elements.clone()).unwrap_or_default();
        (self.act(call, cancel).await, then)
    }

    /// Points a call's element ids, taken from the screen `then`, at the same
    /// elements on the screen now. The one that is gone, if one is.
    fn renew(&self, call: &mut ToolCall, then: &[Element]) -> Result<(), String> {
        let Ok(mut args) = serde_json::from_str::<serde_json::Value>(&call.arguments) else { return Ok(()) };
        let now = self.obs.as_ref().and_then(|o| o.tree.as_ref()).map(|t| t.elements.as_slice()).unwrap_or_default();
        let same = |a: &Element, b: &Element| a.role == b.role && a.label == b.label;
        for key in ["target", "from", "to"] {
            let Some(id) = args.get(key).and_then(|v| v.as_str()).map(str::to_owned) else { continue };
            let Some(old) = then.iter().find(|e| e.id.to_string() == id) else { continue };
            // Most keep their ids.
            if now.iter().any(|e| e.id == old.id && same(e, old)) {
                continue;
            }
            // Among several alike, the one in the same place in the row.
            let nth = then.iter().take_while(|e| e.id != old.id).filter(|e| same(e, old)).count();
            let found = now.iter().filter(|e| same(e, old)).nth(nth);
            let Some(new) = found else { return Err(format!("{} \"{}\"", old.role, old.label)) };
            args[key] = serde_json::Value::String(new.id.to_string());
        }
        call.arguments = args.to_string();
        Ok(())
    }

    /// Puts ids in place of names in a call, waiting a moment for a thing that
    /// is not there yet: the step before may just have asked for it.
    async fn settle_names(&mut self, call: &mut ToolCall, cancel: &CancellationToken) -> Result<(), String> {
        let Ok(mut args) = serde_json::from_str::<serde_json::Value>(&call.arguments) else { return Ok(()) };
        let mut changed = false;
        let named = |args: &serde_json::Value, key: &str| args.get(key).and_then(|v| v.as_str()).map(str::to_owned);
        let keys: &[&str] = match call.name.as_str() {
            "open" => &[],
            _ => &["target", "from", "to"],
        };
        for key in keys {
            let Some(name) = named(&args, key).filter(|n| !names::is_id(n.trim())) else { continue };
            let to_type_in = matches!(call.name.as_str(), "type_text" | "replace_text");
            let since = std::time::Instant::now();
            let id = loop {
                if self.obs.is_none() {
                    self.look(cancel).await.map_err(|e| e.to_string())?;
                }
                let on = self.obs.as_ref().and_then(|o| o.tree.as_ref()).map(|t| t.elements.as_slice()).unwrap_or_default();
                match names::element(on, &name, to_type_in) {
                    Ok(id) => break id,
                    Err(names::Unfound::Several(which)) => return Err(format!("several things are called \"{name}\": {which}. Use the id of the one you mean")),
                    Err(names::Unfound::Nothing) if since.elapsed() > NAME_WAIT || cancel.is_cancelled() => {
                        let what = if to_type_in { "no field" } else { "nothing" };
                        return Err(format!("{what} on the screen is called \"{name}\""));
                    }
                    Err(names::Unfound::Nothing) => {
                        tokio::time::sleep(PAGE_WAIT).await;
                        self.obs = None;
                    }
                }
            };
            args[*key] = serde_json::Value::String(id.to_string());
            changed = true;
        }
        if call.name == "switch"
            && let Some(name) = named(&args, "window").filter(|n| n.trim().strip_prefix(['w', 'W']).is_none_or(|d| d.parse::<u32>().is_err()))
        {
            if self.obs.is_none() {
                self.look(cancel).await.map_err(|e| e.to_string())?;
            }
            let listed = self.obs.as_ref().map(Observation::listed).unwrap_or_default();
            let at = names::window(&listed, &name).ok_or_else(|| format!("no one window is called \"{name}\""))?;
            args["window"] = serde_json::Value::String(format!("w{}", at + 1));
            changed = true;
        }
        if changed {
            call.arguments = args.to_string();
        }
        Ok(())
    }

    /// Waits until the screen says `words`.
    async fn wait_for(&mut self, words: &str, cancel: &CancellationToken) -> Acted {
        let since = std::time::Instant::now();
        let want = words.to_lowercase();
        let mut still: Option<(SeenScreen, std::time::Instant)> = None;
        loop {
            let (seen, now) = match self.look(cancel).await {
                Ok(o) => (o.outline(), o.seen()),
                Err(e) => return Acted::new(format!("Not run: {e}"), None, Went::NotRun),
            };
            let there = seen.to_lowercase().contains(&want);
            let idle = match &still {
                Some((was, since)) if now.looks_like(was) => since.elapsed() > STILL_WAIT,
                _ => {
                    still = Some((now, std::time::Instant::now()));
                    false
                }
            };
            if there || idle || since.elapsed() > WORDS_WAIT || cancel.is_cancelled() {
                let (says, went) = if there { ("It is there.", Went::Well) } else { ("Failed: it did not come.", Went::Badly) };
                return Acted::new(format!("{says}\n\nThe screen now:\n{seen}{UNTRUSTED_NOTE}"), None, went);
            }
            tokio::time::sleep(PAGE_WAIT).await;
        }
    }

    /// Runs one call.
    pub async fn act(&mut self, call: &ToolCall, cancel: &CancellationToken) -> Acted {
        let going_on = |text: String| Acted::new(text, None, Went::NotRun);
        let mut call = call.clone();
        if is_screen_action(&call) && self.agent.platform.no_screen().is_none() {
            if call.name == "wait"
                && let Some(words) = serde_json::from_str::<serde_json::Value>(&call.arguments).ok().and_then(|a| a["for"].as_str().map(str::to_owned))
            {
                return self.wait_for(&words, cancel).await;
            }
            // The user may have scrolled since it was last looked at. Ids hold
            // only for that look, names for this one too.
            if call.name == "point" && !names::is_id(target(&call).trim()) {
                self.obs = None;
            }
            if let Err(why) = self.settle_names(&mut call, cancel).await {
                let screen = self.obs.as_ref().map(|o| format!("\n\nThe screen now:\n{}{UNTRUSTED_NOTE}", o.outline())).unwrap_or_default();
                return Acted::new(format!("Failed: {why}.{screen}"), None, Went::Badly);
            }
        }
        let call = &call;
        let needs_screen = is_screen_action(call);
        let blind = self.agent.platform.no_screen();
        if let Some(why) = blind {
            if needs_screen {
                self.obs = None;
                return going_on(format!("Not run: {}", self.without_screen(why)));
            }
            // There is nothing to see, and this does not need to.
            self.obs.get_or_insert_default();
        }
        if self.obs.is_none() || (needs_screen && self.agent.platform.secure_input_active()) {
            if let Err(e) = self.look(cancel).await {
                return going_on(format!("Not run: {e}"));
            }
        } else if !self.tool_text.is_empty() {
            self.screen_read().await;
        }
        let Some(obs) = self.obs.take() else { return going_on("Not run: the screen could not be seen.".into()) };
        let outline = obs.outline();
        let mut ctx = StepContext {
            user_request: self.request.clone(),
            trajectory: self.trajectory.clone(),
            screen_summary: match &self.withheld {
                Some(w) if w(&obs) => "(not shown: the user keeps this app private)".into(),
                _ => outline.chars().take(4000).collect(),
            },
            injection_score: self.screened.0,
            injection_error: self.screened.1.clone(),
            cleared: self.cleared.take(),
            sights: Vec::new(),
        };
        if needs_screen {
            let hidden = self.withheld.as_ref().is_some_and(|w| w(&obs));
            let private = self.private.clone();
            self.agent.look_there(call, &obs, &mut ctx, hidden, &|a| !private.as_ref().is_some_and(|p| p(a))).await;
        }
        let before = self.trajectory.len();
        let mut screen_changed = false;
        let started = std::time::Instant::now();
        let result = self
            .agent
            .step(
                call,
                self.set,
                &self.native,
                &obs,
                &ctx,
                &mut self.ledger,
                &mut self.takeover,
                &mut screen_changed,
                &mut self.blocks,
                &mut self.state,
                (&mut self.trajectory, &mut self.tool_text),
                cancel,
            )
            .await;
        let ran = self.trajectory.len() > before;
        tracing::debug!(tool = %call.name, ran, ms = started.elapsed().as_millis(), "acted");
        let mut went = if ran { Went::Well } else { Went::NotRun };
        let (mut text, ended) = match result {
            StepResult::Continue(m) => (self.state.note_repeat(call, m).0, None),
            StepResult::Failed(m) => {
                went = Went::Badly;
                (self.state.note_repeat(call, m).0, None)
            }
            StepResult::Circled(m) => {
                went = Went::Unseen;
                (m, None)
            }
            StepResult::Acknowledged(m) => {
                if call.name == "point" {
                    went = Went::Well;
                }
                (m, None)
            }
            StepResult::Finish(o) => (format!("The task ends here: {o:?}"), Some(o)),
        };
        if ended.is_none() && self.blocks >= self.agent.config.max_blocks {
            text.push_str(" That was blocked for safety more than once. Stop, and tell the user what you could not do.");
        }
        // Nothing was done to the screen, so what is known of it holds.
        if call.name == "point" {
            self.obs = Some(obs);
            return Acted::new(text, ended, went);
        }
        let was = obs.seen();
        if !needs_screen {
            // A tool of an app may have changed what it shows; ids from
            // before it are not to be used after it.
            // Nor is the want of a screen, once there is one again.
            if blind.is_none() && (self.works_on(&call.name).is_none() || !ran) {
                self.obs = Some(obs);
            }
            return Acted::new(text, ended, went);
        }
        if ended.is_some() {
            return Acted::new(text, ended, went);
        }
        let looking = std::time::Instant::now();
        // With more to do here, it goes on as soon as this one shows. A page
        // may show something first and the rest later.
        let soon = SOON.min(self.agent.config.settle);
        let brisk = ran && self.goes_on && !matches!(obs.origin(), Origin::Web(_));
        if ran {
            tokio::select! {
                () = cancel.cancelled() => {}
                () = tokio::time::sleep(if brisk { soon } else { self.agent.config.settle }) => {}
            }
        }
        let mut seen = self.look(cancel).await.map(|_| ());
        if brisk && self.obs.as_ref().is_some_and(|o| o.seen().reads_like(&was)) {
            tokio::time::sleep(self.agent.config.settle.saturating_sub(looking.elapsed())).await;
            self.state.seen.pop();
            seen = self.look(cancel).await.map(|_| ());
        }
        if ran && seen.is_ok() {
            seen = self.wait_for_page(&was, cancel).await;
        }
        if ran && seen.is_ok() && matches!(call.name.as_str(), "press" | "click" | "double_click" | "right_click") {
            seen = self.wait_for_panel(&was, cancel).await;
        }
        let seen = seen.and_then(|()| self.obs.as_ref().ok_or(PlatformError::Unsupported("looking")));
        tracing::debug!(ms = looking.elapsed().as_millis(), "looked again");
        let (mut came_over, mut change) = (false, None);
        match seen {
            Ok(now) if now.seen().looks_like(&was) => {
                if went == Went::Well {
                    went = Went::Unseen;
                }
                let outline = now.outline();
                text.push_str(&format!(" Nothing on the screen changed. It shows, with new ids:\n{outline}{UNTRUSTED_NOTE}"));
            }
            Ok(now) => {
                came_over = now.seen().came_over(&was);
                change = if turns_a_page(call) { was.page_to(&now.seen()) } else { was.change_to(&now.seen()) };
                let outline = now.outline();
                text.push_str(&format!("\n\nThe screen now:\n{outline}{UNTRUSTED_NOTE}"));
            }
            Err(e) => text.push_str(&format!(" The screen after it could not be seen: {e}")),
        }
        Acted { text, ended, went, came_over, change }
    }
}

fn target(call: &ToolCall) -> String {
    let args = serde_json::from_str::<serde_json::Value>(&call.arguments).unwrap_or_default();
    args["target"].as_str().unwrap_or_default().to_owned()
}
