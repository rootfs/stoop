//! This Mac's tools, offered to the brain over MCP on this computer only.
//!
//! What acts is Stoop's guarded [`Hands`]: every click, key and app tool is
//! judged, held or approved there. What is added here is the boundary: what a
//! tool answers is checked before it leaves, and what comes back has the real
//! words put in before it is used.

use std::collections::{HashSet, VecDeque};
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::Duration;

use anyhow::{Context, Result};
use axum::extract::{Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::Response;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use rand::RngCore;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListToolsResult, PaginatedRequestParams,
    ServerCapabilities, ServerConfig, Tool, ToolAnnotations,
};
use rmcp::service::RequestContext;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use rmcp::{ErrorData, RoleServer, ServerHandler};
use serde_json::{Value, json};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::{CancellationToken, DropGuard};
use stoop_app::speech::Speech;
use stoop_core::agent::{UNTRUSTED_NOTE, says_and_shows, Agent, AgentEvent, AgentUi, CountdownEnd, Hands, Observation, Outcome, Went};
use stoop_core::model::ToolCall;
use stoop_platform::{Frame, Platform};

use crate::boundary::Boundary;
use crate::crew::Crew;
use crate::told::Told;
use crate::doing::{Watch, describe};
use crate::{brain, given};

/// The server's name; the CLI calls its tools `mac-click` and so on.
pub const NAME: &str = "stoop";
const LOOK: &str = "look";
const PICTURE: &str = "picture";
const STEPS: &str = "steps";
const REST: &str = "rest";
const VOICE: &str = "voice";
const HELPER: &str = "helper";
const STOP_HELPER: &str = "stop_helper";
/// Steps in one go.
const MAX_STEPS: usize = 12;

/// What has not worked, and has not been put right since.
#[derive(Debug, Default)]
struct Trouble {
    why: Option<String>,
    /// Actions in a row that nothing was seen to come of.
    unseen: u32,
    /// What was done for this request, and what came of each.
    steps: VecDeque<String>,
}

/// One action may well do nothing that shows; so many in a row do not.
const UNSEEN: u32 = 2;
/// Steps told when one does not work, and how much of each.
const STEPS_TOLD: usize = 10;
const STEP_ROOM: usize = 160;

impl Trouble {
    /// Notes how a call went. Whether it is time to look into it.
    fn note(&mut self, went: Went, what: &str, says: &str) -> bool {
        let came = match went {
            Went::Well => "worked",
            Went::NotRun => "not run",
            Went::Unseen => "nothing changed",
            Went::Badly => "FAILED",
        };
        let first = says.lines().next().unwrap_or_default();
        let detail = if went == Went::Well { String::new() } else { format!(": {}", first.chars().take(STEP_ROOM).collect::<String>()) };
        self.steps.push_back(format!("{} – {came}{detail}", what.chars().take(STEP_ROOM).collect::<String>()));
        if self.steps.len() > STEPS_TOLD {
            self.steps.pop_front();
        }
        match went {
            Went::Well => (self.why, self.unseen) = (None, 0),
            // A safety check or the user stood in the way: not a fault.
            Went::NotRun => {}
            Went::Unseen => self.unseen += 1,
            Went::Badly => self.unseen = UNSEEN,
        }
        let look = matches!(went, Went::Unseen | Went::Badly) && self.unseen >= UNSEEN;
        if look {
            self.why = Some(first.to_owned());
        }
        look
    }
}

const LOOK_INTO_IT: &str = "That did not do what it was for. Find out why before anything else, from the picture, what is said \
here and the steps that led to it: is there a message, something in the way, the wrong window, something missing? Then put that right, or take another \
way to the same end, such as an app's own tools or another app. Do not make the same call again as if nothing had happened. If \
only the user can settle it, tell them what you see and ask one clear question.";

const THE_WHOLE: &str = "The whole screen as it is now, not only the app in front. Something in it that has no id is clicked by \
its place in this picture: target {\"x\": …, \"y\": …}. Private apps, notifications and web pages behind the one in front are left \
out.";

const ONLY_PICTURED: &str = "This window does not say what is in it, so here is how it looks now. Go by the picture, also for whether \
something changed, and act on places in it: target {\"x\": …, \"y\": …}.";

/// Nobody is there to be asked or told.
pub(crate) struct Nobody;

#[async_trait::async_trait]
impl AgentUi for Nobody {
    async fn say(&self, _: &str) {}
    async fn countdown(&self, _: &str, _: u32, _: CancellationToken) -> CountdownEnd {
        CountdownEnd::Stopped
    }
    fn event(&self, _: AgentEvent) {}
}

/// Tells whether an action waits for the user to leave the mouse alone.
struct Holding {
    ui: Arc<dyn AgentUi>,
    holds: Arc<watch::Sender<bool>>,
}

#[async_trait::async_trait]
impl AgentUi for Holding {
    async fn say(&self, text: &str) {
        self.ui.say(text).await;
    }
    async fn countdown(&self, summary: &str, seconds: u32, cancel: CancellationToken) -> CountdownEnd {
        self.ui.countdown(summary, seconds, cancel).await
    }
    fn event(&self, e: AgentEvent) {
        if let AgentEvent::HandsOff(h) = &e {
            self.holds.send_replace(*h);
        }
        self.ui.event(e);
    }
}

/// Ends once the user says something while an action waits for them. Gives
/// what they said.
async fn spoken_to(mut holds: watch::Receiver<bool>, mut added: watch::Receiver<String>) -> String {
    loop {
        let mut gone = holds.wait_for(|h| *h).await.is_err();
        added.borrow_and_update();
        if !gone {
            let said = tokio::select! {
                r = added.changed() => { gone = r.is_err(); true }
                r = holds.wait_for(|h| !*h) => { gone = r.is_err(); false }
            };
            if said && !gone {
                return added.borrow().clone();
            }
        }
        if gone {
            return std::future::pending().await;
        }
    }
}

/// What the running request needs of the hands.
struct Job {
    cancel: CancellationToken,
    /// Told when the user stopped the task through the hands.
    ended: mpsc::UnboundedSender<Outcome>,
    /// Whether the user is speaking.
    speaking: watch::Receiver<bool>,
    /// What they added to the request, the latest.
    added: watch::Sender<String>,
}

/// After the user stops, how long until their words are known.
const WORDS_WAIT: Duration = Duration::from_millis(1500);

/// Waits while the user is speaking. They may be saying the other half of
/// what they want, or that they do not want it. `Some` if something they said
/// has to be thought about first.
async fn hear_out(mut speaking: watch::Receiver<bool>, mut added: watch::Receiver<String>, cancel: &CancellationToken) -> Option<String> {
    if !*speaking.borrow() {
        return None;
    }
    added.borrow_and_update();
    let words = async {
        while *speaking.borrow_and_update() {
            if speaking.changed().await.is_err() {
                return None;
            }
        }
        // A noise adds nothing, and then the action goes ahead.
        let _ = tokio::time::timeout(WORDS_WAIT, added.changed()).await.ok()?;
        Some(added.borrow().clone())
    };
    let words = tokio::select! {
        w = words => w?,
        () = cancel.cancelled() => return Some("Stopped.".into()),
    };
    Some(format!("Not run: the user was still talking, and added: \"{words}\" Take that in, then go on."))
}

/// What the hands are given.
struct Around {
    platform: Arc<dyn Platform>,
    holds: Arc<watch::Sender<bool>>,
    boundary: Arc<Boundary>,
    watch: Arc<Watch>,
    speech: Option<Speech>,
    crew: Option<Weak<Crew>>,
}

struct Inner {
    /// What it hears and speaks with, if it does.
    speech: Option<Speech>,
    hands: tokio::sync::Mutex<Hands>,
    /// More of them, for what only reads and need not wait for the others.
    readers: Mutex<Vec<Hands>>,
    platform: Arc<dyn Platform>,
    reads: HashSet<String>,
    holds: Arc<watch::Sender<bool>>,
    /// How often the CLI asked what tools there are.
    asked: watch::Sender<u64>,
    boundary: Arc<Boundary>,
    job: Mutex<Job>,
    tools: Vec<Tool>,
    watch: Arc<Watch>,
    trouble: Mutex<Trouble>,
    told: Mutex<Told>,
    /// Who helps. A helper has no helpers.
    crew: Option<Weak<Crew>>,
}

#[derive(Clone)]
pub struct Server(Arc<Inner>);

impl std::fmt::Debug for Server {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Server").field("tools", &self.0.tools.len()).finish()
    }
}

/// The tools' address, served until dropped.
#[derive(Debug)]
pub struct Served {
    pub at: brain::Hands,
    _stop: DropGuard,
}

fn tool(name: &str, about: &str, schema: Value, reads: bool) -> Tool {
    let mut t = Tool::new(name.to_owned(), about.to_owned(), schema.as_object().cloned().unwrap_or_default());
    t.annotations = Some(ToolAnnotations::from_raw(None, Some(reads), None, None, Some(false)));
    t
}

/// Several of the other tools in one call.
fn steps_tool(hands: &Hands) -> Tool {
    let kinds: Vec<&str> = hands.specs().iter().map(|s| s.name.as_str()).filter(|n| *n != "more").collect();
    tool(
        STEPS,
        "Do several things in one go: each step is one of the other tools with its arguments, those of apps and web__read \
too. They run in this order and stop at the first that does not work. You get what each step gave and changed, and the screen at \
the end. Every call you make takes the user seconds of waiting, so use this whenever you know more than the next step: the same \
thing for every slide, row or page, or filling in a form and sending it off. Read something long in one call: each step that turns \
a page (pagedown, or scroll) gives all that came into view, and it stops by itself at the end.",
        json!({ "type": "object", "required": ["steps"], "properties": { "steps": {
            "type": "array", "minItems": 1, "maxItems": MAX_STEPS,
            "items": { "type": "object", "required": ["tool"], "properties": {
                "tool": { "type": "string", "enum": kinds },
                "target": { "type": "string", "description": "What is written on the element, or its id." },
                "text": { "type": "string", "description": "For type_text." },
                "find": { "type": "string", "description": "For replace_text." },
                "replace": { "type": "string", "description": "For replace_text." },
                "keys": { "type": "array", "items": { "type": "string" }, "description": "For press." },
                "dy": { "type": "number", "description": "For scroll." },
                "window": { "type": "string", "description": "For switch." },
                "for": { "type": "string", "description": "For wait: words to wait for." },
                "app": { "type": "string", "description": "For answer." },
                "button": { "type": "string", "description": "For answer." },
                "label": { "type": "string", "description": "For point." },
                "args": { "type": "object", "description": "For a tool with __ in its name: its arguments." },
            } },
        } } }),
        false,
    )
}

/// So many names are enough; more would slow down the recogniser.
const NAMES: usize = 40;

/// The names in what is written on the screen: words with a capital, and those
/// that follow one another together.
fn names<'a>(labels: impl Iterator<Item = &'a str>) -> String {
    let mut all: Vec<String> = Vec::new();
    for label in labels {
        let mut run: Vec<&str> = Vec::new();
        for word in label.split_whitespace().chain([""]) {
            let bare = word.trim_matches(|c: char| !c.is_alphanumeric());
            let named = bare.chars().next().is_some_and(char::is_uppercase) && bare.chars().count() > 2 && run.len() < 3;
            if named {
                run.push(bare);
            }
            if !named || !word.ends_with(char::is_alphanumeric) {
                let name = run.join(" ");
                if !name.is_empty() && !all.contains(&name) {
                    all.push(name);
                }
                run.clear();
            }
        }
        if all.len() >= NAMES {
            break;
        }
    }
    all.truncate(NAMES);
    all.join(", ")
}

/// The app in front, for a model that may not see more.
fn withheld(obs: &Observation) -> String {
    let app = obs.app().map_or("The app in front", |a| a.name.as_str());
    format!(
        "{app} is in front. The user keeps it private, so what it shows is not told to you. Keys and typing work as anywhere. \
If you need to know what is in it, ask the user."
    )
}

impl Server {
    /// `agent`'s model is not used.
    pub async fn new(mut agent: Agent, boundary: Arc<Boundary>, watch: Arc<Watch>, speech: Option<Speech>, crew: &Arc<Crew>) -> Self {
        if let Some(screen) = agent.platform.screen() {
            screen.prepare_reading();
        }
        let platform = agent.platform.clone();
        let holds = Arc::new(watch::Sender::new(false));
        agent.ui = Arc::new(Holding { ui: agent.ui, holds: holds.clone() });
        let mut hands = Hands::new(agent).await;
        let line = boundary.clone();
        hands.withhold(Arc::new(move |o| line.is_private(o)));
        let line = boundary.clone();
        hands.keep_private(Arc::new(move |a| line.is_private_app(a)));
        let none = json!({ "type": "object", "properties": {} });
        let mut tools = vec![
            tool(
                LOOK,
                "See what is on the screen: the app in front, its windows, and its controls and text with ids to act on. Not needed \
after an action, whose answer has the screen, or what is different on it.",
                none.clone(),
                true,
            ),
            tool(
                PICTURE,
                "A picture of the app in front, for what words do not tell: layout, images, charts. look is quicker. With screen: \
all that is on the screen, also panels of macOS, other apps and the menu bar, which look does not tell you of. Take that when \
something you expect is not there, or the user sees something you do not.",
                json!({ "type": "object", "properties": { "screen": { "type": "boolean", "description": "All of the screen, not only the app in front." } } }),
                true,
            ),
        ];
        tools.push(tool(
            REST,
            "Go to sleep, when the user says goodbye or that this is all for now. Say goodbye in a word or two first. They wake you \
by calling you.",
            none.clone(),
            true,
        ));
        if speech.is_some() {
            tools.push(tool(
                VOICE,
                "Change how your voice sounds from now on, when the user asks for it. It takes effect with your next sentence.",
                json!({ "type": "object", "required": ["manner"], "properties": { "manner": { "type": "string", "description":
                    "All of how it is to sound, such as: Speak slowly, softly and calmly. Empty to sound as usual again." } } }),
                true,
            ));
        }
        tools.push(tool(
            HELPER,
            "Hand a job to a helper, who does it beside you while you go on and talk with the user. A helper can use every tool \
of yours that needs no screen, and all of them at once. It does not see the screen and does not know \
what was said, so put all it needs into the job: what is wanted, names, places, dates, addresses, files, and what to report. This \
returns at once. For several jobs, call it several times beside each other. With the name of one that is at work, what you say is \
added to its job.",
            json!({ "type": "object", "required": ["name", "job"], "properties": {
                "name": { "type": "string", "description": "One to three words in the user's language, such as: hotel search." },
                "job": { "type": "string" },
            } }),
            false,
        ));
        tools.push(tool(
            STOP_HELPER,
            "Stop a helper, when the user no longer wants what it does. Without a name: all of them.",
            json!({ "type": "object", "properties": { "name": { "type": "string" } } }),
            false,
        ));
        Self::with(hands, tools, Around { platform, holds, boundary, watch, speech, crew: Some(Arc::downgrade(crew)) })
    }

    /// Hands for a helper: every tool that needs no screen.
    pub async fn beside(&self, platform: Arc<dyn Platform>, ui: Arc<dyn AgentUi>) -> Self {
        let hands = self.0.hands.lock().await.beside(platform.clone(), ui).await;
        let boundary = self.0.boundary.clone();
        let around = Around { platform, holds: Arc::default(), boundary, watch: Arc::default(), speech: None, crew: None };
        Self::with(hands, Vec::new(), around)
    }

    /// Has a helper know what the one it helps has read and was asked since.
    pub async fn catch_up(&self, main: &Self) {
        // The one it helps comes first, here and in `learn`, or each could
        // wait for the other.
        let main = main.0.hands.lock().await;
        self.0.hands.lock().await.catch_up(&main);
    }

    /// Takes in what a helper has read, and its report.
    pub async fn learn(&self, helper: &Self, report: &str) {
        let mut hands = self.0.hands.lock().await;
        hands.learn(&mut *helper.0.hands.lock().await, report);
    }

    /// What the user asked for.
    pub async fn request(&self) -> String {
        self.0.hands.lock().await.request().to_owned()
    }

    /// Whatever these hands do ends with `cancel`.
    pub fn go_until(&self, cancel: CancellationToken) {
        self.0.job.lock().unwrap_or_else(PoisonError::into_inner).cancel = cancel;
    }

    fn with(hands: Hands, mut tools: Vec<Tool>, around: Around) -> Self {
        let Around { platform, holds, boundary, watch, speech, crew } = around;
        tools.push(steps_tool(&hands));
        let reads = hands.specs().iter().filter(|s| hands.only_reads(&s.name)).map(|s| s.name.clone()).collect();
        tools.extend(hands.specs().iter().map(|s| tool(&s.name, &s.description, s.parameters.clone(), false)));
        let job = Mutex::new(Job {
            cancel: CancellationToken::new(),
            ended: mpsc::unbounded_channel().0,
            speaking: watch::channel(false).1,
            added: watch::Sender::default(),
        });
        Self(Arc::new(Inner { hands: tokio::sync::Mutex::new(hands), readers: Mutex::default(), platform, reads, holds, asked: watch::Sender::new(0), boundary, job, tools, watch, trouble: Mutex::default(), told: Mutex::default(), speech, crew }))
    }

    /// The user asks for something, and approves through `platform` where they
    /// have to. Until the next request, `cancel` stops what the hands do, and
    /// the receiver tells if the user did so.
    pub async fn begin(&self, request: &str, platform: Arc<dyn Platform>, speaking: watch::Receiver<bool>, cancel: CancellationToken) -> mpsc::UnboundedReceiver<Outcome> {
        let (ended, rx) = mpsc::unbounded_channel();
        *self.0.job.lock().unwrap_or_else(PoisonError::into_inner) = Job { cancel, ended, speaking, added: watch::Sender::default() };
        *self.0.trouble.lock().unwrap_or_else(PoisonError::into_inner) = Trouble::default();
        let mut hands = self.0.hands.lock().await;
        hands.ask_through(platform);
        hands.begin(request);
        rx
    }

    /// Why the screen is of no use now and what tools remain, if so.
    pub async fn blind(&self) -> Option<String> {
        self.0.hands.lock().await.blind().await
    }

    /// What did not work and was left at that. Told once.
    pub fn left_undone(&self) -> Option<String> {
        self.0.trouble.lock().unwrap_or_else(PoisonError::into_inner).why.take()
    }

    /// What there is to see of why something did not work: every dialog, of
    /// whichever app, and a picture.
    async fn evidence(&self, tool: &str, hands: &mut Hands, cancel: &CancellationToken) -> Vec<ContentBlock> {
        let seen = hands.blind().await.is_none();
        let mut text = {
            let t = self.0.trouble.lock().unwrap_or_else(PoisonError::into_inner);
            let steps: Vec<String> = t.steps.iter().enumerate().map(|(i, s)| format!("{}. {s}", i + 1)).collect();
            format!("What was done for this so far:\n{}\n", steps.join("\n"))
        };
        // An app's own tools work on it wherever it is; how it is there shows
        // only when it is in front.
        if seen {
            hands.show_app_of(tool).await;
        }
        for d in hands.observation().map(|o| o.dialogs.as_slice()).unwrap_or_default() {
            text.push_str(&format!("{} waits for an answer: \"{}\" [{}]\n", d.app.name, d.text, d.buttons.join("] [")));
        }
        let mut all = vec![ContentBlock::text(format!("{}{LOOK_INTO_IT}", self.leaving(&text).await))];
        if seen {
            all.extend(self.whole_screen(hands, cancel).await);
        }
        all
    }

    /// All that is on the screen, for when the app in front does not explain
    /// what is going on.
    async fn whole_screen(&self, hands: &mut Hands, cancel: &CancellationToken) -> Vec<ContentBlock> {
        let since = std::time::Instant::now();
        if let Err(e) = hands.look(cancel).await {
            return vec![ContentBlock::text(format!("The screen could not be seen: {e}"))];
        }
        let picture = async {
            let all = hands.whole_screen().await.map_err(|e| e.to_string())?;
            let obs = hands.observation().ok_or("it could not be seen")?;
            let sent = self.0.boundary.whole(&all, obs).await?;
            Ok::<_, String>((sent, obs.frame.as_ref().map(|f| (f.width, f.height))))
        };
        match picture.await {
            Ok(((bytes, mime), size)) => {
                tracing::info!(ms = since.elapsed().as_millis(), kb = bytes.len() / 1024, "a picture of the whole screen");
                let (w, h) = size.unwrap_or_default();
                vec![ContentBlock::text(format!("{THE_WHOLE} It is {w} by {h}.")), ContentBlock::image(BASE64.encode(bytes), mime)]
            }
            Err(e) => {
                tracing::warn!(error = %e, "no picture of the whole screen");
                let mut some = vec![ContentBlock::text(format!("No picture of the whole screen now ({e}). This is the app in front only:"))];
                some.extend(self.picture(hands, cancel).await);
                some
            }
        }
    }

    /// What the user says next may be about what is on the screen.
    fn expect_names(&self, hands: &Hands) {
        let (Some(speech), Some(tree)) = (&self.0.speech, hands.observation().and_then(|o| o.tree.as_ref())) else { return };
        speech.hearing.expect(names(tree.elements.iter().map(|e| e.label.as_str())));
    }

    /// The user adds to it.
    pub async fn also(&self, words: &str) {
        // First, since an action that waits for it holds the hands.
        let told = self.0.boundary.conceal(words).await.unwrap_or_default();
        self.0.job.lock().unwrap_or_else(PoisonError::into_inner).added.send_replace(told);
        self.0.hands.lock().await.also(words);
    }

    /// A picture the user gave as it may be sent, and what the brain is told
    /// of it. If it cannot be checked, neither.
    pub async fn given(&self, picture: Frame) -> Result<(Vec<u8>, String), String> {
        let size = given::sent_size(&picture);
        let all = self.0.hands.lock().await.read_given(picture).await.map_err(|e| e.to_string())?;
        let (sent, written) = self.0.boundary.given(&all, size).await?;
        Ok((sent, given::note(&written)))
    }

    pub async fn serve(&self) -> Result<Served> {
        let mut key = [0u8; 32];
        rand::rng().fill_bytes(&mut key);
        let token: String = key.iter().map(|b| format!("{b:02x}")).collect();
        let stop = CancellationToken::new();
        let server = self.clone();
        let service = StreamableHttpService::new(
            move || Ok(server.clone()),
            Arc::new(LocalSessionManager::default()),
            StreamableHttpServerConfig::default().with_cancellation_token(stop.child_token()),
        );
        let app = axum::Router::new()
            .nest_service("/mcp", service)
            .layer(axum::middleware::from_fn_with_state(Arc::<str>::from(format!("Bearer {token}")), only_with_the_token));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.context("opening a local port for the tools")?;
        let url = format!("http://{}/mcp", listener.local_addr()?);
        let stopped = stop.clone();
        tokio::spawn(async move {
            let r = axum::serve(listener, app).with_graceful_shutdown(async move { stopped.cancelled().await }).await;
            if let Err(e) = r {
                tracing::warn!(error = %e, "the tools are no longer served");
            }
        });
        Ok(Served { at: brain::Hands { name: NAME.into(), url, token, asked: self.0.asked.subscribe() }, _stop: stop.drop_guard() })
    }

    /// What `text`, read off this Mac, may tell the brain.
    pub(crate) async fn leaving(&self, text: &str) -> String {
        match self.0.boundary.conceal(text).await {
            Ok(t) => t,
            Err(e) => format!("Not shown: it could not be checked for personal data ({e})."),
        }
    }

    /// What the brain was told of the screen may not have reached it, or it
    /// begins anew.
    pub fn forget_screen(&self) {
        self.0.told.lock().unwrap_or_else(PoisonError::into_inner).forget();
    }

    fn tell(&self, outline: &str) -> String {
        self.0.told.lock().unwrap_or_else(PoisonError::into_inner).tell(outline)
    }

    async fn screen(&self, hands: &mut Hands, cancel: &CancellationToken) -> String {
        let (outline, private) = match hands.look_again(cancel).await {
            Ok(obs) => (obs.outline(), self.0.boundary.is_private(obs).then(|| withheld(obs))),
            Err(e) => return format!("The screen could not be seen: {e}"),
        };
        match private {
            Some(w) => w,
            None => match self.0.boundary.conceal(&outline).await {
                Ok(o) => self.tell(&o),
                Err(_) => self.leaving(&outline).await,
            },
        }
    }

    /// A picture of the screen last looked at, if its outline says next to
    /// nothing: the brain would have to ask for one anyway, and wait for it.
    async fn what_words_do_not_tell(&self, hands: &mut Hands) -> Vec<ContentBlock> {
        if !hands.observation().is_some_and(|o| o.tells_little() && !self.0.boundary.is_private(o)) {
            return Vec::new();
        }
        match self.read_picture(hands).await {
            Ok((bytes, mime)) => vec![ContentBlock::text(ONLY_PICTURED), ContentBlock::image(BASE64.encode(bytes), mime)],
            Err(e) => {
                tracing::debug!(error = %e, "no picture of what is not told");
                Vec::new()
            }
        }
    }

    /// The picture last taken. What is written in it is read here, since the
    /// app does not say it, and checked for personal data.
    async fn read_picture(&self, hands: &mut Hands) -> Result<(Vec<u8>, &'static str), String> {
        let all = hands.read_picture().await.map_err(|e| e.to_string())?;
        let obs = hands.observation().ok_or("it could not be seen")?;
        self.0.boundary.whole(&all, obs).await
    }

    async fn picture(&self, hands: &mut Hands, cancel: &CancellationToken) -> Vec<ContentBlock> {
        let say = |t: String| vec![ContentBlock::text(t)];
        let obs = match hands.look(cancel).await {
            Ok(o) => o,
            Err(e) => return say(format!("The screen could not be seen: {e}")),
        };
        if self.0.boundary.is_private(obs) {
            return say(withheld(obs));
        }
        let picture = if obs.tells_little() { self.read_picture(hands).await } else { self.0.boundary.picture(obs).await };
        match picture {
            Ok((bytes, mime)) => vec![ContentBlock::image(BASE64.encode(bytes), mime)],
            Err(e) => say(format!("No picture: {e}.")),
        }
    }

    /// Runs a call that only reads beside whatever else is done. `None` if it
    /// was not let run: the user may have to be asked, which is not for here.
    async fn read(&self, name: &str, args: &Value, cancel: &CancellationToken) -> Option<Vec<ContentBlock>> {
        let args = reveal(&self.0.boundary, args.clone());
        self.0.watch.reads(describe(name, &args, &|_| None));
        let free = self.0.readers.lock().unwrap_or_else(PoisonError::into_inner).pop();
        let mut reader = match free {
            Some(r) => r,
            None => self.0.hands.lock().await.beside(self.0.platform.clone(), Arc::new(Nobody)).await,
        };
        {
            let mut hands = self.0.hands.lock().await;
            hands.screen_read().await;
            reader.stand_in_for(&hands);
        }
        let acted = reader.act(&ToolCall { id: "mcp".into(), name: name.to_owned(), arguments: args.to_string() }, cancel).await;
        let ran = acted.went != Went::NotRun;
        if ran {
            self.0.hands.lock().await.learn(&mut reader, &acted.text);
        }
        self.0.readers.lock().unwrap_or_else(PoisonError::into_inner).push(reader);
        if !ran {
            return None;
        }
        // Pages were fetched from the public web, and hold nothing of the
        // user's.
        let text = if name.starts_with("web__") { acted.text } else { self.leaving(&acted.text).await };
        Some(vec![ContentBlock::text(text)])
    }

    pub(crate) async fn call(&self, name: &str, args: Value) -> Vec<ContentBlock> {
        let (cancel, ended, speaking, added) = {
            let job = self.0.job.lock().unwrap_or_else(PoisonError::into_inner);
            (job.cancel.clone(), job.ended.clone(), job.speaking.clone(), job.added.subscribe())
        };
        let added_while = added.clone();
        // Looking changes nothing, so it need not wait.
        let reads = self.0.reads.contains(name);
        let looks = reads || matches!(name, LOOK | PICTURE | "more" | "point");
        if !looks && let Some(first) = hear_out(speaking, added, &cancel).await {
            return vec![ContentBlock::text(first)];
        }
        if name == REST {
            self.0.watch.rest();
            return vec![ContentBlock::text("You are going to sleep now.")];
        }
        if let (VOICE, Some(speech)) = (name, &self.0.speech) {
            let manner = args.get("manner").and_then(Value::as_str).unwrap_or_default().trim();
            speech.speaking.sound(manner.to_owned());
            let kept = if manner.is_empty() { stoop_app::talk::STYLE } else { manner };
            if let Err(e) = crate::config::keep("voice_style", kept) {
                tracing::warn!(error = %format!("{e:#}"), "the voice is as asked for only until the next start");
            }
            return vec![ContentBlock::text("Your voice is different from your next sentence on. Say something short in it.")];
        }
        // Handing over is not itself an action, and need not wait for one.
        if matches!(name, HELPER | STOP_HELPER) {
            let text = |k: &str| args[k].as_str().map(str::trim).filter(|s| !s.is_empty());
            let says = match self.0.crew.as_ref().and_then(Weak::upgrade) {
                None => "Not run: a helper has no helpers.".into(),
                Some(c) if name == HELPER => c.hand_over(text("name").unwrap_or_default(), text("job").unwrap_or_default()).await,
                Some(c) => c.stop(text("name")),
            };
            return vec![ContentBlock::text(says)];
        }
        if reads && let Some(answer) = self.read(name, &args, &cancel).await {
            return answer;
        }
        let mut hands = tokio::select! {
            h = self.0.hands.lock() => h,
            () = cancel.cancelled() => return vec![ContentBlock::text("Stopped.")],
        };
        let (what, _acting) = {
            let seen = hands.observation().and_then(|o| o.tree.as_ref());
            let label = |id: &str| seen?.elements.iter().find(|e| e.id.to_string() == id).map(|e| e.label.clone());
            // For the user's own screen, so with the real words.
            let what = describe(name, &reveal(&self.0.boundary, args.clone()), &label);
            (what.clone(), self.0.watch.begin(what, !looks))
        };
        match name {
            LOOK => {
                // Whoever asks may no longer have what it was told: the CLI
                // drops old answers of tools.
                self.forget_screen();
                let seen = self.screen(&mut hands, &cancel).await;
                self.expect_names(&hands);
                let mut answer = vec![ContentBlock::text(seen)];
                answer.extend(self.what_words_do_not_tell(&mut hands).await);
                return answer;
            }
            PICTURE => {
                let stuck = self.0.trouble.lock().unwrap_or_else(PoisonError::into_inner).unseen > 0;
                return if stuck || args["screen"].as_bool() == Some(true) {
                    self.whole_screen(&mut hands, &cancel).await
                } else {
                    self.picture(&mut hands, &cancel).await
                };
            }
            _ => {}
        }
        let args = reveal(&self.0.boundary, args);
        // The user may want something else while they use the mouse
        // themselves, and must not have to stop first to be heard.
        let this = cancel.child_token();
        let calls = if name == STEPS {
            match steps(&args) {
                Ok(calls) => calls,
                Err(e) => return vec![ContentBlock::text(e)],
            }
        } else {
            vec![ToolCall { id: "mcp".into(), name: name.to_owned(), arguments: args.to_string() }]
        };
        let mut said = None;
        let mut acted = {
            let act = async { if name == STEPS { hands.act_all(&calls, &this).await } else { hands.act(&calls[0], &this).await } };
            let spoken = spoken_to(self.0.holds.subscribe(), added_while);
            tokio::pin!(act, spoken);
            loop {
                tokio::select! {
                    a = &mut act => break a,
                    w = &mut spoken, if said.is_none() => {
                        said = Some(w);
                        this.cancel();
                    }
                }
            }
        };
        if let Some(w) = said.filter(|_| !cancel.is_cancelled()) {
            acted.ended = None;
            return vec![ContentBlock::text(format!(
                "Not run, or not all of it: the user is using the mouse and keyboard, and added: \"{w}\" See to that. Leave the screen \
to them until they are done; what needs no screen can go on."
            ))];
        }
        if let Some(o) = acted.ended {
            let _ = ended.send(o);
        }
        // Pages were fetched from the public web, and hold nothing of the
        // user's.
        if name.starts_with("web__") {
            return vec![ContentBlock::text(acted.text)];
        }
        let look = self.0.trouble.lock().unwrap_or_else(PoisonError::into_inner).note(acted.went, &what, &acted.text);
        let private = hands.observation().filter(|o| self.0.boundary.is_private(o)).map(withheld);
        let text = match private {
            Some(w) => self.leaving(&format!("{} {w}", says_and_shows(&acted.text).0)).await,
            None => {
                let text = self.leaving(&acted.text).await;
                match says_and_shows(&text) {
                    (says, Some(outline)) => format!("{says}\n\n{}{UNTRUSTED_NOTE}", self.tell(outline)),
                    (_, None) => text,
                }
            }
        };
        let mut answer = vec![ContentBlock::text(text)];
        if look && !cancel.is_cancelled() {
            tracing::info!(tool = name, went = ?acted.went, "looking into it");
            answer.extend(self.evidence(name, &mut hands, &cancel).await);
        } else if acted.came_over && !cancel.is_cancelled() {
            // Only a picture tells what is in it.
            answer.extend(self.whole_screen(&mut hands, &cancel).await);
        } else if acted.went != Went::NotRun && !cancel.is_cancelled() {
            answer.extend(self.what_words_do_not_tell(&mut hands).await);
        }
        answer
    }
}

/// The calls a list of steps stands for.
fn steps(args: &Value) -> Result<Vec<ToolCall>, String> {
    let list = args["steps"].as_array().filter(|l| !l.is_empty()).ok_or("Give the steps as a list.")?;
    if list.len() > MAX_STEPS {
        return Err(format!("At most {MAX_STEPS} steps in one go."));
    }
    list.iter()
        .enumerate()
        .map(|(i, step)| {
            let mut rest = step.as_object().cloned().unwrap_or_default();
            let name = rest.shift_remove("tool").and_then(|t| t.as_str().map(str::to_owned));
            let name = name.filter(|n| !n.is_empty() && n != STEPS).ok_or(format!("Step {} names no tool that can be a step.", i + 1))?;
            // An app's tool may have arguments of any name.
            if name.contains("__") && let Some(Value::Object(args)) = rest.shift_remove("args") {
                rest = args;
            }
            Ok(ToolCall { id: format!("step{i}"), name, arguments: Value::Object(rest).to_string() })
        })
        .collect()
}

/// The real words, wherever a stand-in is among the arguments.
fn reveal(b: &Boundary, v: Value) -> Value {
    match v {
        Value::String(s) => Value::String(b.reveal(&s)),
        Value::Array(a) => Value::Array(a.into_iter().map(|v| reveal(b, v)).collect()),
        Value::Object(o) => Value::Object(o.into_iter().map(|(k, v)| (k, reveal(b, v))).collect()),
        v => v,
    }
}

/// Any program on this computer can reach the port; only the brain knows the
/// token.
async fn only_with_the_token(State(expected): State<Arc<str>>, req: Request, next: Next) -> Result<Response, StatusCode> {
    let given = req.headers().get(header::AUTHORIZATION).map(|v| v.as_bytes()).unwrap_or_default();
    let same = given.len() == expected.len() && given.iter().zip(expected.as_bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0;
    if same { Ok(next.run(req).await) } else { Err(StatusCode::UNAUTHORIZED) }
}

impl ServerHandler for Server {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }

    async fn list_tools(&self, _: Option<PaginatedRequestParams>, _: RequestContext<RoleServer>) -> Result<ListToolsResult, ErrorData> {
        self.0.asked.send_modify(|n| *n += 1);
        Ok(ListToolsResult::with_all_items(self.0.tools.clone()))
    }

    async fn call_tool(&self, r: CallToolRequestParams, _: RequestContext<RoleServer>) -> Result<CallToolResponse, ErrorData> {
        let args = Value::Object(r.arguments.unwrap_or_default());
        let start = std::time::Instant::now();
        let answer = self.call(&r.name, args).await;
        tracing::info!(tool = %r.name, ms = start.elapsed().as_millis(), "used");
        Ok(CallToolResult::success(answer).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_picked_from_what_is_written() {
        let labels = ["Message from Siobhan Kelly, about lunch", "send", "Siobhan Kelly", "OK", "Qwen: the model"];
        assert_eq!(names(labels.into_iter()), "Message, Siobhan Kelly, Qwen");
        let many: Vec<String> = (0..100).map(|i| format!("Name{i}")).collect();
        assert_eq!(names(many.iter().map(String::as_str)).split(", ").count(), NAMES);
        assert_eq!(names([""].into_iter()), "");
    }

    #[tokio::test(start_paused = true)]
    async fn who_uses_the_mouse_is_heard_all_the_same() {
        let (holds, added) = (watch::Sender::new(false), watch::Sender::<String>::default());
        let second = Duration::from_secs(1);
        let mut heard = Box::pin(spoken_to(holds.subscribe(), added.subscribe()));
        added.send_replace("before".into());
        assert!(tokio::time::timeout(second, &mut heard).await.is_err(), "an action that runs is not stopped by words");
        holds.send_replace(true);
        assert!(tokio::time::timeout(second, &mut heard).await.is_err(), "nor by what was said before it had to wait");
        holds.send_replace(false);
        assert!(tokio::time::timeout(second, &mut heard).await.is_err());
        added.send_replace("while it ran on".into());
        assert!(tokio::time::timeout(second, &mut heard).await.is_err());
        holds.send_replace(true);
        assert!(tokio::time::timeout(second, &mut heard).await.is_err());
        added.send_replace("and look up breakfast".into());
        assert_eq!(tokio::time::timeout(second, &mut heard).await.expect("heard"), "and look up breakfast");
    }

    #[tokio::test(start_paused = true)]
    async fn nothing_is_changed_while_the_user_is_still_talking() {
        let cancel = CancellationToken::new();
        let (speak, speaking) = watch::channel(false);
        let added = watch::Sender::<String>::default();
        assert_eq!(hear_out(speaking.clone(), added.subscribe(), &cancel).await, None, "nobody is talking");

        speak.send_replace(true);
        let more = async {
            tokio::time::sleep(Duration::from_secs(3)).await;
            speak.send_replace(false);
            tokio::time::sleep(Duration::from_millis(200)).await;
            added.send_replace("apples and bread".into());
        };
        let (r, ()) = tokio::join!(hear_out(speaking.clone(), added.subscribe(), &cancel), more);
        assert!(r.is_some_and(|r| r.starts_with("Not run") && r.contains("apples and bread")));

        speak.send_replace(true);
        let cough = async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            speak.send_replace(false);
        };
        let (r, ()) = tokio::join!(hear_out(speaking.clone(), added.subscribe(), &cancel), cough);
        assert_eq!(r, None, "a noise holds nothing up");

        speak.send_replace(true);
        cancel.cancel();
        assert_eq!(hear_out(speaking, added.subscribe(), &cancel).await.as_deref(), Some("Stopped."));
    }

    #[test]
    fn what_does_not_work_is_looked_into_and_not_forgotten() {
        let mut t = Trouble::default();
        assert!(!t.note(Went::Unseen, "Clicking", "Done."), "copying shows nothing either");
        assert!(t.note(Went::Unseen, "Clicking", "Done."), "twice is odd");
        assert!(!t.note(Went::Well, "Clicking", "Done.") && t.why.is_none(), "it got past that");
        assert!(t.note(Went::Badly, "Clicking", "Failed: no such file\nmore") && t.why.as_deref() == Some("Failed: no such file"));
        assert!(!t.note(Went::NotRun, "Clicking", "BLOCKED") && t.why.is_some(), "a safety check settles nothing, and is no fault");
        t.note(Went::Well, "Clicking", "Done.");
        assert!(!t.note(Went::NotRun, "Clicking", "BLOCKED") && t.why.is_none());
        assert!(t.steps.iter().any(|s| s == "Clicking – FAILED: Failed: no such file"), "{:?}", t.steps);
        (0..50).for_each(|_| { t.note(Went::Well, "Typing", "Done."); });
        assert_eq!(t.steps.len(), STEPS_TOLD);
    }

    #[test]
    fn steps_become_calls() {
        let ok = json!({ "steps": [{ "tool": "click", "target": "e5" }, { "tool": "type_text", "text": "hi" }] });
        let calls = steps(&ok).expect("two calls");
        assert_eq!((calls[0].name.as_str(), calls[0].arguments.as_str()), ("click", r#"{"target":"e5"}"#));
        assert_eq!((calls[1].name.as_str(), calls[1].arguments.as_str()), ("type_text", r#"{"text":"hi"}"#));
        let app = json!({ "steps": [{ "tool": "web__read", "args": { "url": "https://a.example", "args": 1 } }, { "tool": "mail__list" }] });
        let calls = steps(&app).expect("two calls");
        assert_eq!((calls[0].arguments.as_str(), calls[1].arguments.as_str()), (r#"{"url":"https://a.example","args":1}"#, "{}"));
        for bad in [json!({}), json!({ "steps": [] }), json!({ "steps": [{ "target": "e1" }] }), json!({ "steps": [{ "tool": "steps" }] })] {
            assert!(steps(&bad).is_err(), "{bad}");
        }
        assert!(steps(&json!({ "steps": vec![json!({ "tool": "press" }); MAX_STEPS + 1] })).is_err());
    }
}
