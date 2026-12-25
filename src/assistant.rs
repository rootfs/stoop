//! The assistant: what the user says goes to the brain, what the brain says
//! is spoken, and each hears about the other in time.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Duration;

use agent_client_protocol::v1::schema::StopReason as TurnEnd;
use anyhow::Result;
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use stoop_app::speech::Speech;
use stoop_app::stack::Stack;
use stoop_app::talk::{Brain, Job, Request};
use stoop_core::agent::{Agent, AgentConfig, AgentEvent, AgentUi, CountdownEnd, Outcome, StopReason};
use stoop_core::model::NoModel;
use stoop_core::safety::{AuditSink, Checks};
use stoop_platform::{Approval, Platform};
use stoop_speech::voice::tone;
use stoop_speech::SentenceSplitter;

use crate::boundary::Boundary;
use crate::brain::{Approve, Copilot, Event, Setup};
use crate::config::Config;
use crate::crew::{Crew, Note};
use crate::doing::{Mark, Watch, aloud, still};
use crate::judge::Judge;
use crate::hands::{NAME, Served, Server};
use crate::shorter::Shorter;

/// How long a cancelled turn may take to end.
const WIND_DOWN: Duration = Duration::from_secs(3);
/// How long a new request waits for a reply nobody listens to any more.
/// Cancelling makes the CLI's next request a second or two slower, so up to
/// that long it is quicker to wait. It is mostly written by the time the user
/// has finished talking over it.
const RUN_OUT: Duration = Duration::from_millis(1200);
/// How long a reply that the user has talked over may take to end by itself.
/// Whether it is the user takes about a second to tell.
const LAST_WORDS: Duration = Duration::from_millis(1200);
/// How long telling the brain that it was cut off may take.
const MEND: Duration = Duration::from_millis(2500);
/// Sent before the user says anything, and heard by no one.
const WARM_UP: &str = "(The user has not said anything yet. Answer only: ready)";
/// The longest the user is kept waiting for that.
const WARMING: Duration = Duration::from_secs(8);
/// Work that has gone on for this long without a word is mentioned.
const QUIET: Duration = Duration::from_secs(15);
/// Sent when a helper is done and nothing else is going on.
const NEWS: &str = "(This is from the app: the user has said nothing new. Tell them now what came of it, in a sentence or two and in the \
language you two speak. If they wanted to see it, or something was to be done with it, do that too.)";
/// Told with what the user adds in the middle of work.
const ANOTHER: &str = "You are in the middle of something. If this changes that, go by it. If it is something else, do both: hand the \
one that needs no screen over with helper now, and go on with the other yourself.";
/// Sent when that happens in the middle of work.
const MEANWHILE: &str = "(This is from the app, while you work. Tell the user of it in a sentence, and go on with what you are doing.)";
/// Seconds before a tool of another MCP server runs, for the user to stop it.
const OTHER_TOOLS: u32 = 3;

/// The UI of whichever request is running, and where it asks for approval.
type Now = (Arc<dyn AgentUi>, Arc<dyn Platform>);
#[derive(Default)]
struct CurrentUi(RwLock<Option<Now>>, Arc<Watch>);

impl CurrentUi {
    fn get(&self) -> Option<Arc<dyn AgentUi>> {
        self.0.read().unwrap_or_else(PoisonError::into_inner).as_ref().map(|(ui, _)| ui.clone())
    }
    fn set(&self, ui: Arc<dyn AgentUi>, platform: Arc<dyn Platform>) {
        *self.0.write().unwrap_or_else(PoisonError::into_inner) = Some((ui, platform));
    }
    /// Touch ID or the password. Without anyone to ask, no.
    async fn in_person(&self, what: &str) -> bool {
        let platform = self.0.read().unwrap_or_else(PoisonError::into_inner).as_ref().map(|(_, p)| p.clone());
        match platform {
            Some(p) => matches!(p.presence().confirm(what).await, Ok(Approval::Approved)),
            None => false,
        }
    }
}

#[async_trait]
impl AgentUi for CurrentUi {
    async fn say(&self, text: &str) {
        if let Some(ui) = self.get() {
            ui.say(text).await;
        }
    }
    async fn countdown(&self, summary: &str, seconds: u32, cancel: CancellationToken) -> CountdownEnd {
        match self.get() {
            Some(ui) => ui.countdown(summary, seconds, cancel).await,
            None => CountdownEnd::Stopped,
        }
    }
    fn points(&self) -> bool {
        self.1.marks()
    }
    fn event(&self, e: AgentEvent) {
        if let AgentEvent::Pointing { at, label } = &e {
            self.1.mark(Mark { at: *at, label: label.clone() });
        }
        if let Some(ui) = self.get() {
            ui.event(e);
        }
    }
}

/// `text` without marks for bold, italics, code and links, which are not
/// words.
fn unmarked(text: &str) -> String {
    let mut c: Vec<char> = text.chars().collect();
    // [words](address)
    while let Some(mid) = c.windows(2).position(|w| w == [']', '(']) {
        let (Some(from), Some(to)) = (c[..mid].iter().rposition(|&x| x == '['), c[mid..].iter().position(|&x| x == ')')) else { break };
        c.drain(mid..=mid + to);
        c.remove(from);
    }
    let mark = |i: usize| {
        let near = |j: Option<usize>| j.and_then(|j| c.get(j)).copied().unwrap_or(' ');
        let (before, after) = (near(i.checked_sub(1)), near(Some(i + 1)));
        // "3 * 4" and "3*4" are sums.
        c[i] == '`' || c[i] == '*' && !(before.is_whitespace() && after.is_whitespace() || before.is_numeric() && after.is_numeric())
    };
    (0..c.len()).filter(|&i| !mark(i)).map(|i| c[i]).collect()
}

/// What the user heard of a reply that was cut off.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CutOff(String);

/// The most that is told of what was heard before a cut, from the end.
const HEARD_LAST: usize = 300;

/// The start of a reply the CLI dropped from the conversation when it was
/// cancelled. Without it the model denies having said any of it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Lost(String);
/// Characters of such a reply that are given back.
const GIVEN_BACK: usize = 400;

struct Parts {
    brain: Arc<Copilot>,
    hands: Server,
    _served: Served,
}

pub struct Assistant {
    stack: Stack,
    config: Config,
    boundary: Arc<Boundary>,
    ui: Arc<CurrentUi>,
    parts: tokio::sync::OnceCell<Parts>,
    watch: Arc<Watch>,
    crew: Arc<Crew>,
    /// Told to the brain with the next request.
    cut_off: Mutex<Option<CutOff>>,
    /// Counts the times the user cut in: what a reply says after that is not
    /// for them any more.
    cuts: AtomicU64,
    /// A reply that was cut off and is still being written.
    running_out: tokio::sync::Mutex<Option<(Turn, String, Duration)>>,
    lost: Mutex<Option<Lost>>,
    /// Words of what the user says next that may be others.
    doubtful: Mutex<Vec<String>>,
    shorter: Shorter,
}

type Turn = tokio::task::JoinHandle<Result<TurnEnd>>;

impl std::fmt::Debug for Assistant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Assistant").field("config", &self.config).finish_non_exhaustive()
    }
}

/// Said with everything that was heard rather than typed. As a standing
/// instruction it is forgotten; beside the words, a quick model makes sense of
/// nearly twice as many misheard ones.
const HEARD: &str = "Heard by a speech recogniser, which mixes up words that sound alike. If this does not follow from what \
was said before, say it aloud to yourself and take the similar-sounding words that do.";

/// The next message to the brain.
fn message(words: &str, spoken: bool, place: Option<&str>, cut_off: Option<CutOff>, lost: Option<Lost>, doubtful: &[String]) -> String {
    let mut notes = Vec::new();
    if let Some(Lost(reply)) = lost.filter(|l| !l.0.trim().is_empty()) {
        let start: String = reply.trim().chars().take(GIVEN_BACK).collect();
        notes.push(format!("Your last reply was stopped and is missing above. You were saying: \"{start}…\""));
    }
    if let Some(CutOff(heard)) = cut_off {
        notes.push(match heard.trim() {
            "" => "The user cut in before hearing any of your last reply.".to_owned(),
            h => match h.char_indices().rev().nth(HEARD_LAST) {
                Some((i, _)) => format!("The user cut in. The last they heard of your reply: \"…{}\"", &h[i..]),
                None => format!("The user cut in. Of your last reply they heard only: \"{h}\""),
            },
        });
    }
    if let Some(p) = place {
        notes.push(format!("{}.", p.trim_end_matches('.')));
    }
    if spoken {
        notes.push(HEARD.to_owned());
        if !doubtful.is_empty() {
            notes.push(format!("It is not sure of: {}.", doubtful.join(", ")));
        }
    }
    if notes.is_empty() { words.to_owned() } else { format!("({})\n\n{words}", notes.join(" ")) }
}

/// What a conversation is made of: the reviewer and the assistant go by the
/// same boundary.
pub async fn prepare(config: &Config) -> Result<(Stack, Arc<Boundary>)> {
    let guards = stoop_app::stack::guards().await?;
    let boundary = Arc::new(Boundary::new(guards.0.clone(), &config.private));
    let folder = crate::config::folder()?.join("review");
    let judge = Arc::new(Judge::new(config.copilot.clone(), folder, boundary.clone()));
    if config.safety == Checks::Full {
        let judge = judge.clone();
        tokio::spawn(async move {
            if let Err(e) = judge.ready().await {
                tracing::warn!(error = %format!("{e:#}"), "no reviewer yet");
            }
        });
    }
    let speech = Speech::find(&config.speech, &config.voice_server()).await?;
    let mut stack = stoop_app::stack::build(speech, config.countdown, guards, judge).await?;
    stack.platform = stoop_app::scope::limited(stack.platform, &config.apps)?;
    stack.gate.set_checks(config.safety);
    Ok((stack, boundary))
}

impl Assistant {
    /// `boundary` is the one the stack's reviewer goes by.
    pub fn new(stack: Stack, config: Config, boundary: Arc<Boundary>) -> Self {
        Self { stack, config, boundary, ui: Arc::default(), parts: tokio::sync::OnceCell::new(), watch: Arc::default(), crew: Crew::new(Arc::default()), cut_off: Mutex::default(), cuts: AtomicU64::new(0), running_out: tokio::sync::Mutex::default(), lost: Mutex::default(), doubtful: Mutex::default(), shorter: Shorter::default() }
    }

    /// Has `watch` told what the hands do.
    #[must_use]
    pub fn watched(mut self, watch: Arc<Watch>) -> Self {
        self.crew = Crew::new(watch.clone());
        self.ui = Arc::new(CurrentUi(RwLock::default(), watch.clone()));
        self.watch = watch;
        self
    }

    /// The user stops all that goes on beside the conversation.
    pub fn stop_helpers(&self) {
        self.crew.stop_all();
    }

    /// Starts the brain and the hands, and has the model read its
    /// instructions once. The first real answer then comes in a third of the
    /// time.
    pub async fn warm_up(&self, platform: Arc<dyn Platform>) -> Result<()> {
        let parts = self.parts(platform).await?;
        let start = std::time::Instant::now();
        let (_unheard, mut turn) = parts.brain.prompt(WARM_UP.to_owned());
        match tokio::time::timeout(WARMING, &mut turn).await {
            Ok(r) => {
                r??;
            }
            Err(_) => {
                parts.brain.cancel();
                let _ = tokio::time::timeout(WIND_DOWN, turn).await;
            }
        }
        tracing::info!(ms = start.elapsed().as_millis(), tokens = parts.brain.size(), "warm");
        Ok(())
    }

    /// The conversation's id, once there is one.
    pub fn session(&self) -> Option<String> {
        self.shorter.before().or_else(|| self.parts.get().map(|p| p.brain.session()))
    }

    async fn parts(&self, platform: Arc<dyn Platform>) -> Result<&Parts> {
        self.parts
            .get_or_try_init(|| async {
                let s = &self.stack;
                let agent = Agent {
                    platform,
                    model: Arc::new(NoModel),
                    gate: s.gate.clone(),
                    injection: Some(s.injection.clone()),
                    audit: Some(s.audit.clone() as Arc<dyn AuditSink>),
                    memory: None,
                    ui: self.ui.clone(),
                    config: AgentConfig { dry_run: self.config.dry_run, ..AgentConfig::default() },
                };
                let hands = Server::new(agent, self.boundary.clone(), self.watch.clone(), Some(s.speech.clone()), &self.crew).await;
                let served = hands.serve().await?;
                let setup = Setup {
                    command: self.config.copilot.clone(),
                    model: self.config.model.clone(),
                    effort: self.config.effort.clone(),
                    folder: self.config.workspace(NAME)?,
                    agent: crate::config::AGENT.into(),
                    hands: served.at.clone(),
                    resume: self.config.resume.clone(),
                };
                let (ui, gate) = (self.ui.clone(), s.gate.clone());
                let approve: Approve = Arc::new(move |call| {
                    let (ui, checks) = (ui.clone(), gate.checks());
                    Box::pin(async move {
                        let tool = call.what;
                        match asks(checks, call.grave) {
                            Asks::Nothing => true,
                            // Nobody could stop what they do not know of.
                            _ if call.beside => false,
                            Asks::Touch => ui.in_person(&format!("run: {tool}")).await,
                            Asks::Wait => {
                                ui.countdown(&format!("use {tool}"), OTHER_TOOLS, CancellationToken::new()).await == CountdownEnd::Elapsed
                            }
                        }
                    })
                });
                let brain = match Copilot::start(&setup, approve.clone()).await {
                    // It may have been deleted, or be too old to read.
                    Err(e) if setup.resume.is_some() => {
                        tracing::warn!(error = %format!("{e:#}"), "beginning a new conversation");
                        Copilot::start(&Setup { resume: None, ..setup.clone() }, approve).await?
                    }
                    r => r?,
                };
                if setup.resume.as_ref().is_none_or(|id| *id != brain.session()) {
                    self.shorter.is_new();
                }
                tracing::info!(model = %setup.model, session = %brain.session(), tokens = brain.size(), "ready");
                let brain = Arc::new(brain);
                self.crew.serve(&brain, hands.clone(), s.platform.clone());
                if Shorter::is_long(&brain) {
                    self.shorter.recall(&brain, &self.boundary).await?;
                }
                Ok(Parts { brain, hands, _served: served })
            })
            .await
    }

    /// Stops listening to a turn. Work is cancelled; mere talk is left to
    /// run out, unheard, since its hands are tied with the request it was for.
    async fn drop_turn(&self, brain: &Copilot, turn: Turn, said: &str, working: bool) {
        if working {
            self.cancel(brain, turn, said).await;
        } else {
            *self.running_out.lock().await = Some((turn, said.to_owned(), RUN_OUT));
        }
    }

    async fn cancel(&self, brain: &Copilot, mut turn: Turn, said: &str) {
        brain.cancel();
        // The CLI forgets that part, and what was on the screen with it.
        if let Some(p) = self.parts.get() {
            p.hands.forget_screen();
        }
        let _ = tokio::time::timeout(WIND_DOWN, &mut turn).await;
        *self.lost.lock().unwrap_or_else(PoisonError::into_inner) = Some(Lost(said.to_owned()));
    }

    /// The user is talking over a long reply. Stops it now, and tells the
    /// brain what they heard of it, while they still talk: after a stop the
    /// CLI has forgotten the reply and is slow to answer once, and this way
    /// it is not their answer that waits.
    async fn mend(&self, brain: &Copilot, turn: Turn, said: &str) {
        self.cancel(brain, turn, said).await;
        let lost = self.lost.lock().unwrap_or_else(PoisonError::into_inner).take();
        let cut_off = self.cut_off.lock().unwrap_or_else(PoisonError::into_inner).take();
        let note = message("(They are still talking, and their words come next. Answer only: ok)", false, None, cut_off, lost, &[]);
        let Ok(note) = self.boundary.conceal(&note).await else { return };
        let (_, turn) = brain.prompt(note);
        *self.running_out.lock().await = Some((turn, String::new(), MEND));
    }

    fn doubts(&self) -> Vec<String> {
        std::mem::take(&mut self.doubtful.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// Makes way for the next prompt.
    async fn make_way(&self, brain: &Copilot) {
        if let Some((mut turn, said, most)) = self.running_out.lock().await.take()
            && tokio::time::timeout(most, &mut turn).await.is_err()
        {
            self.cancel(brain, turn, &said).await;
        }
    }

    async fn go(&self, mut job: Job) -> Result<Outcome> {
        let parts = self.parts(job.platform.clone()).await?;
        self.ui.set(job.ui.clone(), job.platform.clone());
        let news = matches!(job.request, Request::News);
        let spoken = news || matches!(job.request, Request::Spoken(_));
        let words = match job.request {
            Request::News if self.crew.has_news() => NEWS.to_owned(),
            Request::News => String::new(),
            Request::Text(ref mut t) | Request::Pictured(ref mut t, _) => std::mem::take(t),
            Request::Spoken(ref mut s) => tokio::select! {
                t = &mut s.transcript => t.unwrap_or_default(),
                () = job.cancel.cancelled() => return Ok(Outcome::Stopped(StopReason::Cancelled)),
            },
        };
        if words.trim().is_empty() {
            return Ok(Outcome::Replied(String::new()));
        }
        let mut said = String::new();
        let r = self.work(&mut job, parts, spoken, news, words.clone(), &mut said).await;
        self.shorter.went(&words, &said);
        if matches!(r, Ok(Outcome::Done(_) | Outcome::Replied(_))) && self.running_out.lock().await.is_none() {
            self.shorter.begin(&parts.brain, &self.boundary).await;
        }
        r
    }

    async fn work(&self, job: &mut Job, parts: &Parts, spoken: bool, news: bool, words: String, said: &mut String) -> Result<Outcome> {
        // What the user said last: it is still for that, and in that language.
        let mut asked_for = if news { parts.hands.request().await } else { words.clone() };
        let mut reports = self.crew.news();
        let mut ended = parts.hands.begin(&asked_for, job.platform.clone(), job.user_speaking.clone(), job.cancel.clone()).await;
        let mut picture = match job.request {
            Request::Pictured(_, ref p) => Some(parts.hands.given(p.clone()).await.map_err(|e| anyhow::anyhow!("the picture could not be checked for personal data, so it was not sent: {e}"))?),
            _ => None,
        };
        let mut next = words;
        let mut acted = false;
        let mut spoke = std::time::Instant::now();
        // What it is sent next is a word of ours, not the user's.
        let mut ours = news;
        let mut pressed = false;
        'turn: loop {
            self.make_way(&parts.brain).await;
            let since = self.shorter.take(&parts.brain).await;
            if since.is_some() {
                parts.hands.forget_screen();
            }
            let lost = self.lost.lock().unwrap_or_else(PoisonError::into_inner).take();
            let cut_off = self.cut_off.lock().unwrap_or_else(PoisonError::into_inner).take();
            let place = match parts.hands.blind().await {
                Some(b) => Some(format!("Know before you begin that {b} Use those, and do not try the screen. If only the screen would do, say so.")),
                None => job.platform.apps().frontmost().ok().map(|a| format!("In front on the Mac: {}", a.name)),
            };
            let text = message(&next, spoken && !std::mem::take(&mut ours), place.as_deref(), cut_off, lost, &self.doubts());
            let mut note = self.crew.note(&Note::default());
            let text = self.boundary.conceal(&format!("{}{text}", since.unwrap_or_default())).await;
            let text = text.map_err(|e| anyhow::anyhow!("what you said could not be checked for personal data: {e}"))?;
            // Helpers' reports are the brain's own words. With names and places
            // hidden in them it could not go on with them.
            let mut text = format!("{}{text}", note.text);
            let sent = picture.take().map(|(p, about)| {
                text.push_str(&about);
                p
            });
            let asked = std::time::Instant::now();
            let mut first = true;
            self.shorter.heard("User", &text);
            let (mut events, turn) = parts.brain.prompt_with(text, sent);
            let mut sentences = SentenceSplitter::new();
            // Words since the last action: while it talks, more from the
            // user has to stop it; while it works, it can take more in.
            let mut talking = false;
            let mut working = false;
            let mut cuts = self.cuts.load(Ordering::Relaxed);
            let mut talked_over: Option<std::time::Instant> = None;
            // Written since someone cut in, and dropped if it was the user.
            let mut held = String::new();
            let mut tick = tokio::time::interval(Duration::from_millis(100));
            loop {
                tokio::select! {
                    // What it said comes before what it did and how it ended.
                    biased;
                    () = job.cancel.cancelled() => {
                        // When they had not finished, it has hardly begun
                        // to answer, and waiting for its end is lost.
                        let now = working || job.went_on.load(Ordering::Acquire);
                        self.drop_turn(&parts.brain, turn, said, now).await;
                        return Ok(Outcome::Stopped(StopReason::Cancelled));
                    }
                    Some(o) = ended.recv() => {
                        self.drop_turn(&parts.brain, turn, said, true).await;
                        return Ok(o);
                    }
                    Some(s) = job.steer.recv() => {
                        parts.hands.also(&s.text).await;
                        asked_for.clone_from(&s.text);
                        let more = self.boundary.conceal(&message(&s.text, spoken, working.then_some(ANOTHER), None, None, &self.doubts())).await.map_err(|e| anyhow::anyhow!("{e}"))?;
                        if !talking && parts.brain.add(&more).await {
                            self.shorter.heard("User", &more);
                            cuts = self.cuts.load(Ordering::Relaxed);
                            held.clear();
                            continue;
                        }
                        self.drop_turn(&parts.brain, turn, said, working).await;
                        next = s.text;
                        continue 'turn;
                    }
                    Ok(()) = reports.changed(), if working => {
                        let more = self.crew.note(&note);
                        let text = format!("{}{MEANWHILE}", more.text);
                        if more.has_reports() && self.crew.has_news() && parts.brain.add(&text).await {
                            self.shorter.heard("The app", &text);
                            note.and(more);
                        }
                    }
                    _ = tick.tick(), if talking => {
                        if self.cuts.load(Ordering::Relaxed) == cuts {
                            talked_over = None;
                            for s in sentences.push(&std::mem::take(&mut held)) {
                                self.say(&job.ui, &s, said).await;
                            }
                        } else if talked_over.get_or_insert_with(std::time::Instant::now).elapsed() > LAST_WORDS {
                            tracing::info!("stopped while the user talks");
                            self.mend(&parts.brain, turn, said).await;
                            return Ok(Outcome::Replied(said.clone()));
                        }
                    }
                    e = events.recv() => match e {
                        Some(Event::Words(w)) => {
                            if !talking {
                                self.shorter.heard("You", "");
                            }
                            self.shorter.more(&w);
                            talking = true;
                            working = false;
                            if std::mem::take(&mut first) {
                                tracing::info!(ms = asked.elapsed().as_millis(), "first words");
                            }
                            // The user has talked over this.
                            held.push_str(&w);
                            if self.cuts.load(Ordering::Relaxed) != cuts {
                                continue;
                            }
                            for s in sentences.push(&std::mem::take(&mut held)) {
                                spoke = std::time::Instant::now();
                                self.say(&job.ui, &s, said).await;
                            }
                        }
                        Some(Event::Acting(tool, args)) => {
                            talking = false;
                            working = true;
                            acted = true;
                            tracing::debug!(%tool, "acting");
                            self.shorter.heard("You used", &format!("{tool} {args}"));
                            if let Some(s) = sentences.finish() {
                                spoke = std::time::Instant::now();
                                self.say(&job.ui, &s, said).await;
                            }
                            // Told to say what it begins, a quick model often
                            // just begins, and the user hears nothing for as
                            // long as the work takes.
                            let tool = tool.strip_prefix(&format!("{NAME}-")).unwrap_or(&tool);
                            if said.is_empty()
                                && spoken
                                && self.cuts.load(Ordering::Relaxed) == cuts
                                && let Some(s) = aloud(tool, &args, &asked_for)
                            {
                                spoke = std::time::Instant::now();
                                self.say(&job.ui, &s, said).await;
                            } else if spoken
                                && spoke.elapsed() > QUIET
                                && self.cuts.load(Ordering::Relaxed) == cuts
                                && let Some(s) = still(&asked_for)
                            {
                                spoke = std::time::Instant::now();
                                job.ui.say(s).await;
                            }
                        }
                        Some(Event::Got(text)) => self.shorter.heard("It gave", &text),
                        None => break,
                    }
                }
            }
            let mut late = None;
            if !held.is_empty() {
                // The rest was written before it is known who cut in.
                let until = std::time::Instant::now() + LAST_WORDS;
                while late.is_none() && self.cuts.load(Ordering::Relaxed) != cuts && std::time::Instant::now() < until && !job.cancel.is_cancelled() {
                    late = tokio::time::timeout(Duration::from_millis(50), job.steer.recv()).await.ok().flatten();
                }
                if self.cuts.load(Ordering::Relaxed) == cuts {
                    for s in sentences.push(&held) {
                        self.say(&job.ui, &s, said).await;
                    }
                }
            }
            if let Some(s) = sentences.finish().filter(|_| self.cuts.load(Ordering::Relaxed) == cuts) {
                self.say(&job.ui, &s, said).await;
            }
            tracing::info!(ms = asked.elapsed().as_millis(), "answered");
            let end = turn.await??;
            if !matches!(end, TurnEnd::Cancelled) {
                self.crew.told(&note);
            }
            // What they added just as it ended.
            if let Some(s) = late.or_else(|| job.steer.try_recv().ok()) {
                parts.hands.also(&s.text).await;
                asked_for.clone_from(&s.text);
                next = s.text;
                continue 'turn;
            }
            // Reporting that something failed is not the end of it: it is to
            // find out why, once, unless it has asked the user.
            let undone = parts.hands.left_undone();
            if let Some(why) = undone.filter(|_| !pressed && !asks_something(said) && self.cuts.load(Ordering::Relaxed) == cuts)
                && !matches!(end, TurnEnd::Cancelled | TurnEnd::Refusal)
            {
                tracing::info!(%why, "not leaving it at that");
                (next, ours, pressed) = (left_at_that(&why), true, true);
                continue 'turn;
            }
            return Ok(match end {
                TurnEnd::Cancelled => Outcome::Stopped(StopReason::Cancelled),
                TurnEnd::Refusal => Outcome::Stopped(StopReason::Model("it declined".into())),
                _ if acted => Outcome::Done(said.clone()),
                _ => Outcome::Replied(said.clone()),
            });
        }
    }

    async fn say(&self, ui: &Arc<dyn AgentUi>, sentence: &str, said: &mut String) {
        // Spoken here, so the real words are back in it.
        let s = self.boundary.reveal(&unmarked(sentence.trim()));
        if s.is_empty() {
            return;
        }
        if !tone(&s).0.is_empty() {
            tracing::debug!(tone = tone(&s).0, "a sentence of its own tone");
        }
        ui.say(&s).await;
        if !said.is_empty() {
            said.push(' ');
        }
        // The tone is for the voice only.
        said.push_str(tone(&s).1);
    }
}

#[async_trait]
impl Brain for Assistant {
    fn interrupted(&self, heard: &str) {
        self.cuts.fetch_add(1, Ordering::Relaxed);
        *self.cut_off.lock().unwrap_or_else(PoisonError::into_inner) = Some(CutOff(heard.to_owned()));
    }

    fn heard_only(&self, heard: &str) {
        // Unless it was told already.
        if let Some(c) = self.cut_off.lock().unwrap_or_else(PoisonError::into_inner).as_mut() {
            tracing::debug!(guessed = %c.0, %heard, "heard until the cut");
            heard.clone_into(&mut c.0);
        }
    }

    fn doubtful(&self, words: &[String]) {
        self.doubtful.lock().unwrap_or_else(PoisonError::into_inner).extend_from_slice(words);
    }

    fn has_news(&self) -> bool {
        self.crew.has_news()
    }

    fn not_interrupted(&self) {
        if self.cuts.load(Ordering::Relaxed) > 0 {
            self.cuts.fetch_sub(1, Ordering::Relaxed);
        }
        *self.cut_off.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    async fn run(&self, job: Job) -> Outcome {
        self.go(job).await.unwrap_or_else(|e| {
            tracing::warn!(error = %format!("{e:#}"), "the request failed");
            Outcome::Stopped(StopReason::Model(format!("{e:#}")))
        })
    }
}

fn asks_something(said: &str) -> bool {
    said.trim_end().ends_with(['?', '？'])
}

fn left_at_that(why: &str) -> String {
    format!(
        "(This is from the app, not the user.) What was asked is not done yet: the last step did not work ({why}). Do not leave it \
at that. Take a picture of the screen, find the cause, and put it right or take another way. If only the user can settle it, \
tell them what you see and ask one clear question. Do not say again what they have been told."
    )
}

/// What another server's tool needs before it runs.
#[derive(Debug, PartialEq)]
enum Asks {
    Nothing,
    Wait,
    Touch,
}

fn asks(checks: Checks, grave: bool) -> Asks {
    match (checks, grave) {
        (Checks::Off, _) => Asks::Nothing,
        (_, true) => Asks::Touch,
        (_, false) => Asks::Wait,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_the_checks_off_other_servers_tools_ask_nothing_either() {
        assert_eq!([true, false].map(|grave| asks(Checks::Off, grave)), [Asks::Nothing, Asks::Nothing]);
        for c in [Checks::Quick, Checks::Full] {
            assert_eq!([true, false].map(|grave| asks(c, grave)), [Asks::Touch, Asks::Wait]);
        }
    }

    #[test]
    fn marks_are_not_read_out() {
        assert_eq!(unmarked("From *The Three Princes*, a **bold** `tale`."), "From The Three Princes, a bold tale.");
        assert_eq!(unmarked("See [the page](https://a.example/x_(y) and [email-1]."), "See the page and [email-1].");
        assert_eq!(unmarked("3 * 4 and 3*4"), "3 * 4 and 3*4");
    }

    #[test]
    fn the_brain_is_told_what_was_heard_of_a_reply_that_was_cut_off() {
        assert_eq!(message("hello", false, None, None, None, &[]), "hello");
        assert!(message("hello", true, None, None, None, &[]).starts_with("(Heard by a speech recogniser"));
        let m = message("and at sunset?", false, Some("In front on the Mac: Safari"), Some(CutOff("The sky is".into())), None, &[]);
        assert!(m.starts_with("(The user cut in. Of your last reply they heard only: \"The sky is\" In front on the Mac: Safari.)"), "{m}");
        assert!(m.ends_with("\n\nand at sunset?"));
        let m = message("go on", false, None, Some(CutOff("Once".into())), Some(Lost("Once upon a time".into())), &[]);
        assert!(m.contains("missing above. You were saying: \"Once upon a time…\"") && m.contains("heard only: \"Once\""), "{m}");
        assert_eq!(message("hi", false, None, None, Some(Lost(String::new())), &[]), "hi", "nothing was lost");
        assert!(message("stop", false, None, Some(CutOff(" ".into())), None, &[]).contains("before hearing any"));
        let long = format!("Once. {}The end was", "And on it went. ".repeat(60));
        let m = message("go on", false, None, Some(CutOff(long)), None, &[]);
        assert!(m.contains("The end was\"") && !m.contains("Once.") && m.len() < 500, "{m}");
        let m = message("write to Dena", true, None, None, None, &["Dena".into()]);
        assert!(m.contains("not sure of: Dena."), "{m}");
    }
}
