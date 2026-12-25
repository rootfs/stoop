//! A door for the user's own phone: it asks, with a picture if it likes, and
//! this Mac does it.
//!
//! It is open only while `stoop phone` runs. The phone is let in once, with a
//! code that is good for a few minutes, and gets a key of its own. It knows
//! this Mac by its certificate, which the code names, so nobody between the two
//! can take its place. What is risky waits for a tap on the phone, however
//! long the Mac's own countdown is, and without one it is not done.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use async_trait::async_trait;
use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine;
use base64::engine::general_purpose::{STANDARD as BASE64, URL_SAFE_NO_PAD as BASE64_URL};
use rand::RngCore;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use futures::StreamExt;
use stoop_core::agent::Steer;
use stoop_core::model::{TextToSpeech, Voice};
use stoop_app::talk::{Brain, Job, Request as Asked};
use stoop_core::agent::{AgentEvent, AgentUi, CountdownEnd, Outcome, StopReason};
use stoop_platform::Platform;
use tokio::sync::{mpsc, oneshot, watch};
use tokio_util::sync::CancellationToken;

pub const PORT: u16 = 47813;
/// How long a new phone can be let in.
const PAIRING: Duration = Duration::from_secs(300);
/// A picture of a phone has a few MB.
const MOST: usize = 32 << 20;
/// How long a risky action waits for the tap.
const TAP: Duration = Duration::from_secs(60);
/// Tells the phone, and shows us, that the other is still there.
const TICK: Duration = Duration::from_secs(3);

fn secret() -> String {
    let mut b = [0u8; 32];
    rand::rng().fill_bytes(&mut b);
    BASE64_URL.encode(b)
}

fn digest(of: &[u8]) -> String {
    Sha256::digest(of).iter().map(|b| format!("{b:02x}")).collect()
}

/// Takes as long wherever they differ.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}

/// Written so that no other user of this Mac can read it.
fn keep(path: &Path, what: &[u8]) -> Result<()> {
    use std::io::Write;
    let new = path.with_extension("new");
    let _ = std::fs::remove_file(&new);
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&new).with_context(|| format!("writing {}", new.display()))?;
    f.write_all(what)?;
    f.sync_all()?;
    std::fs::rename(&new, path).with_context(|| format!("writing {}", path.display()))
}

/// A phone that was let in. Its key is not kept, only what tells it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phone {
    pub name: String,
    key: String,
}

/// The phones that were let in, and what this Mac shows them.
#[derive(Debug)]
pub struct Known {
    folder: PathBuf,
    phones: Mutex<Vec<Phone>>,
    code: Mutex<Option<(String, Instant)>>,
}

impl Known {
    pub fn in_folder(folder: PathBuf) -> Result<Self> {
        let file = folder.join("phones.json");
        let phones = match std::fs::read(&file) {
            Ok(b) => serde_json::from_slice(&b).with_context(|| format!("reading {}", file.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e).with_context(|| format!("reading {}", file.display())),
        };
        Ok(Self { folder, phones: Mutex::new(phones), code: Mutex::default() })
    }

    pub fn names(&self) -> Vec<String> {
        self.phones.lock().unwrap_or_else(PoisonError::into_inner).iter().map(|p| p.name.clone()).collect()
    }

    pub fn forget_all(&self) -> Result<()> {
        self.phones.lock().unwrap_or_else(PoisonError::into_inner).clear();
        keep(&self.folder.join("phones.json"), b"[]")
    }

    /// A code for one new phone. An earlier one is good no more.
    pub fn new_code(&self) -> String {
        let code = secret();
        *self.code.lock().unwrap_or_else(PoisonError::into_inner) = Some((code.clone(), Instant::now() + PAIRING));
        code
    }

    /// The key for a phone that has the code. The code is good once.
    fn let_in(&self, code: &str, name: &str) -> Result<Option<String>> {
        {
            let mut now = self.code.lock().unwrap_or_else(PoisonError::into_inner);
            if !now.as_ref().is_some_and(|(c, until)| same(c, code) && Instant::now() < *until) {
                return Ok(None);
            }
            *now = None;
        }
        let key = secret();
        let name: String = name.chars().filter(|c| !c.is_control()).take(40).collect();
        let mut phones = self.phones.lock().unwrap_or_else(PoisonError::into_inner);
        phones.push(Phone { name, key: digest(key.as_bytes()) });
        keep(&self.folder.join("phones.json"), &serde_json::to_vec_pretty(&*phones)?)?;
        Ok(Some(key))
    }

    fn knows(&self, key: &str) -> bool {
        let key = digest(key.as_bytes());
        self.phones.lock().unwrap_or_else(PoisonError::into_inner).iter().fold(false, |known, p| known | same(&p.key, &key))
    }

    /// The certificate and its key, made the first time.
    fn certificate(&self) -> Result<(Vec<u8>, Vec<u8>)> {
        let (cert, key) = (self.folder.join("phone-cert.der"), self.folder.join("phone-key.der"));
        if let (Ok(c), Ok(k)) = (std::fs::read(&cert), std::fs::read(&key)) {
            return Ok((c, k));
        }
        let made = rcgen::generate_simple_self_signed(vec!["stoop.local".to_owned()])?;
        let (c, k) = (made.cert.der().to_vec(), made.signing_key.serialize_der());
        keep(&key, &k)?;
        keep(&cert, &c)?;
        Ok((c, k))
    }
}

/// What the phone needs to find this Mac, know it and be let in.
pub fn link(hosts: &[String], port: u16, certificate: &str, code: &str) -> String {
    format!("stoop://pair?hosts={}&port={port}&cert={certificate}&code={code}", hosts.join(","))
}

/// Where this Mac can be reached: by its name at home, and by the addresses it
/// has, also in a private network such as Tailscale's.
fn hosts(only: Option<IpAddr>) -> Vec<String> {
    if let Some(ip) = only.filter(|ip| !ip.is_unspecified()) {
        return vec![ip.to_string()];
    }
    let name = std::process::Command::new("/usr/sbin/scutil").args(["--get", "LocalHostName"]).output().ok();
    let name = name.and_then(|o| String::from_utf8(o.stdout).ok()).map(|n| n.trim().to_owned()).filter(|n| !n.is_empty());
    let mut all: Vec<String> = name.map(|n| format!("{n}.local")).into_iter().collect();
    let addresses = if_addrs::get_if_addrs().unwrap_or_default();
    all.extend(addresses.iter().filter(|a| !a.is_loopback() && !a.is_link_local()).map(if_addrs::Interface::ip).filter(IpAddr::is_ipv4).map(|ip| ip.to_string()));
    all.truncate(6);
    all
}

/// Says sentences one after the other, in the voice this Mac has.
#[derive(Clone)]
pub struct Mouth {
    pub tts: Arc<dyn TextToSpeech>,
    pub voice: Voice,
}

impl std::fmt::Debug for Mouth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mouth").field("voice", &self.voice).finish_non_exhaustive()
    }
}

impl Mouth {
    /// The sound of a sentence, as a WAV file.
    async fn say(&self, sentence: &str, cancel: &CancellationToken) -> Result<Vec<u8>> {
        let (tone, text) = stoop_speech::voice::tone(sentence);
        let voice = Voice { tone: tone.to_owned(), ..self.voice.clone() };
        let mut sound = self.tts.speak(text, &voice, cancel.clone()).await?;
        let (mut rate, mut all) = (24_000, Vec::new());
        while let Some(p) = sound.next().await {
            let p = p?;
            rate = p.sample_rate;
            all.extend(p.samples);
        }
        anyhow::ensure!(!all.is_empty() && !cancel.is_cancelled(), "no sound");
        Ok(wav(rate, &all))
    }
}

fn wav(rate: u32, samples: &[f32]) -> Vec<u8> {
    let len = u32::try_from(samples.len() * 2).unwrap_or(u32::MAX - 36);
    let mut w = Vec::with_capacity(44 + samples.len() * 2);
    w.extend(b"RIFF");
    w.extend((36 + len).to_le_bytes());
    w.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    w.extend(rate.to_le_bytes());
    w.extend((rate * 2).to_le_bytes());
    w.extend(b"\x02\0\x10\0data");
    w.extend(len.to_le_bytes());
    #[allow(clippy::cast_possible_truncation)]
    w.extend(samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
    w
}

/// What the brain says and does, sent to the phone as it happens.
struct Screen {
    /// What is still to be said aloud, if the phone wants to hear it.
    aloud: Option<mpsc::UnboundedSender<String>>,
    out: mpsc::UnboundedSender<serde_json::Value>,
    waiting: Arc<Mutex<HashMap<u64, oneshot::Sender<bool>>>>,
    next: Arc<AtomicU64>,
}

impl Screen {
    fn tell(&self, v: serde_json::Value) {
        let _ = self.out.send(v);
    }
}

#[async_trait]
impl AgentUi for Screen {
    async fn say(&self, text: &str) {
        self.tell(json!({ "said": stoop_speech::voice::tone(text).1 }));
        if let Some(a) = &self.aloud {
            let _ = a.send(text.to_owned());
        }
    }

    async fn countdown(&self, summary: &str, _: u32, cancel: CancellationToken) -> CountdownEnd {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let (tx, answer) = oneshot::channel();
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner).insert(id, tx);
        tracing::info!("waiting for the phone to allow it");
        self.tell(json!({ "allow": { "id": id, "what": summary, "seconds": TAP.as_secs() } }));
        let allowed = tokio::select! {
            a = tokio::time::timeout(TAP, answer) => matches!(a, Ok(Ok(true))),
            () = cancel.cancelled() => false,
        };
        self.waiting.lock().unwrap_or_else(PoisonError::into_inner).remove(&id);
        self.tell(json!({ "settled": { "id": id, "allowed": allowed } }));
        if allowed { CountdownEnd::Elapsed } else { CountdownEnd::Stopped }
    }

    fn event(&self, e: AgentEvent) {
        match e {
            AgentEvent::Acting { summary } => self.tell(json!({ "doing": summary })),
            AgentEvent::Held { summary, reason } => self.tell(json!({ "doing": format!("{summary}: {reason}") })),
            AgentEvent::Blocked { reason } => self.tell(json!({ "blocked": reason })),
            AgentEvent::HandsOff(true) => self.tell(json!({ "doing": "Waiting: someone is using the Mac" })),
            _ => {}
        }
    }
}

/// Who does what is asked.
#[derive(Clone)]
pub struct Worker {
    pub brain: Arc<dyn Brain>,
    /// Whether helpers are still at something, and how to stop them.
    pub helpers: Arc<dyn Fn() -> bool + Send + Sync>,
    pub stop_helpers: Arc<dyn Fn() + Send + Sync>,
}

impl std::fmt::Debug for Worker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Worker").finish_non_exhaustive()
    }
}

impl Worker {
    /// Does it, and tells what helpers it gave parts of it to report.
    async fn run(&self, mut request: Asked, job: impl Fn(Asked) -> (mpsc::UnboundedSender<Steer>, Job), cancel: &CancellationToken) -> Outcome {
        loop {
            let (_steer, job) = job(request);
            let o = self.brain.run(job).await;
            while !cancel.is_cancelled() && !self.brain.has_news() && (self.helpers)() {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            if cancel.is_cancelled() {
                (self.stop_helpers)();
                return Outcome::Stopped(StopReason::Cancelled);
            }
            if !self.brain.has_news() {
                return o;
            }
            request = Asked::News;
        }
    }
}

#[derive(Clone)]
struct Door {
    known: Arc<Known>,
    mouth: Option<Mouth>,
    worker: Worker,
    platform: Arc<dyn Platform>,
    busy: Arc<tokio::sync::Mutex<()>>,
    waiting: Arc<Mutex<HashMap<u64, oneshot::Sender<bool>>>>,
    next: Arc<AtomicU64>,
}

#[derive(Deserialize)]
struct Pair {
    code: String,
    name: String,
}

#[derive(Deserialize)]
struct Ask {
    text: String,
    /// A PNG or JPEG, in base64.
    picture: Option<String>,
    /// Whether to send the sound of what is said.
    #[serde(default)]
    aloud: bool,
}

#[derive(Deserialize)]
struct Allow {
    id: u64,
    allow: bool,
}

type Refused = (StatusCode, &'static str);

async fn pair(State(d): State<Door>, Json(p): Json<Pair>) -> Result<Response, Refused> {
    match d.known.let_in(&p.code, &p.name) {
        Ok(Some(key)) => {
            tracing::info!("a phone was let in");
            Ok(Json(json!({ "key": key })).into_response())
        }
        Ok(None) => Err((StatusCode::FORBIDDEN, "This code is not good any more. Get a new one on the Mac.")),
        Err(e) => {
            tracing::warn!(error = %format!("{e:#}"), "could not let a phone in");
            Err((StatusCode::INTERNAL_SERVER_ERROR, "The Mac could not remember this phone."))
        }
    }
}

async fn only_known(State(d): State<Door>, req: Request, next: Next) -> Result<Response, StatusCode> {
    let key = req.headers().get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
    if key.is_some_and(|k| d.known.knows(k)) { Ok(next.run(req).await) } else { Err(StatusCode::UNAUTHORIZED) }
}

async fn allow(State(d): State<Door>, Json(a): Json<Allow>) -> StatusCode {
    match d.waiting.lock().unwrap_or_else(PoisonError::into_inner).remove(&a.id).map(|tx| tx.send(a.allow)) {
        Some(Ok(())) => StatusCode::NO_CONTENT,
        _ => StatusCode::GONE,
    }
}

fn ending(o: &Outcome) -> serde_json::Value {
    match o {
        Outcome::Done(_) | Outcome::Asked(_) | Outcome::Replied(_) => json!({ "end": "done" }),
        Outcome::Stopped(r) => json!({ "end": "stopped", "why": match r {
            StopReason::Cancelled => "Stopped.",
            StopReason::TakenOver => "Someone used the mouse or keyboard of the Mac.",
            StopReason::Declined => "You did not allow it.",
            StopReason::Blocked => "It was blocked for safety.",
            StopReason::SecureInput => "The Mac asks for a password.",
            StopReason::StepLimit | StopReason::Stuck | StopReason::Unfinished => "It could not be finished.",
            StopReason::Model(e) | StopReason::Platform(e) => e,
        } }),
    }
}

/// Does one request, and tells of it line by line. When the phone goes away, it
/// ends.
async fn ask(State(d): State<Door>, Json(a): Json<Ask>) -> Result<Response, Refused> {
    if a.text.trim().is_empty() {
        return Err((StatusCode::BAD_REQUEST, "Nothing was asked."));
    }
    let request = match a.picture {
        None => Asked::Text(a.text),
        Some(p) => {
            const BAD: Refused = (StatusCode::BAD_REQUEST, "This picture could not be read.");
            let read = tokio::task::spawn_blocking(move || crate::given::upright(&BASE64.decode(p)?)).await;
            Asked::Pictured(a.text, read.map_err(|_| BAD)?.map_err(|_| BAD)?)
        }
    };
    let Ok(turn) = d.busy.clone().try_lock_owned() else {
        return Err((StatusCode::CONFLICT, "The Mac is still at the last request."));
    };
    let (out, mut lines) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    let (to_say, mut sentences) = mpsc::unbounded_channel::<String>();
    let mouth = d.mouth.clone().filter(|_| a.aloud);
    let ui = Arc::new(Screen { aloud: mouth.is_some().then(|| to_say.clone()), out: out.clone(), waiting: d.waiting.clone(), next: d.next.clone() });
    let (speaks, hushed) = (out.clone(), cancel.clone());
    let speaking = tokio::spawn(async move {
        let Some(mouth) = mouth else { return };
        // An empty one is the last.
        while let Some(s) = sentences.recv().await.filter(|s| !s.is_empty()) {
            let sound = mouth.say(&s, &hushed).await;
            if let Err(e) = &sound {
                tracing::warn!(error = %format!("{e:#}"), "the phone has to say it by itself");
            }
            // Without a sound the phone says it in its own voice.
            let _ = speaks.send(json!({ "voice": { "text": stoop_speech::voice::tone(&s).1, "wav": sound.ok().map(|w| BASE64.encode(w)) } }));
        }
    });
    let job_cancel = cancel.clone();
    tokio::spawn(async move {
        let job = |request| {
            let (tx, steer) = mpsc::unbounded_channel();
            (tx, Job { request, steer, cancel: job_cancel.clone(), went_on: Arc::default(), user_speaking: watch::channel(false).1, platform: d.platform.clone(), ui: ui.clone() })
        };
        let _ = out.send(ending(&d.worker.run(request, job, &job_cancel).await));
        // Another can be asked for while the rest is still said.
        drop(turn);
        let _ = to_say.send(String::new());
        let _ = speaking.await;
        let _ = out.send(json!({ "bye": true }));
    });
    let gone = cancel.drop_guard();
    let told = async_stream::stream! {
        let _gone = gone;
        let mut tick = tokio::time::interval(TICK);
        loop {
            let line = tokio::select! {
                biased;
                l = lines.recv() => match l {
                    Some(l) => l,
                    None => break,
                },
                _ = tick.tick() => json!({}),
            };
            let last = line.get("bye").is_some();
            yield Ok::<_, std::convert::Infallible>(Bytes::from(format!("{line}\n")));
            // The brain keeps the way to say more.
            if last {
                break;
            }
        }
    };
    Ok(([(header::CONTENT_TYPE, "application/x-ndjson")], Body::from_stream(told)).into_response())
}

fn router(d: Door) -> Router {
    Router::new()
        .route("/v1/hello", get(|| async { Json(json!({ "stoop": env!("CARGO_PKG_VERSION") })) }))
        .route("/v1/ask", post(ask))
        .route("/v1/allow", post(allow))
        .layer(axum::middleware::from_fn_with_state(d.clone(), only_known))
        .layer(DefaultBodyLimit::max(MOST))
        // Anyone can send something here.
        .route("/v1/pair", post(pair).layer(DefaultBodyLimit::max(4096)))
        .with_state(d)
}

/// An open door. It closes when this is dropped.
pub struct Open {
    pub at: SocketAddr,
    pub known: Arc<Known>,
    /// What tells this Mac from any other.
    pub certificate: String,
    hosts: Vec<String>,
    handle: axum_server::Handle<SocketAddr>,
}

impl std::fmt::Debug for Open {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Open").field("at", &self.at).finish_non_exhaustive()
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        self.handle.shutdown();
    }
}

impl Open {
    /// A link that lets one more phone in.
    pub fn invite(&self) -> String {
        link(&self.hosts, self.at.port(), &self.certificate, &self.known.new_code())
    }
}

pub async fn open(known: Known, listen: SocketAddr, worker: Worker, mouth: Option<Mouth>, platform: Arc<dyn Platform>) -> Result<Open> {
    let known = Arc::new(known);
    let (cert, key) = known.certificate()?;
    let certificate = digest(&cert);
    let tls = axum_server::tls_rustls::RustlsConfig::from_der(vec![cert], key).await.context("the certificate for the phone")?;
    let listener = std::net::TcpListener::bind(listen).with_context(|| format!("opening {listen}"))?;
    listener.set_nonblocking(true)?;
    let at = listener.local_addr()?;
    let door = Door { known: known.clone(), mouth, worker, platform, busy: Arc::default(), waiting: Arc::default(), next: Arc::new(AtomicU64::new(1)) };
    let handle = axum_server::Handle::new();
    let server = axum_server::from_tcp_rustls(listener, tls)?.handle(handle.clone());
    tokio::spawn(async move {
        if let Err(e) = server.serve(router(door).into_make_service()).await {
            tracing::warn!(error = %e, "the door for the phone closed");
        }
    });
    Ok(Open { at, known, certificate, hosts: hosts(Some(listen.ip())), handle })
}

/// The link as a square code for the camera, in letters for the terminal.
pub fn square(link: &str) -> Result<String> {
    let code = qrcode::QrCode::with_error_correction_level(link, qrcode::EcLevel::L).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(code.render::<qrcode::render::unicode::Dense1x2>().dark_color(qrcode::render::unicode::Dense1x2::Light).light_color(qrcode::render::unicode::Dense1x2::Dark).build())
}

#[cfg(test)]
mod tests {
    use stoop_platform::{AccessibilityTree, AppActions, Apps, Capabilities, DuplexAudio, InputSynth, KillSwitchTap, Permissions, ScreenCapture, UserPresence};

    use super::*;

    /// A Mac that is asked for nothing here.
    struct Nothing;

    impl Platform for Nothing {
        fn name(&self) -> &'static str {
            "none"
        }
        fn capabilities(&self) -> Capabilities {
            unimplemented!()
        }
        fn audio(&self) -> Option<Arc<dyn DuplexAudio>> {
            None
        }
        fn screen(&self) -> Option<Arc<dyn ScreenCapture>> {
            None
        }
        fn accessibility(&self) -> Option<Arc<dyn AccessibilityTree>> {
            None
        }
        fn input(&self) -> Option<Arc<dyn InputSynth>> {
            None
        }
        fn apps(&self) -> Arc<dyn Apps> {
            unimplemented!()
        }
        fn permissions(&self) -> Arc<dyn Permissions> {
            unimplemented!()
        }
        fn kill_switch(&self) -> Option<Arc<dyn KillSwitchTap>> {
            None
        }
        fn presence(&self) -> Arc<dyn UserPresence> {
            unimplemented!()
        }
        fn app_actions(&self) -> Option<Arc<dyn AppActions>> {
            None
        }
        fn secure_input_active(&self) -> bool {
            false
        }
    }

    /// Has a sound for all but "mute".
    struct Beep;

    #[async_trait]
    impl TextToSpeech for Beep {
        async fn speak(&self, text: &str, _: &Voice, _: CancellationToken) -> stoop_core::model::ModelResult<futures::stream::BoxStream<'static, stoop_core::model::ModelResult<stoop_core::model::Pcm>>> {
            let sounds = if text == "mute" { vec![] } else { vec![Ok(stoop_core::model::Pcm { sample_rate: 24_000, samples: vec![0.5; 240] })] };
            Ok(futures::stream::iter(sounds).boxed())
        }
    }

    /// Says back what it is asked, sends if it may, or works until stopped.
    #[derive(Default)]
    struct Echo {
        stopped: Arc<Mutex<bool>>,
    }

    #[async_trait]
    impl Brain for Echo {
        async fn run(&self, job: Job) -> Outcome {
            match job.request {
                Asked::Text(t) if t.eq_ignore_ascii_case("send") => match job.ui.countdown("send the mail", 0, job.cancel.clone()).await {
                    CountdownEnd::Elapsed => Outcome::Done("sent".into()),
                    _ => Outcome::Stopped(StopReason::Declined),
                },
                Asked::Text(t) if t.eq_ignore_ascii_case("work") => {
                    job.ui.say("Working.").await;
                    job.cancel.cancelled().await;
                    *self.stopped.lock().unwrap() = true;
                    Outcome::Stopped(StopReason::Cancelled)
                }
                Asked::Text(t) => {
                    job.ui.say(&t).await;
                    Outcome::Replied(t)
                }
                Asked::Pictured(t, p) => {
                    job.ui.say(&format!("{t} {}x{}", p.width, p.height)).await;
                    Outcome::Replied(t)
                }
                _ => Outcome::Replied(String::new()),
            }
        }
    }

    struct Rig {
        door: Open,
        http: reqwest::Client,
        stopped: Arc<Mutex<bool>>,
        folder: PathBuf,
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.folder);
        }
    }

    async fn rig(name: &str) -> Rig {
        let folder = std::env::temp_dir().join(format!("stoop-phone-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&folder);
        std::fs::create_dir_all(&folder).unwrap();
        let brain = Arc::new(Echo::default());
        let stopped = brain.stopped.clone();
        let worker = Worker { brain, helpers: Arc::new(|| false), stop_helpers: Arc::new(|| {}) };
        let door = open(Known::in_folder(folder.clone()).unwrap(), ([127, 0, 0, 1], 0).into(), worker, Some(Mouth { tts: Arc::new(Beep), voice: Voice { model: String::new(), voice: None, language: String::new(), expressive_tags: false, style: String::new(), tone: String::new() } }), Arc::new(Nothing)).await.unwrap();
        let http = reqwest::Client::builder().tls_danger_accept_invalid_certs(true).tls_info(true).build().unwrap();
        Rig { door, http, stopped, folder }
    }

    impl Rig {
        fn post(&self, path: &str, key: &str, body: &serde_json::Value) -> reqwest::RequestBuilder {
            self.http.post(format!("https://{}{path}", self.door.at)).bearer_auth(key).json(body)
        }

        async fn key(&self) -> String {
            let code = self.door.known.new_code();
            let r = self.post("/v1/pair", "", &json!({ "code": code, "name": "Phone" })).send().await.unwrap();
            assert_eq!(r.status(), 200);
            r.json::<serde_json::Value>().await.unwrap()["key"].as_str().unwrap().to_owned()
        }

        async fn told(&self, key: &str, body: serde_json::Value) -> String {
            self.post("/v1/ask", key, &body).send().await.unwrap().text().await.unwrap()
        }
    }

    #[tokio::test]
    async fn only_a_phone_that_was_let_in_is_heard_and_a_code_lets_in_one() {
        let r = rig("in").await;
        for path in ["/v1/ask", "/v1/allow"] {
            assert_eq!(r.post(path, "guess", &json!({ "text": "hi", "id": 1, "allow": true })).send().await.unwrap().status(), 401, "{path}");
        }
        let pair = |code: String| r.post("/v1/pair", "", &json!({ "code": code, "name": "Phone" })).send();
        assert_eq!(pair(String::new()).await.unwrap().status(), 403, "nobody was invited");
        let old = r.door.known.new_code();
        let code = r.door.known.new_code();
        assert_eq!(pair(old).await.unwrap().status(), 403, "a newer code was made");
        assert_eq!(pair(code.clone()).await.unwrap().status(), 200);
        assert_eq!(pair(code).await.unwrap().status(), 403, "it was used");

        let key = r.key().await;
        assert!(r.told(&key, json!({ "text": "hello" })).await.contains(r#"{"said":"hello"}"#));
        let kept = std::fs::read_to_string(r.folder.join("phones.json")).unwrap();
        assert!(!kept.contains(&key), "what is kept opens nothing");
        // After a restart it is still known, until it is forgotten.
        let again = Known::in_folder(r.folder.clone()).unwrap();
        assert!(again.knows(&key) && !again.knows("guess"));
        again.forget_all().unwrap();
        assert!(!again.knows(&key) && !Known::in_folder(r.folder.clone()).unwrap().knows(&key));
    }

    #[tokio::test]
    async fn the_link_names_the_certificate_that_is_shown_and_its_key_is_for_this_user_only() {
        use std::os::unix::fs::PermissionsExt;
        let r = rig("cert").await;
        let answer = r.post("/v1/pair", "", &json!({ "code": "", "name": "" })).send().await.unwrap();
        let shown = answer.extensions().get::<reqwest::tls::TlsInfo>().unwrap().peer_certificate().unwrap();
        assert!(r.door.invite().contains(&format!("&cert={}&", digest(shown))));
        for f in ["phone-key.der", "phone-cert.der"] {
            assert_eq!(std::fs::metadata(r.folder.join(f)).unwrap().permissions().mode() & 0o777, 0o600, "{f}");
        }
        let again = Known::in_folder(r.folder.clone()).unwrap().certificate().unwrap();
        assert_eq!(digest(&again.0), r.door.certificate, "the phone would not know another");
    }

    #[tokio::test]
    async fn what_is_risky_is_done_only_after_a_tap() {
        let r = rig("tap").await;
        let key = r.key().await;
        for (allow, end) in [(true, r#""end":"done""#), (false, "You did not allow it.")] {
            let mut answer = r.post("/v1/ask", &key, &json!({ "text": "send" })).send().await.unwrap();
            let mut told = String::new();
            while !told.contains("allow") {
                told.push_str(&String::from_utf8_lossy(&answer.chunk().await.unwrap().unwrap()));
            }
            assert!(told.contains("send the mail") && !told.contains("end\":"), "{told}");
            let id: u64 = told.split("\"id\":").nth(1).unwrap().split([',', '}']).next().unwrap().parse().unwrap();
            assert_eq!(r.post("/v1/allow", &key, &json!({ "id": id + 1, "allow": true })).send().await.unwrap().status(), 410);
            assert_eq!(r.post("/v1/allow", &key, &json!({ "id": id, "allow": allow })).send().await.unwrap().status(), 204);
            let rest = answer.text().await.unwrap();
            assert!(rest.contains(end), "{rest}");
        }
    }

    #[tokio::test]
    async fn what_is_said_can_be_heard_too_or_the_phone_says_it_itself() {
        let r = rig("aloud").await;
        let key = r.key().await;
        assert!(!r.told(&key, json!({ "text": "hello" })).await.contains("voice"), "it did not ask for it");
        let told = r.told(&key, json!({ "text": "hello", "aloud": true })).await;
        let voice = told.lines().map(|l| serde_json::from_str::<serde_json::Value>(l).unwrap()).find(|l| l.get("voice").is_some()).unwrap();
        let sound = BASE64.decode(voice["voice"]["wav"].as_str().unwrap()).unwrap();
        assert_eq!((voice["voice"]["text"].as_str(), sound.len(), &sound[..4], &sound[24..28]), (Some("hello"), 44 + 480, b"RIFF".as_slice(), 24_000u32.to_le_bytes().as_slice()));
        assert!(told.trim_end().ends_with(r#"{"bye":true}"#));
        assert!(r.told(&key, json!({ "text": "mute", "aloud": true })).await.contains(r#"{"voice":{"text":"mute","wav":null}}"#));
    }

    /// A Mac that only says things back, to try the app on: "send" asks for a
    /// tap, "work" goes on until it is stopped.
    #[tokio::test]
    #[ignore = "waits for the app in the simulator"]
    #[allow(clippy::print_stdout)]
    async fn a_door_to_try_the_app_on() {
        let r = rig("try").await;
        for _ in 0..600 {
            // A new one once it is used.
            if r.door.known.code.lock().unwrap().is_none() {
                println!("{}", r.door.invite());
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    }

    #[tokio::test]
    async fn one_thing_at_a_time_and_none_once_the_phone_is_gone() {
        let r = rig("gone").await;
        let key = r.key().await;
        let mut answer = r.post("/v1/ask", &key, &json!({ "text": "work" })).send().await.unwrap();
        while !String::from_utf8_lossy(&answer.chunk().await.unwrap().unwrap()).contains("Working") {}
        assert_eq!(r.post("/v1/ask", &key, &json!({ "text": "hi" })).send().await.unwrap().status(), 409);
        drop(answer);
        for _ in 0..100 {
            if *r.stopped.lock().unwrap() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(*r.stopped.lock().unwrap(), "nobody is there to see it");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(r.told(&key, json!({ "text": "hello" })).await.contains("hello"));
    }

    #[tokio::test]
    async fn a_picture_comes_along_and_what_is_none_is_refused() {
        let r = rig("picture").await;
        let key = r.key().await;
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(30, 20).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let picture = BASE64.encode(png.into_inner());
        assert!(r.told(&key, json!({ "text": "what", "picture": picture })).await.contains("what 30x20"));
        for bad in ["not base64!", "aGVsbG8="] {
            assert_eq!(r.post("/v1/ask", &key, &json!({ "text": "what", "picture": bad })).send().await.unwrap().status(), 400);
        }
    }
}
