//! Records a public demo of an assistant. A synthetic "picky creator"
//! persona talks to it through a virtual microphone, judging only what
//! it hears played and sees in the Chrome Guest and Keynote windows; the
//! two windows and both voices are recorded with captions. The user's own
//! microphone is never opened.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use futures::future::BoxFuture;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use crate::talk::{self, Brain, ConfirmKind, Speaker as TalkSpeaker, TalkEvent, TalkOptions};
use crate::{paths, stack};
use stoop_core::model::ChatModel;
use stoop_core::safety::PiiDetector;
use stoop_demo::captions::CaptionEvent;
use stoop_demo::eyes::{CHROME, KEYNOTE, MODEL_SIDE, WindowEyes, WindowTarget, snap};
use stoop_demo::hearing;
use stoop_demo::mic::{MicConfig, VirtualMic};
use stoop_demo::persona::{self, Persona, PersonaConfig, PersonaEnd, Senses};
use stoop_demo::privacy::{self, PrivacyConfig};
use stoop_demo::recorder::{self, Recorder, RecorderConfig};
use stoop_demo::reviewer::{Goal, JsonlEvidenceLog, Reviewer, ReviewerConfig};
use stoop_demo::sck;
use stoop_demo::tap::Speaker;

pub const START_URL: &str = "https://en.wikipedia.org/wiki/Waggle_dance";

/// Makes the assistant's brain from the demo's stack, which reaches only the
/// demo's windows.
pub type MakeBrain = Box<dyn FnOnce(stack::Stack) -> BoxFuture<'static, Result<Arc<dyn Brain>>> + Send>;

pub struct DemoArgs {
    /// What the assistant is called in the captions.
    pub name: &'static str,
    /// What the assistant is made of, for the profile "demo".
    pub stack: stack::Stack,
    /// Looks at the windows and judges them, for the synthetic user.
    pub viewer: Arc<dyn ChatModel>,
    pub max_minutes: u64,
    pub out: Option<PathBuf>,
    pub url: String,
    pub burn_captions: bool,
    pub brain: MakeBrain,
}

impl std::fmt::Debug for DemoArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DemoArgs").field("name", &self.name).field("url", &self.url).finish_non_exhaustive()
    }
}

fn goal() -> Goal {
    Goal {
        task: "Research how honeybees use the waggle dance (Wikipedia, in the Chrome Guest window) and build an \
               interactive Keynote tutorial about it, in the one open Keynote document."
            .into(),
        checklist: vec![
            "About 4 content slides explaining the waggle dance, each illustrated with a relevant, sharp image".into(),
            "Facts on the slides match the source page (angle to the sun = direction, duration of the waggle run = distance)"
                .into(),
            "A 3-question quiz; each answer stays hidden until a click reveals it (a build)".into(),
            "The quiz is not trivially easy".into(),
            "A Sources slide crediting Wikipedia and Wikimedia Commons (image authors and licences)".into(),
            "Slides are not crowded with text".into(),
        ],
    }
}

pub async fn run(args: DemoArgs) -> Result<()> {
    let out_dir = args.out.clone().unwrap_or_else(|| recorder::default_out_dir(args.name));
    std::fs::create_dir_all(&out_dir).with_context(|| format!("creating {}", out_dir.display()))?;

    eprintln!("Before recording:");
    for s in privacy::suggestions() {
        eprintln!("  - {s}");
    }

    let mut stack = args.stack.clone();
    let pii: Arc<dyn PiiDetector> = Arc::clone(&stack.pii);
    let platform = Arc::clone(&stack.platform);
    let endpoint = stack.server.endpoint.clone();
    let speakers = stack.platform.audio().context("this platform has no audio")?;

    // Pre-flight: a Chrome Guest window, and nothing personal in the windows.
    eprintln!("Opening a Chrome Guest window on {} …", args.url);
    let guest = privacy::ensure_demo_browser(&args.url, privacy::DEMO_BROWSER_PORT)
        .await
        .map_err(|e| anyhow!("demo browser: {e}"))?;
    let general_actions = check_mcp_config()?;
    tokio::time::sleep(Duration::from_secs(3)).await;
    let chrome = WindowTarget::chrome().pinned(guest.id);
    let pcfg = PrivacyConfig::default();
    let pre = privacy::preflight(&[chrome.clone(), WindowTarget::keynote()], &*pii, &pcfg)
        .await
        .map_err(|e| anyhow!("privacy pre-flight: {e}"))?;
    for w in &pre.warnings {
        eprintln!("pre-flight: {w}");
    }
    for f in &pre.findings {
        eprintln!("pre-flight FINDING in {}: {} ({})", f.source, f.text, f.kind);
    }
    pre.require_clean().map_err(|e| anyhow!("not recording: {e}"))?;
    let mut keynote_ids = keynote_windows(&[], &*pii, &pcfg).await;
    eprintln!("Pre-flight clean: {}", pre.scanned.join(", "));
    bring_to_front(&*platform, &guest).await?;

    // The rig: the assistant's speech goes to the real speakers; the
    // persona's voice is the only microphone.
    let mic = Arc::new(VirtualMic::new(speakers, MicConfig::default()));
    let mut ids = vec![guest.id];
    ids.extend(keynote_ids.iter().copied());
    let rec = Recorder::start(
        &ids,
        &mic.taps(),
        RecorderConfig { out_dir: out_dir.clone(), burn_captions: args.burn_captions, assistant: args.name.into(), whole_display: true, ..RecorderConfig::default() },
    )
    .map_err(|e| anyhow!("recorder: {e}"))?;
    let origin = rec.origin();
    let captions = rec.captions();
    eprintln!("Recording to {}", out_dir.display());

    let cancel = CancellationToken::new();
    {
        let c = cancel.clone();
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            eprintln!("(stopping)");
            c.cancel();
        });
    }

    // The assistant itself, for real (not a dry run), limited to the demo's
    // windows: the guest browser's process (not the user's own Chrome) and
    // Keynote.
    stack.platform = crate::scope::scoped(
        Arc::clone(&platform),
        crate::scope::Scope { pids: vec![guest.pid], app_ids: vec![KEYNOTE.into()], general_actions, openable: Vec::new() },
    );
    let brain = (args.brain)(stack.clone()).await?;
    let (ev_tx, ev_rx) = mpsc::unbounded_channel();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let events = tokio::spawn(caption_events(ev_rx, captions.clone(), origin, ready_tx, args.name));
    let talk = {
        let audio: Arc<dyn stoop_platform::DuplexAudio> = mic.clone();
        let c = cancel.clone();
        tokio::spawn(async move { talk::run(stack, audio, brain, TalkOptions::default(), Some(ev_tx), c).await })
    };

    // The page in full, for the persona to check facts against.
    let source = read_page(&args.url).await;
    // The persona: hears the tapped playback, sees the two windows.
    let (ears, tts) = persona::voices(&endpoint);
    let evidence = out_dir.join("evidence.jsonl");
    let log = JsonlEvidenceLog::create(&evidence, Some(out_dir.join("evidence-frames")))?;
    let max_session = Duration::from_secs(args.max_minutes.max(1) * 60);
    let mut rcfg = ReviewerConfig::default();
    rcfg.limits.max_session = max_session;
    rcfg.limits.max_turns = 12;
    let mut reviewer = Reviewer::new(Arc::clone(&args.viewer), goal(), rcfg).with_log(Arc::new(log));
    match source {
        Ok(text) => reviewer = reviewer.with_source(text),
        Err(e) => eprintln!("The reviewer cannot check facts: {}: {e}", args.url),
    }
    let speaking = Arc::new(AtomicBool::new(false));
    let (heard_tx, heard_rx) = mpsc::unbounded_channel();
    let listener = tokio::spawn(hearing::listen(
        mic.taps().subscribe(),
        Arc::new(ears),
        origin,
        heard_tx,
        Arc::clone(&speaking),
        cancel.clone(),
    ));
    let eyes = Arc::new(WindowEyes { targets: vec![chrome, WindowTarget::keynote()], keynote_text: true, max_side: MODEL_SIDE });
    let persona = Persona::new(reviewer, tts, mic.voice(), PersonaConfig::default(), origin).with_captions(captions.clone());
    let persona = {
        let c = cancel.clone();
        let guest = guest.clone();
        tokio::spawn(async move {
            // Speak only once the assistant is listening.
            tokio::select! {
                _ = ready_rx => {}
                () = c.cancelled() => {}
            }
            // It acts on the frontmost window: make sure that is the
            // Guest window before the opening request.
            bring_to_front(&*platform, &guest).await.map_err(|e| stoop_demo::DemoError::Capture(format!("{e:#}")))?;
            persona.run(Senses { heard: heard_rx, assistant_speaking: speaking, eyes }, c).await
        })
    };

    // Until the persona is done, time is up or Ctrl-C; meanwhile add
    // Keynote windows to the recording as they appear.
    let deadline = tokio::time::sleep(max_session + Duration::from_secs(60));
    tokio::pin!(deadline);
    let mut persona = persona;
    let mut watch = tokio::time::interval(Duration::from_secs(2));
    let report = loop {
        tokio::select! {
            r = &mut persona => break Some(r),
            () = &mut deadline => { eprintln!("(time is up)"); break None; }
            () = cancel.cancelled() => break None,
            _ = watch.tick() => {
                let now = keynote_windows(&keynote_ids, &*pii, &pcfg).await;
                if now != keynote_ids {
                    let mut ids = vec![guest.id];
                    ids.extend(now.iter().copied());
                    match rec.set_windows(&ids) {
                        Ok(()) => {
                            let _ = captions.send(CaptionEvent::Note { at: origin.elapsed(), text: "Keynote".into() });
                            keynote_ids = now;
                        }
                        Err(e) => eprintln!("recorder: {e}"),
                    }
                }
            }
        }
    };
    if report.is_some() {
        // Let the last words play out.
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    cancel.cancel();
    let report = match report {
        Some(r) => Some(r),
        None => tokio::time::timeout(Duration::from_secs(10), persona).await.ok(),
    };
    match report {
        Some(Ok(Ok(r))) => {
            let end = match &r.end {
                PersonaEnd::Ended(reason) => format!("{reason:?}"),
                PersonaEnd::Cancelled => "stopped".into(),
            };
            eprintln!("Persona: {end}; {} decisions, said {} times.", r.decisions.len(), r.said.len());
        }
        Some(Ok(Err(e))) => eprintln!("persona error: {e}"),
        Some(Err(e)) => eprintln!("persona task: {e}"),
        None => eprintln!("persona did not finish"),
    }
    match tokio::time::timeout(Duration::from_secs(15), talk).await {
        Ok(Ok(Err(e))) => eprintln!("talk: {e:#}"),
        Ok(Err(e)) => eprintln!("talk task: {e}"),
        Err(_) => eprintln!("talk did not stop in time"),
        Ok(Ok(Ok(()))) => {}
    }
    let _ = tokio::time::timeout(Duration::from_secs(5), listener).await;
    drop(captions);
    let _ = tokio::time::timeout(Duration::from_secs(2), events).await;

    eprintln!("Finishing the video …");
    let take = rec.stop().await.map_err(|e| anyhow!("recorder: {e}"))?;
    eprintln!("Post-flight privacy scan …");
    let post = privacy::postflight(&take.video, Some(&take.captions), Duration::from_secs(5), &*pii, &pcfg).await;
    println!("video:    {}", take.video.display());
    println!("captions: {}", take.captions.display());
    println!("evidence: {}", evidence.display());
    match post {
        Ok(p) if p.ok() => println!("post-flight: clean ({} samples)", p.scanned.len()),
        Ok(p) => {
            for f in &p.findings {
                println!("post-flight FINDING in {}: {} ({})", f.source, f.text, f.kind);
            }
            return Err(anyhow!("the video shows personal information; do not publish it"));
        }
        Err(e) => return Err(anyhow!("post-flight scan failed: {e}")),
    }
    Ok(())
}

/// The demo profile's app-control servers must name their app, and drive the
/// demo browser (not a browser of the user's own) when one is configured.
/// Checks the profile's app-control servers and returns the id prefixes of
/// those that work on no app in particular (such as reading web pages),
/// which the session may use whatever is in front.
async fn read_page(url: &str) -> Result<String> {
    Ok(stack::web()?.read(&url.parse()?).await?)
}

fn check_mcp_config() -> Result<Vec<String>> {
    let path = paths::data_dir()?.join("mcp.toml");
    let config = stoop_mcp::Config::load(&path).map_err(|e| anyhow!(e))?;
    let endpoint = format!("http://127.0.0.1:{}", privacy::DEMO_BROWSER_PORT);
    let mut general = vec![stoop_web::PREFIX.to_owned()];
    for s in &config.servers {
        let browser = s.args.iter().any(|a| a.contains("chrome-devtools-mcp") || a.contains("playwright"));
        if browser && !s.args.iter().any(|a| a == &endpoint) {
            bail!("{}: the {:?} server must use --browserUrl {endpoint}, the demo browser", path.display(), s.name);
        }
        if s.app.is_none() {
            eprintln!("The {:?} server names no app; the demo offers its tools whatever is in front.", s.name);
            general.push(format!("{}{}.", stoop_mcp::PREFIX, s.name));
        }
    }
    if config.servers.is_empty() {
        eprintln!("No app-control servers in {}; the assistant will use the screen, mouse and keyboard only.", path.display());
    }
    Ok(general)
}

/// Brings the Chrome Guest window to the front (Chrome activated through
/// `NSRunningApplication`, then the Guest window raised) and checks that it
/// is the focused window.
async fn bring_to_front(platform: &dyn stoop_platform::Platform, guest: &sck::WindowInfo) -> Result<()> {
    let mut title = guest.title.trim().to_owned();
    let mut seen = String::from("unknown");
    for attempt in 0..4 {
        // The page may have loaded or navigated since the window was found.
        if let Ok(Ok(all)) = tokio::task::spawn_blocking(sck::list_windows).await
            && let Some(w) = all.iter().find(|w| w.id == guest.id)
        {
            title = w.title.trim().to_owned();
        }
        if let Err(e) = stoop_macos::MacApps.activate_pid(guest.pid) {
            eprintln!("activating Chrome: {e}");
        }
        if attempt > 0 && !title.is_empty() {
            raise_chrome_window(&title).await;
        }
        tokio::time::sleep(Duration::from_millis(600)).await;
        let focus = match platform.accessibility() {
            Some(ax) => ax.focus_context().await.ok(),
            None => None,
        };
        let Some(focus) = focus else { continue };
        let app_ok = focus.app.as_ref().is_some_and(|a| a.id == CHROME);
        let win = focus.window_title.unwrap_or_default();
        let win_ok = title.is_empty() || (!win.is_empty() && (win.contains(&title) || title.contains(win.trim())));
        if app_ok && win_ok {
            return Ok(());
        }
        seen = format!("{} / {win:?}", focus.app.map(|a| a.id).unwrap_or_default());
    }
    Err(anyhow!(
        "could not bring the Chrome Guest window ({title:?}) to the front (focused: {seen}); close other windows in front of it and retry"
    ))
}

/// Asks Chrome (read-only apart from window order) to put the window whose
/// active tab has `title` in front.
async fn raise_chrome_window(title: &str) {
    let esc = title.replace('\\', "\\\\").replace('"', "\\\"");
    let script = format!(
        "tell application \"Google Chrome\"\n repeat with w in windows\n set t to title of active tab of w\n if t is not \"\" and \"{esc}\" contains t then\n set index of w to 1\n exit repeat\n end if\n end repeat\nend tell"
    );
    let _ = tokio::task::spawn_blocking(move || std::process::Command::new("/usr/bin/osascript").arg("-e").arg(script).output()).await;
}

/// Keynote windows on screen whose content passes the privacy scan
/// (`known` ones are not rescanned). A window that fails (for example the
/// document picker listing personal files) is left out of the recording.
async fn keynote_windows(known: &[u32], pii: &dyn PiiDetector, cfg: &PrivacyConfig) -> Vec<u32> {
    let Ok(Ok(all)) = tokio::task::spawn_blocking(sck::list_windows).await else { return known.to_vec() };
    let mut out = BTreeSet::new();
    for w in all.iter().filter(|w| w.bundle_id == KEYNOTE && w.on_screen && w.layer == 0) {
        if known.contains(&w.id) {
            out.insert(w.id);
            continue;
        }
        let target = WindowTarget::keynote().pinned(w.id);
        let Ok(Ok(Some(s))) = tokio::task::spawn_blocking(move || snap(&target, 2400)).await else { continue };
        let text = format!("{}\n{}", s.window.title, s.lines.join("\n"));
        match privacy::scan_text("Keynote", &text, pii, cfg).await {
            Ok(f) if f.is_empty() => {
                out.insert(w.id);
            }
            Ok(f) => eprintln!("not recording a Keynote window: {} finding(s), e.g. {:?}", f.len(), f.first().map(|f| &f.kind)),
            Err(e) => eprintln!("Keynote window scan: {e}"),
        }
    }
    out.into_iter().collect()
}

/// Turns the assistant's events into captions (and reports when it is listening).
async fn caption_events(
    mut rx: mpsc::UnboundedReceiver<TalkEvent>,
    tx: mpsc::UnboundedSender<CaptionEvent>,
    origin: Instant,
    ready: tokio::sync::oneshot::Sender<()>,
    name: &str,
) {
    let mut ready = Some(ready);
    let mut open: Option<(Duration, String)> = None;
    let close = |open: &mut Option<(Duration, String)>, text: Option<&str>| {
        if let Some((start, said)) = open.take() {
            let text = text.unwrap_or(&said).trim().to_owned();
            if !text.is_empty() {
                let _ = tx.send(CaptionEvent::Said { speaker: Speaker::Assistant, start, end: origin.elapsed(), text });
            }
        }
    };
    while let Some(e) = rx.recv().await {
        let at = origin.elapsed();
        match e {
            TalkEvent::Ready => {
                eprintln!("{name} is listening.");
                if let Some(r) = ready.take() {
                    let _ = r.send(());
                }
            }
            TalkEvent::AssistantSpeaking { text, source } => {
                close(&mut open, None);
                eprintln!("{name}{}: {text}", if source == TalkSpeaker::Task { " (task)" } else { "" });
                open = Some((at, text));
            }
            TalkEvent::AssistantFinished { .. } => close(&mut open, None),
            TalkEvent::Interrupted { heard_text, .. } => {
                eprintln!("({name} interrupted)");
                close(&mut open, Some(&heard_text));
            }
            TalkEvent::UserTranscript { text, .. } => eprintln!("creator: {text}"),
            TalkEvent::TaskStarted { instruction, .. } => {
                eprintln!("[task] {instruction}");
                let _ = tx.send(CaptionEvent::Task { at, text: instruction });
            }
            TalkEvent::TaskSteered { text, .. } => {
                eprintln!("[task steered] {text}");
                let _ = tx.send(CaptionEvent::Note { at, text: format!("change: {text}") });
            }
            TalkEvent::TaskProgress { text, spoken: false, .. } => eprintln!("[task] {text}"),
            TalkEvent::TaskFinished { outcome, .. } => {
                eprintln!("[task ended] {outcome:?}");
                let _ = tx.send(CaptionEvent::Note { at, text: "task finished".into() });
            }
            TalkEvent::ConfirmationRequested { summary, kind, .. } => {
                let how = match kind {
                    ConfirmKind::Presence => "Touch ID".to_owned(),
                    ConfirmKind::Countdown { seconds } => format!("{seconds} s to cancel"),
                };
                eprintln!("[confirm, {how}] {summary}");
                let _ = tx.send(CaptionEvent::Confirmation { at, text: summary });
            }
            TalkEvent::ConfirmationResolved { approved, .. } => {
                let _ = tx.send(CaptionEvent::Note { at, text: if approved { "confirmed" } else { "cancelled" }.into() });
            }
            TalkEvent::Error(e) => eprintln!("error: {e}"),
            _ => {}
        }
    }
    close(&mut open, None);
}
