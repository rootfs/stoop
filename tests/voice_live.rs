//! A spoken conversation with Copilot as the brain, with no microphone,
//! speaker or desktop: a virtual device plays synthesised speech into the
//! capture stream at real-time pace, and the desktop is one text document
//! that takes what is typed. The models, the guards, the gate, the CLI and
//! the tools between them are real. Measures how soon it answers and how
//! soon it falls silent.
//!
//! ```sh
//! cargo test --release --test voice_live -- --ignored --nocapture
//! ```
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::{self, BoxStream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use stoop::assistant::Assistant;
use stoop::boundary::Boundary;
use stoop::judge::Judge;
use stoop_app::speech::{EngineKind, Speech, VoiceServer};
use stoop_app::wake::Doze;
use stoop::config::Config;
use stoop_app::stack::{Stack, guards};
use stoop_app::talk::{self, Speaker, TalkEvent, TalkOptions};
use stoop_core::model::{TextToSpeech, Voice};
use stoop_core::safety::{FileAudit, Gate, GateConfig, Policy};
use stoop_platform::{
    AccessibilityTree, AppInfo, Approval, Apps, AudioDevice, AudioFormat, AudioFrame, Capabilities, DeviceChange,
    DuplexAudio, Element, ElementAction, ElementId, ElementTree, FocusContext, Grant, InputScope, InputSynth, KeyOp,
    KillSwitchTap, Permission, Permissions, Platform, PlatformError, PlaybackSink, Point, PointerOp, Presence, Rect,
    TreeScope, UserInputActivity, UserPresence,
};

type PResult<T> = stoop_platform::Result<T>;

// ------------------------------------------------------------ virtual audio

#[derive(Default)]
struct Wire {
    mic: Mutex<VecDeque<f32>>,
    mic_rate: Mutex<u32>,
    /// Samples queued for playback, samples played, and when last counted.
    out: Mutex<(u64, u64, Option<Instant>)>,
    out_rate: Mutex<u32>,
    flushes: Mutex<Vec<Instant>>,
}

impl Wire {
    fn advance(&self) {
        let rate = u64::from(*self.out_rate.lock().unwrap());
        let mut o = self.out.lock().unwrap();
        let now = Instant::now();
        if let Some(last) = o.2 {
            let n = ((now - last).as_secs_f64() * rate as f64) as u64;
            let n = n.min(o.0);
            o.0 -= n;
            o.1 += n;
        }
        o.2 = Some(now);
    }

    /// Starts playing `pcm` into the microphone; returns when the speech
    /// itself (past leading silence) starts and ends.
    fn speak(&self, pcm: &[f32]) -> (Instant, Instant) {
        let rate = f64::from(*self.mic_rate.lock().unwrap());
        let mut q = self.mic.lock().unwrap();
        let ahead = q.len() as f64 / rate;
        let onset = pcm.iter().position(|s| s.abs() > 0.02).unwrap_or(0) as f64 / rate;
        let end = pcm.iter().rposition(|s| s.abs() > 0.02).unwrap_or(pcm.len()) as f64 / rate;
        q.extend(pcm);
        let now = Instant::now();
        (now + Duration::from_secs_f64(ahead + onset), now + Duration::from_secs_f64(ahead + end))
    }
}

struct Virtual(Arc<Wire>);

#[async_trait]
impl DuplexAudio for Virtual {
    fn devices(&self) -> PResult<Vec<AudioDevice>> {
        Ok(vec![])
    }
    async fn open_capture(&self) -> PResult<BoxStream<'static, AudioFrame>> {
        let wire = self.0.clone();
        let rate = *wire.mic_rate.lock().unwrap();
        let n = rate as usize / 50;
        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_millis(20));
            loop {
                tick.tick().await;
                let mut samples: Vec<f32> = {
                    let mut q = wire.mic.lock().unwrap();
                    let k = n.min(q.len());
                    q.drain(..k).collect()
                };
                samples.resize(n, 0.0);
                if tx.send(AudioFrame { sample_rate: rate, samples }).is_err() {
                    break;
                }
            }
        });
        Ok(Box::pin(tokio_stream_from(rx)))
    }
    async fn open_playback(&self, format: AudioFormat) -> PResult<Box<dyn PlaybackSink>> {
        *self.0.out_rate.lock().unwrap() = format.sample_rate;
        Ok(Box::new(Sink(self.0.clone())))
    }
    fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
        Box::pin(stream::pending())
    }
}

fn tokio_stream_from<T: Send + 'static>(mut rx: mpsc::UnboundedReceiver<T>) -> impl futures::Stream<Item = T> {
    stream::poll_fn(move |cx| rx.poll_recv(cx))
}

struct Sink(Arc<Wire>);

impl PlaybackSink for Sink {
    fn push(&mut self, pcm: &[f32]) -> PResult<()> {
        self.0.advance();
        self.0.out.lock().unwrap().0 += pcm.len() as u64;
        Ok(())
    }
    fn flush_now(&mut self) {
        self.0.advance();
        self.0.out.lock().unwrap().0 = 0;
        self.0.flushes.lock().unwrap().push(Instant::now());
    }
    fn played_samples(&self) -> u64 {
        self.0.advance();
        self.0.out.lock().unwrap().1
    }
    fn queued_samples(&self) -> u64 {
        self.0.advance();
        self.0.out.lock().unwrap().0
    }
}

// ------------------------------------------------------------ fake OS: Keynote

struct Os;
struct Ax;
struct Input;
struct OsApps;
struct Perms;
struct Kill;
struct Nobody;
struct NoPicture;

#[async_trait]
impl stoop_platform::ScreenCapture for NoPicture {
    async fn displays(&self) -> PResult<Vec<stoop_platform::Display>> {
        Ok(vec![])
    }
    async fn capture(&self, _: stoop_platform::CaptureTarget, _: u32) -> PResult<stoop_platform::Frame> {
        Err(PlatformError::Refused("no picture".into()))
    }
}

static DOC: Mutex<String> = Mutex::new(String::new());

fn editor() -> ElementTree {
    let text = DOC.lock().unwrap().clone();
    ElementTree {
        app: AppInfo { name: "TextEdit".into(), id: "com.apple.TextEdit".into(), pid: 42 },
        window_title: Some("Untitled".into()),
        document_url: None,
        elements: vec![Element {
            id: ElementId(1),
            role: "text_area".into(),
            native_role: String::new(),
            label: String::new(),
            value: Some(text),
            frame: Rect { x: 40.0, y: 20.0, w: 300.0, h: 200.0 },
            enabled: true,
            focused: true,
            secure: false,
            actions: vec![ElementAction::Focus],
        }],
        truncated: false,
    }
}

impl Platform for Os {
    fn name(&self) -> &'static str {
        "virtual"
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            accessibility_tree: true,
            hardware_aec: false,
            window_capture: false,
            input_injection: InputScope::All,
            global_hotkeys: false,
            user_presence: Presence::Biometric,
            app_actions: false,
        }
    }
    fn audio(&self) -> Option<Arc<dyn DuplexAudio>> {
        None
    }
    fn screen(&self) -> Option<Arc<dyn stoop_platform::ScreenCapture>> {
        Some(Arc::new(NoPicture))
    }
    fn accessibility(&self) -> Option<Arc<dyn AccessibilityTree>> {
        Some(Arc::new(Ax))
    }
    fn input(&self) -> Option<Arc<dyn InputSynth>> {
        Some(Arc::new(Input))
    }
    fn apps(&self) -> Arc<dyn Apps> {
        Arc::new(OsApps)
    }
    fn permissions(&self) -> Arc<dyn Permissions> {
        Arc::new(Perms)
    }
    fn kill_switch(&self) -> Option<Arc<dyn KillSwitchTap>> {
        Some(Arc::new(Kill))
    }
    fn presence(&self) -> Arc<dyn UserPresence> {
        Arc::new(Nobody)
    }
    fn app_actions(&self) -> Option<Arc<dyn stoop_platform::AppActions>> {
        None
    }
    fn secure_input_active(&self) -> bool {
        false
    }
}

#[async_trait]
impl AccessibilityTree for Ax {
    async fn snapshot(&self, _: TreeScope) -> PResult<ElementTree> {
        Ok(editor())
    }
    async fn perform(&self, _: ElementId, _: ElementAction) -> PResult<()> {
        Ok(())
    }
    async fn focus_context(&self) -> PResult<FocusContext> {
        Ok(FocusContext { app: Some(editor().app), window_title: Some("Untitled".into()), ..FocusContext::default() })
    }
}

#[async_trait]
impl InputSynth for Input {
    async fn pointer(&self, _: PointerOp) -> PResult<()> {
        Ok(())
    }
    async fn keys(&self, op: KeyOp) -> PResult<()> {
        // Like any editor: select all, move to the end, a new line.
        static ALL: Mutex<bool> = Mutex::new(false);
        let mut all = ALL.lock().unwrap();
        let mut doc = DOC.lock().unwrap();
        let mut put = |t: &str| {
            if std::mem::take(&mut *all) {
                doc.clear();
            }
            doc.push_str(t);
        };
        match op {
            KeyOp::Text(t) => put(&t),
            KeyOp::Chord(c) => match c.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
                ["cmd", "a"] => *all = true,
                ["return" | "enter"] => put("\n"),
                ["delete" | "backspace"] => {
                    if std::mem::take(&mut *all) {
                        doc.clear();
                    } else {
                        doc.pop();
                    }
                }
                _ => *all = false,
            },
        }
        Ok(())
    }
    fn pointer_position(&self) -> PResult<Point> {
        Ok(Point { x: 1.0, y: 1.0 })
    }
    fn release_all(&self) {}
}

#[async_trait]
impl Apps for OsApps {
    fn frontmost(&self) -> PResult<AppInfo> {
        Ok(editor().app)
    }
    async fn open(&self, _: &str) -> PResult<()> {
        Ok(())
    }
}

impl Permissions for Perms {
    fn status(&self) -> Vec<(Permission, Grant)> {
        vec![]
    }
    fn request(&self, _: Permission) -> PResult<()> {
        Ok(())
    }
    fn identity(&self) -> String {
        "virtual".into()
    }
}

impl KillSwitchTap for Kill {
    fn install(&self, _: Box<dyn Fn() + Send + Sync>) -> PResult<()> {
        Ok(())
    }
    fn user_input(&self) -> PResult<BoxStream<'static, UserInputActivity>> {
        Ok(Box::pin(stream::pending()))
    }
}

#[async_trait]
impl UserPresence for Nobody {
    async fn confirm(&self, _: &str) -> PResult<Approval> {
        Ok(Approval::Denied)
    }
}


// ------------------------------------------------------------ the run

async fn synth(tts: &dyn TextToSpeech, text: &str, voice: &str) -> (u32, Vec<f32>) {
    let v = Voice { model: String::new(), voice: Some(voice.into()), language: String::new(), expressive_tags: false, style: String::new(), tone: String::new() };
    let mut s = tts.speak(text, &v, CancellationToken::new()).await.unwrap();
    let (mut rate, mut out) = (0, Vec::new());
    while let Some(p) = s.next().await {
        let p = p.unwrap();
        rate = p.sample_rate;
        out.extend(p.samples);
    }
    (rate, out)
}

type Log = Arc<Mutex<Vec<(Instant, TalkEvent)>>>;

async fn wait_for(log: &Log, from: usize, secs: u64, f: impl Fn(&TalkEvent) -> bool) -> Option<(usize, Instant, TalkEvent)> {
    let deadline = Instant::now() + Duration::from_secs(secs);
    loop {
        {
            let l = log.lock().unwrap();
            if let Some((i, (t, e))) = l.iter().enumerate().skip(from).find(|(_, (_, e))| f(e)) {
                return Some((i, *t, e.clone()));
            }
        }
        if Instant::now() > deadline {
            return None;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

fn spoken_since(log: &Log, from: usize) -> String {
    log.lock()
        .unwrap()
        .iter()
        .skip(from)
        .filter_map(|(_, e)| match e {
            TalkEvent::AssistantSpeaking { text, source: Speaker::Task } => Some(text.as_str().to_owned()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn ms(d: Duration) -> u128 {
    d.as_millis()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs Copilot CLI signed in, the speech models, the guard models and Smart Turn"]
async fn a_spoken_conversation_that_can_be_cut_into_and_added_to() {
    let _ = std::fs::create_dir_all(env!("CARGO_TARGET_TMPDIR"));
    let _ = tracing_subscriber::fmt().with_env_filter(tracing_subscriber::EnvFilter::from_default_env()).try_init();
    let mut config = Config::default();
    if let Ok(m) = std::env::var("STOOP_MODEL") {
        config.model = m;
    }
    let (pii, injection) = guards().await.unwrap();
    let boundary = Arc::new(Boundary::new(pii.clone(), &config.private));
    let folder = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("review");
    let judge = Arc::new(Judge::new(config.copilot.clone(), folder, boundary.clone()));
    judge.ready().await.unwrap();
    let gate = Arc::new(Gate::new(Policy::builtin(), pii.clone(), judge, GateConfig::default()));
    let audit = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("audit.jsonl");
    let audit = Arc::new(FileAudit::open(&audit, Duration::from_secs(3600)).unwrap());
    // STOOP_SPEECH=http://127.0.0.1:8000/v1 has it all go through a server.
    let (order, server) = match std::env::var("STOOP_SPEECH") {
        Ok(url) => (EngineKind::Server, VoiceServer { url, ..VoiceServer::default() }),
        Err(_) => (EngineKind::Stoop, VoiceServer::default()),
    };
    let voices = Speech::find(&[order], &server).await.unwrap();
    let tts = voices.speaking.clone();
    let stack = Stack { platform: Arc::new(Os), gate, pii, injection, audit, speech: voices };

    let lines = [
        ("chatter", "Hey, stop that. I told him the meeting is on Thursday, and could you open the window?"),
        ("call", "Hey Stoop, what is seven times six?"),
        ("q1", "What is the capital of France? Just the city, please."),
        ("q2", "And of Italy?"),
        ("story", "Tell me a long story about a dragon who learns to bake bread."),
        ("barge", "Sorry, stop. How many legs does a spider have?"),
        ("back", "What was the story about that you were telling me?"),
        ("tale", "Tell me a long story about a lighthouse keeper."),
        ("stop", "Stop."),
        ("task", "Type a shopping list into the document on my screen: apples, bread and cheese, one per line."),
        ("add", "Also add two bottles of milk."),
    ];
    // Someone on television, who is not to be listened to.
    let tv = [
        ("tv1", "Good evening, and welcome back to the programme. Tonight we visit a small harbour town that has not changed in two hundred years."),
        ("tv2", "The recipe is simple: two onions, some butter, and a great deal of patience. My grandmother made it every Sunday."),
    ];
    let mut speech = std::collections::HashMap::new();
    for (k, text) in tv {
        speech.insert(k, synth(&tts, text, "serena").await.1);
    }
    let mut rate = 0;
    for (k, text) in lines {
        let (r, pcm) = synth(&tts, text, "aiden").await;
        rate = r;
        speech.insert(k, pcm);
    }
    let wire = Arc::new(Wire::default());
    *wire.mic_rate.lock().unwrap() = rate;
    *wire.out_rate.lock().unwrap() = 24_000;

    let assistant = Arc::new(Assistant::new(stack.clone(), config, boundary));
    let start = Instant::now();
    assistant.warm_up(stack.platform.clone()).await.unwrap();
    let mut report = vec![format!("brain ready in {} ms", ms(start.elapsed()))];
    let (etx, mut erx) = mpsc::unbounded_channel();
    let log: Log = Arc::default();
    let l2 = log.clone();
    let t0 = Instant::now();
    tokio::spawn(async move {
        while let Some(e) = erx.recv().await {
            println!("{:>7.2}s  {e:?}", t0.elapsed().as_secs_f64());
            l2.lock().unwrap().push((Instant::now(), e));
        }
    });
    let doze = Arc::new(Doze::new("Hey Stoop", true));
    let follower = Arc::new(stoop_app::whose::Follower::load().await.unwrap());
    let opts = TalkOptions { captions: true, doze: Some(doze.clone()), follower: Some(follower), ..TalkOptions::default() };
    let cancel = CancellationToken::new();
    let run = tokio::spawn(talk::run(stack, Arc::new(Virtual(wire.clone())), assistant.clone(), opts, Some(etx), cancel.clone()));
    wait_for(&log, 0, 60, |e| matches!(e, TalkEvent::Ready)).await.expect("not ready");
    tokio::time::sleep(Duration::from_secs(1)).await;
    let speaking = |e: &TalkEvent| matches!(e, TalkEvent::AssistantSpeaking { source: Speaker::Task, .. });
    let finished = |e: &TalkEvent| matches!(e, TalkEvent::AssistantFinished { source: Speaker::Task });

    // Asleep, it lets people talk, and wakes to its name with the question.
    let from = log.lock().unwrap().len();
    // STOOP_NO_CHATTER leaves this scene out, to measure the others.
    if std::env::var_os("STOOP_NO_CHATTER").is_none() {
        wire.speak(&speech["chatter"]);
        tokio::time::sleep(Duration::from_secs(5)).await;
    }
    assert_eq!(log.lock().unwrap().len(), from, "it took part in someone else's conversation");
    let (_, end) = wire.speak(&speech["call"]);
    let (i, woke, _) = wait_for(&log, from, 20, |e| matches!(e, TalkEvent::Woken)).await.expect("it slept on");
    let says = |e: &TalkEvent| matches!(e, TalkEvent::AssistantSpeaking { text, .. } if text.contains("42") || text.to_lowercase().contains("forty"));
    let (i, spoke, _) = wait_for(&log, i, 60, says).await.unwrap_or_else(|| panic!("no answer: {}", spoken_since(&log, from)));
    wait_for(&log, i, 60, finished).await.expect("unfinished");
    let before = end.saturating_duration_since(woke);
    report.push(format!("woken {} ms before the end of the question, answered {} ms after it: {:?}", ms(before), ms(spoke.saturating_duration_since(end)), spoken_since(&log, from)));
    assert!(!doze.dozing());
    tokio::time::sleep(Duration::from_millis(500)).await;

    for (k, right) in [("q1", "Paris"), ("q2", "Rome")] {
        let from = log.lock().unwrap().len();
        let (_, end) = wire.speak(&speech[k]);
        let says = |e: &TalkEvent| matches!(e, TalkEvent::AssistantSpeaking { text, .. } if text.contains(right));
        let (i, spoke, _) = wait_for(&log, from, 60, says).await.unwrap_or_else(|| panic!("no answer: {}", spoken_since(&log, from)));
        wait_for(&log, i, 60, finished).await.expect("unfinished");
        let said = spoken_since(&log, from);
        report.push(format!("{k}: end of speech -> first audio {} ms: {said:?}", ms(spoke.saturating_duration_since(end))));
        assert!(said.contains(right), "{said}");
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    let from = log.lock().unwrap().len();
    wire.speak(&speech["story"]);
    wait_for(&log, from, 60, speaking).await.expect("no story");
    tokio::time::sleep(Duration::from_secs(4)).await;
    // The television talks over the story, twice. It goes on.
    let asked = |log: &Log, from: usize| log.lock().unwrap().iter().skip(from).filter(|(_, e)| matches!(e, TalkEvent::TaskStarted { .. } | TalkEvent::TaskSteered { .. })).count();
    for k in ["tv1", "tv2"] {
        let before = log.lock().unwrap().len();
        let (_, end) = wire.speak(&speech[k]);
        tokio::time::sleep(end.saturating_duration_since(Instant::now())).await;
        let after = log.lock().unwrap().len();
        // A sentence may take ten seconds.
        wait_for(&log, after, 20, speaking).await;
        tokio::time::sleep(Duration::from_secs(1)).await;
        let told = spoken_since(&log, after);
        report.push(format!("{k} over the story: cut off {} times, then went on with {:?}",
            log.lock().unwrap().iter().skip(before).filter(|(_, e)| matches!(e, TalkEvent::Interrupted { .. })).count(), told.chars().take(80).collect::<String>()));
        report.push(format!("   {} requests taken back", asked(&log, before)));
        assert!(!told.is_empty(), "the story ended with {k}");
        let answered = ["good evening", "grandmother", "recipe", "harbour", "welcome"].into_iter().find(|w| told.to_lowercase().contains(w));
        assert_eq!(answered, None, "{k} was answered: {told}");
    }
    let flushes = wire.flushes.lock().unwrap().len();
    let now = log.lock().unwrap().len();
    let (onset, end) = wire.speak(&speech["barge"]);
    let (j, _, _) = wait_for(&log, now, 30, |e| matches!(e, TalkEvent::Interrupted { .. })).await.expect("no barge-in");
    let silent = wire.flushes.lock().unwrap().get(flushes).copied().expect("playback not flushed");
    let answers = |e: &TalkEvent| matches!(e, TalkEvent::AssistantSpeaking { text, .. } if text.to_lowercase().contains("eight") || text.contains('8'));
    let (a, spoke, _) = wait_for(&log, j, 60, answers).await.expect("no answer to the interruption");
    wait_for(&log, a, 60, finished).await.expect("unfinished");
    let said = spoken_since(&log, j);
    report.push(format!("cut in: silent after {} ms, answered {} ms after the end of speech: {said:?}",
        ms(silent.saturating_duration_since(onset)), ms(spoke.saturating_duration_since(end))));
    assert!(said.to_lowercase().contains("eight") || said.contains('8'), "{said}");
    tokio::time::sleep(Duration::from_millis(500)).await;

    let from = log.lock().unwrap().len();
    wire.speak(&speech["back"]);
    let (i, _, _) = wait_for(&log, from, 60, speaking).await.expect("no answer");
    wait_for(&log, i, 60, finished).await.expect("unfinished");
    let said = spoken_since(&log, from);
    report.push(format!("memory of a story that was cut off: {said:?}"));
    assert!(said.to_lowercase().contains("dragon"), "{said}");
    tokio::time::sleep(Duration::from_millis(500)).await;

    // "Stop", and nothing else: it stops, and nobody has a remark on it.
    let from = log.lock().unwrap().len();
    wire.speak(&speech["tale"]);
    wait_for(&log, from, 60, speaking).await.expect("no story");
    tokio::time::sleep(Duration::from_secs(4)).await;
    let from = log.lock().unwrap().len();
    let (_, end) = wire.speak(&speech["stop"]);
    let (_, silent, _) = wait_for(&log, from, 10, |e| matches!(e, TalkEvent::Interrupted { .. })).await.expect("not cut off");
    tokio::time::sleep(Duration::from_secs(8)).await;
    let said = spoken_since(&log, from);
    report.push(format!("stop: silent {} ms after the word, then said {said:?}", ms(silent.saturating_duration_since(end))));
    let steered = log.lock().unwrap()[from..].iter().any(|(_, e)| matches!(e, TalkEvent::TaskSteered { .. }));
    assert!(!steered && said.len() < 20, "went on after a stop: {said}");

    let from = log.lock().unwrap().len();
    let (_, end) = wire.speak(&speech["task"]);
    let (i, spoke, _) = wait_for(&log, from, 60, speaking).await.expect("said nothing");
    wire.speak(&speech["add"]);
    wire.speak(&speech["tv1"]);
    wait_for(&log, i, 90, |e| matches!(e, TalkEvent::TaskFinished { .. })).await.expect("task not finished");
    // What was added may be a task of its own.
    for _ in 0..80 {
        if DOC.lock().unwrap().to_lowercase().contains("milk") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    wait_for(&log, i, 60, finished).await;
    // Added on to a request that is over, it is a request of its own.
    for _ in 0..60 {
        if DOC.lock().unwrap().contains("milk") {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    let doc = DOC.lock().unwrap().clone();
    report.push(format!("task: first audio {} ms, said {:?}, document {doc:?}", ms(spoke.saturating_duration_since(end)), spoken_since(&log, from)));

    cancel.cancel();
    run.await.unwrap().unwrap();
    println!("\n--- report ---");
    for r in &report {
        println!("{r}");
    }
    assert!(!doc.to_lowercase().contains("harbour"), "the television wrote {doc:?}");
    for w in ["apples", "bread", "cheese", "milk"] {
        assert!(doc.to_lowercase().contains(w), "{w} is missing from {doc:?}");
    }
}
