//! Speaks a script to the assistant as a user would, on the real screen, and
//! notes when each thing happened, to see where the time goes.
//!
//! ```sh
//! cargo run --release --example replay -- SCRIPT OUT [ID]
//! ```
//!
//! A line of SCRIPT is what is said before the assistant answers, with `/`
//! where the speaker pauses. The next one is said once it has finished. OUT
//! gets a line of JSON for each event. A line `~ 60` says nothing for so many
//! seconds, to hear what comes by itself. One that begins with `+5 ` is said five
//! seconds after the one before, whatever goes on. With the ID of a conversation it is
//! carried on. The microphone and the speaker are not used. It needs the
//! permissions of the app, so run it from inside a bundle signed like it.
#![allow(clippy::unwrap_used, clippy::print_stdout, missing_docs)]

use std::io::Write as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt as _;
use futures::stream::{self, BoxStream};
use serde_json::{Value, json};
use stoop::assistant::{Assistant, prepare};
use stoop::config::Config;
use stoop_app::talk::{self, Speaker, TalkEvent, TalkOptions};
use stoop_core::model::{TextToSpeech, Voice};
use stoop_platform::{AudioDevice, AudioFormat, AudioFrame, DeviceChange, DuplexAudio, PlaybackSink};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// Between two parts of what is said.
const PAUSE: Duration = Duration::from_millis(900);
/// After an answer, before the next line.
const REST: Duration = Duration::from_millis(1500);
/// The longest one line may take.
const MOST: Duration = Duration::from_secs(420);
const RATE: u32 = 24_000;

#[derive(Default)]
struct Wire {
    mic: Mutex<std::collections::VecDeque<f32>>,
    /// Samples waiting, samples played, and when that was so.
    out: Mutex<(u64, u64, Option<Instant>)>,
}

impl Wire {
    fn advance(&self) -> (u64, u64) {
        let mut o = self.out.lock().unwrap();
        let now = Instant::now();
        if let Some(last) = o.2 {
            let n = (((now - last).as_secs_f64() * f64::from(RATE)) as u64).min(o.0);
            o.0 -= n;
            o.1 += n;
        }
        o.2 = Some(now);
        (o.0, o.1)
    }
}

struct Virtual(Arc<Wire>);
struct Sink(Arc<Wire>);

impl PlaybackSink for Sink {
    fn push(&mut self, pcm: &[f32]) -> stoop_platform::Result<()> {
        self.0.advance();
        self.0.out.lock().unwrap().0 += pcm.len() as u64;
        Ok(())
    }
    fn flush_now(&mut self) {
        self.0.advance();
        self.0.out.lock().unwrap().0 = 0;
    }
    fn played_samples(&self) -> u64 {
        self.0.advance().1
    }
    fn queued_samples(&self) -> u64 {
        self.0.advance().0
    }
}

#[async_trait]
impl DuplexAudio for Virtual {
    fn devices(&self) -> stoop_platform::Result<Vec<AudioDevice>> {
        Ok(Vec::new())
    }
    async fn open_capture(&self) -> stoop_platform::Result<BoxStream<'static, AudioFrame>> {
        let (wire, n) = (self.0.clone(), RATE as usize / 50);
        let (tx, mut rx) = mpsc::unbounded_channel();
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
                if tx.send(AudioFrame { sample_rate: RATE, samples }).is_err() {
                    break;
                }
            }
        });
        Ok(stream::poll_fn(move |cx| rx.poll_recv(cx)).boxed())
    }
    async fn open_playback(&self, _: AudioFormat) -> stoop_platform::Result<Box<dyn PlaybackSink>> {
        Ok(Box::new(Sink(self.0.clone())))
    }
    fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
        stream::pending().boxed()
    }
}

/// Without the silence around it, so that its end is the end.
async fn synth(tts: &dyn TextToSpeech, text: &str) -> Vec<f32> {
    let v = Voice { model: String::new(), voice: Some("aiden".into()), language: String::new(), expressive_tags: false, style: String::new(), tone: String::new() };
    let mut s = tts.speak(text, &v, CancellationToken::new()).await.unwrap();
    let mut out = Vec::new();
    while let Some(p) = s.next().await {
        out.extend(p.unwrap().samples);
    }
    let loud = |s: &f32| s.abs() > 0.02;
    let (a, b) = (out.iter().position(loud).unwrap_or(0), out.iter().rposition(loud).unwrap_or(0));
    out[a..=b.max(a)].to_vec()
}

fn told(e: &TalkEvent) -> (&'static str, Value) {
    match e {
        TalkEvent::UserTurnStarted { .. } => ("user_began", Value::Null),
        TalkEvent::UserTurnEnded { .. } => ("turn_over", Value::Null),
        TalkEvent::UserTranscript { text, .. } => ("heard", json!(text)),
        TalkEvent::AssistantSpeaking { text, .. } => ("speaking", json!(text)),
        TalkEvent::AssistantFinished { .. } => ("spoke", Value::Null),
        TalkEvent::Interrupted { .. } => ("interrupted", Value::Null),
        TalkEvent::TaskStarted { task, .. } => ("began", json!(task)),
        TalkEvent::TaskProgress { text, spoken, .. } => (if *spoken { "wrote" } else { "did" }, json!(text)),
        TalkEvent::TaskFinished { task, outcome } => ("finished", json!([task, format!("{outcome:?}").chars().take(40).collect::<String>()])),
        TalkEvent::HandsOff { waiting } => ("hands_off", json!(waiting)),
        TalkEvent::ConfirmationRequested { summary, .. } => ("asks", json!(summary)),
        TalkEvent::ConfirmationResolved { approved, .. } => ("answered", json!(approved)),
        TalkEvent::Error(e) => ("error", json!(e)),
        _ => ("other", Value::Null),
    }
}

struct Log {
    out: std::fs::File,
    all: Vec<&'static str>,
    /// Requests begun and not finished, and when something last happened.
    open: i64,
    last: Instant,
}

fn note(log: &Mutex<Log>, what: &'static str, more: Value) {
    let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64();
    let mut l = log.lock().unwrap();
    writeln!(l.out, "{}", json!({ "at": at, "what": what, "more": more })).unwrap();
    l.all.push(what);
    l.last = Instant::now();
    match what {
        "began" => l.open += 1,
        "finished" => l.open -= 1,
        _ => {}
    }
}

fn main() -> anyhow::Result<()> {
    if let Some(code) = stoop_app::identity::relaunch_as_own_app()? {
        std::process::exit(code);
    }
    let args: Vec<String> = std::env::args().collect();
    let mut config = Config::load()?;
    stoop::path::adopt(&config.copilot)?;
    config.resume = args.get(3).cloned();
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "stoop=debug,stoop_core=debug,stoop_app=debug,stoop_speech=debug".into()))
        .init();
    let (script, out) = (std::fs::read_to_string(&args[1])?, std::fs::File::create(&args[2])?);
    let work = std::thread::spawn(move || tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(replay(script, out, config)));
    stoop_app::speech::main_loop(|| work.is_finished());
    work.join().unwrap()
}

async fn replay(script: String, out: std::fs::File, config: Config) -> anyhow::Result<()> {
    let log = Arc::new(Mutex::new(Log { out, all: Vec::new(), open: 0, last: Instant::now() }));
    let (stack, boundary) = prepare(&config).await?;
    let tts = stack.speech.speaking.clone();
    let mut lines = Vec::new();
    for l in script.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let (after, l) = match l.strip_prefix('+').and_then(|r| r.split_once(' ')) {
            Some((secs, rest)) => (Some(Duration::from_secs(secs.parse()?)), rest),
            None => (None, l),
        };
        let mut parts = Vec::new();
        for p in l.split('/').filter(|_| !l.starts_with('~')) {
            parts.push(synth(&tts, p.trim()).await);
        }
        lines.push((l.to_owned(), parts, after));
    }
    let assistant = Arc::new(Assistant::new(stack.clone(), config, boundary));
    note(&log, "warming", Value::Null);
    assistant.warm_up(stack.platform.clone()).await?;
    note(&log, "warm", json!(assistant.session()));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let l = log.clone();
    tokio::spawn(async move {
        while let Some(e) = rx.recv().await {
            let (what, more) = told(&e);
            if what != "other" {
                note(&l, what, more);
            }
        }
    });
    let (wire, cancel) = (Arc::new(Wire::default()), CancellationToken::new());
    let run = tokio::spawn(talk::run(stack, Arc::new(Virtual(wire.clone())), assistant.clone(), TalkOptions::default(), Some(tx), cancel.clone()));
    tokio::time::sleep(Duration::from_secs(3)).await;
    let soon: Vec<Option<Duration>> = lines.iter().skip(1).map(|l| l.2).chain([None]).collect();
    for ((text, parts, _), soon) in lines.into_iter().zip(soon) {
        note(&log, "says", json!(text));
        if let Some(secs) = text.strip_prefix('~') {
            tokio::time::sleep(Duration::from_secs(secs.trim().parse()?)).await;
            note(&log, "over", Value::Null);
            continue;
        }
        for (i, p) in parts.iter().enumerate() {
            if i > 0 {
                tokio::time::sleep(PAUSE).await;
            }
            note(&log, "part", Value::Null);
            wire.mic.lock().unwrap().extend(p);
            tokio::time::sleep(Duration::from_secs_f64(p.len() as f64 / f64::from(RATE))).await;
        }
        note(&log, "said", Value::Null);
        // Done when it neither works, nor speaks, nor is about to.
        let since = Instant::now();
        if let Some(t) = soon {
            tokio::time::sleep(t).await;
            continue;
        }
        loop {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let (waiting, _) = wire.advance();
            let l = log.lock().unwrap();
            let answered = l.all.iter().rposition(|w| *w == "finished") > l.all.iter().rposition(|w| *w == "said");
            if (answered && l.open <= 0 && waiting == 0 && l.last.elapsed() > REST) || since.elapsed() > MOST {
                break;
            }
        }
        note(&log, "over", json!(since.elapsed().as_secs_f64()));
    }
    note(&log, "end", json!(assistant.session()));
    cancel.cancel();
    let _ = tokio::time::timeout(Duration::from_secs(5), run).await;
    let _ = Speaker::Task;
    Ok(())
}
