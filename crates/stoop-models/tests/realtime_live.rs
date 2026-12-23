//! Live realtime conversations against the oMLX server on this machine
//! (`/v1/realtime` with Qwen3-Omni). The user's questions are spoken by the
//! server's own Qwen3-TTS model, streamed in memory, and sent up in 20 ms
//! chunks at real-time pace, as a microphone would.
//!
//! cargo test -p stoop-models --test realtime_live -- --ignored --nocapture --test-threads=1
#![allow(clippy::unwrap_used, clippy::print_stdout, clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde_json::json;
use tokio_util::sync::CancellationToken;
use stoop_core::model::{
    REALTIME_SAMPLE_RATE, RealtimeCommand, RealtimeConfig, RealtimeEvent, RealtimeModel, RealtimeSession, ResponseStatus,
    TextToSpeech, ToolCall, ToolSpec, Voice,
};
use stoop_models::{Endpoint, OpenAiRealtime, OpenAiTts};

const OMNI: &str = "Qwen3-Omni-30B-A3B-Instruct-8bit";
const TTS: &str = "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit";
const CHUNK: usize = (REALTIME_SAMPLE_RATE / 50) as usize;

/// One realtime session at a time: the server caps concurrent sessions.
static SERVER: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

fn endpoint() -> Endpoint {
    Endpoint::new(&std::env::var("STOOP_OMLX").unwrap_or_else(|_| "http://127.0.0.1:8000/v1".into()), false).unwrap()
}

/// Speaks `text` with Qwen3-TTS and returns 24 kHz PCM16.
async fn say(text: &str, voice: &str) -> Vec<i16> {
    let tts = OpenAiTts::new(endpoint());
    let v = Voice { model: TTS.into(), voice: Some(voice.into()), language: String::new(), expressive_tags: false, style: String::new(), tone: String::new() };
    let mut s = tts.speak(text, &v, CancellationToken::new()).await.unwrap();
    let (mut rate, mut samples) = (0, Vec::new());
    while let Some(p) = s.next().await {
        let p = p.unwrap();
        rate = p.sample_rate;
        samples.extend(p.samples);
    }
    assert!(!samples.is_empty(), "the TTS model produced no speech");
    let pcm = resample(&samples, rate, REALTIME_SAMPLE_RATE);
    println!("[tts] {text:?}: {:.2} s of speech at {rate} Hz", pcm.len() as f64 / f64::from(REALTIME_SAMPLE_RATE));
    pcm.iter().map(|s| (s.clamp(-1.0, 1.0) * 32767.0) as i16).collect()
}

fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let step = f64::from(from) / f64::from(to);
    let n = (x.len() as f64 / step) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 * step;
            let j = t as usize;
            let f = (t - j as f64) as f32;
            let b = x.get(j + 1).copied().unwrap_or(x[j]);
            x[j] * (1.0 - f) + b * f
        })
        .collect()
}

async fn connect(cfg: RealtimeConfig) -> RealtimeSession {
    let model = OpenAiRealtime::new(endpoint(), OMNI);
    let t = Instant::now();
    let s = model.connect(cfg).await.unwrap();
    println!("[realtime] connected in {} ms, caps {:?}", t.elapsed().as_millis(), s.caps);
    s
}

/// Streams the utterance at real-time pace in 20 ms chunks, with a little
/// silence on either side as a microphone would capture.
async fn talk(s: &RealtimeSession, pcm: &[i16]) {
    let silence = vec![0i16; REALTIME_SAMPLE_RATE as usize / 5];
    let audio: Vec<i16> = silence.iter().chain(pcm).chain(&silence).copied().collect();
    let mut tick = tokio::time::interval(Duration::from_millis(20));
    for chunk in audio.chunks(CHUNK) {
        tick.tick().await;
        s.commands.send(RealtimeCommand::Audio(Arc::from(chunk))).await.unwrap();
    }
}

#[derive(Debug, Default)]
struct Reply {
    text: String,
    audio_samples: usize,
    calls: Vec<ToolCall>,
    status: Option<ResponseStatus>,
    errors: Vec<(String, String)>,
    first_text: Option<Duration>,
    first_audio: Option<Duration>,
    total: Duration,
}

impl Reply {
    fn audio_secs(&self) -> f64 {
        self.audio_samples as f64 / f64::from(REALTIME_SAMPLE_RATE)
    }

    fn print(&self, label: &str) {
        let ms = |d: Option<Duration>| d.map_or_else(|| "-".into(), |d| format!("{} ms", d.as_millis()));
        println!(
            "[{label}] commit→first text {}, commit→first audio {}, total {} ms; {:.2} s audio; status {:?}\n[{label}] reply: {:?}",
            ms(self.first_text),
            ms(self.first_audio),
            self.total.as_millis(),
            self.audio_secs(),
            self.status,
            self.text
        );
    }
}

/// Collects one reply. `stop_after` barges in once that much audio arrived:
/// it cancels and truncates, and returns how long the audio kept coming.
async fn collect(s: &mut RealtimeSession, start: Instant, stop_after: Option<Duration>) -> (Reply, Option<BargeIn>) {
    let mut r = Reply::default();
    let mut barge: Option<BargeIn> = None;
    loop {
        let ev = tokio::time::timeout(Duration::from_secs(120), s.events.recv()).await.unwrap().unwrap();
        match ev {
            RealtimeEvent::Text(t) => {
                r.first_text.get_or_insert(start.elapsed());
                r.text.push_str(&t);
            }
            RealtimeEvent::Audio(p) => {
                assert_eq!(p.sample_rate, REALTIME_SAMPLE_RATE);
                r.first_audio.get_or_insert(start.elapsed());
                r.audio_samples += p.samples.len();
                if let Some(b) = &mut barge {
                    b.late_audio_samples += p.samples.len();
                    b.last_audio = Some(b.at.elapsed());
                } else if let Some(after) = stop_after
                    && r.audio_secs() >= after.as_secs_f64()
                {
                    let heard_ms = after.as_millis() as u32;
                    s.commands.send(RealtimeCommand::Cancel).await.unwrap();
                    s.commands.send(RealtimeCommand::Truncate { audio_end_ms: heard_ms, heard_text: None }).await.unwrap();
                    barge = Some(BargeIn {
                        at: Instant::now(),
                        heard_ms,
                        late_audio_samples: 0,
                        last_audio: None,
                        done: None,
                        truncated: None,
                    });
                }
            }
            RealtimeEvent::ToolCall(c) => r.calls.push(c),
            RealtimeEvent::Truncated => {
                if let Some(b) = &mut barge {
                    b.truncated = Some(b.at.elapsed());
                }
            }
            RealtimeEvent::Error { code, message } => {
                println!("[realtime] error {code}: {message}");
                r.errors.push((code, message));
            }
            RealtimeEvent::ResponseDone { status, usage } => {
                r.total = start.elapsed();
                r.status = Some(status);
                if let Some(b) = &mut barge {
                    b.done = Some(b.at.elapsed());
                }
                println!("[realtime] done {status:?}, usage {usage:?}");
                break;
            }
            RealtimeEvent::Committed | RealtimeEvent::ResponseStarted => {}
        }
    }
    if let Some(b) = &mut barge
        && b.truncated.is_none()
    {
        while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(10), s.events.recv()).await {
            if matches!(ev, RealtimeEvent::Truncated) {
                b.truncated = Some(b.at.elapsed());
                break;
            }
            println!("[realtime] after done: {ev:?}");
        }
    }
    (r, barge)
}

#[derive(Debug)]
struct BargeIn {
    at: Instant,
    heard_ms: u32,
    late_audio_samples: usize,
    last_audio: Option<Duration>,
    done: Option<Duration>,
    truncated: Option<Duration>,
}

/// Speaks a question, commits, asks for a reply and waits for it.
async fn ask(s: &mut RealtimeSession, question: &[i16]) -> Reply {
    talk(s, question).await;
    let start = Instant::now();
    s.commands.send(RealtimeCommand::Commit).await.unwrap();
    s.commands.send(RealtimeCommand::Respond).await.unwrap();
    collect(s, start, None).await.0
}

fn has(text: &str, words: &[&str]) -> bool {
    let t = text.to_lowercase();
    words.iter().any(|w| t.contains(w))
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the oMLX server with Qwen3-Omni and Qwen3-TTS"]
async fn spoken_question_gets_a_spoken_answer() {
    let _one = SERVER.lock().await;
    let q = say("What is the capital of France?", "ryan").await;
    let mut s = connect(RealtimeConfig::default()).await;
    let r = ask(&mut s, &q).await;
    r.print("english");
    assert_eq!(r.status, Some(ResponseStatus::Completed));
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(r.audio_secs() > 0.5, "the reply should be spoken");
    assert!(has(&r.text, &["paris"]), "unexpected answer {:?}", r.text);

    // A second turn in the same session keeps the conversation.
    let q2 = say("And what is its most famous tower called?", "ryan").await;
    let r2 = ask(&mut s, &q2).await;
    r2.print("follow-up");
    assert_eq!(r2.status, Some(ResponseStatus::Completed));
    assert!(has(&r2.text, &["eiffel"]), "unexpected answer {:?}", r2.text);
}

/// The mode where Stoop speaks the reply with its own TTS: only the text is
/// used. The server always speaks too (it has no text-only output), so the
/// client simply ignores the audio; barge-in truncates by the heard text.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the oMLX server with Qwen3-Omni and Qwen3-TTS"]
async fn text_output_session_with_separate_tts() {
    let _one = SERVER.lock().await;
    let q = say("Name three primary colors.", "serena").await;
    let mut s = connect(RealtimeConfig::default()).await;
    let r = ask(&mut s, &q).await;
    r.print("text-mode");
    assert_eq!(r.status, Some(ResponseStatus::Completed));
    assert!(has(&r.text, &["red", "blue", "yellow"]), "unexpected answer {:?}", r.text);
    let first_text = r.first_text.unwrap();
    println!("[text-mode] text leads audio by {} ms", r.first_audio.unwrap().saturating_sub(first_text).as_millis());

    // Barge-in in text mode: cancel early and keep only the text our TTS spoke.
    let story = say("Tell me a long story about a dragon who learns to bake bread.", "serena").await;
    talk(&s, &story).await;
    let start = Instant::now();
    s.commands.send(RealtimeCommand::Commit).await.unwrap();
    s.commands.send(RealtimeCommand::Respond).await.unwrap();
    let mut text = String::new();
    let mut at = None;
    loop {
        let ev = tokio::time::timeout(Duration::from_secs(120), s.events.recv()).await.unwrap().unwrap();
        match ev {
            RealtimeEvent::Text(t) if at.is_none() => {
                text.push_str(&t);
                if text.split_whitespace().count() >= 8 {
                    let heard: String = text.split_whitespace().take(5).collect::<Vec<_>>().join(" ");
                    println!("[text-mode] barge-in after {} ms; heard {heard:?}", start.elapsed().as_millis());
                    s.commands.send(RealtimeCommand::Cancel).await.unwrap();
                    s.commands
                        .send(RealtimeCommand::Truncate { audio_end_ms: 0, heard_text: Some(heard) })
                        .await
                        .unwrap();
                    at = Some(Instant::now());
                }
            }
            RealtimeEvent::ResponseDone { status, .. } => {
                println!("[text-mode] {status:?} {} ms after cancel", at.map_or(0, |a| a.elapsed().as_millis()));
                assert_eq!(status, ResponseStatus::Cancelled);
            }
            RealtimeEvent::Truncated => {
                println!("[text-mode] truncated {} ms after cancel", at.map_or(0, |a| a.elapsed().as_millis()));
                break;
            }
            RealtimeEvent::Error { code, message } => panic!("{code}: {message}"),
            _ => {}
        }
    }
    let q = say("Repeat exactly the last sentence you said to me.", "serena").await;
    let r = ask(&mut s, &q).await;
    r.print("text-mode recall");
    assert_eq!(r.status, Some(ResponseStatus::Completed));
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the oMLX server with Qwen3-Omni and Qwen3-TTS"]
async fn barge_in_stops_the_reply_quickly() {
    let _one = SERVER.lock().await;
    let story = say("Tell me a long story about a dragon who learns to bake bread.", "ryan").await;
    let mut s = connect(RealtimeConfig::default()).await;
    talk(&s, &story).await;
    let start = Instant::now();
    s.commands.send(RealtimeCommand::Commit).await.unwrap();
    s.commands.send(RealtimeCommand::Respond).await.unwrap();
    let (r, b) = collect(&mut s, start, Some(Duration::from_millis(1500))).await;
    r.print("barge-in");
    let b = b.expect("the reply ended before the barge-in");
    let ms = |d: Option<Duration>| d.map_or_else(|| "-".into(), |d| format!("{} ms", d.as_millis()));
    println!(
        "[barge-in] after cancel: {:.0} ms more audio arrived (last {}), response.done {}, truncated {}",
        b.late_audio_samples as f64 * 1000.0 / f64::from(REALTIME_SAMPLE_RATE),
        ms(b.last_audio),
        ms(b.done),
        ms(b.truncated)
    );
    assert_eq!(r.status, Some(ResponseStatus::Cancelled));
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    assert!(b.done.unwrap() < Duration::from_millis(500), "the reply kept going after the cancel");
    assert!(b.truncated.is_some(), "the server did not confirm the truncation");
    assert!(b.heard_ms > 0);

    // The conversation goes on after the cut.
    let q = say("Okay, stop. What is two plus two?", "ryan").await;
    let r = ask(&mut s, &q).await;
    r.print("after barge-in");
    assert_eq!(r.status, Some(ResponseStatus::Completed));
    assert!(has(&r.text, &["four", "4"]), "unexpected answer {:?}", r.text);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the oMLX server with Qwen3-Omni and Qwen3-TTS"]
async fn tool_call_round_trip() {
    let _one = SERVER.lock().await;
    let tool = ToolSpec {
        name: "get_weather".into(),
        description: "Current weather for a city.".into(),
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}),
    };
    let mut s = connect(RealtimeConfig { tools: vec![tool], ..RealtimeConfig::default() }).await;
    assert!(s.caps.tools, "the server should report tool support");
    let q = say("What's the weather like in Tokyo right now?", "ryan").await;
    let r = ask(&mut s, &q).await;
    r.print("tool call");
    assert!(r.errors.is_empty(), "{:?}", r.errors);
    let call = r.calls.first().expect("no tool call").clone();
    println!("[tool] {} {}", call.name, call.arguments);
    assert_eq!(call.name, "get_weather");
    assert!(call.arguments.to_lowercase().contains("tokyo"), "{}", call.arguments);

    let start = Instant::now();
    let output = json!({"city": "Tokyo", "condition": "light snow", "temperature_c": -3}).to_string();
    s.commands.send(RealtimeCommand::ToolOutput { call_id: call.id, output }).await.unwrap();
    s.commands.send(RealtimeCommand::Respond).await.unwrap();
    let (r, _) = collect(&mut s, start, None).await;
    r.print("tool answer");
    assert_eq!(r.status, Some(ResponseStatus::Completed));
    assert!(r.audio_secs() > 0.5);
    assert!(has(&r.text, &["snow", "-3", "minus three", "three"]), "unexpected answer {:?}", r.text);
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the oMLX server with Qwen3-Omni and Qwen3-TTS"]
async fn chinese_question() {
    let _one = SERVER.lock().await;
    let q = say("法国的首都是哪个城市？", "vivian").await;
    let mut s = connect(RealtimeConfig::default()).await;
    let r = ask(&mut s, &q).await;
    r.print("chinese");
    assert_eq!(r.status, Some(ResponseStatus::Completed));
    assert!(r.audio_secs() > 0.5);
    assert!(r.text.contains("巴黎"), "unexpected answer {:?}", r.text);
}
