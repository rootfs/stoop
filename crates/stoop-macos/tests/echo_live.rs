//! Live echo-cancellation measurements through the real speakers and
//! microphone. Speech comes from the local Qwen3-TTS server and stays in
//! memory.
//!
//! ```text
//! cargo test -p stoop-macos --test echo_live -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Needs the microphone permission for the terminal and skips with a
//! message otherwise. A raw cpal capture of the same microphone runs
//! alongside as the reference listener.
#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::print_stdout)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use futures::StreamExt;
use futures::stream::BoxStream;
use tokio::time::timeout;
use stoop_cpal::{CpalAudio, Queue};
use stoop_macos::{MacAudio, MacPlatform};
use stoop_platform::{
    AudioFormat, AudioFrame, DuplexAudio, Grant, Permission, Platform, PlaybackSink, Transport,
};

const TTS_RATE: u32 = 24_000;
const ASSISTANT: &str = "Good afternoon. I found three flights to Lisbon next Tuesday. \
    The cheapest leaves at seven forty in the morning and costs two hundred and twelve euros. \
    Would you like me to book it, or should I look for something later in the day?";
const USER: &str = "Wait, stop. Book the later one instead, the one in the evening.";

type Rec = Vec<(Instant, AudioFrame)>;

fn granted() -> Grant {
    Grant::Granted
}

fn microphone_granted() -> bool {
    let mic = MacPlatform::new()
        .permissions()
        .status()
        .into_iter()
        .find(|(q, _)| *q == Permission::Microphone)
        .map(|(_, g)| g);
    if mic != Some(Grant::Granted) {
        println!("SKIP: microphone permission is {mic:?} for this terminal");
    }
    mic == Some(Grant::Granted)
}

/// 24 kHz mono speech from the local TTS server (16-bit PCM response).
fn speech(voice: &str, text: &str) -> Option<Vec<f32>> {
    let fetch = || -> Result<Vec<f32>, String> {
        let body = format!(
            r#"{{"model":"Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit","input":"{text}","voice":"{voice}","response_format":"pcm"}}"#
        );
        let mut s = TcpStream::connect("127.0.0.1:8000").map_err(|e| e.to_string())?;
        s.set_read_timeout(Some(Duration::from_secs(120))).ok();
        write!(
            s,
            "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .map_err(|e| e.to_string())?;
        let mut raw = Vec::new();
        s.read_to_end(&mut raw).map_err(|e| e.to_string())?;
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or("no HTTP header")?;
        let head = String::from_utf8_lossy(&raw[..split]);
        if !head.starts_with("HTTP/1.1 200") {
            return Err(format!("{head} {}", String::from_utf8_lossy(&raw[split..])));
        }
        Ok(raw[split + 4..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
            .collect())
    };
    match fetch() {
        Ok(p) if p.len() > TTS_RATE as usize => Some(p),
        other => {
            println!(
                "SKIP: no speech from the local TTS server: {:?}",
                other.map(|p| p.len())
            );
            None
        }
    }
}

fn seconds(pcm: &[f32]) -> Duration {
    Duration::from_secs_f64(pcm.len() as f64 / f64::from(TTS_RATE))
}

fn db(power: f64) -> f64 {
    10.0 * power.max(1e-12).log10()
}

fn frame_db(f: &AudioFrame) -> f64 {
    let n = f.samples.len().max(1) as f64;
    db(f.samples.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>() / n)
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Energy of each 100 ms block (ten 10 ms frames) arriving in `[from, to)`.
fn blocks(rec: &Rec, from: Instant, to: Instant) -> Vec<f64> {
    let inside: Vec<&AudioFrame> = rec
        .iter()
        .filter(|(t, _)| *t >= from && *t < to)
        .map(|(_, f)| f)
        .collect();
    inside
        .as_chunks::<10>()
        .0
        .iter()
        .map(|c| {
            let n: usize = c.iter().map(|f| f.samples.len()).sum();
            let e: f64 = c
                .iter()
                .flat_map(|f| f.samples.iter())
                .map(|s| f64::from(*s).powi(2))
                .sum();
            db(e / n.max(1) as f64)
        })
        .collect()
}

fn all_blocks(rec: &Rec) -> Vec<f64> {
    match (rec.first(), rec.last()) {
        (Some((a, _)), Some((b, _))) => blocks(rec, *a, *b + Duration::from_millis(1)),
        _ => Vec::new(),
    }
}

/// Frames with their arrival time, until `dur` has passed.
async fn record(s: &mut BoxStream<'static, AudioFrame>, dur: Duration) -> Rec {
    let end = Instant::now() + dur;
    let mut out = Vec::new();
    while let Some(left) = end.checked_duration_since(Instant::now()) {
        match timeout(left, s.next()).await {
            Ok(Some(f)) => out.push((Instant::now(), f)),
            _ => break,
        }
    }
    out
}

async fn record_both(
    a: &mut BoxStream<'static, AudioFrame>,
    b: &mut BoxStream<'static, AudioFrame>,
    dur: Duration,
) -> (Rec, Rec) {
    tokio::join!(record(a, dur), record(b, dur))
}

/// Median per-block echo reduction where the raw mic clearly hears the
/// speaker (10 dB over the room).
fn paired_erle(raw: &Rec, processed: &Rec, room_db: f64) -> f64 {
    median(
        all_blocks(raw)
            .iter()
            .zip(&all_blocks(processed))
            .filter(|(r, _)| **r > room_db + 10.0)
            .map(|(r, p)| r - p)
            .collect(),
    )
}

/// When the reference listener hears the speaker stop after `t0`: the first
/// frame 20 dB under the pre-flush level (or near the room's), staying
/// there for 50 ms. Includes
/// the microphone's own input latency.
fn silent_after(raw: &Rec, t0: Instant, room_db: f64) -> Option<Duration> {
    let before = median(
        raw.iter()
            .filter(|(t, _)| *t < t0 && t0.duration_since(*t) < Duration::from_millis(200))
            .map(|(_, f)| frame_db(f))
            .collect(),
    );
    let quiet = (before - 20.0).max(room_db + 3.0);
    let after: Vec<_> = raw.iter().filter(|(t, _)| *t >= t0).collect();
    (0..after.len()).find_map(|i| {
        let w = after.get(i..i + 5)?;
        w.iter()
            .all(|(_, f)| frame_db(f) < quiet)
            .then(|| after[i].0.duration_since(t0))
    })
}

/// When `played_samples` stops advancing after a flush at `t0`.
async fn played_settles(sink: &dyn PlaybackSink, t0: Instant) -> Duration {
    let mut last = sink.played_samples();
    let mut changed = Instant::now();
    while changed.elapsed() < Duration::from_millis(60) && t0.elapsed() < Duration::from_secs(2) {
        tokio::time::sleep(Duration::from_millis(1)).await;
        let now = sink.played_samples();
        if now != last {
            last = now;
            changed = Instant::now();
        }
    }
    changed.duration_since(t0)
}

fn tone(secs: f32) -> Vec<f32> {
    (0..(secs * TTS_RATE as f32) as usize)
        .map(|i| 0.5 * (i as f32 * 1000.0 * std::f32::consts::TAU / TTS_RATE as f32).sin())
        .collect()
}

async fn open_sink(audio: &dyn DuplexAudio) -> Box<dyn PlaybackSink> {
    let format = AudioFormat {
        sample_rate: TTS_RATE,
        channels: 1,
    };
    timeout(Duration::from_secs(15), audio.open_playback(format))
        .await
        .expect("playback open timed out")
        .expect("playback")
}

/// Opens capture, returning it with the open and first-frame times.
async fn open_capture(
    audio: &dyn DuplexAudio,
) -> (BoxStream<'static, AudioFrame>, Duration, Duration) {
    let t = Instant::now();
    let mut cap = timeout(Duration::from_secs(15), audio.open_capture())
        .await
        .expect("capture open timed out")
        .expect("capture");
    let opened = t.elapsed();
    timeout(Duration::from_secs(5), cap.next())
        .await
        .expect("no capture frames within 5 s (microphone prompt pending?)")
        .expect("capture ended");
    (cap, opened, t.elapsed())
}

fn ms(d: Duration) -> String {
    format!("{:.0} ms", d.as_secs_f64() * 1e3)
}

struct PathResult {
    idle_db: f64,
    speech_db: f64,
    raw_db: f64,
    erle: f64,
    flush_heard: Option<Duration>,
    flush_clock: Duration,
}

/// Plays `pcm` through `audio` while capturing through it and the raw
/// listener, then flushes a tone mid-play.
async fn run_path(audio: &dyn DuplexAudio, pcm: &[f32], room_db: f64) -> (PathResult, String) {
    let (mut cap, opened, first) = open_capture(audio).await;
    let mut raw = CpalAudio::new(granted)
        .open_capture()
        .await
        .expect("raw listener");
    let mut sink = open_sink(audio).await;

    record(&mut cap, Duration::from_millis(800)).await;
    let idle_db = median(all_blocks(&record(&mut cap, Duration::from_secs(1)).await));

    sink.push(pcm).unwrap();
    let (got, raw_got) = record_both(
        &mut cap,
        &mut raw,
        seconds(pcm) + Duration::from_millis(300),
    )
    .await;
    assert!(
        sink.played_samples() >= pcm.len() as u64 * 9 / 10,
        "playback did not run"
    );

    sink.push(&tone(3.0)).unwrap();
    tokio::time::sleep(Duration::from_millis(1000)).await;
    let listen = record(&mut raw, Duration::from_millis(800));
    let flush = async {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let t0 = Instant::now();
        sink.flush_now();
        (t0, played_settles(sink.as_ref(), t0).await)
    };
    let (heard, (t0, flush_clock)) = tokio::join!(listen, flush);
    assert_eq!(sink.queued_samples(), 0);
    let r = PathResult {
        idle_db,
        speech_db: median(all_blocks(&got)),
        raw_db: median(all_blocks(&raw_got)),
        erle: paired_erle(&raw_got, &got, room_db),
        flush_heard: silent_after(&heard, t0, room_db),
        flush_clock,
    };
    let line = format!(
        "capture open {}, first frame {}; median 100 ms block: idle {:.1} dBFS, during speech {:.1} dBFS \
         (raw mic {:.1} dBFS); flush: played_samples settles in {}, speaker heard stopping after {}",
        ms(opened),
        ms(first),
        r.idle_db,
        r.speech_db,
        r.raw_db,
        ms(r.flush_clock),
        r.flush_heard.map_or("(not detected)".into(), ms),
    );
    (r, line)
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "plays speech through the speakers; needs the microphone and the local TTS server"]
async fn voice_processing_cancels_the_assistants_own_voice() {
    if !microphone_granted() {
        return;
    }
    let Some(pcm) = speech("ryan", ASSISTANT) else {
        return;
    };
    println!("assistant speech: {:.1} s", seconds(&pcm).as_secs_f64());

    let cpal = CpalAudio::new(granted);
    let mut listener = cpal.open_capture().await.unwrap();
    let room_db = median(all_blocks(
        &record(&mut listener, Duration::from_secs(1)).await,
    ));
    drop(listener);
    println!("room (raw mic): {room_db:.1} dBFS");

    let (plain, line) = run_path(&cpal, &pcm, room_db).await;
    println!("cpal: {line}");
    tokio::time::sleep(Duration::from_millis(500)).await;
    let vpio = MacAudio::new(granted);
    let (processed, line) = run_path(&vpio, &pcm, room_db).await;
    println!("voice processing: {line}");
    assert!(
        vpio.echo_cancellation(),
        "fell back: {:?}",
        vpio.fallback_reason()
    );
    let again = vpio.open_capture().await.unwrap();
    println!(
        "other-audio ducking minimised: {:?}",
        vpio.ducking_minimised()
    );
    drop(again);

    let erle_paths = plain.speech_db - processed.speech_db;
    println!(
        "ERLE: cpal path vs voice processing {erle_paths:.1} dB; raw vs processed in the same playback {:.1} dB (cpal path {:.1} dB)",
        processed.erle, plain.erle
    );
    assert!(
        erle_paths > 10.0,
        "echo cancellation removed only {erle_paths:.1} dB"
    );
    assert!(processed.erle > 10.0);
    assert!(processed.flush_clock < Duration::from_millis(200));
}

/// A second speaker (not the one voice processing plays to) stands in for
/// the user talking over the assistant.
fn user_speaker() -> Option<cpal::Device> {
    let host = cpal::default_host();
    let default = host.default_output_device().and_then(|d| d.id().ok());
    let physical: Vec<String> = MacAudio::new(granted)
        .devices()
        .ok()?
        .into_iter()
        .filter(|d| {
            d.output
                && matches!(
                    d.transport,
                    Transport::BuiltIn | Transport::Display | Transport::Usb
                )
        })
        .map(|d| d.id)
        .collect();
    host.output_devices().ok()?.find(|d| {
        let id = d.id().ok();
        id != default && id.is_some_and(|i| physical.contains(&i.to_string()))
    })
}

/// Plays mono 24 kHz `pcm` on `device`; the stream plays until dropped.
fn play_on(device: &cpal::Device, pcm: &[f32]) -> cpal::Stream {
    let def = device.default_output_config().unwrap();
    let channels = usize::from(def.channels());
    let ratio = f64::from(TTS_RATE) / f64::from(def.sample_rate());
    let mut q = Queue::default();
    q.push_interleaved(pcm, 1, usize::MAX).unwrap();
    let mut mono = Vec::new();
    let stream = device
        .build_output_stream::<f32, _, _>(
            def.config(),
            move |data, _| {
                mono.resize(data.len() / channels, 0.0);
                q.render(ratio, &mut mono);
                for (frame, s) in data.chunks_exact_mut(channels).zip(&mono) {
                    frame.fill(*s);
                }
            },
            |_| {},
            Some(Duration::from_secs(5)),
        )
        .unwrap();
    stream.play().unwrap();
    stream
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "plays speech through two speakers; needs the microphone, the local TTS server and a second output device"]
async fn user_speech_survives_while_the_assistant_talks() {
    if !microphone_granted() {
        return;
    }
    let Some(device) = user_speaker() else {
        println!("SKIP: no second physical output device to play the user's voice");
        return;
    };
    let name = device
        .description()
        .map(|d| d.name().to_string())
        .unwrap_or_default();
    let (Some(far), Some(near)) = (speech("ryan", ASSISTANT), speech("serena", USER)) else {
        return;
    };
    let vpio = MacAudio::new(granted);
    let (mut cap, _, _) = open_capture(&vpio).await;
    let mut raw = CpalAudio::new(granted).open_capture().await.unwrap();
    let mut sink = open_sink(&vpio).await;
    let room_db = median(all_blocks(&record(&mut raw, Duration::from_secs(1)).await));
    let near_len = seconds(&near);

    // The user alone, as a reference.
    let t = Instant::now();
    let user = play_on(&device, &near);
    let (alone, alone_raw) =
        record_both(&mut cap, &mut raw, near_len + Duration::from_millis(300)).await;
    drop(user);
    let window = |s: Instant| {
        (
            s + Duration::from_millis(300),
            s + near_len - Duration::from_millis(300),
        )
    };
    let (a, b) = window(t);
    let user_raw_db = median(blocks(&alone_raw, a, b));
    if user_raw_db < room_db + 10.0 {
        println!(
            "SKIP: the user's voice on {name} is inaudible to the mic ({user_raw_db:.1} vs room {room_db:.1} dBFS)"
        );
        return;
    }
    let user_alone_db = median(blocks(&alone, a, b));

    // The assistant talks; three seconds in, the user talks over it.
    tokio::time::sleep(Duration::from_millis(500)).await;
    let start = Instant::now();
    sink.push(&far).unwrap();
    let barge = async {
        tokio::time::sleep(Duration::from_secs(3)).await;
        (Instant::now(), play_on(&device, &near))
    };
    let (rec, (t_user, user)) =
        tokio::join!(record(&mut cap, near_len + Duration::from_secs(4)), barge);
    drop(user);
    sink.flush_now();
    let echo_db = median(blocks(&rec, start + Duration::from_millis(500), t_user));
    let (a, b) = window(t_user);
    let double_talk_db = median(blocks(&rec, a, b));

    println!("user voice on {name}: raw mic {user_raw_db:.1} dBFS, room {room_db:.1} dBFS");
    println!(
        "processed capture, median 100 ms block: user alone {user_alone_db:.1} dBFS, assistant alone (echo) {echo_db:.1} dBFS, both talking {double_talk_db:.1} dBFS"
    );
    println!(
        "user attenuated by {:.1} dB during double talk; user over echo margin {:.1} dB",
        user_alone_db - double_talk_db,
        double_talk_db - echo_db
    );
    assert!(
        double_talk_db - echo_db > 10.0,
        "barge-in would not stand out from the echo"
    );
}
