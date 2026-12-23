//! Live check of the real Smart Turn v3.2 model on synthesised speech.
//!
//! `cargo test -p stoop-speech --test live_smart_turn -- --ignored --nocapture`
//! (add `--features coreml` to also time CoreML). The model is downloaded
//! and verified on first use, or taken from `STOOP_SMART_TURN_MODEL`.
//! Speech comes from macOS `say` and, when it is running, the local TTS
//! server at `STOOP_TTS_URL` (default http://127.0.0.1:8000).

#![cfg(feature = "smart-turn")]
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;
use std::time::Instant;

use stoop_core::model::TurnDetector;
use stoop_speech::download::{SMART_TURN_V3_2_CPU, ensure_model};
use stoop_speech::resample::StreamResampler;
use stoop_speech::{Accelerator, SmartTurn, SmartTurnOptions};

/// (complete utterance, a natural truncation of it)
const CASES: &[(&str, &str)] = &[
    (
        "What's the weather like in Paris today?",
        "What's the weather like in",
    ),
    (
        "Please open my calendar and show me tomorrow's meetings.",
        "Please open my calendar and",
    ),
    (
        "I'd like to book a table for two at seven tonight.",
        "I'd like to book a table for, um,",
    ),
    (
        "Can you send that file to Bob?",
        "Can you send that file to",
    ),
    (
        "Turn off the lights in the kitchen.",
        "Turn off the lights in the, uh",
    ),
    (
        "Thanks, that's all I needed.",
        "So what I was thinking is that",
    ),
];

async fn model() -> PathBuf {
    if let Ok(p) = std::env::var("STOOP_SMART_TURN_MODEL") {
        return p.into();
    }
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("models");
    ensure_model(&SMART_TURN_V3_2_CPU, &dir).await.unwrap()
}

/// 24 kHz PCM16 from the local TTS server, resampled to 16 kHz.
async fn server_tts(text: &str) -> Option<Vec<f32>> {
    let base = std::env::var("STOOP_TTS_URL").unwrap_or_else(|_| "http://127.0.0.1:8000".into());
    let body = format!(
        r#"{{"model":"chatterbox-turbo-fp16","input":{},"response_format":"pcm"}}"#,
        json_string(text)
    );
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/audio/speech"))
        .header("content-type", "application/json")
        .body(body)
        .timeout(std::time::Duration::from_secs(60))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let bytes = resp.bytes().await.ok()?;
    let pcm: Vec<f32> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from(i16::from_le_bytes(*b)) / 32768.0)
        .collect();
    let mut rs = StreamResampler::new(24_000, 16_000).unwrap();
    let mut out = Vec::new();
    rs.push(&pcm, &mut out);
    Some(trim(out))
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Cuts leading and trailing silence, so trailing silence is controlled.
fn trim(x: Vec<f32>) -> Vec<f32> {
    let (on, off) = common::speech_bounds(&x);
    x[on..off.min(x.len())].to_vec()
}

/// What the turn model sees when the VAD pauses: speech, then `pause`
/// seconds of room noise.
fn at_pause(speech: &[f32], pause: f32) -> Vec<f32> {
    let mut x = common::silence(0.3);
    x.extend(speech);
    x.extend(common::silence(pause));
    common::add_noise(&mut x, 0.001);
    x
}

struct Row {
    source: &'static str,
    complete: bool,
    text: String,
    p: [f32; 3],
}

#[tokio::test]
#[ignore = "runs the real model; downloads it on first use"]
async fn smart_turn_separates_complete_from_truncated_speech() {
    let path = model().await;
    let st = SmartTurn::load(&path, &SmartTurnOptions::default()).unwrap();
    const PAUSES: [f32; 3] = [0.2, 0.5, 1.0];

    let mut rows = Vec::new();
    let server_up = server_tts("Hello.").await.is_some();
    for (full, cut) in CASES {
        for (complete, text) in [(true, *full), (false, *cut)] {
            let mut sources: Vec<(&'static str, Vec<f32>)> = Vec::new();
            if let Some(x) = common::say(text, "Samantha") {
                sources.push(("say", trim(x)));
            }
            if server_up && let Some(x) = server_tts(text).await {
                sources.push(("chatterbox", x));
            }
            for (source, speech) in sources {
                let mut p = [0.0; 3];
                for (k, pause) in PAUSES.iter().enumerate() {
                    let x = at_pause(&speech, *pause);
                    if k == 0 {
                        let wav = common::tmp(&format!(
                            "st-{source}-{}-{}.wav",
                            complete as u8,
                            rows.len()
                        ));
                        write_wav(&wav, &x);
                    }
                    p[k] = st.end_probability(&x).unwrap();
                }
                rows.push(Row {
                    source,
                    complete,
                    text: text.to_owned(),
                    p,
                });
            }
        }
    }
    assert!(!rows.is_empty(), "no speech source available");

    println!(
        "\n{:<11} {:<9} {:>6} {:>6} {:>6}  text",
        "source", "kind", "0.2s", "0.5s", "1.0s"
    );
    for r in &rows {
        let kind = if r.complete { "complete" } else { "truncated" };
        println!(
            "{:<11} {:<9} {:>6.3} {:>6.3} {:>6.3}  {}",
            r.source, kind, r.p[0], r.p[1], r.p[2], r.text
        );
    }
    let mean = |complete: bool, k: usize| {
        let v: Vec<f32> = rows
            .iter()
            .filter(|r| r.complete == complete)
            .map(|r| r.p[k])
            .collect();
        v.iter().sum::<f32>() / v.len() as f32
    };
    let correct = rows
        .iter()
        .filter(|r| (r.p[0] >= 0.5) == r.complete)
        .count();
    println!(
        "mean p at 0.2 s: complete {:.3}, truncated {:.3}; {correct}/{} classified correctly at 0.2 s",
        mean(true, 0),
        mean(false, 0),
        rows.len()
    );
    assert!(mean(true, 0) > mean(false, 0) + 0.3);
    assert!(correct * 4 >= rows.len() * 3, "at least 75% correct");

    // Latency: one prediction on an eight-second window.
    let x = at_pause(
        &common::say(CASES[0].0, "Samantha").unwrap_or_else(|| common::silence(2.0)),
        0.2,
    );
    for (name, accel) in [("auto", Accelerator::Auto), ("cpu", Accelerator::Cpu), ("coreml", Accelerator::CoreMl)] {
        let Ok(st) = SmartTurn::load(
            &path,
            &SmartTurnOptions {
                accelerator: accel,
                ..SmartTurnOptions::default()
            },
        ) else {
            println!("{name}: not available in this build");
            continue;
        };
        st.predict(&x).unwrap();
        let mut times: Vec<f64> = (0..20)
            .map(|_| {
                let t = Instant::now();
                st.predict(&x).unwrap();
                t.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        times.sort_by(f64::total_cmp);
        println!(
            "{name}: median {:.1} ms, p90 {:.1} ms (features + inference)",
            times[10], times[18]
        );
    }
    let feats = stoop_speech::features::WhisperFeatures::new();
    let t = Instant::now();
    for _ in 0..20 {
        std::hint::black_box(
            feats.compute(&stoop_speech::features::WhisperFeatures::fit_window(&x)),
        );
    }
    println!(
        "features alone: {:.1} ms",
        t.elapsed().as_secs_f64() * 1000.0 / 20.0
    );
}

fn write_wav(path: &std::path::Path, x: &[f32]) {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for &s in x {
        w.write_sample(s).unwrap();
    }
    w.finalize().unwrap();
}
