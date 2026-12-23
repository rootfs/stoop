//! Real speech for tests, synthesised locally into the build's temp dir.

#![allow(dead_code, clippy::unwrap_used)]

use std::path::PathBuf;
use std::process::Command;

pub fn tmp(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("stoop-speech");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

/// Mono 16 kHz speech from macOS `say`, or `None` where it is unavailable.
pub fn say(text: &str, voice: &str) -> Option<Vec<f32>> {
    let path = tmp(&format!(
        "say-{:016x}.wav",
        hash(&format!("{voice}|{text}"))
    ));
    if !path.exists() {
        let status = Command::new("say")
            .args(["-v", voice, "-o"])
            .arg(&path)
            .args(["--file-format=WAVE", "--data-format=LEI16@16000", text])
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
    }
    let mut r = hound::WavReader::open(&path).ok()?;
    let spec = r.spec();
    assert_eq!((spec.sample_rate, spec.channels), (16_000, 1));
    Some(
        r.samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.0)
            .collect(),
    )
}

fn hash(s: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

pub fn silence(secs: f32) -> Vec<f32> {
    vec![0.0; (secs * 16_000.0) as usize]
}

/// Deterministic low-level noise, so silence is not digital zero.
pub fn add_noise(x: &mut [f32], amp: f32) {
    let mut s: u64 = 0x9E37_79B9_7F4A_7C15;
    for v in x {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *v += amp * ((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0);
    }
}

/// Index of the first and last sample above `-40 dBFS` in 10 ms windows.
pub fn speech_bounds(x: &[f32]) -> (usize, usize) {
    let loud: Vec<usize> = x
        .chunks(160)
        .enumerate()
        .filter(|(_, c)| stoop_speech::vad::level_dbfs(c) > -40.0)
        .map(|(i, _)| i * 160)
        .collect();
    (loud[0], loud[loud.len() - 1] + 160)
}
