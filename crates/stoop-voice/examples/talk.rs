//! Says a text into `speech.wav`, and tells what it hears in it:
//! `cargo run --release -p stoop-voice --example talk -- "Hello!" "cheerful"`
#![allow(clippy::print_stdout, clippy::unwrap_used, clippy::cast_possible_truncation)]

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use futures::StreamExt;
    use stoop_voice::{Engine, Manner, SPEAKING_RATE};

    let mut args = std::env::args().skip(1);
    let text = args.next().unwrap_or_else(|| "Hello there. How can I help you today?".into());
    let style = args.next().unwrap_or_default();
    let models = std::env::var("MODELS").unwrap_or_else(|_| format!("{}/.omlx/models", std::env::var("HOME").unwrap()));

    let engine =
        Engine::load(format!("{models}/Qwen3-ASR-1.7B-8bit"), format!("{models}/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit")).await?;
    let mut speech = engine.say(&text, &Manner { style, ..Manner::default() });
    let mut sound = Vec::new();
    while let Some(piece) = speech.next().await {
        sound.extend(piece?);
    }

    let data: Vec<u8> = sound.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
    let len = data.len() as u32;
    let mut wav = Vec::from(*b"RIFF");
    wav.extend((36 + len).to_le_bytes());
    wav.extend(*b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    wav.extend(SPEAKING_RATE.to_le_bytes());
    wav.extend((SPEAKING_RATE * 2).to_le_bytes());
    wav.extend(*b"\x02\0\x10\0data");
    wav.extend(len.to_le_bytes());
    wav.extend(data);
    std::fs::write("speech.wav", wav)?;

    // Two of three samples: from 24 to 16 kHz, well enough for this.
    let lower: Vec<f32> = sound.as_chunks::<3>().0.iter().flat_map(|c| [c[0], f32::midpoint(c[1], c[2])]).collect();
    let heard = engine.hear(&lower, "").await?;
    println!("speech.wav says, in {}: {}", heard.language.unwrap_or_default(), heard.text);
    Ok(())
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {}
