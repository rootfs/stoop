//! The engine with its real models. Run with
//! `cargo test --release -p stoop-voice -- --ignored --nocapture`, with the
//! models where oMLX keeps them.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
#![allow(clippy::unwrap_used, clippy::print_stdout)]

use std::path::PathBuf;
use std::time::{Duration, Instant};

use futures::StreamExt;
use stoop_voice::{Engine, Manner};

fn model(name: &str) -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap()).join(".omlx/models").join(name)
}

fn calm() -> Manner {
    Manner { style: "Speak in a calm, warm, friendly and steady voice, at an even, natural pace.".into(), seed: Some(1), ..Manner::default() }
}

/// To 16 kHz, well enough for a recogniser.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss, clippy::cast_precision_loss)]
fn at_16k(all: &[f32]) -> Vec<f32> {
    let step = 1.5;
    (0..(all.len() as f32 / step) as usize)
        .map(|i| {
            let at = i as f32 * step;
            let (a, b) = (all[at as usize], all.get(at as usize + 1).copied().unwrap_or(0.0));
            a + (b - a) * at.fract()
        })
        .collect()
}

fn letters(s: &str) -> String {
    s.to_lowercase().chars().filter(|c| c.is_alphanumeric()).collect()
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "needs the speech models and a GPU"]
async fn it_understands_itself_and_hears_while_it_speaks() {
    let start = Instant::now();
    let engine = Engine::load(model("Qwen3-ASR-1.7B-8bit"), model("Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit")).await.unwrap();
    println!("loaded in {:?}", start.elapsed());

    let mut kept = Vec::new();
    for text in ["What is the capital of France?", "明天上午九点提醒我开会。", "Vergiss nicht, morgen früh Brot zu kaufen."] {
        let asked = Instant::now();
        let mut speech = engine.say(text, &calm());
        let (mut parts, mut first) = (Vec::new(), None);
        while let Some(p) = speech.next().await {
            first.get_or_insert_with(|| asked.elapsed());
            parts.extend(p.unwrap());
        }
        let made = asked.elapsed();
        let sound = at_16k(&parts);
        #[allow(clippy::cast_precision_loss)]
        let seconds = Duration::from_secs_f32(sound.len() as f32 / 16_000.0);
        let asked = Instant::now();
        let heard = engine.hear(&sound, "").await.unwrap().text;
        println!("{text} | first sound {:?} | {seconds:?} made in {made:?} | heard in {:?}: {heard}", first.unwrap(), asked.elapsed());
        assert_eq!(letters(&heard), letters(text));
        assert!(made < seconds, "slower than it plays");
        kept.push(sound);
    }

    // While it speaks, it hears, and does not wait for the end to do so.
    let long = "Once upon a time there was a dragon who wanted to bake bread, and nobody in the village would lend it an oven.";
    let mut speech = engine.say(long, &calm());
    assert!(speech.next().await.unwrap().is_ok());
    let asked = Instant::now();
    assert_eq!(letters(&engine.hear(&kept[0], "").await.unwrap().text), "whatisthecapitaloffrance");
    let waited = asked.elapsed();
    println!("heard in {waited:?} while it spoke");
    assert!(waited < Duration::from_millis(600), "{waited:?}");

    // Cut off, it is free at once for what comes next.
    drop(speech);
    let asked = Instant::now();
    let mut next = engine.say("Yes?", &calm());
    assert!(next.next().await.unwrap().is_ok());
    println!("spoke again {:?} after it was cut off", asked.elapsed());
    assert!(asked.elapsed() < Duration::from_millis(600));

    // A single word after much talk, which the model may take for nothing.
    let before = "Tell me a long story about a dragon who learns to bake bread. Once upon a time a dragon named Ash lived above a \
                  small village. Sorry, stop. How many legs does a spider have? Eight. What was the story about that you were \
                  telling me? It was about Ash, a dragon learning to bake bread. Type a shopping list into the document on my \
                  screen. ";
    let mut lost = Vec::new();
    for word in ["Apples.", "Stop.", "Yes.", "Bread.", "Cancel.", "Tomorrow."] {
        for seed in 0..4 {
            let manner = Manner { voice: "aiden".into(), seed: Some(seed), ..Manner::default() };
            let mut sound = Vec::new();
            let mut speech = engine.say(word, &manner);
            while let Some(p) = speech.next().await {
                sound.extend(p.unwrap());
            }
            if engine.hear(&at_16k(&sound), &before.repeat(3)).await.unwrap().text.is_empty() {
                lost.push((word, seed));
            }
        }
    }
    assert!(lost.is_empty(), "heard nothing in {lost:?}");

    // Too short to be speech, and nothing at all.
    assert_eq!(engine.hear(&[0.0; 100], "").await.unwrap().text, "");
    assert_eq!(engine.hear(&[], "").await.unwrap().text, "");
}
