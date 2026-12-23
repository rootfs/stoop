//! VAD on real speech (macOS `say`; skipped elsewhere).

mod common;

use std::time::Duration;

use stoop_speech::vad::{SpeechEdge, VAD_SAMPLE_RATE, Vad, VadConfig};

fn edges(x: &[f32]) -> Vec<SpeechEdge> {
    let mut vad = Vad::new(VadConfig::default());
    let mut frames = Vec::new();
    // Uneven chunks, like a capture callback.
    for chunk in x.chunks(333) {
        vad.push(chunk, &mut frames);
    }
    frames.iter().filter_map(|f| f.edge).collect()
}

fn at(sample: usize) -> Duration {
    Duration::from_secs_f64(sample as f64 / f64::from(VAD_SAMPLE_RATE))
}

#[test]
fn speech_is_found_where_it_is() {
    let Some(speech) = common::say("The quick brown fox jumps over the lazy dog.", "Samantha")
    else {
        eprintln!("`say` unavailable; skipped");
        return;
    };
    let mut x = common::silence(1.0);
    x.extend(&speech);
    x.extend(common::silence(1.5));
    common::add_noise(&mut x, 0.002);
    let (on, off) = common::speech_bounds(&x);
    let e = edges(&x);
    let SpeechEdge::Start(start) = e[0] else {
        panic!("{e:?}")
    };
    let Some(SpeechEdge::Stop(stop)) = e.last().copied() else {
        panic!("{e:?}")
    };
    println!(
        "speech {:?}..{:?}, vad {start:?}..{stop:?}, edges {e:?}",
        at(on),
        at(off)
    );
    assert!(
        start + Duration::from_millis(60) >= at(on) && start <= at(on) + Duration::from_millis(150)
    );
    assert!(
        stop + Duration::from_millis(100) >= at(off)
            && stop <= at(off) + Duration::from_millis(300)
    );
    // Word gaps in fluent speech are not pauses.
    assert!(e.len() <= 4, "{e:?}");
}

#[test]
fn noise_and_hum_are_not_speech() {
    let mut x = common::silence(3.0);
    common::add_noise(&mut x, 0.05);
    for (i, v) in x.iter_mut().enumerate() {
        *v += 0.1 * (std::f32::consts::TAU * 50.0 * i as f32 / 16_000.0).sin();
    }
    assert_eq!(edges(&x), vec![]);
}

#[test]
fn a_pause_between_sentences_is_found() {
    let (Some(a), Some(b)) = (
        common::say("Open the calendar.", "Samantha"),
        common::say("Then email Bob.", "Samantha"),
    ) else {
        eprintln!("`say` unavailable; skipped");
        return;
    };
    let mut x = common::silence(0.5);
    x.extend(&a);
    x.extend(common::silence(0.8));
    x.extend(&b);
    x.extend(common::silence(0.8));
    let e = edges(&x);
    let starts = e
        .iter()
        .filter(|e| matches!(e, SpeechEdge::Start(_)))
        .count();
    assert_eq!(starts, 2, "{e:?}");
}
