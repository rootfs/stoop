//! The system voice, with the main loop it needs: so this is a program and not
//! a `#[test]`.
#![allow(clippy::unwrap_used)]

#[cfg(target_os = "macos")]
fn main() {
    use std::time::Duration;

    use futures::StreamExt;
    use stoop_apple::speech::SystemVoice;
    use stoop_core::model::{Pcm, TextToSpeech, Voice};
    use tokio_util::sync::CancellationToken;

    async fn speaks_and_stops() {
        let voice = Voice { model: String::new(), voice: None, language: String::new(), expressive_tags: false, style: String::new(), tone: String::new() };
        for text in ["You have two meetings tomorrow.", "明天上午九点开会。"] {
            let sound: Vec<_> = SystemVoice.speak(text, &voice, CancellationToken::new()).await.unwrap().collect().await;
            let sound: Vec<Pcm> = sound.into_iter().collect::<Result<_, _>>().unwrap();
            #[allow(clippy::cast_precision_loss)]
            let seconds: f32 = sound.iter().map(|p| p.samples.len() as f32 / p.sample_rate as f32).sum();
            assert!((0.8..6.0).contains(&seconds), "{text}: {seconds} s");
        }
        let cancel = CancellationToken::new();
        let long = "And then the dragon went on. ".repeat(200);
        let mut sound = SystemVoice.speak(&long, &voice, cancel.clone()).await.unwrap();
        assert!(sound.next().await.unwrap().is_ok());
        cancel.cancel();
        tokio::time::timeout(Duration::from_secs(5), sound.count()).await.expect("goes on though it was stopped");
    }

    let test = std::thread::spawn(|| {
        tokio::runtime::Builder::new_current_thread().enable_time().build().unwrap().block_on(speaks_and_stops());
    });
    stoop_apple::main_loop(|| test.is_finished());
    test.join().unwrap();
}

#[cfg(not(target_os = "macos"))]
fn main() {}
