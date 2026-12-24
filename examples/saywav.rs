//! `saywav VOICE OUT.wav TEXT`
#![allow(clippy::unwrap_used, missing_docs)]
use futures::StreamExt as _;
use stoop::{assistant::prepare, config::Config};
use stoop_core::{model::{TextToSpeech as _, Voice}, safety::Checks};
#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (stack, _) = prepare(&Config { safety: Checks::Quick, ..Config::default() }).await?;
    for l in std::fs::read_to_string(&a[1])?.lines() {
        let (to, text) = l.split_once('|').unwrap();
        let v = Voice { model: String::new(), voice: Some(a[0].clone()), language: String::new(), expressive_tags: false, style: "Speak naturally and clearly, at an easy pace.".into(), tone: String::new() };
        let mut s = stack.speech.speaking.speak(text, &v, tokio_util::sync::CancellationToken::new()).await?;
        let (mut rate, mut all) = (24000, vec![]);
        while let Some(p) = s.next().await { let p = p?; rate = p.sample_rate; all.extend(p.samples); }
        let mut w = b"RIFF".to_vec(); let n = u32::try_from(all.len() * 2).unwrap();
        w.extend((36 + n).to_le_bytes()); w.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0"); w.extend(rate.to_le_bytes()); w.extend((rate * 2).to_le_bytes()); w.extend(b"\x02\0\x10\0data"); w.extend(n.to_le_bytes());
        w.extend(all.iter().flat_map(|x| ((x.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()));
        std::fs::write(to, w)?;
    }
    Ok(())
}
