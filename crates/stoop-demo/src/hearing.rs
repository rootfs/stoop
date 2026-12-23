//! The persona's ears: turns the tapped assistant playback into [`Heard`]
//! utterances by transcribing exactly the audio that was played. Long
//! utterances are transcribed in pieces so the reviewer can react while the
//! assistant is still talking; a flush ends the piece as cut off.

use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use stoop_core::model::ModelResult;
use stoop_speech::resample::StreamResampler;

use crate::reviewer::Heard;
use crate::tap::{Speaker, TapEvent};

/// Speech-to-text for played audio.
#[async_trait]
pub trait Transcriber: Send + Sync {
    /// 16 kHz mono samples.
    async fn transcribe(&self, pcm16k: &[f32], cancel: CancellationToken) -> ModelResult<String>;
}

#[async_trait]
impl Transcriber for stoop_models::OpenAiStt {
    async fn transcribe(&self, pcm16k: &[f32], cancel: CancellationToken) -> ModelResult<String> {
        tokio::select! {
            r = self.transcribe(pcm16k, "") => r,
            () = cancel.cancelled() => Ok(String::new()),
        }
    }
}

/// A finished piece of played speech.
#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub at: Instant,
    pub rate: u32,
    pub samples: Vec<f32>,
    pub cut_off: bool,
}

/// Groups played audio into pieces: a silence gap or a flush ends one, and
/// a piece never grows beyond `max_len` of audio.
#[derive(Debug)]
pub struct Segmenter {
    gap: Duration,
    max_len: Duration,
    cur: Option<Piece>,
    last_end: Option<Instant>,
}

impl Segmenter {
    pub fn new(gap: Duration, max_len: Duration) -> Self {
        Self { gap, max_len, cur: None, last_end: None }
    }

    pub fn audio(&mut self, at: Instant, rate: u32, samples: &[f32]) -> Option<Piece> {
        let chunk = Duration::from_secs_f64(samples.len() as f64 / f64::from(rate.max(1)));
        let mut done = None;
        if let (Some(cur), Some(end)) = (&self.cur, self.last_end)
            && (at.saturating_duration_since(end) >= self.gap || cur.rate != rate)
        {
            done = self.cur.take();
        }
        let cur = self.cur.get_or_insert_with(|| Piece { at, rate, samples: Vec::new(), cut_off: false });
        cur.samples.extend_from_slice(samples);
        self.last_end = Some(at + chunk);
        let len = Duration::from_secs_f64(cur.samples.len() as f64 / f64::from(rate.max(1)));
        if done.is_none() && len >= self.max_len {
            done = self.cur.take();
        }
        done
    }

    pub fn flushed(&mut self) -> Option<Piece> {
        self.cur.take().map(|mut p| {
            p.cut_off = true;
            p
        })
    }

    /// Ends the current piece once `now` is a gap past its last audio.
    pub fn tick(&mut self, now: Instant) -> Option<Piece> {
        match self.last_end {
            Some(end) if now.saturating_duration_since(end) >= self.gap => self.cur.take(),
            _ => None,
        }
    }

    pub fn speaking(&self, now: Instant) -> bool {
        self.last_end.is_some_and(|end| now.saturating_duration_since(end) < Duration::from_millis(300))
    }
}

/// Listens to the assistant's tapped playback and sends transcribed pieces.
/// `speaking` is updated as audio plays (for interruption decisions).
pub async fn listen(
    mut taps: mpsc::UnboundedReceiver<TapEvent>,
    transcriber: Arc<dyn Transcriber>,
    origin: Instant,
    out: mpsc::UnboundedSender<Heard>,
    speaking: Arc<std::sync::atomic::AtomicBool>,
    cancel: CancellationToken,
) {
    use std::sync::atomic::Ordering;
    let mut seg = Segmenter::new(Duration::from_millis(700), Duration::from_secs(4));
    let mut tick = tokio::time::interval(Duration::from_millis(100));
    let (piece_tx, mut piece_rx) = mpsc::unbounded_channel::<Piece>();
    // Transcription runs in order on its own task so listening never stalls.
    let worker = {
        let cancel = cancel.clone();
        tokio::spawn(async move {
            while let Some(p) = piece_rx.recv().await {
                let mut pcm = Vec::new();
                match StreamResampler::new(p.rate, 16_000) {
                    Ok(mut r) => {
                        r.push(&p.samples, &mut pcm);
                        r.push(&[0.0; 480], &mut pcm);
                    }
                    Err(e) => {
                        tracing::warn!("resample for transcription: {e}");
                        continue;
                    }
                }
                match transcriber.transcribe(&pcm, cancel.clone()).await {
                    Ok(text) if !text.is_empty() => {
                        let at = p.at.saturating_duration_since(origin);
                        if out.send(Heard { at, text, cut_off: p.cut_off }).is_err() {
                            return;
                        }
                    }
                    Ok(_) => {}
                    Err(e) => tracing::warn!("transcription: {e}"),
                }
            }
        })
    };
    loop {
        let piece = tokio::select! {
            () = cancel.cancelled() => break,
            _ = tick.tick() => seg.tick(Instant::now()),
            e = taps.recv() => match e {
                None => break,
                Some(TapEvent::Audio { speaker: Speaker::Assistant, at, rate, samples }) => seg.audio(at, rate, &samples),
                Some(TapEvent::Flushed { speaker: Speaker::Assistant, .. }) => seg.flushed(),
                Some(_) => None,
            },
        };
        speaking.store(seg.speaking(Instant::now()), Ordering::Relaxed);
        if let Some(p) = piece {
            let _ = piece_tx.send(p);
        }
    }
    if let Some(p) = seg.tick(Instant::now() + Duration::from_secs(3600)) {
        let _ = piece_tx.send(p);
    }
    drop(piece_tx);
    let _ = worker.await;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segments_at_gaps_length_and_flush() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut s = Segmenter::new(ms(700), ms(400));
        let chunk = [0.1f32; 100]; // 100 ms at 1 kHz
        assert!(s.audio(t0, 1000, &chunk).is_none());
        assert!(s.speaking(t0 + ms(150)));
        assert!(s.tick(t0 + ms(700)).is_none());
        // 600 ms of silence after the end at 100 ms: still the same piece.
        assert!(s.audio(t0 + ms(700), 1000, &chunk).is_none());
        // A 700 ms gap closes it.
        let p = s.audio(t0 + ms(1500), 1000, &chunk).expect("gap ends piece");
        assert_eq!((p.at, p.samples.len(), p.cut_off), (t0, 200, false));
        assert!(!s.speaking(t0 + ms(1900)));
        // Reaching the max length closes it too.
        let _ = s.audio(t0 + ms(1600), 1000, &chunk);
        let _ = s.audio(t0 + ms(1700), 1000, &chunk);
        let p = s.audio(t0 + ms(1800), 1000, &chunk).expect("max length");
        assert_eq!(p.samples.len(), 400);
        // A flush ends the piece as cut off.
        let _ = s.audio(t0 + ms(1900), 1000, &chunk);
        let p = s.flushed().expect("flush");
        assert!(p.cut_off);
        assert!(s.flushed().is_none());
        let _ = s.audio(t0 + ms(2000), 1000, &chunk);
        assert_eq!(s.tick(t0 + ms(2800)).map(|p| p.samples.len()), Some(100));
    }
}
