//! Taps on what is actually heard: the assistant's playback (exactly what
//! left the speaker, cut where a barge-in flushed it) and the persona's
//! voice (as the virtual microphone delivered it).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError, Weak};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use stoop_platform::PlaybackSink;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Speaker {
    Persona,
    Assistant,
}

#[derive(Debug, Clone)]
pub enum TapEvent {
    /// Mono samples that started sounding at `at`.
    Audio { speaker: Speaker, at: Instant, rate: u32, samples: Arc<[f32]> },
    /// Playback was cut here; nothing queued after this point was heard.
    Flushed { speaker: Speaker, at: Instant },
}

/// Fan-out of tap events to any number of listeners (persona ears, recorder).
#[derive(Debug, Default)]
pub struct TapHub {
    subs: Mutex<Vec<mpsc::UnboundedSender<TapEvent>>>,
}

impl TapHub {
    pub fn subscribe(&self) -> mpsc::UnboundedReceiver<TapEvent> {
        let (tx, rx) = mpsc::unbounded_channel();
        self.subs.lock().unwrap_or_else(PoisonError::into_inner).push(tx);
        rx
    }

    pub(crate) fn publish(&self, e: TapEvent) {
        self.subs.lock().unwrap_or_else(PoisonError::into_inner).retain(|s| s.send(e.clone()).is_ok());
    }
}

/// Position bookkeeping between what was pushed to a sink and what it
/// reports as played. Positions count frames (samples per channel) from the
/// sink's own `played_samples` origin.
#[derive(Debug, Default)]
pub struct TapLedger {
    buf: VecDeque<f32>,
    /// Position of `buf[0]`.
    start: u64,
    /// Position the next pushed sample will take.
    write: u64,
}

impl TapLedger {
    pub fn at(origin: u64) -> Self {
        Self { buf: VecDeque::new(), start: origin, write: origin }
    }

    pub fn push(&mut self, mono: &[f32]) {
        self.buf.extend(mono);
        self.write += mono.len() as u64;
    }

    /// Removes and returns the samples played by position `played`.
    pub fn take_played(&mut self, played: u64) -> Vec<f32> {
        let end = played.min(self.write);
        if end <= self.start {
            return Vec::new();
        }
        let n = usize::try_from(end - self.start).unwrap_or(usize::MAX).min(self.buf.len());
        self.start += n as u64;
        self.buf.drain(..n).collect()
    }

    /// The sink dropped its queue with `played` frames played: returns what
    /// was still heard before the cut and how many frames were discarded.
    /// The next push continues at `played`, as the sink's counter does.
    pub fn flush(&mut self, played: u64) -> (Vec<f32>, u64) {
        let heard = self.take_played(played);
        let cut = played.min(self.write).max(self.start);
        let dropped = self.write - cut;
        self.buf.clear();
        self.start = played.max(cut);
        self.write = self.start;
        (heard, dropped)
    }

    pub fn pending(&self) -> u64 {
        self.write - self.start
    }
}

struct Shared {
    inner: Box<dyn PlaybackSink>,
    ledger: TapLedger,
    channels: usize,
    rate: u32,
}

impl Shared {
    fn drain(&mut self, hub: &TapHub) {
        let played = self.inner.played_samples();
        let chunk = self.ledger.take_played(played);
        publish_played(hub, self.rate, chunk);
    }
}

fn publish_played(hub: &TapHub, rate: u32, chunk: Vec<f32>) {
    if chunk.is_empty() {
        return;
    }
    let dur = Duration::from_secs_f64(chunk.len() as f64 / f64::from(rate.max(1)));
    let now = Instant::now();
    let at = now.checked_sub(dur).unwrap_or(now);
    hub.publish(TapEvent::Audio { speaker: Speaker::Assistant, at, rate, samples: chunk.into() });
}

fn lock(m: &Mutex<Shared>) -> std::sync::MutexGuard<'_, Shared> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A playback sink that forwards everything to the real one and reports
/// to the hub exactly the audio that was played out.
pub struct TapSink {
    shared: Arc<Mutex<Shared>>,
    hub: Arc<TapHub>,
}

impl std::fmt::Debug for TapSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TapSink").finish_non_exhaustive()
    }
}

/// How often played audio is collected from the real sink.
const PUMP: Duration = Duration::from_millis(10);

impl TapSink {
    /// Wraps `inner`. Needs a Tokio runtime: a task collects played audio
    /// every 10 ms while the sink lives.
    pub fn new(inner: Box<dyn PlaybackSink>, rate: u32, channels: u16, hub: Arc<TapHub>) -> Self {
        let origin = inner.played_samples();
        let shared = Arc::new(Mutex::new(Shared {
            inner,
            ledger: TapLedger::at(origin),
            channels: usize::from(channels.max(1)),
            rate,
        }));
        let weak: Weak<Mutex<Shared>> = Arc::downgrade(&shared);
        let pump_hub = Arc::clone(&hub);
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                let mut tick = tokio::time::interval(PUMP);
                tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                loop {
                    tick.tick().await;
                    let Some(shared) = weak.upgrade() else { return };
                    lock(&shared).drain(&pump_hub);
                }
            });
        }
        Self { shared, hub }
    }
}

impl PlaybackSink for TapSink {
    fn push(&mut self, pcm: &[f32]) -> stoop_platform::Result<()> {
        let mut s = lock(&self.shared);
        s.inner.push(pcm)?;
        let ch = s.channels;
        let mono: Vec<f32> = if ch == 1 {
            pcm.to_vec()
        } else {
            pcm.chunks_exact(ch).map(|f| f.iter().sum::<f32>() / ch as f32).collect()
        };
        s.ledger.push(&mono);
        Ok(())
    }

    fn flush_now(&mut self) {
        let mut s = lock(&self.shared);
        s.inner.flush_now();
        let played = s.inner.played_samples();
        let (heard, _) = s.ledger.flush(played);
        let rate = s.rate;
        publish_played(&self.hub, rate, heard);
        self.hub.publish(TapEvent::Flushed { speaker: Speaker::Assistant, at: Instant::now() });
    }

    fn played_samples(&self) -> u64 {
        let mut s = lock(&self.shared);
        s.drain(&self.hub);
        s.inner.played_samples()
    }

    fn queued_samples(&self) -> u64 {
        lock(&self.shared).inner.queued_samples()
    }
}

impl Drop for TapSink {
    fn drop(&mut self) {
        lock(&self.shared).drain(&self.hub);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    #[test]
    fn ledger_returns_exactly_what_was_played() {
        let mut l = TapLedger::at(100);
        l.push(&[1.0, 2.0, 3.0, 4.0]);
        assert!(l.take_played(100).is_empty());
        assert_eq!(l.take_played(102), vec![1.0, 2.0]);
        // A counter beyond what was pushed only yields what exists.
        l.push(&[5.0]);
        assert_eq!(l.take_played(110), vec![3.0, 4.0, 5.0]);
        assert_eq!(l.pending(), 0);
    }

    #[test]
    fn flush_keeps_what_was_heard_and_continues_at_the_played_position() {
        let mut l = TapLedger::at(0);
        l.push(&[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(l.take_played(1), vec![1.0]);
        let (heard, dropped) = l.flush(3);
        assert_eq!(heard, vec![2.0, 3.0]);
        assert_eq!(dropped, 2);
        assert_eq!(l.pending(), 0);
        // The sink's counter keeps counting from 3 for new audio.
        l.push(&[6.0, 7.0]);
        assert_eq!(l.take_played(4), vec![6.0]);
        assert_eq!(l.take_played(5), vec![7.0]);
        // A flush with nothing queued drops nothing.
        assert_eq!(l.flush(5), (vec![], 0));
    }

    struct FakeSink {
        played: Arc<AtomicU64>,
        queued: u64,
        flushes: Arc<AtomicU64>,
    }

    impl PlaybackSink for FakeSink {
        fn push(&mut self, pcm: &[f32]) -> stoop_platform::Result<()> {
            self.queued += pcm.len() as u64 / 2;
            Ok(())
        }
        fn flush_now(&mut self) {
            self.flushes.fetch_add(1, Ordering::SeqCst);
            self.queued = 0;
        }
        fn played_samples(&self) -> u64 {
            self.played.load(Ordering::SeqCst)
        }
        fn queued_samples(&self) -> u64 {
            self.queued
        }
    }

    fn drain(rx: &mut mpsc::UnboundedReceiver<TapEvent>) -> (Vec<f32>, usize) {
        let (mut audio, mut flushes) = (Vec::new(), 0);
        while let Ok(e) = rx.try_recv() {
            match e {
                TapEvent::Audio { samples, speaker, rate, .. } => {
                    assert_eq!((speaker, rate), (Speaker::Assistant, 8));
                    audio.extend_from_slice(&samples);
                }
                TapEvent::Flushed { .. } => flushes += 1,
            }
        }
        (audio, flushes)
    }

    #[tokio::test]
    async fn sink_taps_played_stereo_audio_as_mono_and_cuts_at_flush() {
        let played = Arc::new(AtomicU64::new(50));
        let flushes = Arc::new(AtomicU64::new(0));
        let hub = Arc::new(TapHub::default());
        let mut rx = hub.subscribe();
        let inner = FakeSink { played: played.clone(), queued: 0, flushes: flushes.clone() };
        let mut sink = TapSink::new(Box::new(inner), 8, 2, hub.clone());
        // Stereo frames (L, R) → mono averages 1..=6.
        sink.push(&[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0]).unwrap();
        played.store(52, Ordering::SeqCst);
        assert_eq!(sink.played_samples(), 52);
        assert_eq!(drain(&mut rx), (vec![1.0, 2.0], 0));
        played.store(53, Ordering::SeqCst);
        sink.flush_now();
        assert_eq!(flushes.load(Ordering::SeqCst), 1);
        assert_eq!(drain(&mut rx), (vec![3.0], 1));
        // New speech after the cut: positions continue from 53.
        sink.push(&[0.0, 1.0, 0.0, 1.0]).unwrap();
        played.store(55, Ordering::SeqCst);
        drop(sink);
        assert_eq!(drain(&mut rx), (vec![0.5, 0.5], 0));
    }

    #[tokio::test(start_paused = true)]
    async fn the_pump_publishes_without_being_asked() {
        let played = Arc::new(AtomicU64::new(0));
        let hub = Arc::new(TapHub::default());
        let mut rx = hub.subscribe();
        let inner = FakeSink { played: played.clone(), queued: 0, flushes: Arc::default() };
        let mut sink = TapSink::new(Box::new(inner), 8, 1, hub);
        sink.push(&[1.0, 2.0]).unwrap();
        played.store(2, Ordering::SeqCst);
        tokio::time::sleep(PUMP * 3).await;
        assert_eq!(drain(&mut rx), (vec![1.0, 2.0], 0));
        drop(sink);
    }
}
