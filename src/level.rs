//! How loud each side is right now, for something to move with the voices.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use futures::StreamExt;
use futures::stream::BoxStream;
use stoop_platform::{AudioDevice, AudioFormat, AudioFrame, DeviceChange, DuplexAudio, PlaybackSink, Result};

/// A share of full loudness, from 0 to 1, as the ear takes it.
#[derive(Debug, Default)]
struct Level(AtomicU32);

impl Level {
    fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
    fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

#[derive(Debug, Default)]
pub struct Levels {
    mic: Level,
    voice: Level,
}

impl Levels {
    /// Pretends, for a preview.
    pub fn set(&self, mic: f32, voice: f32) {
        self.mic.set(mic);
        self.voice.set(voice);
    }
    /// The user's microphone.
    pub fn mic(&self) -> f32 {
        self.mic.get()
    }
    /// The assistant's voice, as it is played.
    pub fn voice(&self) -> f32 {
        self.voice.get()
    }
}

/// From the noise floor of a quiet room (-55 dB) to a raised voice (-15 dB).
fn loudness(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let power = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
    let db = 10.0 * power.max(1e-10).log10();
    ((db + 55.0) / 40.0).clamp(0.0, 1.0)
}

/// `inner`, telling `levels` how loud both ways are.
pub struct Metered {
    pub inner: Arc<dyn DuplexAudio>,
    pub levels: Arc<Levels>,
}

impl std::fmt::Debug for Metered {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Metered").field("levels", &self.levels).finish_non_exhaustive()
    }
}

#[async_trait]
impl DuplexAudio for Metered {
    fn devices(&self) -> Result<Vec<AudioDevice>> {
        self.inner.devices()
    }
    async fn open_capture(&self) -> Result<BoxStream<'static, AudioFrame>> {
        let levels = self.levels.clone();
        let frames = self.inner.open_capture().await?;
        Ok(frames.inspect(move |f| levels.mic.set(loudness(&f.samples))).boxed())
    }
    async fn open_playback(&self, format: AudioFormat) -> Result<Box<dyn PlaybackSink>> {
        let inner = self.inner.open_playback(format).await?;
        Ok(Box::new(MeteredSink { inner, levels: self.levels.clone(), pushed: 0, ahead: Mutex::default() }))
    }
    fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
        self.inner.device_changes()
    }
}

/// Speech is queued well before it is heard, so its loudness is kept until
/// its turn comes.
struct MeteredSink {
    inner: Box<dyn PlaybackSink>,
    levels: Arc<Levels>,
    pushed: u64,
    /// Where each stretch ends, and how loud it is.
    ahead: Mutex<VecDeque<(u64, f32)>>,
}

/// Samples per stretch: about 20 ms.
const STRETCH: usize = 480;

impl PlaybackSink for MeteredSink {
    fn push(&mut self, pcm: &[f32]) -> Result<()> {
        self.inner.push(pcm)?;
        let ahead = self.ahead.get_mut().unwrap_or_else(PoisonError::into_inner);
        for s in pcm.chunks(STRETCH) {
            self.pushed += s.len() as u64;
            ahead.push_back((self.pushed, loudness(s)));
        }
        Ok(())
    }
    fn flush_now(&mut self) {
        self.inner.flush_now();
        self.ahead.get_mut().unwrap_or_else(PoisonError::into_inner).clear();
        self.pushed = self.inner.played_samples() + self.inner.queued_samples();
        self.levels.voice.set(0.0);
    }
    /// The conversation asks for this all the time, which moves the level on.
    fn played_samples(&self) -> u64 {
        let played = self.inner.played_samples();
        let mut ahead = self.ahead.lock().unwrap_or_else(PoisonError::into_inner);
        while ahead.front().is_some_and(|(end, _)| *end <= played) {
            ahead.pop_front();
        }
        self.levels.voice.set(ahead.front().map_or(0.0, |(_, l)| *l));
        played
    }
    fn queued_samples(&self) -> u64 {
        self.inner.queued_samples()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::*;

    struct Sink(Arc<AtomicU64>);
    impl PlaybackSink for Sink {
        fn push(&mut self, _: &[f32]) -> Result<()> {
            Ok(())
        }
        fn flush_now(&mut self) {}
        fn played_samples(&self) -> u64 {
            self.0.load(Ordering::Relaxed)
        }
        fn queued_samples(&self) -> u64 {
            0
        }
    }

    #[test]
    fn the_voice_is_as_loud_as_what_is_being_heard_and_not_what_is_queued() {
        let played = Arc::new(AtomicU64::new(0));
        let levels = Arc::new(Levels::default());
        let mut s = MeteredSink { inner: Box::new(Sink(played.clone())), levels: levels.clone(), pushed: 0, ahead: Mutex::default() };
        s.push(&[0.0; 960]).expect("queued");
        s.push(&[0.3; 960]).expect("queued");
        s.played_samples();
        assert_eq!(levels.voice(), 0.0, "the quiet part comes first");
        played.store(1000, Ordering::Relaxed);
        s.played_samples();
        assert!(levels.voice() > 0.9, "{}", levels.voice());
        s.flush_now();
        assert_eq!(levels.voice(), 0.0, "cut off");
        s.push(&[0.3; 480]).expect("queued");
        s.played_samples();
        assert!(levels.voice() > 0.9, "what is said next is measured from where it stopped");
    }

    #[test]
    fn a_quiet_room_is_still_and_a_voice_is_not() {
        assert_eq!(loudness(&[0.001; 480]), 0.0);
        assert!((0.4..0.9).contains(&loudness(&[0.05; 480])));
        assert_eq!(loudness(&[0.9; 480]), 1.0);
    }
}
