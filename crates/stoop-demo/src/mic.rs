//! Virtual microphone for the demo. Capture is a real-time paced stream of
//! the persona's synthesized speech (room-noise floor otherwise); playback
//! goes to the real speakers through the wrapped [`DuplexAudio`] and is
//! tapped, so the persona and the recorder get exactly what was heard.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::{SinkExt, StreamExt};
use tokio::sync::Notify;
use stoop_platform::{AudioDevice, AudioFormat, AudioFrame, DeviceChange, DuplexAudio, PlaybackSink, Transport};
use stoop_speech::resample::StreamResampler;

use crate::pacing::Pacer;
use crate::tap::{Speaker, TapEvent, TapHub, TapSink};

#[derive(Debug, Clone)]
pub struct MicConfig {
    pub rate: u32,
    pub frame: Duration,
    /// RMS level of a white room-noise floor in dBFS; `None` for silence.
    pub noise_dbfs: Option<f32>,
}

impl Default for MicConfig {
    fn default() -> Self {
        Self { rate: 24_000, frame: Duration::from_millis(20), noise_dbfs: Some(-65.0) }
    }
}

#[derive(Default)]
struct Queue {
    samples: VecDeque<f32>,
    resampler: Option<StreamResampler>,
}

/// Speech waiting to be "said" into the microphone.
pub struct VoiceQueue {
    rate: u32,
    q: Mutex<Queue>,
    drained: Notify,
}

impl std::fmt::Debug for VoiceQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VoiceQueue").field("rate", &self.rate).field("queued", &self.queued()).finish()
    }
}

impl VoiceQueue {
    fn new(rate: u32) -> Self {
        Self { rate, q: Mutex::new(Queue::default()), drained: Notify::new() }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.q.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Queues speech at `rate` Hz, converting to the microphone rate.
    pub fn push(&self, rate: u32, samples: &[f32]) {
        let mut q = self.lock();
        if rate == self.rate {
            q.samples.extend(samples);
            return;
        }
        if q.resampler.as_ref().is_none_or(|r| r.from_rate() != rate) {
            q.resampler = StreamResampler::new(rate, self.rate).ok();
        }
        let mut out = Vec::new();
        if let Some(r) = q.resampler.as_mut() {
            r.push(samples, &mut out);
        }
        q.samples.extend(out);
    }

    /// Drops anything not yet said.
    pub fn clear(&self) {
        let mut q = self.lock();
        q.samples.clear();
        if let Some(r) = q.resampler.as_mut() {
            r.reset();
        }
        drop(q);
        self.drained.notify_waiters();
    }

    pub fn queued(&self) -> usize {
        self.lock().samples.len()
    }

    pub fn is_speaking(&self) -> bool {
        self.queued() > 0
    }

    /// Resolves once everything queued has been delivered.
    pub async fn finished(&self) {
        loop {
            let wait = self.drained.notified();
            if !self.is_speaking() {
                return;
            }
            wait.await;
        }
    }

    /// Fills `frame` with queued speech; returns how many samples were speech.
    fn take(&self, frame: &mut [f32]) -> usize {
        let mut q = self.lock();
        let n = frame.len().min(q.samples.len());
        for (dst, src) in frame.iter_mut().zip(q.samples.drain(..n)) {
            *dst = src;
        }
        let empty = q.samples.is_empty();
        drop(q);
        if n > 0 && empty {
            self.drained.notify_waiters();
        }
        n
    }
}

/// [`DuplexAudio`] whose microphone is the persona and whose speaker is real.
pub struct VirtualMic {
    inner: Arc<dyn DuplexAudio>,
    cfg: MicConfig,
    hub: Arc<TapHub>,
    voice: Arc<VoiceQueue>,
    generation: Arc<AtomicU64>,
}

impl std::fmt::Debug for VirtualMic {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VirtualMic").field("cfg", &self.cfg).finish_non_exhaustive()
    }
}

impl VirtualMic {
    pub fn new(inner: Arc<dyn DuplexAudio>, cfg: MicConfig) -> Self {
        let voice = Arc::new(VoiceQueue::new(cfg.rate));
        Self { inner, cfg, hub: Arc::new(TapHub::default()), voice, generation: Arc::new(AtomicU64::new(0)) }
    }

    /// Where the persona's speech goes.
    pub fn voice(&self) -> Arc<VoiceQueue> {
        Arc::clone(&self.voice)
    }

    /// Played assistant audio and delivered persona audio.
    pub fn taps(&self) -> Arc<TapHub> {
        Arc::clone(&self.hub)
    }
}

fn noise_amplitude(dbfs: Option<f32>) -> f32 {
    // Uniform noise in [-a, a] has RMS a/√3.
    dbfs.map_or(0.0, |db| 10f32.powf(db / 20.0) * 3f32.sqrt())
}

#[async_trait]
impl DuplexAudio for VirtualMic {
    fn devices(&self) -> stoop_platform::Result<Vec<AudioDevice>> {
        let mut d: Vec<AudioDevice> = self.inner.devices()?.into_iter().map(|mut d| {
            d.input = false;
            d
        }).filter(|d| d.output).collect();
        d.insert(0, AudioDevice {
            id: "stoop-demo-voice".into(),
            name: "Demo voice".into(),
            input: true,
            output: false,
            transport: Transport::Virtual,
        });
        Ok(d)
    }

    /// One capture at a time: opening a new one ends the previous stream.
    async fn open_capture(&self) -> stoop_platform::Result<BoxStream<'static, AudioFrame>> {
        let generation = self.generation.fetch_add(1, Ordering::SeqCst) + 1;
        let current = Arc::clone(&self.generation);
        let (mut tx, rx) = futures::channel::mpsc::channel::<AudioFrame>(64);
        let voice = Arc::clone(&self.voice);
        let hub = Arc::clone(&self.hub);
        let rate = self.cfg.rate;
        let frame_len = usize::try_from(u128::from(rate) * self.cfg.frame.as_micros() / 1_000_000).unwrap_or(480).max(1);
        let frame_dur = Duration::from_secs_f64(frame_len as f64 / f64::from(rate));
        let amp = noise_amplitude(self.cfg.noise_dbfs);
        tokio::spawn(async move {
            let start = Instant::now();
            let mut pacer = Pacer::new(rate, frame_len, 10);
            let mut tick = tokio::time::interval(frame_dur);
            tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            let mut rng = fastrand::Rng::with_seed(0x5eed);
            loop {
                tick.tick().await;
                if current.load(Ordering::SeqCst) != generation {
                    return;
                }
                let due = pacer.due(start.elapsed());
                let first = pacer.frames_sent() - due;
                for i in 0..due {
                    let mut frame = vec![0.0f32; frame_len];
                    let spoken = voice.take(&mut frame);
                    if spoken > 0 {
                        let at = start + frame_dur.mul_f64((first + i) as f64);
                        hub.publish(TapEvent::Audio {
                            speaker: Speaker::Persona,
                            at,
                            rate,
                            samples: frame[..spoken].to_vec().into(),
                        });
                    }
                    if amp > 0.0 {
                        for s in &mut frame {
                            *s += (rng.f32() * 2.0 - 1.0) * amp;
                        }
                    }
                    if tx.send(AudioFrame { sample_rate: rate, samples: frame }).await.is_err() {
                        return;
                    }
                }
            }
        });
        Ok(rx.boxed())
    }

    async fn open_playback(&self, format: AudioFormat) -> stoop_platform::Result<Box<dyn PlaybackSink>> {
        let inner = self.inner.open_playback(format).await?;
        Ok(Box::new(TapSink::new(inner, format.sample_rate, format.channels, Arc::clone(&self.hub))))
    }

    fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
        self.inner.device_changes()
    }
}

/// Speakers that play nowhere: the played position advances with the wall
/// clock as a real device would. For checks without sound and for tests.
#[derive(Debug, Default)]
pub struct MutedSpeakers;

struct MutedSink {
    rate: u32,
    channels: u64,
    queued: u64,
    played: u64,
    /// Wall time at which `played` was last brought up to date.
    since: Instant,
}

impl MutedSink {
    fn due(&self) -> u64 {
        ((self.since.elapsed().as_secs_f64() * f64::from(self.rate)) as u64).min(self.queued)
    }

    /// Moves played audio out of the queue; `since` stays the start of what
    /// is still queued.
    fn advance(&mut self) {
        let n = self.due();
        self.played += n;
        self.queued -= n;
        self.since += Duration::from_secs_f64(n as f64 / f64::from(self.rate));
        if self.queued == 0 {
            self.since = Instant::now();
        }
    }
}

impl PlaybackSink for MutedSink {
    fn push(&mut self, pcm: &[f32]) -> stoop_platform::Result<()> {
        self.advance();
        self.queued += pcm.len() as u64 / self.channels;
        Ok(())
    }
    fn flush_now(&mut self) {
        self.advance();
        self.queued = 0;
        self.since = Instant::now();
    }
    fn played_samples(&self) -> u64 {
        self.played + self.due()
    }
    fn queued_samples(&self) -> u64 {
        self.queued - self.due()
    }
}

#[async_trait]
impl DuplexAudio for MutedSpeakers {
    fn devices(&self) -> stoop_platform::Result<Vec<AudioDevice>> {
        Ok(vec![AudioDevice { id: "muted".into(), name: "Muted speakers".into(), input: false, output: true, transport: Transport::Virtual }])
    }
    async fn open_capture(&self) -> stoop_platform::Result<BoxStream<'static, AudioFrame>> {
        Ok(futures::stream::pending().boxed())
    }
    async fn open_playback(&self, format: AudioFormat) -> stoop_platform::Result<Box<dyn PlaybackSink>> {
        Ok(Box::new(MutedSink {
            rate: format.sample_rate.max(1),
            channels: u64::from(format.channels.max(1)),
            queued: 0,
            played: 0,
            since: Instant::now(),
        }))
    }
    fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
        futures::stream::empty().boxed()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    struct NoAudio;

    #[async_trait]
    impl DuplexAudio for NoAudio {
        fn devices(&self) -> stoop_platform::Result<Vec<AudioDevice>> {
            Ok(vec![AudioDevice { id: "spk".into(), name: "Speakers".into(), input: true, output: true, transport: Transport::BuiltIn }])
        }
        async fn open_capture(&self) -> stoop_platform::Result<BoxStream<'static, AudioFrame>> {
            panic!("the real microphone must never be opened")
        }
        async fn open_playback(&self, _: AudioFormat) -> stoop_platform::Result<Box<dyn PlaybackSink>> {
            panic!("unused")
        }
        fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
            futures::stream::empty().boxed()
        }
    }

    #[tokio::test]
    async fn capture_delivers_queued_speech_in_real_time_then_silence() {
        let mic = VirtualMic::new(Arc::new(NoAudio), MicConfig { rate: 8000, frame: Duration::from_millis(20), noise_dbfs: None });
        let devices = mic.devices().unwrap();
        assert_eq!(devices.iter().filter(|d| d.input).count(), 1);
        assert_eq!(devices[0].name, "Demo voice");
        let mut taps = mic.taps().subscribe();
        // 100 ms of speech at 16 kHz → 800 samples at 8 kHz.
        mic.voice().push(16_000, &vec![0.5; 1600]);
        assert!(mic.voice().is_speaking());
        let started = Instant::now();
        let mut cap = mic.open_capture().await.unwrap();
        let mut voiced = 0usize;
        let mut frames = 0;
        while frames < 10 {
            let f = cap.next().await.unwrap();
            assert_eq!((f.sample_rate, f.samples.len()), (8000, 160));
            voiced += f.samples.iter().filter(|s| (**s - 0.5).abs() < 0.05).count();
            frames += 1;
        }
        let elapsed = started.elapsed();
        // 10 frames of 20 ms cannot arrive much faster than 200 ms.
        assert!(elapsed >= Duration::from_millis(180), "{elapsed:?}");
        assert!((720..=820).contains(&voiced), "{voiced}");
        tokio::time::timeout(Duration::from_secs(1), mic.voice().finished()).await.unwrap();
        let mut tapped = 0;
        while let Ok(TapEvent::Audio { speaker, samples, .. }) = taps.try_recv() {
            assert_eq!(speaker, Speaker::Persona);
            tapped += samples.len();
        }
        assert!((760..=840).contains(&tapped), "{tapped}");
        // A second capture ends the first.
        let _second = mic.open_capture().await.unwrap();
        let rest: Vec<_> = tokio::time::timeout(Duration::from_secs(1), cap.collect::<Vec<_>>()).await.unwrap();
        assert!(rest.len() <= 64);
    }

    #[tokio::test]
    async fn muted_speakers_play_in_real_time_and_flush() {
        let mut sink = MutedSpeakers.open_playback(AudioFormat { sample_rate: 1000, channels: 2 }).await.unwrap();
        sink.push(&[0.0; 400]).unwrap();
        assert_eq!(sink.queued_samples(), 200);
        std::thread::sleep(Duration::from_millis(60));
        let p = sink.played_samples();
        assert!((50..=120).contains(&p), "{p}");
        sink.flush_now();
        let after = sink.played_samples();
        assert_eq!(sink.queued_samples(), 0);
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(sink.played_samples(), after);
        sink.push(&[0.0; 20]).unwrap();
        std::thread::sleep(Duration::from_millis(30));
        assert_eq!(sink.played_samples(), after + 10);
    }

    #[test]
    fn noise_floor_has_the_requested_rms() {
        let a = noise_amplitude(Some(-60.0));
        let mut rng = fastrand::Rng::with_seed(1);
        let n = 100_000;
        let rms = ((0..n).map(|_| ((rng.f32() * 2.0 - 1.0) * a).powi(2)).sum::<f32>() / n as f32).sqrt();
        assert!((20.0 * rms.log10() + 60.0).abs() < 0.2, "{rms}");
        assert_eq!(noise_amplitude(None), 0.0);
    }
}
