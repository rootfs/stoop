//! [`DuplexAudio`] through cpal, shared by every platform plugin (CoreAudio
//! on macOS and iOS, WASAPI on Windows).
//!
//! Capture is the default input device downmixed to mono and cut into
//! 10 ms frames. Playback is a bounded in-memory queue resampled to the
//! output device. Audio is never written to disk.
//!
//! Limitation: cpal opens plain I/O units (HAL, RemoteIO, WASAPI), not the
//! OS voice-processing unit, so capture is **not** echo-cancelled here.

use std::collections::{HashMap, VecDeque};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use async_trait::async_trait;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, ErrorKind, InterfaceType, StreamConfig};
use futures::channel::mpsc as fmpsc;
use futures::stream::{BoxStream, Stream, StreamExt};
use stoop_platform::{
    AudioDevice, AudioFormat, AudioFrame, DeviceChange, DuplexAudio, Grant, Permission,
    PlatformError, PlaybackSink, Result, Transport,
};

mod util;
use util::{lock, recv_until, run_blocking};

const FRAME_MS: u32 = 10;
/// Frames buffered for a slow consumer before new ones are dropped (2 s).
const CAPTURE_BUFFER_FRAMES: usize = 200;
const MAX_QUEUE_SECONDS: usize = 120;
const OPEN_TIMEOUT: Duration = Duration::from_secs(5);
const DEVICE_POLL: Duration = Duration::from_secs(1);

/// The OS microphone grant, checked before every capture so a denial is
/// reported as a missing permission rather than as silence.
pub type MicrophoneGrant = fn() -> Grant;
/// Runs before any stream opens (iOS activates its audio session here).
pub type PrepareSession = fn() -> Result<()>;

#[derive(Debug, Clone, Copy)]
pub struct CpalAudio {
    microphone: MicrophoneGrant,
    prepare: Option<PrepareSession>,
}

impl CpalAudio {
    pub fn new(microphone: MicrophoneGrant) -> Self {
        Self { microphone, prepare: None }
    }

    pub fn with_session(self, prepare: PrepareSession) -> Self {
        Self { prepare: Some(prepare), ..self }
    }

    fn prepare(&self) -> Result<()> {
        self.prepare.map_or(Ok(()), |p| p())
    }
}

pub(crate) fn map_transport(t: InterfaceType) -> Transport {
    match t {
        InterfaceType::BuiltIn => Transport::BuiltIn,
        InterfaceType::Usb => Transport::Usb,
        InterfaceType::Bluetooth => Transport::Bluetooth,
        InterfaceType::Hdmi | InterfaceType::DisplayPort => Transport::Display,
        InterfaceType::Virtual | InterfaceType::Aggregate => Transport::Virtual,
        _ => Transport::Other,
    }
}

/// Errors after which the stream no longer plays. Glitches (xruns,
/// real-time refusal) and automatic reroutes leave it running.
fn stops_stream(kind: ErrorKind) -> bool {
    matches!(
        kind,
        ErrorKind::DeviceNotAvailable
            | ErrorKind::HostUnavailable
            | ErrorKind::PermissionDenied
            | ErrorKind::StreamInvalidated
    )
}

fn os(what: &str, e: impl std::fmt::Display) -> PlatformError {
    PlatformError::Os(format!("{what}: {e}"))
}

fn device_info(d: &cpal::Device) -> Option<AudioDevice> {
    let id = d.id().ok()?.to_string();
    let desc = d.description().ok();
    Some(AudioDevice {
        id,
        name: desc
            .as_ref()
            .map(|d| d.name().to_string())
            .unwrap_or_default(),
        input: d.supports_input(),
        output: d.supports_output(),
        transport: desc
            .map(|d| map_transport(d.interface_type()))
            .unwrap_or(Transport::Other),
    })
}

fn list_devices() -> Result<Vec<AudioDevice>> {
    let host = cpal::default_host();
    let devices = host.devices().map_err(|e| os("listing audio devices", e))?;
    Ok(devices.filter_map(|d| device_info(&d)).collect())
}

fn default_ids() -> (Option<String>, Option<String>) {
    let host = cpal::default_host();
    let id = |d: Option<cpal::Device>| d.and_then(|d| d.id().ok()).map(|i| i.to_string());
    (
        id(host.default_input_device()),
        id(host.default_output_device()),
    )
}

/// Mixes interleaved samples down to mono.
pub fn downmix(data: &[f32], channels: usize, out: &mut Vec<f32>) {
    let channels = channels.max(1);
    out.extend(
        data.chunks_exact(channels)
            .map(|c| c.iter().sum::<f32>() / channels as f32),
    );
}

/// A stream that stops its audio thread when dropped.
struct Guarded<S> {
    inner: S,
    _stop: mpsc::Sender<()>,
}

impl<S: Stream + Unpin> Stream for Guarded<S> {
    type Item = S::Item;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

fn capture_thread(
    frames: fmpsc::Sender<AudioFrame>,
    ready: mpsc::SyncSender<Result<()>>,
    stop: mpsc::Receiver<()>,
) {
    let opened = (|| -> Result<cpal::Stream> {
        let host = cpal::default_host();
        let device = host
            .default_input_device()
            .ok_or_else(|| PlatformError::Os("no input device".into()))?;
        let def = device
            .default_input_config()
            .map_err(|e| os("input config", e))?;
        let rate = def.sample_rate();
        let channels = usize::from(def.channels());
        let frame_len = (rate * FRAME_MS / 1000).max(1) as usize;
        let config = StreamConfig {
            channels: def.channels(),
            sample_rate: rate,
            buffer_size: BufferSize::Default,
        };
        let mut pending: Vec<f32> = Vec::with_capacity(frame_len * 2);
        let mut frames = frames;
        let stream = device
            .build_input_stream::<f32, _, _>(
                config,
                move |data, _| {
                    downmix(data, channels, &mut pending);
                    while pending.len() >= frame_len {
                        let rest = pending.split_off(frame_len);
                        let samples = std::mem::replace(&mut pending, rest);
                        // Drop frames rather than block the audio thread.
                        let _ = frames.try_send(AudioFrame {
                            sample_rate: rate,
                            samples,
                        });
                    }
                },
                |_err| {},
                Some(OPEN_TIMEOUT),
            )
            .map_err(|e| os("opening the microphone", e))?;
        stream
            .play()
            .map_err(|e| os("starting the microphone", e))?;
        Ok(stream)
    })();
    match opened {
        Ok(stream) => {
            let _ = ready.send(Ok(()));
            // Runs until the consumer drops the capture stream.
            let _ = stop.recv();
            drop(stream);
        }
        Err(e) => {
            let _ = ready.send(Err(e));
        }
    }
}

/// Playback queue shared with the output callback: mono samples at the
/// producer's rate, resampled on the way out.
#[derive(Debug, Default)]
pub struct Queue {
    buf: VecDeque<f32>,
    /// Fractional read position into `buf`, in input samples.
    pos: f64,
    played: u64,
}

impl Queue {
    /// Fills `out` (mono, output rate) by linear interpolation, consuming
    /// input at `ratio` = input rate / output rate. Underruns are silent.
    pub fn render(&mut self, ratio: f64, out: &mut [f32]) {
        for o in out.iter_mut() {
            let i = self.pos.floor() as usize;
            let frac = (self.pos - i as f64) as f32;
            match (self.buf.get(i), self.buf.get(i + 1)) {
                (Some(a), Some(b)) => {
                    *o = a + (b - a) * frac;
                    self.pos += ratio;
                }
                // The last one there is. Waiting for a next one to blend it
                // with would leave it unplayed for good, and what is being
                // said would never be over.
                (Some(a), None) => {
                    *o = *a;
                    self.pos += ratio;
                }
                _ => *o = 0.0,
            }
        }
        let consumed = (self.pos.floor() as usize).min(self.buf.len());
        self.buf.drain(..consumed);
        self.pos -= consumed as f64;
        self.played += consumed as u64;
    }

    /// Downmixes interleaved `pcm` and appends it, replacing non-finite
    /// samples with silence. Refuses audio that would exceed `max_queued`.
    pub fn push_interleaved(
        &mut self,
        pcm: &[f32],
        channels: usize,
        max_queued: usize,
    ) -> Result<()> {
        let mut mono = Vec::with_capacity(pcm.len() / channels.max(1));
        downmix(pcm, channels, &mut mono);
        if self.buf.len() + mono.len() > max_queued {
            return Err(PlatformError::Refused("playback queue is full".into()));
        }
        self.buf.extend(mono.into_iter().map(|s| {
            if s.is_finite() {
                s.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        }));
        Ok(())
    }

    /// Drops everything not yet handed to the device.
    pub fn flush(&mut self) {
        self.buf.clear();
        self.pos = 0.0;
    }

    /// Input samples handed to the device so far.
    pub fn played(&self) -> u64 {
        self.played
    }

    /// Input samples waiting to be played.
    pub fn queued(&self) -> u64 {
        self.buf.len() as u64
    }
}

struct CpalPlayback {
    queue: Arc<Mutex<Queue>>,
    channels: usize,
    max_queued: usize,
    failed: Arc<AtomicBool>,
    _stop: mpsc::Sender<()>,
}

impl std::fmt::Debug for CpalPlayback {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpalPlayback")
            .field("channels", &self.channels)
            .finish()
    }
}

impl PlaybackSink for CpalPlayback {
    /// `pcm` is interleaved at the format given to `open_playback`.
    fn push(&mut self, pcm: &[f32]) -> Result<()> {
        if self.failed.load(Ordering::Relaxed) {
            return Err(PlatformError::Os("the output device stopped".into()));
        }
        lock(&self.queue).push_interleaved(pcm, self.channels, self.max_queued)
    }

    fn flush_now(&mut self) {
        lock(&self.queue).flush();
    }

    /// Input frames (per channel) that have been handed to the device.
    fn played_samples(&self) -> u64 {
        lock(&self.queue).played()
    }

    fn queued_samples(&self) -> u64 {
        lock(&self.queue).queued()
    }
}

fn playback_thread(
    format: AudioFormat,
    queue: Arc<Mutex<Queue>>,
    failed: Arc<AtomicBool>,
    ready: mpsc::SyncSender<Result<()>>,
    stop: mpsc::Receiver<()>,
) {
    let opened = (|| -> Result<cpal::Stream> {
        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| PlatformError::Os("no output device".into()))?;
        let def = device
            .default_output_config()
            .map_err(|e| os("output config", e))?;
        let out_rate = def.sample_rate();
        let out_channels = usize::from(def.channels()).max(1);
        let ratio = f64::from(format.sample_rate) / f64::from(out_rate);
        let config = StreamConfig {
            channels: def.channels(),
            sample_rate: out_rate,
            buffer_size: BufferSize::Default,
        };
        let mut mono: Vec<f32> = Vec::new();
        let on_error = Arc::clone(&failed);
        let stream = device
            .build_output_stream::<f32, _, _>(
                config,
                move |data, _| {
                    mono.resize(data.len() / out_channels, 0.0);
                    lock(&queue).render(ratio, &mut mono);
                    for (frame, s) in data.chunks_exact_mut(out_channels).zip(&mono) {
                        frame.fill(*s);
                    }
                },
                move |err: cpal::Error| {
                    if stops_stream(err.kind()) {
                        on_error.store(true, Ordering::Relaxed);
                    }
                },
                Some(OPEN_TIMEOUT),
            )
            .map_err(|e| os("opening the speaker", e))?;
        stream.play().map_err(|e| os("starting playback", e))?;
        Ok(stream)
    })();
    match opened {
        Ok(stream) => {
            let _ = ready.send(Ok(()));
            let _ = stop.recv();
            drop(stream);
        }
        Err(e) => {
            let _ = ready.send(Err(e));
        }
    }
}

fn spawn_audio<F: FnOnce() + Send + 'static>(name: &str, f: F) -> Result<()> {
    std::thread::Builder::new()
        .name(format!("stoop-audio-{name}"))
        .spawn(f)
        .map(|_| ())
        .map_err(|e| os("spawning an audio thread", e))
}

#[async_trait]
impl DuplexAudio for CpalAudio {
    fn devices(&self) -> Result<Vec<AudioDevice>> {
        list_devices()
    }

    async fn open_capture(&self) -> Result<BoxStream<'static, AudioFrame>> {
        if (self.microphone)() == Grant::Denied {
            return Err(PlatformError::PermissionMissing(Permission::Microphone));
        }
        let prepare = *self;
        run_blocking("audio-open", move || {
            prepare.prepare()?;
            let (tx, rx) = fmpsc::channel(CAPTURE_BUFFER_FRAMES);
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let (stop_tx, stop_rx) = mpsc::channel();
            spawn_audio("capture", move || capture_thread(tx, ready_tx, stop_rx))?;
            recv_until(&ready_rx, OPEN_TIMEOUT * 2, "opening the microphone")??;
            Ok(Guarded {
                inner: rx,
                _stop: stop_tx,
            }
            .boxed())
        })
        .await
    }

    async fn open_playback(&self, format: AudioFormat) -> Result<Box<dyn PlaybackSink>> {
        if !(8_000..=192_000).contains(&format.sample_rate) || !(1..=8).contains(&format.channels) {
            return Err(PlatformError::Refused(format!(
                "unsupported audio format {format:?}"
            )));
        }
        let prepare = *self;
        run_blocking("audio-open", move || {
            prepare.prepare()?;
            let queue = Arc::new(Mutex::new(Queue::default()));
            let failed = Arc::new(AtomicBool::new(false));
            let (ready_tx, ready_rx) = mpsc::sync_channel(1);
            let (stop_tx, stop_rx) = mpsc::channel();
            let (q, f) = (Arc::clone(&queue), Arc::clone(&failed));
            spawn_audio("playback", move || {
                playback_thread(format, q, f, ready_tx, stop_rx)
            })?;
            recv_until(&ready_rx, OPEN_TIMEOUT * 2, "opening the speaker")??;
            Ok(Box::new(CpalPlayback {
                queue,
                channels: usize::from(format.channels),
                max_queued: format.sample_rate as usize * MAX_QUEUE_SECONDS,
                failed,
                _stop: stop_tx,
            }) as Box<dyn PlaybackSink>)
        })
        .await
    }

    /// Polls the device list once a second; the thread exits when the
    /// stream is dropped.
    fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
        let (mut tx, rx) = fmpsc::channel(32);
        let spawned = spawn_audio("devices", move || {
            let snapshot = || -> HashMap<String, AudioDevice> {
                list_devices()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|d| (d.id.clone(), d))
                    .collect()
            };
            let mut known = snapshot();
            let mut defaults = default_ids();
            while !tx.is_closed() {
                std::thread::sleep(DEVICE_POLL);
                let now = snapshot();
                let mut changes = Vec::new();
                changes.extend(
                    known
                        .keys()
                        .filter(|k| !now.contains_key(*k))
                        .cloned()
                        .map(DeviceChange::Removed),
                );
                changes.extend(
                    now.iter()
                        .filter(|(k, _)| !known.contains_key(*k))
                        .map(|(_, d)| DeviceChange::Added(d.clone())),
                );
                let now_defaults = default_ids();
                if now_defaults != defaults {
                    changes.push(DeviceChange::DefaultChanged);
                }
                for c in changes {
                    if tx.try_send(c).is_err() && tx.is_closed() {
                        return;
                    }
                }
                known = now;
                defaults = now_defaults;
            }
        });
        match spawned {
            Ok(()) => rx.boxed(),
            Err(_) => futures::stream::empty().boxed(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_of_a_sentence_is_played_at_any_rate_of_the_device() {
        for rate in [16_000.0, 22_050.0, 24_000.0, 44_100.0, 48_000.0, 96_000.0] {
            let mut q = Queue::default();
            // Two pieces, as speech arrives, and then nothing.
            q.push_interleaved(&vec![0.5; 26_000], 1, usize::MAX).unwrap();
            q.push_interleaved(&vec![0.5; 880], 1, usize::MAX).unwrap();
            for _ in 0..600 {
                q.render(24_000.0 / rate, &mut [0.0; 256]);
            }
            assert_eq!((q.played(), q.queued()), (26_880, 0), "at {rate}");
        }
    }

    #[test]
    fn maps_transports() {
        assert_eq!(map_transport(InterfaceType::BuiltIn), Transport::BuiltIn);
        assert_eq!(
            map_transport(InterfaceType::DisplayPort),
            Transport::Display
        );
        assert_eq!(map_transport(InterfaceType::Hdmi), Transport::Display);
        assert_eq!(map_transport(InterfaceType::Aggregate), Transport::Virtual);
        assert_eq!(map_transport(InterfaceType::Network), Transport::Other);
    }

    #[test]
    fn only_lasting_errors_stop_playback() {
        assert!(stops_stream(ErrorKind::DeviceNotAvailable));
        assert!(stops_stream(ErrorKind::StreamInvalidated));
        assert!(!stops_stream(ErrorKind::Xrun));
        assert!(!stops_stream(ErrorKind::DeviceChanged));
        assert!(!stops_stream(ErrorKind::RealtimeDenied));
    }

    #[test]
    fn downmixes_stereo() {
        let mut out = Vec::new();
        downmix(&[1.0, 0.0, 0.5, 0.5], 2, &mut out);
        assert_eq!(out, vec![0.5, 0.5]);
    }

    #[test]
    fn queue_passes_through_at_equal_rates_and_counts_played() {
        let mut q = Queue::default();
        q.buf.extend([0.1, 0.2, 0.3]);
        let mut out = [9.0; 5];
        q.render(1.0, &mut out);
        assert_eq!(out, [0.1, 0.2, 0.3, 0.0, 0.0]);
        assert_eq!(q.played, 3);
        assert!(q.buf.is_empty());
    }

    #[test]
    fn queue_upsamples_by_interpolation() {
        let mut q = Queue::default();
        q.buf.extend([0.0, 1.0, 0.0]);
        let mut out = [0.0; 4];
        q.render(0.5, &mut out);
        assert_eq!(out, [0.0, 0.5, 1.0, 0.5]);
        assert_eq!(q.played, 2);
        q.flush();
        assert_eq!(q.buf.len(), 0);
    }

    #[test]
    fn push_downmixes_sanitises_and_bounds_the_queue() {
        let mut q = Queue::default();
        q.push_interleaved(&[0.5, 0.5, f32::NAN, 0.0, 3.0, 3.0], 2, 3)
            .unwrap();
        assert_eq!(q.buf, [0.5, 0.0, 1.0]);
        assert!(q.push_interleaved(&[0.1, 0.1], 2, 3).is_err());
        assert_eq!(q.queued(), 3);
    }
}
