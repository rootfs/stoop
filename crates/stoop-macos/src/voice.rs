//! Echo-cancelled [`DuplexAudio`] on Apple's Voice Processing I/O unit (the
//! one FaceTime uses), through `coreaudio-rs`.
//!
//! Capture and playback share **one** unit, so the canceller's echo reference
//! is exactly what is sent to the speaker. The unit runs while any capture
//! stream or playback sink is alive; several sinks are mixed. Ducking of
//! other apps' audio is set to the minimum the OS allows. When the default
//! input or output device changes the unit is rebuilt in place and open
//! streams carry on. Audio stays in memory.
//!
//! If the unit cannot start, the cpal path (no echo cancellation) takes over
//! and [`MacAudio::echo_cancellation`] turns false.
#![allow(unsafe_code)]

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::task::{Context, Poll};
use std::time::Duration;

use async_trait::async_trait;
use coreaudio::audio_unit::audio_format::LinearPcmFlags;
use coreaudio::audio_unit::macos_helpers::{
    get_audio_device_ids, get_default_device_id, get_device_name, get_device_transport_type,
};
use coreaudio::audio_unit::render_callback::{Args, data};
use coreaudio::audio_unit::{AudioUnit, Element, IOType, SampleFormat, Scope, StreamFormat};
use futures::channel::mpsc as fmpsc;
use futures::stream::{BoxStream, Stream, StreamExt};
use objc2_audio_toolbox::{
    AUVoiceIOOtherAudioDuckingConfiguration, AUVoiceIOOtherAudioDuckingLevel,
    kAUVoiceIOProperty_OtherAudioDuckingConfiguration, kAudioOutputUnitProperty_CurrentDevice,
    kAudioOutputUnitProperty_EnableIO, kAudioOutputUnitProperty_IsRunning,
};
use objc2_core_audio_types::AudioTimeStampFlags;
use stoop_cpal::{CpalAudio, MicrophoneGrant, Queue};
use stoop_platform::util::{lock, recv_until, run_blocking};
use stoop_platform::{
    AudioDevice, AudioFormat, AudioFrame, DeviceChange, DuplexAudio, Grant, Permission,
    PlatformError, PlaybackSink, Result, Transport,
};

/// The rate both sides of the unit run at; the OS converts to the hardware.
const RATE: u32 = 48_000;
const FRAME_LEN: usize = (RATE / 100) as usize;
/// Frames buffered for a slow consumer before new ones are dropped (2 s).
const CAPTURE_BUFFER_FRAMES: usize = 200;
const MAX_QUEUE_SECONDS: usize = 120;
const OPEN_TIMEOUT: Duration = Duration::from_secs(10);
const DEVICE_POLL: Duration = Duration::from_millis(500);
/// Render buffers remembered for the played-out position (≈ 0.3 s).
const MARKS: usize = 32;

/// Duplex audio for macOS: Voice Processing I/O, falling back to cpal.
#[derive(Debug, Clone)]
pub struct MacAudio {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    microphone: MicrophoneGrant,
    fallback: CpalAudio,
    session: Mutex<Weak<Session>>,
    /// Why voice processing is not in use, once it has failed.
    unavailable: Mutex<Option<String>>,
}

impl MacAudio {
    pub fn new(microphone: MicrophoneGrant) -> Self {
        Self {
            inner: Arc::new(Inner {
                microphone,
                fallback: CpalAudio::new(microphone),
                session: Mutex::new(Weak::new()),
                unavailable: Mutex::new(None),
            }),
        }
    }

    /// Whether capture is echo-cancelled: the voice-processing unit exists
    /// on this Mac and has not failed to start.
    pub fn echo_cancellation(&self) -> bool {
        static PRESENT: OnceLock<bool> = OnceLock::new();
        *PRESENT.get_or_init(|| AudioUnit::new_uninitialized(IOType::VoiceProcessingIO).is_ok())
            && lock(&self.inner.unavailable).is_none()
    }

    /// Why audio fell back to the path without echo cancellation.
    pub fn fallback_reason(&self) -> Option<String> {
        lock(&self.inner.unavailable).clone()
    }

    /// Whether the running unit accepted minimal ducking of other audio;
    /// `None` while no unit runs.
    pub fn ducking_minimised(&self) -> Option<bool> {
        lock(&self.inner.session)
            .upgrade()
            .map(|s| s.shared.ducking_minimised.load(Ordering::Relaxed))
    }

    fn sticky_fallback(&self) -> bool {
        lock(&self.inner.unavailable).is_some()
    }

    /// The running session, or a new one. Blocks while the unit starts.
    fn session(&self) -> Result<Arc<Session>> {
        let mut slot = lock(&self.inner.session);
        if let Some(s) = slot.upgrade() {
            return Ok(s);
        }
        match Session::start() {
            Ok(s) => {
                *slot = Arc::downgrade(&s);
                Ok(s)
            }
            Err(e) => {
                *lock(&self.inner.unavailable) = Some(e.to_string());
                Err(e)
            }
        }
    }
}

fn os(what: &str, e: impl std::fmt::Display) -> PlatformError {
    PlatformError::Os(format!("{what}: {e}"))
}

// ---------------------------------------------------------------- pure logic

/// Cuts a sample stream into fixed-length frames.
#[derive(Debug)]
struct Framer {
    len: usize,
    pending: Vec<f32>,
}

impl Framer {
    fn new(len: usize) -> Self {
        Self {
            len: len.max(1),
            pending: Vec::with_capacity(len * 2),
        }
    }

    fn push(&mut self, samples: &[f32], mut emit: impl FnMut(Vec<f32>)) {
        self.pending.extend_from_slice(samples);
        while self.pending.len() >= self.len {
            let rest = self.pending.split_off(self.len);
            emit(std::mem::replace(&mut self.pending, rest));
        }
    }
}

/// One render buffer: from host time `at` for `dur` ticks the device plays
/// `len` input samples, after `before` already handed over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Mark {
    at: u64,
    dur: u64,
    before: u64,
    len: u64,
}

/// Maps host time to the input sample being played out, from the output
/// time stamps of recent render buffers.
#[derive(Debug, Default)]
struct PlayClock {
    marks: VecDeque<Mark>,
}

impl PlayClock {
    fn record(&mut self, m: Mark) {
        if self.marks.len() == MARKS {
            self.marks.pop_front();
        }
        self.marks.push_back(m);
    }

    /// Input samples heard by host time `now`, never more than `handed`.
    fn heard(&self, now: u64, handed: u64) -> u64 {
        let pos = match self.marks.iter().rev().find(|m| m.at <= now) {
            Some(m) => {
                let elapsed = now - m.at;
                if elapsed >= m.dur {
                    m.before + m.len
                } else {
                    m.before + m.len * elapsed / m.dur.max(1)
                }
            }
            None => self.marks.front().map_or(handed, |m| m.before),
        };
        pos.min(handed)
    }
}

fn map_transport(t: u32) -> Transport {
    use objc2_core_audio::*;
    #[allow(non_upper_case_globals)]
    match t {
        kAudioDeviceTransportTypeBuiltIn => Transport::BuiltIn,
        kAudioDeviceTransportTypeUSB => Transport::Usb,
        kAudioDeviceTransportTypeBluetooth | kAudioDeviceTransportTypeBluetoothLE => {
            Transport::Bluetooth
        }
        kAudioDeviceTransportTypeHDMI | kAudioDeviceTransportTypeDisplayPort => Transport::Display,
        kAudioDeviceTransportTypeVirtual
        | kAudioDeviceTransportTypeAggregate
        | kAudioDeviceTransportTypeAutoAggregate => Transport::Virtual,
        _ => Transport::Other,
    }
}

/// Fills in the transports cpal leaves unknown on macOS, matching by name.
fn with_transports(mut devices: Vec<AudioDevice>) -> Vec<AudioDevice> {
    let known: Vec<(String, u32)> = get_audio_device_ids()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|id| {
            Some((
                get_device_name(id).ok()?,
                get_device_transport_type(id).ok()?,
            ))
        })
        .collect();
    for d in devices
        .iter_mut()
        .filter(|d| d.transport == Transport::Other)
    {
        if let Some((_, t)) = known.iter().find(|(name, _)| *name == d.name) {
            d.transport = map_transport(*t);
        }
    }
    devices
}

/// Adds `src` into `dst`.
fn mix_into(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

// ---------------------------------------------------------------- the unit

/// What the audio callbacks share with the handles.
#[derive(Debug)]
struct Shared {
    captures: Mutex<Vec<fmpsc::Sender<AudioFrame>>>,
    tracks: Mutex<Vec<Arc<Mutex<Track>>>>,
    /// Host-clock ticks per second.
    ticks: f64,
    /// No unit is running (device gone, rebuild failed).
    down: AtomicBool,
    ducking_minimised: AtomicBool,
}

/// One playback sink's queue and output clock.
#[derive(Debug)]
struct Track {
    queue: Queue,
    clock: PlayClock,
    /// Input rate / unit rate.
    ratio: f64,
}

/// Owns the unit's thread; the unit stops when the last handle drops this.
#[derive(Debug)]
struct Session {
    shared: Arc<Shared>,
    _stop: mpsc::Sender<()>,
}

fn host_now() -> u64 {
    // SAFETY: reads the host clock; no arguments, no preconditions.
    unsafe { objc2_core_audio::AudioGetCurrentHostTime() }
}

fn host_ticks_per_second() -> f64 {
    // SAFETY: reads a constant of the host clock.
    unsafe { objc2_core_audio::AudioGetHostClockFrequency() }
}

type Defaults = (Option<u32>, Option<u32>);

fn defaults() -> Defaults {
    (get_default_device_id(true), get_default_device_id(false))
}

impl Session {
    fn start() -> Result<Arc<Session>> {
        let shared = Arc::new(Shared {
            captures: Mutex::new(Vec::new()),
            tracks: Mutex::new(Vec::new()),
            ticks: host_ticks_per_second(),
            down: AtomicBool::new(false),
            ducking_minimised: AtomicBool::new(false),
        });
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        let (stop_tx, stop_rx) = mpsc::channel();
        let s = Arc::clone(&shared);
        std::thread::Builder::new()
            .name("stoop-audio-vpio".into())
            .spawn(move || run_unit(s, ready_tx, stop_rx))
            .map_err(|e| os("spawning the audio thread", e))?;
        recv_until(&ready_rx, OPEN_TIMEOUT, "starting voice processing")??;
        Ok(Arc::new(Session {
            shared,
            _stop: stop_tx,
        }))
    }
}

/// Keeps a unit running until the session is dropped, rebuilding it when the
/// default devices change or it stops on its own.
fn run_unit(shared: Arc<Shared>, ready: mpsc::SyncSender<Result<()>>, stop: mpsc::Receiver<()>) {
    let mut devices = defaults();
    let mut unit = match build_unit(&shared, devices) {
        Ok(u) => {
            let _ = ready.send(Ok(()));
            Some(u)
        }
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    while let Err(mpsc::RecvTimeoutError::Timeout) = stop.recv_timeout(DEVICE_POLL) {
        let now = defaults();
        let healthy = unit.as_ref().is_some_and(is_running);
        if now == devices && healthy {
            continue;
        }
        // The old unit must be gone before a new one opens the devices.
        drop(unit.take());
        unit = build_unit(&shared, now).ok();
        shared.down.store(unit.is_none(), Ordering::Relaxed);
        devices = now;
    }
}

fn is_running(unit: &AudioUnit) -> bool {
    unit.get_property::<u32>(
        kAudioOutputUnitProperty_IsRunning,
        Scope::Global,
        Element::Output,
    )
    .is_ok_and(|r| r != 0)
}

fn err(what: &'static str) -> impl Fn(coreaudio::Error) -> PlatformError {
    move |e| os(what, e)
}

fn build_unit(shared: &Arc<Shared>, (input, output): Defaults) -> Result<AudioUnit> {
    let mut unit = AudioUnit::new_uninitialized(IOType::VoiceProcessingIO)
        .map_err(err("creating the voice-processing unit"))?;
    let on = 1u32;
    unit.set_property(
        kAudioOutputUnitProperty_EnableIO,
        Scope::Input,
        Element::Input,
        Some(&on),
    )
    .map_err(err("enabling voice-processing input"))?;
    unit.set_property(
        kAudioOutputUnitProperty_EnableIO,
        Scope::Output,
        Element::Output,
        Some(&on),
    )
    .map_err(err("enabling voice-processing output"))?;
    // Pin the devices we watch; the unit's own default may otherwise lag.
    if let Some(id) = input {
        let _ = unit.set_property(
            kAudioOutputUnitProperty_CurrentDevice,
            Scope::Global,
            Element::Input,
            Some(&id),
        );
    }
    if let Some(id) = output {
        let _ = unit.set_property(
            kAudioOutputUnitProperty_CurrentDevice,
            Scope::Global,
            Element::Output,
            Some(&id),
        );
    }
    let format = StreamFormat {
        sample_rate: f64::from(RATE),
        sample_format: SampleFormat::F32,
        flags: LinearPcmFlags::IS_FLOAT
            | LinearPcmFlags::IS_PACKED
            | LinearPcmFlags::IS_NON_INTERLEAVED,
        channels: 1,
    };
    unit.set_stream_format(format, Scope::Output, Element::Input)
        .map_err(err("setting the capture format"))?;
    unit.set_stream_format(format, Scope::Input, Element::Output)
        .map_err(err("setting the playback format"))?;
    // Other apps' audio is ducked while voice processing runs; ask for the
    // least, and only while someone is talking (macOS 14+).
    let ducking = AUVoiceIOOtherAudioDuckingConfiguration {
        mEnableAdvancedDucking: 1,
        mDuckingLevel: AUVoiceIOOtherAudioDuckingLevel::Min,
    };
    let minimised = unit
        .set_property(
            kAUVoiceIOProperty_OtherAudioDuckingConfiguration,
            Scope::Global,
            Element::Output,
            Some(&ducking),
        )
        .is_ok();
    shared.ducking_minimised.store(minimised, Ordering::Relaxed);

    let capture = Arc::clone(shared);
    let mut framer = Framer::new(FRAME_LEN);
    unit.set_input_callback(move |args: Args<data::NonInterleaved<f32>>| {
        let Some(mono) = args.data.channels().next() else {
            return Ok(());
        };
        let mut senders = lock(&capture.captures);
        if senders.is_empty() {
            return Ok(());
        }
        framer.push(mono, |samples| {
            for tx in senders.iter_mut() {
                // Drop frames rather than block the audio thread.
                let _ = tx.try_send(AudioFrame {
                    sample_rate: RATE,
                    samples: samples.clone(),
                });
            }
        });
        senders.retain(|tx| !tx.is_closed());
        Ok(())
    })
    .map_err(err("installing the capture callback"))?;

    let render = Arc::clone(shared);
    let mut scratch: Vec<f32> = Vec::new();
    unit.set_render_callback(move |mut args: Args<data::NonInterleaved<f32>>| {
        let n = args.num_frames;
        let ts = args.time_stamp;
        let at = if ts.mFlags.contains(AudioTimeStampFlags::HostTimeValid) {
            ts.mHostTime
        } else {
            host_now()
        };
        let dur = (n as f64 / f64::from(RATE) * render.ticks) as u64;
        scratch.resize(n, 0.0);
        let mut channels = args.data.channels_mut();
        let Some(out) = channels.next() else {
            return Ok(());
        };
        out.fill(0.0);
        for track in lock(&render.tracks).iter() {
            let mut t = lock(track);
            let before = t.queue.played();
            let ratio = t.ratio;
            t.queue.render(ratio, &mut scratch);
            let len = t.queue.played() - before;
            t.clock.record(Mark {
                at,
                dur,
                before,
                len,
            });
            mix_into(out, &scratch);
        }
        for s in out.iter_mut() {
            *s = s.clamp(-1.0, 1.0);
        }
        for other in channels {
            other.copy_from_slice(out);
        }
        Ok(())
    })
    .map_err(err("installing the playback callback"))?;

    unit.initialize()
        .map_err(err("initialising voice processing"))?;
    unit.start().map_err(err("starting voice processing"))?;
    Ok(unit)
}

// ---------------------------------------------------------------- handles

/// A capture stream that keeps the session alive.
struct Capture {
    rx: fmpsc::Receiver<AudioFrame>,
    _session: Arc<Session>,
}

impl Stream for Capture {
    type Item = AudioFrame;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<AudioFrame>> {
        Pin::new(&mut self.rx).poll_next(cx)
    }
}

#[derive(Debug)]
struct VoicePlayback {
    track: Arc<Mutex<Track>>,
    channels: usize,
    max_queued: usize,
    session: Arc<Session>,
}

impl PlaybackSink for VoicePlayback {
    /// `pcm` is interleaved at the format given to `open_playback`.
    fn push(&mut self, pcm: &[f32]) -> Result<()> {
        if self.session.shared.down.load(Ordering::Relaxed) {
            return Err(PlatformError::Os("the output device stopped".into()));
        }
        lock(&self.track)
            .queue
            .push_interleaved(pcm, self.channels, self.max_queued)
    }

    fn flush_now(&mut self) {
        lock(&self.track).queue.flush();
    }

    /// Input samples (per channel) played out of the speaker by now,
    /// according to the output time stamps of the render buffers.
    fn played_samples(&self) -> u64 {
        let t = lock(&self.track);
        t.clock.heard(host_now(), t.queue.played())
    }

    fn queued_samples(&self) -> u64 {
        lock(&self.track).queue.queued()
    }
}

impl Drop for VoicePlayback {
    fn drop(&mut self) {
        lock(&self.session.shared.tracks).retain(|t| !Arc::ptr_eq(t, &self.track));
    }
}

#[async_trait]
impl DuplexAudio for MacAudio {
    fn devices(&self) -> Result<Vec<AudioDevice>> {
        self.inner.fallback.devices().map(with_transports)
    }

    async fn open_capture(&self) -> Result<BoxStream<'static, AudioFrame>> {
        if (self.inner.microphone)() == Grant::Denied {
            return Err(PlatformError::PermissionMissing(Permission::Microphone));
        }
        if !self.sticky_fallback() {
            let this = self.clone();
            let opened = run_blocking("audio-open", move || {
                let session = this.session()?;
                let (tx, rx) = fmpsc::channel(CAPTURE_BUFFER_FRAMES);
                lock(&session.shared.captures).push(tx);
                Ok(Capture {
                    rx,
                    _session: session,
                }
                .boxed())
            })
            .await;
            if opened.is_ok() {
                return opened;
            }
        }
        self.inner.fallback.open_capture().await
    }

    /// Voice processing needs the microphone, so without a granted
    /// microphone playback goes through cpal rather than prompting.
    async fn open_playback(&self, format: AudioFormat) -> Result<Box<dyn PlaybackSink>> {
        if !(8_000..=192_000).contains(&format.sample_rate) || !(1..=8).contains(&format.channels) {
            return Err(PlatformError::Refused(format!(
                "unsupported audio format {format:?}"
            )));
        }
        if (self.inner.microphone)() == Grant::Granted && !self.sticky_fallback() {
            let this = self.clone();
            let opened = run_blocking("audio-open", move || {
                let session = this.session()?;
                let track = Arc::new(Mutex::new(Track {
                    queue: Queue::default(),
                    clock: PlayClock::default(),
                    ratio: f64::from(format.sample_rate) / f64::from(RATE),
                }));
                lock(&session.shared.tracks).push(Arc::clone(&track));
                Ok(Box::new(VoicePlayback {
                    track,
                    channels: usize::from(format.channels),
                    max_queued: format.sample_rate as usize * MAX_QUEUE_SECONDS,
                    session,
                }) as Box<dyn PlaybackSink>)
            })
            .await;
            if opened.is_ok() {
                return opened;
            }
        }
        self.inner.fallback.open_playback(format).await
    }

    fn device_changes(&self) -> BoxStream<'static, DeviceChange> {
        self.inner.fallback.device_changes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framer_emits_whole_frames_and_keeps_the_rest() {
        let mut f = Framer::new(3);
        let mut out = Vec::new();
        f.push(&[1.0, 2.0], |v| out.push(v));
        assert!(out.is_empty());
        f.push(&[3.0, 4.0, 5.0, 6.0, 7.0], |v| out.push(v));
        assert_eq!(out, vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        assert_eq!(f.pending, vec![7.0]);
        f.push(&[8.0, 9.0], |v| out.push(v));
        assert_eq!(out.len(), 3);
        assert!(f.pending.is_empty());
    }

    fn clock() -> PlayClock {
        let mut c = PlayClock::default();
        c.record(Mark {
            at: 1000,
            dur: 100,
            before: 0,
            len: 10,
        });
        c.record(Mark {
            at: 1100,
            dur: 100,
            before: 10,
            len: 10,
        });
        c
    }

    #[test]
    fn nothing_is_heard_before_the_first_buffer_plays() {
        assert_eq!(clock().heard(999, 20), 0);
        assert_eq!(PlayClock::default().heard(5, 7), 7);
    }

    #[test]
    fn position_interpolates_within_a_buffer() {
        let c = clock();
        assert_eq!(c.heard(1000, 20), 0);
        assert_eq!(c.heard(1050, 20), 5);
        assert_eq!(c.heard(1150, 20), 15);
        assert_eq!(c.heard(1199, 20), 19);
        assert_eq!(c.heard(5000, 20), 20);
        // Queued past the last rendered buffer is not heard yet.
        assert_eq!(c.heard(1250, 100), 20);
        assert_eq!(c.heard(5000, 100), 20);
    }

    #[test]
    fn position_never_passes_what_was_handed_over() {
        assert_eq!(clock().heard(5000, 12), 12);
    }

    #[test]
    fn clock_keeps_a_bounded_history() {
        let mut c = PlayClock::default();
        for i in 0..(MARKS as u64 + 5) {
            c.record(Mark {
                at: i * 10,
                dur: 10,
                before: i,
                len: 1,
            });
        }
        assert_eq!(c.marks.len(), MARKS);
        assert_eq!(c.marks.front().map(|m| m.before), Some(5));
        assert_eq!(c.heard(0, 100), 5);
    }

    #[test]
    fn maps_core_audio_transports() {
        use objc2_core_audio::*;
        assert_eq!(
            map_transport(kAudioDeviceTransportTypeBuiltIn),
            Transport::BuiltIn
        );
        assert_eq!(map_transport(kAudioDeviceTransportTypeUSB), Transport::Usb);
        assert_eq!(
            map_transport(kAudioDeviceTransportTypeBluetoothLE),
            Transport::Bluetooth
        );
        assert_eq!(
            map_transport(kAudioDeviceTransportTypeDisplayPort),
            Transport::Display
        );
        assert_eq!(
            map_transport(kAudioDeviceTransportTypeAggregate),
            Transport::Virtual
        );
        assert_eq!(
            map_transport(kAudioDeviceTransportTypeAirPlay),
            Transport::Other
        );
    }

    #[test]
    fn mixes_by_summing() {
        let mut d = [0.25, -0.5];
        mix_into(&mut d, &[0.25, 0.25]);
        assert_eq!(d, [0.5, -0.25]);
    }
}
