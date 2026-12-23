//! Streaming voice activity detection on 16 kHz echo-cancelled microphone
//! audio (design §5.2.1).
//!
//! The per-frame classifier is [`earshot`] (pure Rust, 16 ms frames, no model
//! files, roughly Silero-level accuracy at a fraction of the cost). Its own
//! segmenter only works on whole buffers, so the same smoothing and
//! hysteresis is applied here incrementally, frame by frame.

use std::time::Duration;

/// Sample rate the detector, the turn model and the recogniser run at.
pub const VAD_SAMPLE_RATE: u32 = 16_000;
/// Samples per detector frame.
pub const VAD_FRAME: usize = earshot::FRAME_SIZE;
/// Duration of one detector frame (16 ms).
pub const VAD_FRAME_DURATION: Duration =
    Duration::from_millis((VAD_FRAME as u64 * 1000) / VAD_SAMPLE_RATE as u64);

/// Level reported for digital silence.
pub const SILENCE_DBFS: f32 = -120.0;

#[derive(Debug, Clone, PartialEq)]
pub struct VadConfig {
    /// Exponential smoothing of the raw probability, in `[0, 1)`.
    pub smoothing: f32,
    /// Smoothed probability that starts speech.
    pub attack: f32,
    /// Smoothed probability below which speech counts as paused.
    pub decay: f32,
    /// Consecutive voiced frames needed to start speech.
    pub start_frames: u16,
    /// Consecutive unvoiced frames needed to end speech. This is the VAD
    /// pause that triggers an end-of-turn prediction, not an end-of-turn
    /// timer.
    pub end_frames: u16,
    /// Frames quieter than this are never voice. Set from the calibrated
    /// noise floor so sensitivity follows the room.
    pub min_level_dbfs: Option<f32>,
    /// Frames at the start of a stream that are classified but never count
    /// as voice: `earshot` adapts to the background and reports a burst of
    /// speech for the first ~100 ms of steady noise.
    pub warmup_frames: u16,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            smoothing: 0.4,
            attack: 0.6,
            decay: 0.5,
            start_frames: 2,
            end_frames: 10,
            min_level_dbfs: None,
            warmup_frames: 10,
        }
    }
}

/// A transition of the speech state. Times are stream time, measured in
/// 16 kHz samples from the first frame pushed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechEdge {
    /// Speech started at the first frame of the voiced run.
    Start(Duration),
    /// Speech paused at the first frame of the silent run.
    Stop(Duration),
}

/// The detector's view of one 16 ms frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadFrame {
    /// Stream time of the frame's first sample.
    pub at: Duration,
    /// Raw classifier probability.
    pub raw: f32,
    /// Smoothed probability.
    pub prob: f32,
    /// RMS level of the frame.
    pub level_dbfs: f32,
    /// The hysteresis state after this frame: inside speech or not.
    pub voiced: bool,
    pub edge: Option<SpeechEdge>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Silence,
    PendingStart { voiced: u16 },
    Voice { silent: u16 },
}

/// A per-frame speech classifier: probability that one 256-sample frame of
/// 16 kHz audio is speech. [`earshot`] is the default; another model (or a
/// test double) can be swapped in.
pub trait SpeechClassifier: Send {
    fn predict(&mut self, frame: &[f32]) -> f32;
    fn reset(&mut self);
}

impl SpeechClassifier for earshot::Detector {
    fn predict(&mut self, frame: &[f32]) -> f32 {
        earshot::Detector::predict(self, frame).as_f32()
    }
    fn reset(&mut self) {
        earshot::Detector::reset(self);
    }
}

/// Incremental voice activity detector. Push 16 kHz mono samples of any
/// length; frames come out every 256 samples.
pub struct Vad {
    detector: Box<dyn SpeechClassifier>,
    config: VadConfig,
    pending: Vec<f32>,
    state: State,
    smoothed: f32,
    frames: u64,
}

impl std::fmt::Debug for Vad {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Vad")
            .field("config", &self.config)
            .field("state", &self.state)
            .field("frames", &self.frames)
            .finish()
    }
}

/// Stream time of frame `n`.
pub fn frame_time(n: u64) -> Duration {
    Duration::from_micros(n * VAD_FRAME as u64 * 1_000_000 / u64::from(VAD_SAMPLE_RATE))
}

/// RMS level in dBFS.
pub fn level_dbfs(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return SILENCE_DBFS;
    }
    let energy: f64 = samples
        .iter()
        .map(|&s| f64::from(s) * f64::from(s))
        .sum::<f64>()
        / samples.len() as f64;
    if energy <= 1e-12 {
        SILENCE_DBFS
    } else {
        (10.0 * energy.log10()) as f32
    }
}

impl Vad {
    /// A detector using `earshot`.
    pub fn new(config: VadConfig) -> Self {
        Self::with_classifier(config, earshot::Detector::default_boxed())
    }

    pub fn with_classifier(config: VadConfig, detector: Box<dyn SpeechClassifier>) -> Self {
        Self {
            detector,
            config,
            pending: Vec::with_capacity(VAD_FRAME * 2),
            state: State::Silence,
            smoothed: 0.0,
            frames: 0,
        }
    }

    pub fn config(&self) -> &VadConfig {
        &self.config
    }

    /// Whether the detector is currently inside speech.
    pub fn in_speech(&self) -> bool {
        matches!(self.state, State::Voice { .. })
    }

    /// Stream time of the next frame.
    pub fn now(&self) -> Duration {
        frame_time(self.frames)
    }

    /// Feeds 16 kHz samples, appending one [`VadFrame`] per completed frame.
    pub fn push(&mut self, samples: &[f32], out: &mut Vec<VadFrame>) {
        let mut rest = samples;
        if !self.pending.is_empty() {
            let take = (VAD_FRAME - self.pending.len()).min(rest.len());
            self.pending.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.pending.len() == VAD_FRAME {
                let frame = std::mem::take(&mut self.pending);
                out.push(self.process_frame(&frame));
                self.pending = frame;
                self.pending.clear();
            }
        }
        let (frames, remainder) = rest.as_chunks::<VAD_FRAME>();
        for frame in frames {
            out.push(self.process_frame(frame));
        }
        self.pending.extend_from_slice(remainder);
    }

    /// Classifies exactly one frame of [`VAD_FRAME`] samples.
    pub fn process_frame(&mut self, frame: &[f32]) -> VadFrame {
        debug_assert_eq!(frame.len(), VAD_FRAME);
        let n = self.frames;
        self.frames += 1;
        let level = level_dbfs(frame);
        let raw = if frame.len() == VAD_FRAME {
            self.detector.predict(frame)
        } else {
            0.0
        };
        let gated = n < u64::from(self.config.warmup_frames)
            || self.config.min_level_dbfs.is_some_and(|min| level < min);
        self.step(n, raw, if gated { 0.0 } else { raw }, level)
    }

    /// Smoothing and hysteresis for frame `n` with classifier output `p`.
    fn step(&mut self, n: u64, raw: f32, p: f32, level: f32) -> VadFrame {
        let a = self.config.smoothing.clamp(0.0, 0.999);
        self.smoothed = a * self.smoothed + (1.0 - a) * p;

        let start_frames = u64::from(self.config.start_frames.max(1));
        let end_frames = u64::from(self.config.end_frames.max(1));
        let mut edge = None;
        self.state = match self.state {
            State::Silence | State::PendingStart { .. } => {
                if self.smoothed >= self.config.attack {
                    let voiced = match self.state {
                        State::PendingStart { voiced } => voiced + 1,
                        _ => 1,
                    };
                    if u64::from(voiced) >= start_frames {
                        edge = Some(SpeechEdge::Start(frame_time(n + 1 - u64::from(voiced))));
                        State::Voice { silent: 0 }
                    } else {
                        State::PendingStart { voiced }
                    }
                } else {
                    State::Silence
                }
            }
            State::Voice { silent } => {
                let silent = if self.smoothed >= self.config.decay {
                    0
                } else {
                    silent + 1
                };
                if u64::from(silent) >= end_frames {
                    edge = Some(SpeechEdge::Stop(frame_time(n + 1 - u64::from(silent))));
                    State::Silence
                } else {
                    State::Voice { silent }
                }
            }
        };
        VadFrame {
            at: frame_time(n),
            raw,
            prob: self.smoothed,
            level_dbfs: level,
            voiced: self.in_speech(),
            edge,
        }
    }

    /// Forgets all state, including the classifier's context.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.pending.clear();
        self.state = State::Silence;
        self.smoothed = 0.0;
        self.frames = 0;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn noise(secs: f32, amp: f32, seed: u64) -> Vec<f32> {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..(secs * VAD_SAMPLE_RATE as f32) as usize)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn run(vad: &mut Vad, audio: &[f32], chunk: usize) -> Vec<VadFrame> {
        let mut out = Vec::new();
        for c in audio.chunks(chunk) {
            vad.push(c, &mut out);
        }
        out
    }

    fn edges(frames: &[VadFrame]) -> Vec<SpeechEdge> {
        frames.iter().filter_map(|f| f.edge).collect()
    }

    #[test]
    fn frames_are_emitted_every_256_samples_regardless_of_chunking() {
        let audio = noise(1.0, 0.01, 1);
        let a = run(&mut Vad::new(VadConfig::default()), &audio, 160);
        let b = run(&mut Vad::new(VadConfig::default()), &audio, 997);
        assert_eq!(a.len(), 16_000 / 256);
        assert_eq!(a, b, "chunk size must not change results");
        assert_eq!(a[1].at, Duration::from_millis(16));
    }

    #[test]
    fn silence_and_low_noise_never_start_speech() {
        let mut vad = Vad::new(VadConfig::default());
        let mut audio = vec![0.0; 16_000];
        audio.extend(noise(2.0, 0.003, 7));
        let frames = run(&mut vad, &audio, 320);
        assert!(edges(&frames).is_empty(), "{:?}", edges(&frames));
        assert!(frames.iter().all(|f| !f.voiced));
    }

    #[test]
    fn level_gate_suppresses_quiet_frames() {
        let cfg = VadConfig {
            min_level_dbfs: Some(0.0),
            ..VadConfig::default()
        };
        let mut vad = Vad::new(cfg);
        let frames = run(&mut vad, &noise(1.0, 0.5, 3), 256);
        assert!(frames.iter().all(|f| f.prob == 0.0 && !f.voiced));
    }

    #[test]
    fn level_of_full_scale_sine_is_minus_three_db() {
        let s: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.1).sin()).collect();
        assert!((level_dbfs(&s) + 3.01).abs() < 0.1);
        assert_eq!(level_dbfs(&[0.0; 10]), SILENCE_DBFS);
    }

    /// Drives the hysteresis directly with a probability sequence.
    fn hysteresis(probs: &[f32], cfg: VadConfig) -> Vec<(bool, Option<SpeechEdge>)> {
        let mut vad = Vad::new(VadConfig {
            smoothing: 0.0,
            ..cfg
        });
        probs
            .iter()
            .map(|&p| {
                let f = vad.step_with_probability(p);
                (f.voiced, f.edge)
            })
            .collect()
    }

    #[test]
    fn hysteresis_needs_start_frames_and_end_frames() {
        let cfg = VadConfig {
            start_frames: 2,
            end_frames: 3,
            ..VadConfig::default()
        };
        let p = [0.9, 0.1, 0.9, 0.9, 0.55, 0.4, 0.4, 0.9, 0.4, 0.4, 0.4, 0.0];
        let r = hysteresis(&p, cfg);
        // A single voiced frame does not start speech.
        assert_eq!(r[0], (false, None));
        assert_eq!(r[2], (false, None));
        // Second consecutive voiced frame starts it, dated to the first.
        assert_eq!(r[3], (true, Some(SpeechEdge::Start(frame_time(2)))));
        // 0.55 is above decay: still speech.
        assert_eq!(r[4], (true, None));
        // Two silent frames then voice again: no stop.
        assert_eq!(r[7], (true, None));
        // Three silent frames stop it, dated to the first silent frame.
        assert_eq!(r[10], (false, Some(SpeechEdge::Stop(frame_time(8)))));
        assert_eq!(r.iter().filter(|x| x.1.is_some()).count(), 2);
    }

    impl Vad {
        /// Test hook: runs the hysteresis on a given probability.
        fn step_with_probability(&mut self, p: f32) -> VadFrame {
            let n = self.frames;
            self.frames += 1;
            self.step(n, p, p, 0.0)
        }
    }
}
