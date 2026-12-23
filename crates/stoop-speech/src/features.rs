//! Whisper log-mel features as Smart Turn v3 expects them.
//!
//! This is the computation of `transformers.WhisperFeatureExtractor(
//! chunk_length=8)` with `do_normalize=True` (also vendored by pipecat as
//! `compute_whisper_log_mel_features`): zero-mean unit-variance waveform
//! normalisation, a centred reflect-padded STFT (400-point periodic Hann
//! window, hop 160), the power spectrum projected on 80 Slaney mel filters,
//! `log10` with a floor, a dynamic range of 8 decades below the maximum, and
//! `(x + 4) / 4`. Existing Rust mel crates follow whisper.cpp's framing and
//! normalisation instead, which shifts every value, so the reference is
//! ported directly on top of `realfft`.

use std::sync::Arc;

use realfft::num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};

pub const SAMPLE_RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_MELS: usize = 80;
/// Eight seconds of audio.
pub const N_SAMPLES: usize = 8 * SAMPLE_RATE;
/// Feature frames for [`N_SAMPLES`] (the trailing STFT frame is dropped).
pub const N_FRAMES: usize = N_SAMPLES / HOP;
const N_BINS: usize = N_FFT / 2 + 1;
const MEL_FLOOR: f64 = 1e-10;
const NORM_EPS: f64 = 1e-7;

/// One triangular mel filter: weights for FFT bins `start..start + w.len()`.
#[derive(Debug, Clone)]
struct Filter {
    start: usize,
    weights: Vec<f64>,
}

/// Precomputed window, filterbank and FFT plan. Cheap to share.
#[derive(Clone)]
pub struct WhisperFeatures {
    window: Vec<f64>,
    filters: Vec<Filter>,
    fft: Arc<dyn RealToComplex<f64>>,
}

impl std::fmt::Debug for WhisperFeatures {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WhisperFeatures")
            .field("n_mels", &self.filters.len())
            .finish_non_exhaustive()
    }
}

impl Default for WhisperFeatures {
    fn default() -> Self {
        Self::new()
    }
}

fn hz_to_mel(f: f64) -> f64 {
    let (min_log_hz, min_log_mel, logstep) = (1000.0, 15.0, 27.0 / 6.4f64.ln());
    if f >= min_log_hz {
        min_log_mel + (f / min_log_hz).ln() * logstep
    } else {
        3.0 * f / 200.0
    }
}

fn mel_to_hz(m: f64) -> f64 {
    let (min_log_hz, min_log_mel, logstep) = (1000.0, 15.0, 6.4f64.ln() / 27.0);
    if m >= min_log_mel {
        min_log_hz * (logstep * (m - min_log_mel)).exp()
    } else {
        200.0 * m / 3.0
    }
}

/// `np.linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    (0..n)
        .map(|i| if i == n - 1 { b } else { a + step * i as f64 })
        .collect()
}

/// Slaney-scale, Slaney-normalised filterbank from 0 Hz to Nyquist, as a
/// dense `[bin][mel]` matrix.
fn mel_filterbank() -> Vec<[f64; N_MELS]> {
    let mel_freqs = linspace(
        hz_to_mel(0.0),
        hz_to_mel(SAMPLE_RATE as f64 / 2.0),
        N_MELS + 2,
    );
    let filter_freqs: Vec<f64> = mel_freqs.iter().map(|&m| mel_to_hz(m)).collect();
    let fft_freqs = linspace(0.0, (SAMPLE_RATE / 2) as f64, N_BINS);
    let diff: Vec<f64> = filter_freqs.windows(2).map(|w| w[1] - w[0]).collect();
    let mut bank = vec![[0.0; N_MELS]; N_BINS];
    for (b, &f) in fft_freqs.iter().enumerate() {
        for m in 0..N_MELS {
            let down = -(filter_freqs[m] - f) / diff[m];
            let up = (filter_freqs[m + 2] - f) / diff[m + 1];
            let enorm = 2.0 / (filter_freqs[m + 2] - filter_freqs[m]);
            bank[b][m] = down.min(up).max(0.0) * enorm;
        }
    }
    bank
}

impl WhisperFeatures {
    pub fn new() -> Self {
        // Periodic Hann: np.hanning(N + 1)[:-1].
        let window = (0..N_FFT)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N_FFT as f64).cos())
            .collect();
        let bank = mel_filterbank();
        let filters = (0..N_MELS)
            .map(|m| {
                let nz: Vec<usize> = (0..N_BINS).filter(|&b| bank[b][m] > 0.0).collect();
                match (nz.first(), nz.last()) {
                    (Some(&s), Some(&e)) => Filter {
                        start: s,
                        weights: (s..=e).map(|b| bank[b][m]).collect(),
                    },
                    _ => Filter {
                        start: 0,
                        weights: Vec::new(),
                    },
                }
            })
            .collect();
        let fft = RealFftPlanner::<f64>::new().plan_fft_forward(N_FFT);
        Self {
            window,
            filters,
            fft,
        }
    }

    /// Prepares a turn window the way Smart Turn's reference does: keeps the
    /// last eight seconds, or left-pads shorter audio with silence.
    pub fn fit_window(audio: &[f32]) -> Vec<f32> {
        if audio.len() >= N_SAMPLES {
            audio[audio.len() - N_SAMPLES..].to_vec()
        } else {
            let mut v = vec![0.0; N_SAMPLES - audio.len()];
            v.extend_from_slice(audio);
            v
        }
    }

    /// Log-mel features of exactly [`N_SAMPLES`] samples (shorter input is
    /// right-padded, longer input truncated, as the reference does), as a
    /// row-major `[N_MELS][N_FRAMES]` array.
    pub fn compute(&self, audio: &[f32]) -> Vec<f32> {
        let mut x = vec![0.0f32; N_SAMPLES];
        let n = audio.len().min(N_SAMPLES);
        x[..n].copy_from_slice(&audio[..n]);

        // Waveform normalisation over the whole padded buffer, rounded to f32
        // like the reference.
        let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / N_SAMPLES as f64;
        let var = x
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / N_SAMPLES as f64;
        let (mean32, scale32) = (mean as f32, (var + NORM_EPS).sqrt() as f32);
        let xs: Vec<f64> = x
            .iter()
            .map(|&v| f64::from((v - mean32) / scale32))
            .collect();

        // Reflect padding (edge sample excluded) of N_FFT / 2 on both sides.
        let pad = N_FFT / 2;
        let mut padded = Vec::with_capacity(N_SAMPLES + 2 * pad);
        padded.extend((1..=pad).rev().map(|i| xs[i]));
        padded.extend_from_slice(&xs);
        padded.extend((1..=pad).map(|i| xs[N_SAMPLES - 1 - i]));

        let mut frame = self.fft.make_input_vec();
        let mut spec: Vec<Complex<f64>> = self.fft.make_output_vec();
        let mut scratch = self.fft.make_scratch_vec();
        let mut power = vec![0.0f64; N_BINS];
        let mut log_spec = vec![0.0f64; N_MELS * N_FRAMES];
        for t in 0..N_FRAMES {
            let seg = &padded[t * HOP..t * HOP + N_FFT];
            for ((o, s), w) in frame.iter_mut().zip(seg).zip(&self.window) {
                *o = s * w;
            }
            if self
                .fft
                .process_with_scratch(&mut frame, &mut spec, &mut scratch)
                .is_err()
            {
                continue;
            }
            for (p, c) in power.iter_mut().zip(&spec) {
                *p = c.norm_sqr();
            }
            for (m, f) in self.filters.iter().enumerate() {
                let e: f64 = f
                    .weights
                    .iter()
                    .zip(&power[f.start..])
                    .map(|(w, p)| w * p)
                    .sum();
                log_spec[m * N_FRAMES + t] = e.max(MEL_FLOOR).log10();
            }
        }
        let max = log_spec.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        log_spec
            .iter()
            .map(|&v| ((v.max(max - 8.0) + 4.0) / 4.0) as f32)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic test signal shared with the Python reference: a chirp
    /// plus a 220 Hz tone burst, all in f32.
    pub(crate) fn reference_signal() -> Vec<f32> {
        (0..48_000)
            .map(|i| {
                let t = i as f64 / 16_000.0;
                let chirp = 0.3 * (2.0 * std::f64::consts::PI * (100.0 * t + 400.0 * t * t)).sin();
                let burst = if (1.0..2.0).contains(&t) {
                    0.2 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                } else {
                    0.0
                };
                (chirp + burst) as f32
            })
            .collect()
    }

    #[test]
    fn mel_filterbank_matches_the_slaney_reference() {
        // Values from transformers.audio_utils.mel_filter_bank(201, 80, 0,
        // 8000, 16000, norm="slaney", mel_scale="slaney").
        let bank = mel_filterbank();
        let expected = [
            (1, 0, 0.024_862_593_984_176_087),
            (2, 1, 0.022_871_772_096_078_023),
            (100, 62, 0.006_172_718_498_657_561),
            (150, 72, 0.002_193_423_129_976_048),
            (199, 79, 0.000_448_759_027_589_055_84),
            (100, 50, 0.0),
        ];
        for (b, m, v) in expected {
            assert!(
                (bank[b][m] - v).abs() < 1e-9,
                "bank[{b}][{m}] = {} != {v}",
                bank[b][m]
            );
        }
        let first_bin = (0..N_BINS).find(|&b| bank[b][40] > 0.0);
        assert_eq!(first_bin, Some(42));
    }

    #[test]
    fn features_match_the_python_reference() {
        let feats =
            WhisperFeatures::new().compute(&WhisperFeatures::fit_window(&reference_signal()));
        assert_eq!(feats.len(), N_MELS * N_FRAMES);
        // (mel, frame, value) from pipecat's compute_whisper_log_mel_features
        // on the same left-padded signal.
        for &(m, t, v) in REFERENCE_POINTS {
            let got = feats[m * N_FRAMES + t];
            assert!((got - v).abs() < 2e-4, "feature[{m}][{t}] = {got} != {v}");
        }
        let mean = feats.iter().map(|&v| f64::from(v)).sum::<f64>() / feats.len() as f64;
        assert!(
            (mean - REFERENCE_MEAN).abs() < 1e-5,
            "mean {mean} != {REFERENCE_MEAN}"
        );
    }

    #[test]
    fn short_audio_is_left_padded_and_long_audio_keeps_the_end() {
        let short = WhisperFeatures::fit_window(&[1.0, 2.0]);
        assert_eq!(short.len(), N_SAMPLES);
        assert_eq!(&short[N_SAMPLES - 2..], &[1.0, 2.0]);
        assert!(short[..N_SAMPLES - 2].iter().all(|&v| v == 0.0));
        let long: Vec<f32> = (0..N_SAMPLES + 5).map(|i| i as f32).collect();
        let w = WhisperFeatures::fit_window(&long);
        assert_eq!(w[0], 5.0);
        assert_eq!(w[N_SAMPLES - 1], (N_SAMPLES + 4) as f32);
    }

    #[test]
    fn silence_gives_a_constant_floor() {
        let f = WhisperFeatures::new().compute(&vec![0.0; N_SAMPLES]);
        assert!(f.iter().all(|&v| (v - f[0]).abs() < 1e-6));
    }

    // From transformers' WhisperFeatureExtractor(chunk_length=8) (identical
    // to pipecat's vendored copy within 1.2e-7) on `reference_signal`
    // left-padded to eight seconds.
    const REFERENCE_MEAN: f64 = -0.138_739_341_092_295_94;
    const REFERENCE_POINTS: &[(usize, usize, f32)] = &[
        (0, 0, -0.093_263_51),
        (0, 799, 0.241_361_08),
        (5, 600, 1.515_196_9),
        (10, 620, 0.454_408_17),
        (20, 650, -0.049_417_257),
        (40, 700, 1.708_443_2),
        (79, 799, 0.003_645_539_3),
        (3, 560, -0.053_413_75),
        (30, 580, -0.028_451_204),
        (60, 640, -0.231_803_3),
        (15, 700, 0.809_686_7),
        (50, 760, 0.143_648_62),
        (70, 790, -0.231_803_3),
        (25, 610, 1.730_011_5),
        (45, 675, -0.216_863_63),
    ];
}
