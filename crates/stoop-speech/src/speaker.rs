//! Whose voice is it? A vector for a stretch of speech; two of one speaker
//! point much the same way.
//!
//! The model is CAM++ of 3D-Speaker, trained on Chinese and English. It takes
//! Kaldi's filter-bank features, computed here on `realfft` the way
//! `kaldi-native-fbank` does (400-point Povey window, hop 160, 80 mel bins
//! from 20 Hz), less their mean over the stretch.

use std::path::Path;
use std::sync::{Arc, Mutex};

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use realfft::{RealFftPlanner, RealToComplex};

use crate::SpeechError;

const RATE: f64 = 16_000.0;
const FRAME: usize = 400;
const HOP: usize = 160;
const FFT: usize = 512;
const MELS: usize = 80;
const LOW: f64 = 20.0;
const PREEMPHASIS: f64 = 0.97;
/// More than this tells it nothing new.
const LONGEST: usize = 8 * 16_000;

/// The voice in a stretch of speech, of length 1.
#[derive(Debug, Clone, PartialEq)]
pub struct Voice(Vec<f32>);

impl Voice {
    /// The mean of `voices`, each counting by its weight.
    pub fn blend<'a>(voices: impl IntoIterator<Item = (&'a Voice, f32)>) -> Option<Voice> {
        let mut sum: Vec<f32> = Vec::new();
        for (v, w) in voices {
            sum.resize(v.0.len(), 0.0);
            for (s, x) in sum.iter_mut().zip(&v.0) {
                *s += x * w;
            }
        }
        Voice::of(sum)
    }

    pub fn of(mut v: Vec<f32>) -> Option<Voice> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if !n.is_finite() || n <= 0.0 {
            return None;
        }
        v.iter_mut().for_each(|x| *x /= n);
        Some(Voice(v))
    }

    /// From 1, the same, to -1.
    pub fn like(&self, other: &Voice) -> f32 {
        self.0.iter().zip(&other.0).map(|(a, b)| a * b).sum()
    }
}

/// Tells voices apart.
pub trait Voices: Send + Sync {
    /// The voice in 16 kHz speech; `None` if it is too short to have one.
    fn voice(&self, speech: &[f32]) -> Option<Voice>;
}

struct Features {
    window: Vec<f64>,
    /// Per mel bin, the first FFT bin and the weights from there.
    mels: Vec<(usize, Vec<f64>)>,
    fft: Arc<dyn RealToComplex<f64>>,
}

impl Features {
    fn new() -> Self {
        let window = (0..FRAME).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (FRAME - 1) as f64).cos()).powf(0.85)).collect();
        let mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
        let (low, high) = (mel(LOW), mel(RATE / 2.0));
        let step = (high - low) / (MELS + 1) as f64;
        let mels = (0..MELS)
            .map(|m| {
                let left = low + step * m as f64;
                let (centre, right) = (left + step, left + 2.0 * step);
                let weight = |bin: usize| {
                    let at = mel(RATE / FFT as f64 * bin as f64);
                    if at <= left || at >= right { 0.0 } else if at <= centre { (at - left) / step } else { (right - at) / step }
                };
                let first = (0..FFT / 2).find(|b| weight(*b) > 0.0).unwrap_or(0);
                (first, (first..FFT / 2).map(weight).take_while(|w| *w > 0.0).collect())
            })
            .collect();
        Self { window, mels, fft: RealFftPlanner::new().plan_fft_forward(FFT) }
    }

    /// `[frames][MELS]`, row by row, less the mean of each bin.
    fn compute(&self, speech: &[f32]) -> Option<(usize, Vec<f32>)> {
        let frames = speech.len().checked_sub(FRAME)? / HOP + 1;
        let mut out = Vec::with_capacity(frames * MELS);
        let (mut input, mut spectrum) = (self.fft.make_input_vec(), self.fft.make_output_vec());
        for f in 0..frames {
            let part = &speech[f * HOP..f * HOP + FRAME];
            let mean = part.iter().map(|x| f64::from(*x)).sum::<f64>() / FRAME as f64;
            let level = |i: usize| f64::from(part[i]) - mean;
            input.fill(0.0);
            for (i, w) in self.window.iter().enumerate() {
                input[i] = (level(i) - PREEMPHASIS * level(i.saturating_sub(1))) * w;
            }
            self.fft.process(&mut input, &mut spectrum).ok()?;
            for (first, weights) in &self.mels {
                let energy: f64 = weights.iter().zip(&spectrum[*first..]).map(|(w, c)| w * c.norm_sqr()).sum();
                out.push(energy.max(f64::from(f32::EPSILON)).ln() as f32);
            }
        }
        for m in 0..MELS {
            let mean = out.iter().skip(m).step_by(MELS).sum::<f32>() / frames as f32;
            out.iter_mut().skip(m).step_by(MELS).for_each(|x| *x -= mean);
        }
        Some((frames, out))
    }
}

pub struct SpeakerModel {
    session: Mutex<Session>,
    features: Features,
}

impl std::fmt::Debug for SpeakerModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpeakerModel").finish_non_exhaustive()
    }
}

impl SpeakerModel {
    pub fn load(path: &Path) -> Result<Self, SpeechError> {
        let err = |e: &dyn std::fmt::Display| SpeechError::Model(format!("{}: {e}", path.display()));
        let env = stoop_onnx::environment().map_err(|e| err(&e))?;
        let session = Session::builder(env)
            .map_err(|e| err(&e))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| err(&e))?
            .with_intra_threads(2)
            .map_err(|e| err(&e))?
            .commit_from_file(path)
            .map_err(|e| err(&e))?;
        Ok(Self { session: Mutex::new(session), features: Features::new() })
    }
}

impl Voices for SpeakerModel {
    fn voice(&self, speech: &[f32]) -> Option<Voice> {
        let speech = &speech[speech.len().saturating_sub(LONGEST)..];
        let (frames, x) = self.features.compute(speech)?;
        let x = Tensor::from_array(([1, frames, MELS], x)).ok()?;
        let mut session = self.session.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let out = session.run(ort::inputs![x]).map_err(|e| tracing::warn!(error = %e, "no voice could be told")).ok()?;
        let (_, v) = out[0].try_extract_tensor::<f32>().ok()?;
        Voice::of(v.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voices_are_compared_by_direction_and_not_by_loudness() {
        let v = |x: &[f32]| Voice::of(x.to_vec()).expect("a direction");
        assert!((v(&[1.0, 0.0]).like(&v(&[9.0, 0.0])) - 1.0).abs() < 1e-6);
        assert!(v(&[1.0, 0.0]).like(&v(&[0.0, 2.0])).abs() < 1e-6);
        assert!(Voice::of(vec![0.0, 0.0]).is_none(), "silence has none");
        let both = Voice::blend([(&v(&[1.0, 0.0]), 3.0), (&v(&[0.0, 1.0]), 1.0)]).expect("a direction");
        assert!(both.like(&v(&[1.0, 0.0])) > both.like(&v(&[0.0, 1.0])));
    }
}
