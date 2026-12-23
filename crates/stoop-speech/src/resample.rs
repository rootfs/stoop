//! Streaming sample-rate conversion between the capture device, the 16 kHz
//! speech models and the 24 kHz realtime protocol, using `rubato`'s
//! synchronous FFT resampler.

use rubato::audioadapter_buffers::direct::InterleavedSlice;
use rubato::{Fft, FixedSync, Resampler};

/// Converts a mono stream from one rate to another. Input can arrive in
/// chunks of any size; output is produced in 10 ms blocks. The resampler's
/// startup delay is trimmed, so output sample `k` lines up with input time
/// `k / to`.
pub struct StreamResampler {
    from: u32,
    to: u32,
    inner: Option<Box<Fft<f32>>>,
    pending: Vec<f32>,
    out_block: Vec<f32>,
    trim: usize,
}

impl std::fmt::Debug for StreamResampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamResampler")
            .field("from", &self.from)
            .field("to", &self.to)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, thiserror::Error)]
#[error("cannot resample {from} Hz to {to} Hz: {reason}")]
pub struct ResampleError {
    pub from: u32,
    pub to: u32,
    pub reason: String,
}

impl StreamResampler {
    pub fn new(from: u32, to: u32) -> Result<Self, ResampleError> {
        let err = |reason: String| ResampleError { from, to, reason };
        if from == 0 || to == 0 {
            return Err(err("zero sample rate".into()));
        }
        let (inner, trim, block) = if from == to {
            (None, 0, 0)
        } else {
            let chunk = (from as usize / 100).max(1);
            let fft = Fft::<f32>::new(from as usize, to as usize, chunk, 1, FixedSync::Input)
                .map_err(|e| err(e.to_string()))?;
            let trim = fft.output_delay();
            let block = fft.output_frames_max();
            (Some(Box::new(fft)), trim, block)
        };
        Ok(Self {
            from,
            to,
            inner,
            pending: Vec::new(),
            out_block: vec![0.0; block],
            trim,
        })
    }

    pub fn from_rate(&self) -> u32 {
        self.from
    }

    pub fn to_rate(&self) -> u32 {
        self.to
    }

    /// Appends the resampled form of `input` to `out`.
    pub fn push(&mut self, input: &[f32], out: &mut Vec<f32>) {
        let Some(fft) = self.inner.as_mut() else {
            out.extend_from_slice(input);
            return;
        };
        self.pending.extend_from_slice(input);
        let mut start = 0;
        loop {
            let need = fft.input_frames_next();
            if self.pending.len() - start < need {
                break;
            }
            let chunk = &self.pending[start..start + need];
            let produced = match (
                InterleavedSlice::new(chunk, 1, need),
                InterleavedSlice::new_mut(&mut self.out_block[..], 1, fft.output_frames_max()),
            ) {
                (Ok(i), Ok(mut o)) => fft
                    .process_into_buffer(&i, &mut o, None)
                    .map(|(_, n)| n)
                    .unwrap_or(0),
                _ => 0,
            };
            start += need;
            let block = &self.out_block[..produced];
            let skip = self.trim.min(block.len());
            self.trim -= skip;
            out.extend_from_slice(&block[skip..]);
        }
        self.pending.drain(..start);
    }

    /// Clears buffered input and restarts the stream.
    pub fn reset(&mut self) {
        self.pending.clear();
        if let Some(fft) = self.inner.as_mut() {
            fft.reset();
            self.trim = fft.output_delay();
        }
    }
}

/// Converts f32 samples to PCM16 with clipping.
pub fn to_pcm16(samples: &[f32]) -> Vec<i16> {
    samples
        .iter()
        .map(|&s| {
            if s.is_finite() {
                (s.clamp(-1.0, 1.0) * 32767.0).round() as i16
            } else {
                0
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, hz: f32, secs: f32) -> Vec<f32> {
        (0..(rate as f32 * secs) as usize)
            .map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / rate as f32).sin() * 0.5)
            .collect()
    }

    #[test]
    fn same_rate_is_passthrough() {
        let mut r = StreamResampler::new(16_000, 16_000).unwrap();
        let mut out = Vec::new();
        r.push(&[0.1, 0.2], &mut out);
        assert_eq!(out, [0.1, 0.2]);
    }

    #[test]
    fn downsampling_48k_to_16k_keeps_length_phase_and_tone() {
        let input = sine(48_000, 440.0, 1.0);
        let mut r = StreamResampler::new(48_000, 16_000).unwrap();
        let mut out = Vec::new();
        for c in input.chunks(333) {
            r.push(c, &mut out);
        }
        // All but the trimmed delay and a partial block arrive.
        assert!(out.len() > 15_400 && out.len() <= 16_000, "{}", out.len());
        let reference = sine(16_000, 440.0, 1.0);
        let err: f32 = out[1000..15_000]
            .iter()
            .zip(&reference[1000..15_000])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.02, "aligned with the input timeline: max err {err}");
    }

    #[test]
    fn upsampling_16k_to_24k_is_aligned() {
        let input = sine(16_000, 300.0, 0.5);
        let mut r = StreamResampler::new(16_000, 24_000).unwrap();
        let mut out = Vec::new();
        r.push(&input, &mut out);
        let reference = sine(24_000, 300.0, 0.5);
        let n = out.len().min(reference.len()) - 500;
        let err: f32 = out[500..n]
            .iter()
            .zip(&reference[500..n])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.02, "max err {err}");
    }

    #[test]
    fn pcm16_clips_and_zeroes_nan() {
        assert_eq!(
            to_pcm16(&[2.0, -2.0, f32::NAN, 0.5]),
            [32767, -32767, 0, 16384]
        );
    }
}
