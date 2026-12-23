//! OpenAI Privacy Filter as an in-process [`PiiDetector`].
//!
//! The model labels every token with one of 33 BIOES classes over eight
//! categories (account number, address, email, person, phone, URL, date,
//! secret). Spans are decoded with the reference constrained Viterbi decoder
//! and the calibrated operating point shipped next to the weights.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use ort::session::Session;
use ort::value::TensorElementType;
use stoop_core::safety::gate::{GuardError, GuardResult, PiiDetector, PiiKind, PiiSpan};

use crate::bioes::{Biases, LabelSet, Viterbi, spans};
use crate::onnx::{Device, RuntimeOptions, Shared, batch, err, id2label, read_json, session, tokenizer};

const WINDOW: usize = 512;
const OVERLAP: usize = 128;
const BATCH: usize = 1;

#[derive(Debug, Clone)]
pub struct PrivacyFilterConfig {
    /// ONNX file inside the model directory.
    pub model_file: String,
    /// Tokens per forward pass. The model attends 128 tokens to each side, so
    /// longer texts are cut into overlapping windows whose per-token
    /// probabilities are averaged before decoding, as the reference does.
    pub window_tokens: usize,
    pub overlap_tokens: usize,
    /// Windows run together in one forward pass. On CPU (M4 Max) batching
    /// measured slower than sequential windows, so the default is 1.
    pub max_batch: usize,
    /// Larger inputs are refused with an error rather than scanned in part.
    pub max_input_bytes: usize,
    pub runtime: RuntimeOptions,
}

impl Default for PrivacyFilterConfig {
    fn default() -> Self {
        Self {
            model_file: "onnx/model_q4.onnx".into(),
            window_tokens: WINDOW,
            overlap_tokens: OVERLAP,
            max_batch: BATCH,
            max_input_bytes: 256 * 1024,
            runtime: RuntimeOptions::default().on(Device::Accelerated),
        }
    }
}

/// On-device PII and secret detector backed by OpenAI Privacy Filter.
#[derive(Debug, Clone)]
pub struct PrivacyFilter {
    engine: Shared<Engine>,
    max_input_bytes: usize,
}

#[derive(Debug)]
struct Engine {
    session: Session,
    tokenizer: tokenizers::Tokenizer,
    labels: LabelSet,
    kinds: Vec<PiiKind>,
    viterbi: Viterbi,
    attention_mask: bool,
    output: String,
    window: usize,
    overlap: usize,
    max_batch: usize,
}

impl PrivacyFilter {
    /// Loads the model from `dir` (as laid out by [`crate::fetch`]) on a
    /// blocking thread.
    pub async fn load(dir: impl AsRef<Path>, config: PrivacyFilterConfig) -> GuardResult<Self> {
        let dir = dir.as_ref().to_owned();
        tokio::task::spawn_blocking(move || Self::load_blocking(&dir, config))
            .await
            .map_err(|e| err("load task", e))?
    }

    pub fn load_blocking(dir: &Path, config: PrivacyFilterConfig) -> GuardResult<Self> {
        if config.window_tokens < 16 || config.overlap_tokens * 2 >= config.window_tokens {
            return Err(GuardError(
                "privacy filter: overlap must be under half the window".into(),
            ));
        }
        let labels = LabelSet::from_id2label(&id2label(&read_json(dir, "config.json")?)?)?;
        let calibration = std::fs::read_to_string(dir.join("viterbi_calibration.json"))
            .map_err(|e| err("read viterbi_calibration.json", e))?;
        let viterbi = Viterbi::new(&labels, &Biases::from_calibration_json(&calibration)?);
        let kinds = labels.categories().iter().map(|c| kind_of(c)).collect();
        let mut tokenizer = tokenizer(dir)?;
        tokenizer
            .with_truncation(None)
            .map_err(|e| err("tokenizer", e))?;
        tokenizer.with_padding(None);
        let session = session(&dir.join(&config.model_file), &config.runtime)?;

        let mut attention_mask = false;
        for input in session.inputs() {
            match input.name() {
                "input_ids" => {}
                "attention_mask" => attention_mask = true,
                other => {
                    return Err(GuardError(format!(
                        "privacy filter: unexpected model input {other:?}"
                    )));
                }
            }
            if input.dtype().tensor_type() != Some(TensorElementType::Int64) {
                return Err(GuardError(format!(
                    "privacy filter: input {} is not int64",
                    input.name()
                )));
            }
        }
        if !session.inputs().iter().any(|i| i.name() == "input_ids") {
            return Err(GuardError(
                "privacy filter: model has no input_ids input".into(),
            ));
        }
        let output = session
            .outputs()
            .iter()
            .find(|o| o.name() == "logits")
            .or_else(|| session.outputs().first())
            .map(|o| o.name().to_owned())
            .ok_or_else(|| GuardError("privacy filter: model has no outputs".into()))?;
        let engine = Engine {
            session,
            tokenizer,
            labels,
            kinds,
            viterbi,
            attention_mask,
            output,
            window: config.window_tokens,
            overlap: config.overlap_tokens,
            max_batch: config.max_batch.max(1),
        };
        Ok(Self {
            engine: Shared::new(engine),
            max_input_bytes: config.max_input_bytes,
        })
    }
}

#[async_trait]
impl PiiDetector for PrivacyFilter {
    async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>> {
        if text.len() > self.max_input_bytes {
            return Err(GuardError(format!(
                "privacy filter: input of {} bytes exceeds the {} byte limit",
                text.len(),
                self.max_input_bytes
            )));
        }
        if text.trim().is_empty() {
            return Ok(Vec::new());
        }
        let text: Arc<str> = Arc::from(text);
        self.engine.run(move |e| e.detect(&text)).await
    }
}

impl Engine {
    fn detect(&mut self, text: &str) -> GuardResult<Vec<PiiSpan>> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| err("tokenize", e))?;
        let ids: Vec<i64> = enc.get_ids().iter().map(|&i| i64::from(i)).collect();
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let n = self.labels.len();
        let mut probs = vec![0f32; ids.len() * n];
        let mut counts = vec![0u32; ids.len()];
        let ranges = windows(ids.len(), self.window, self.overlap);
        for group in ranges.chunks(self.max_batch) {
            let rows: Vec<&[i64]> = group.iter().map(|&(s, e)| &ids[s..e]).collect();
            let batch_probs = self.forward(&rows)?;
            let len = rows[0].len();
            for (&(start, _), window_probs) in group.iter().zip(batch_probs.chunks_exact(len * n)) {
                for (t, p) in window_probs.chunks_exact(n).enumerate() {
                    let dst = &mut probs[(start + t) * n..(start + t + 1) * n];
                    dst.iter_mut().zip(p).for_each(|(d, s)| *d += s);
                    counts[start + t] += 1;
                }
            }
        }
        for (t, c) in counts.iter().enumerate() {
            if *c == 0 {
                return Err(GuardError(
                    "privacy filter: a token was not covered by any window".into(),
                ));
            }
            let inv = 1.0 / *c as f32;
            probs[t * n..(t + 1) * n].iter_mut().for_each(|p| *p *= inv);
        }
        let logprobs: Vec<f32> = probs.iter().map(|p| p.max(1e-30).ln()).collect();
        let path = self.viterbi.decode(&logprobs)?;

        let offsets = enc.get_offsets();
        let mut out: Vec<PiiSpan> = Vec::new();
        for (cat, first, end) in spans(&path, &self.labels) {
            let (Some(a), Some(b)) = (offsets.get(first), offsets.get(end - 1)) else {
                return Err(GuardError(
                    "privacy filter: span outside the token range".into(),
                ));
            };
            let Some(span_text) = slice_trimmed(text, a.0, b.1) else {
                continue;
            };
            let ids_of: Vec<usize> = self.labels.ids_of(cat).collect();
            let score = (first..end)
                .map(|t| ids_of.iter().map(|&i| probs[t * n + i]).sum::<f32>())
                .sum::<f32>()
                / (end - first) as f32;
            let kind = self.kinds.get(cat).copied().unwrap_or(PiiKind::Other);
            if !out.iter().any(|s| s.kind == kind && s.text == span_text) {
                out.push(PiiSpan {
                    kind,
                    text: span_text.to_owned(),
                    score: score.clamp(0.0, 1.0),
                });
            }
        }
        Ok(out)
    }

    /// Softmax probabilities, `[rows, len, n]` row-major, for equally long windows.
    fn forward(&mut self, rows: &[&[i64]]) -> GuardResult<Vec<f32>> {
        let b = rows.len();
        let len = rows.first().map_or(0, |r| r.len());
        if b == 0 || rows.iter().any(|r| r.len() != len) {
            return Err(GuardError(
                "privacy filter: windows in a batch differ in length".into(),
            ));
        }
        let mut inputs = vec![("input_ids", batch(b, rows.concat())?)];
        if self.attention_mask {
            inputs.push(("attention_mask", batch(b, vec![1; b * len])?));
        }
        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| err("privacy filter inference", e))?;
        let value = outputs
            .get(&self.output)
            .ok_or_else(|| GuardError("privacy filter: logits missing from the output".into()))?;
        let (shape, logits) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| err("privacy filter logits", e))?;
        let n = self.labels.len();
        if shape.len() != 3
            || shape[0] != b as i64
            || shape[1] != len as i64
            || shape[2] != n as i64
            || logits.len() != b * len * n
        {
            return Err(GuardError(format!(
                "privacy filter: unexpected logits shape {shape:?}"
            )));
        }
        let mut probs = Vec::with_capacity(logits.len());
        for r in logits.chunks_exact(n) {
            softmax_into(r, &mut probs)?;
        }
        Ok(probs)
    }
}

pub(crate) fn softmax_into(logits: &[f32], out: &mut Vec<f32>) -> GuardResult<()> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() || logits.iter().any(|x| x.is_nan()) {
        return Err(GuardError("model produced non-finite logits".into()));
    }
    let start = out.len();
    out.extend(logits.iter().map(|x| (x - max).exp()));
    let z: f32 = out[start..].iter().sum();
    out[start..].iter_mut().for_each(|p| *p /= z);
    Ok(())
}

/// `[start, end)` token windows covering `len` tokens, consecutive windows
/// sharing `overlap` tokens; the last window is aligned to the end.
pub(crate) fn windows(len: usize, window: usize, overlap: usize) -> Vec<(usize, usize)> {
    if len <= window {
        return vec![(0, len)];
    }
    let step = window - overlap;
    let mut out = Vec::new();
    let mut start = 0;
    loop {
        if start + window >= len {
            out.push((len - window, len));
            break;
        }
        out.push((start, start + window));
        start += step;
    }
    out
}

/// `text[start..end]` widened to char boundaries and trimmed of whitespace.
fn slice_trimmed(text: &str, mut start: usize, mut end: usize) -> Option<&str> {
    end = end.min(text.len());
    if start >= end {
        return None;
    }
    while !text.is_char_boundary(start) {
        start -= 1;
    }
    while !text.is_char_boundary(end) {
        end += 1;
    }
    let s = text.get(start..end)?.trim();
    (!s.is_empty()).then_some(s)
}

fn kind_of(category: &str) -> PiiKind {
    match category.strip_prefix("private_").unwrap_or(category) {
        "account_number" => PiiKind::AccountNumber,
        "address" => PiiKind::Address,
        "email" => PiiKind::Email,
        "person" => PiiKind::Person,
        "phone" => PiiKind::Phone,
        "url" => PiiKind::Url,
        "date" => PiiKind::Date,
        "secret" => PiiKind::Secret,
        _ => PiiKind::Other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_cover_every_token_with_the_requested_overlap() {
        assert_eq!(windows(5, 8, 2), [(0, 5)]);
        assert_eq!(windows(8, 8, 2), [(0, 8)]);
        assert_eq!(windows(20, 8, 2), [(0, 8), (6, 14), (12, 20)]);
        assert_eq!(windows(15, 8, 2), [(0, 8), (6, 14), (7, 15)]);
        for len in 1..200 {
            let w = windows(len, 32, 8);
            let mut covered = vec![false; len];
            for (s, e) in &w {
                assert!(e - s <= 32);
                covered[*s..*e].iter_mut().for_each(|c| *c = true);
            }
            assert!(covered.iter().all(|c| *c), "{len}");
        }
    }

    #[test]
    fn spans_snap_to_char_boundaries() {
        let t = "电话 13812345678 。";
        // A byte-level token can start in the middle of a multi-byte char.
        assert_eq!(slice_trimmed(t, 1, 6), Some("电话"));
        assert_eq!(slice_trimmed(t, 6, 19), Some("13812345678"));
        assert_eq!(slice_trimmed(t, 6, 7), None);
        assert_eq!(slice_trimmed(t, 5, 999), Some("话 13812345678 。"));
    }

    #[test]
    fn categories_map_to_gate_kinds() {
        assert_eq!(kind_of("private_email"), PiiKind::Email);
        assert_eq!(kind_of("account_number"), PiiKind::AccountNumber);
        assert_eq!(kind_of("secret"), PiiKind::Secret);
        assert_eq!(kind_of("private_something_new"), PiiKind::Other);
    }

    #[test]
    fn softmax_rejects_non_finite_logits() {
        let mut v = Vec::new();
        softmax_into(&[0.0, 1.0], &mut v).unwrap();
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6 && v[1] > v[0]);
        assert!(softmax_into(&[0.0, f32::NAN], &mut v).is_err());
        assert!(softmax_into(&[f32::INFINITY, 0.0], &mut v).is_err());
    }
}
