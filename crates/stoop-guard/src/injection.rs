//! Prompt-injection classifier for untrusted text, as an [`InjectionDetector`].
//!
//! Any Hugging Face sequence classifier exported to ONNX with a positive
//! label (default `INJECTION`) works; the default model is Horizon-Labs
//! prompt-injection-guard-small. Text longer than one window is scored in
//! overlapping token windows and the highest window score is returned, so an
//! instruction buried in a long page is not diluted by benign text around it.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use ort::session::Session;
use ort::value::TensorElementType;
use stoop_core::safety::gate::{GuardError, GuardResult, InjectionDetector};

use crate::onnx::{RuntimeOptions, Shared, batch, err, id2label, read_json, session, tokenizer};
use crate::privacy_filter::{softmax_into, windows};

#[derive(Debug, Clone)]
pub struct InjectionClassifierConfig {
    pub model_file: String,
    /// Label whose probability is the score (case-insensitive).
    pub positive_label: String,
    /// Tokens per window, special tokens included.
    pub window_tokens: usize,
    /// Tokens shared by consecutive windows.
    pub overlap_tokens: usize,
    /// Windows scored together in one forward pass (default 1: batching
    /// measured slower on CPU).
    pub max_batch: usize,
    /// Larger inputs are refused with an error rather than scanned in part.
    pub max_input_bytes: usize,
    pub runtime: RuntimeOptions,
}

impl Default for InjectionClassifierConfig {
    fn default() -> Self {
        Self {
            model_file: "onnx/model_quantized.onnx".into(),
            positive_label: "INJECTION".into(),
            window_tokens: 512,
            overlap_tokens: 128,
            max_batch: 1,
            max_input_bytes: 1024 * 1024,
            runtime: RuntimeOptions::default(),
        }
    }
}

/// On-device prompt-injection detector.
#[derive(Debug, Clone)]
pub struct InjectionClassifier {
    engine: Shared<Engine>,
    max_input_bytes: usize,
}

#[derive(Debug)]
struct Engine {
    session: Session,
    tokenizer: tokenizers::Tokenizer,
    /// Special tokens the post-processor wraps around a single sequence.
    prefix: Vec<u32>,
    suffix: Vec<u32>,
    /// Content tokens per window.
    body: usize,
    overlap: usize,
    max_batch: usize,
    positive: usize,
    num_labels: usize,
    attention_mask: bool,
    token_type_ids: bool,
    output: String,
}

impl InjectionClassifier {
    pub async fn load(
        dir: impl AsRef<Path>,
        config: InjectionClassifierConfig,
    ) -> GuardResult<Self> {
        let dir = dir.as_ref().to_owned();
        tokio::task::spawn_blocking(move || Self::load_blocking(&dir, config))
            .await
            .map_err(|e| err("load task", e))?
    }

    pub fn load_blocking(dir: &Path, config: InjectionClassifierConfig) -> GuardResult<Self> {
        if config.window_tokens < 16 || config.overlap_tokens * 2 >= config.window_tokens {
            return Err(GuardError(
                "injection classifier: overlap must be under half the window".into(),
            ));
        }
        let labels = id2label(&read_json(dir, "config.json")?)?;
        let num_labels = labels.len();
        let positive = labels
            .iter()
            .find(|(_, l)| l.eq_ignore_ascii_case(&config.positive_label))
            .map(|(i, _)| *i)
            .ok_or_else(|| {
                GuardError(format!(
                    "injection classifier: no label {:?} in config.json",
                    config.positive_label
                ))
            })?;
        if positive >= num_labels || labels.keys().copied().ne(0..num_labels) {
            return Err(GuardError(
                "injection classifier: label ids are not contiguous".into(),
            ));
        }
        let mut tokenizer = tokenizer(dir)?;
        // The shipped tokenizer.json truncates at 1024 tokens, which would let
        // an attacker hide an injection after the cut. Windows are built here
        // instead: tokenizers' own overflow windows do not cover the whole
        // input for this tokenizer.
        tokenizer
            .with_truncation(None)
            .map_err(|e| err("tokenizer", e))?;
        tokenizer.with_padding(None);
        let (prefix, suffix) = special_tokens(&tokenizer)?;
        let body = config
            .window_tokens
            .saturating_sub(prefix.len() + suffix.len());
        if body <= config.overlap_tokens * 2 {
            return Err(GuardError(
                "injection classifier: window too small for the special tokens and overlap".into(),
            ));
        }
        let session = session(&dir.join(&config.model_file), &config.runtime)?;

        let (mut ids, mut attention_mask, mut token_type_ids) = (false, false, false);
        for input in session.inputs() {
            match input.name() {
                "input_ids" => ids = true,
                "attention_mask" => attention_mask = true,
                "token_type_ids" => token_type_ids = true,
                other => {
                    return Err(GuardError(format!(
                        "injection classifier: unexpected model input {other:?}"
                    )));
                }
            }
            if input.dtype().tensor_type() != Some(TensorElementType::Int64) {
                return Err(GuardError(format!(
                    "injection classifier: input {} is not int64",
                    input.name()
                )));
            }
        }
        if !ids {
            return Err(GuardError(
                "injection classifier: model has no input_ids input".into(),
            ));
        }
        let output = session
            .outputs()
            .iter()
            .find(|o| o.name() == "logits")
            .or_else(|| session.outputs().first())
            .map(|o| o.name().to_owned())
            .ok_or_else(|| GuardError("injection classifier: model has no outputs".into()))?;
        let engine = Engine {
            session,
            tokenizer,
            prefix,
            suffix,
            body,
            overlap: config.overlap_tokens,
            max_batch: config.max_batch.max(1),
            positive,
            num_labels,
            attention_mask,
            token_type_ids,
            output,
        };
        Ok(Self {
            engine: Shared::new(engine),
            max_input_bytes: config.max_input_bytes,
        })
    }
}

#[async_trait]
impl InjectionDetector for InjectionClassifier {
    async fn score(&self, text: &str) -> GuardResult<f32> {
        if text.len() > self.max_input_bytes {
            return Err(GuardError(format!(
                "injection classifier: input of {} bytes exceeds the {} byte limit",
                text.len(),
                self.max_input_bytes
            )));
        }
        if text.trim().is_empty() {
            return Ok(0.0);
        }
        let text: Arc<str> = Arc::from(text);
        self.engine.run(move |e| e.score(&text)).await
    }
}

impl Engine {
    fn score(&mut self, text: &str) -> GuardResult<f32> {
        let enc = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| err("tokenize", e))?;
        let tokens = enc.get_ids();
        let mut best = 0f32;
        for group in windows(tokens.len(), self.body, self.overlap).chunks(self.max_batch) {
            let mut ids = Vec::new();
            for &(start, end) in group {
                ids.extend(
                    self.prefix
                        .iter()
                        .chain(&tokens[start..end])
                        .chain(&self.suffix)
                        .map(|&i| i64::from(i)),
                );
            }
            for score in self.batch_scores(group.len(), ids)? {
                best = best.max(score);
            }
        }
        Ok(best)
    }

    /// Positive-label probability for each of `rows` equally long windows.
    fn batch_scores(&mut self, rows: usize, ids: Vec<i64>) -> GuardResult<Vec<f32>> {
        let total = ids.len();
        let mut inputs = vec![("input_ids", batch(rows, ids)?)];
        if self.attention_mask {
            inputs.push(("attention_mask", batch(rows, vec![1; total])?));
        }
        if self.token_type_ids {
            inputs.push(("token_type_ids", batch(rows, vec![0; total])?));
        }
        let outputs = self
            .session
            .run(inputs)
            .map_err(|e| err("injection inference", e))?;
        let value = outputs.get(&self.output).ok_or_else(|| {
            GuardError("injection classifier: logits missing from the output".into())
        })?;
        let (shape, logits) = value
            .try_extract_tensor::<f32>()
            .map_err(|e| err("injection logits", e))?;
        if shape.len() != 2 || shape[0] != rows as i64 || logits.len() != rows * self.num_labels {
            return Err(GuardError(format!(
                "injection classifier: unexpected logits shape {shape:?}"
            )));
        }
        logits
            .chunks_exact(self.num_labels)
            .map(|l| positive_probability(l, self.positive))
            .collect()
    }
}

/// Splits the post-processor's single-sequence template into the special
/// tokens before and after the content, e.g. `<bos> $A <eos>`.
fn special_tokens(tokenizer: &tokenizers::Tokenizer) -> GuardResult<(Vec<u32>, Vec<u32>)> {
    let probe = "hello world";
    let plain = tokenizer
        .encode(probe, false)
        .map_err(|e| err("tokenize", e))?;
    let wrapped = tokenizer
        .encode(probe, true)
        .map_err(|e| err("tokenize", e))?;
    split_template(plain.get_ids(), wrapped.get_ids()).ok_or_else(|| {
        GuardError(
            "injection classifier: cannot infer the tokenizer's special-token template".into(),
        )
    })
}

fn split_template(plain: &[u32], wrapped: &[u32]) -> Option<(Vec<u32>, Vec<u32>)> {
    if plain.is_empty() || wrapped.len() < plain.len() {
        return None;
    }
    let at = wrapped.windows(plain.len()).position(|w| w == plain)?;
    Some((wrapped[..at].to_vec(), wrapped[at + plain.len()..].to_vec()))
}

fn positive_probability(logits: &[f32], positive: usize) -> GuardResult<f32> {
    if logits.len() == 1 {
        let x = logits[0];
        if !x.is_finite() {
            return Err(GuardError("model produced non-finite logits".into()));
        }
        return Ok(1.0 / (1.0 + (-x).exp()));
    }
    let mut p = Vec::with_capacity(logits.len());
    softmax_into(logits, &mut p)?;
    p.get(positive)
        .copied()
        .ok_or_else(|| GuardError("positive label out of range".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positive_probability_uses_the_configured_label() {
        assert!(positive_probability(&[-3.0, 3.0], 1).unwrap() > 0.99);
        assert!(positive_probability(&[-3.0, 3.0], 0).unwrap() < 0.01);
        assert!((positive_probability(&[0.0], 0).unwrap() - 0.5).abs() < 1e-6);
        assert!(positive_probability(&[f32::NAN, 0.0], 1).is_err());
        assert!(positive_probability(&[1.0, 0.0], 2).is_err());
    }

    #[test]
    fn template_split_finds_the_special_tokens() {
        assert_eq!(
            split_template(&[5, 6], &[1, 5, 6, 2]),
            Some((vec![1], vec![2]))
        );
        assert_eq!(split_template(&[5, 6], &[5, 6]), Some((vec![], vec![])));
        assert_eq!(split_template(&[5, 6], &[1, 5, 7, 2]), None);
        assert_eq!(split_template(&[], &[1, 2]), None);
    }
}
