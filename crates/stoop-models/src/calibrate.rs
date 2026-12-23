//! Model calibration probes (design §9.1 "Model performance" and "Model
//! residency"): resident size, cold-load time, warm first token, tokens/s,
//! speech real-time factor and GPU contention, measured on the real server.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use eventsource_stream::Eventsource;
use futures::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use stoop_core::calibration::{Aspect, CalibrationError, Probe};
use stoop_core::model::{ModelError, ModelResult, TextToSpeech, Voice};
use stoop_core::residency::{Contention, Measurements, MemoryTelemetry, ModelFigures, ModelServer};

use crate::omlx::OmlxServer;
use crate::tts::OpenAiTts;

/// What a model is measured as.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum Subject {
    Chat { model: String },
    Speech { voice: Voice },
    Embedding { model: String },
}

impl Subject {
    pub fn model(&self) -> &str {
        match self {
            Subject::Chat { model } | Subject::Embedding { model } => model,
            Subject::Speech { voice } => &voice.model,
        }
    }
}

/// The reply model, the guard and a voice, measured running together.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContentionSubjects {
    pub reply: String,
    pub guard: String,
    pub voice: Option<Voice>,
}

/// The stored result of a model probe.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelCalibration {
    pub telemetry: MemoryTelemetry,
    pub measurements: Measurements,
    /// KV cache per context token, from each chat model's own config.
    pub kv_bytes_per_token: BTreeMap<String, u64>,
}

/// One streamed chat request, timed from the client.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChatTiming {
    pub first_token: Duration,
    pub total: Duration,
    pub tokens: u32,
    /// Server-reported load time; non-zero means the model was not resident.
    pub model_load: Option<Duration>,
}

impl ChatTiming {
    pub fn tokens_per_s(&self) -> Option<f64> {
        let decode = self.total.checked_sub(self.first_token)?.as_secs_f64();
        (self.tokens > 1 && decode > 0.0).then(|| f64::from(self.tokens - 1) / decode)
    }
}

const LONG_PROMPT: &str = "Write a long, detailed story about a lighthouse keeper. Do not stop early.";

/// Streams one chat completion and times the first token (visible or
/// reasoning) and the whole reply.
pub async fn time_chat(server: &OmlxServer, model: &str, prompt: &str, max_tokens: u32) -> ModelResult<ChatTiming> {
    let body = json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": true,
        "stream_options": {"include_usage": true},
        "reasoning_effort": "low",
    });
    let t = Instant::now();
    let resp = server.endpoint().post("chat/completions", &body, Duration::from_secs(300)).await?;
    let mut events = resp.bytes_stream().eventsource();
    let (mut first, mut chunks, mut usage_tokens, mut load) = (None, 0u32, None, None);
    while let Some(ev) = events.next().await {
        let ev = ev.map_err(|e| ModelError::Protocol(e.to_string()))?;
        if ev.data.trim() == "[DONE]" {
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(&ev.data) else { continue };
        let delta = v.pointer("/choices/0/delta");
        let has_text = ["content", "reasoning_content", "reasoning"]
            .iter()
            .any(|k| delta.and_then(|d| d.get(*k)).and_then(Value::as_str).is_some_and(|s| !s.is_empty()));
        if has_text {
            first.get_or_insert_with(|| t.elapsed());
            chunks += 1;
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            usage_tokens = u.get("completion_tokens").and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok());
            load = u.get("model_load_duration").and_then(Value::as_f64).filter(|s| *s > 0.0).map(Duration::from_secs_f64);
        }
    }
    let total = t.elapsed();
    let first_token = first.ok_or_else(|| ModelError::Protocol(format!("{model} produced no tokens")))?;
    Ok(ChatTiming { first_token, total, tokens: usage_tokens.unwrap_or(chunks), model_load: load })
}

/// One utterance, timed from the client.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeechTiming {
    pub first_audio: Duration,
    pub total: Duration,
    pub audio: Duration,
}

impl SpeechTiming {
    /// Seconds of synthesis per second of speech.
    pub fn rtf(&self) -> Option<f64> {
        (self.audio > Duration::ZERO).then(|| self.total.as_secs_f64() / self.audio.as_secs_f64())
    }
}

const SENTENCE: &str = "The quick brown fox jumps over the lazy dog, and then it runs back home before the rain starts.";

pub async fn time_speech(tts: &OpenAiTts, voice: &Voice, text: &str) -> ModelResult<SpeechTiming> {
    let t = Instant::now();
    let mut s = tts.speak(text, voice, CancellationToken::new()).await?;
    let (mut first, mut seconds) = (None, 0.0);
    while let Some(pcm) = s.next().await {
        let pcm = pcm?;
        if !pcm.samples.is_empty() {
            first.get_or_insert_with(|| t.elapsed());
        }
        if pcm.sample_rate > 0 {
            #[allow(clippy::cast_precision_loss)]
            let n = pcm.samples.len() as f64;
            seconds += n / f64::from(pcm.sample_rate);
        }
    }
    let first_audio = first.ok_or_else(|| ModelError::Protocol(format!("{} produced no audio", voice.model)))?;
    Ok(SpeechTiming { first_audio, total: t.elapsed(), audio: Duration::from_secs_f64(seconds) })
}

async fn time_embedding(server: &OmlxServer, model: &str) -> ModelResult<Duration> {
    let t = Instant::now();
    server.endpoint().post("embeddings", &json!({"model": model, "input": "How warm is it today?"}), Duration::from_secs(60)).await?;
    Ok(t.elapsed())
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

fn median(mut v: Vec<Duration>) -> Option<Duration> {
    v.sort_unstable();
    v.get(v.len() / 2).copied()
}

/// KV-cache bytes per context token at 16 bits, from a model's
/// `config.json`: the largest attention stack in it, counting only layers
/// whose cache grows with the context (not sliding-window ones).
pub fn kv_bytes_per_token(config: &Value) -> Option<u64> {
    fn walk(v: &Value, best: &mut Option<u64>) {
        match v {
            Value::Object(o) => {
                let n = |k: &str| o.get(k).and_then(Value::as_u64);
                if let (Some(layers), Some(kv)) = (n("num_hidden_layers"), n("num_key_value_heads")) {
                    let head = n("head_dim").or_else(|| Some(n("hidden_size")? / n("num_attention_heads")?.max(1)));
                    let full = o.get("layer_types").and_then(Value::as_array).map_or(layers, |t| {
                        t.iter().filter(|l| l.as_str().is_some_and(|s| !s.contains("sliding"))).count() as u64
                    });
                    if let Some(h) = head {
                        let bytes = 2 * full * kv * h * 2;
                        *best = Some(best.map_or(bytes, |b| b.max(bytes)));
                    }
                }
                o.values().for_each(|c| walk(c, best));
            }
            Value::Array(a) => a.iter().for_each(|c| walk(c, best)),
            _ => {}
        }
    }
    let mut best = None;
    walk(config, &mut best);
    best
}

/// The resident set before calibration started, to put back afterwards.
pub async fn snapshot(server: &dyn ModelServer) -> ModelResult<BTreeSet<String>> {
    Ok(server.resident().await?.into_iter().map(|r| r.id).collect())
}

/// Unloads what calibration loaded and reloads what it unloaded (including
/// models the server evicted to make room). Only models in `touched` are
/// unloaded, so models others loaded meanwhile stay.
pub async fn restore(server: &dyn ModelServer, before: &BTreeSet<String>, touched: &BTreeSet<String>) -> ModelResult<()> {
    let now = snapshot(server).await?;
    for m in now.difference(before).filter(|m| touched.contains(*m)) {
        server.unload(m).await?;
    }
    for m in before.difference(&now) {
        server.load(m).await?;
    }
    Ok(())
}

/// Measures model figures through an oMLX server.
#[derive(Debug)]
pub struct ModelProbe {
    server: OmlxServer,
    tts: OpenAiTts,
    subjects: Vec<Subject>,
    contention: Option<ContentionSubjects>,
    /// Residency also measures cold loads and contention; performance only
    /// warm figures.
    aspect: Aspect,
}

impl ModelProbe {
    pub fn residency(server: OmlxServer, subjects: Vec<Subject>, contention: Option<ContentionSubjects>) -> Self {
        let tts = OpenAiTts::new(server.endpoint().clone());
        Self { server, tts, subjects, contention, aspect: Aspect::ModelResidency }
    }

    /// Registers a reference clip for a cloned voice.
    #[must_use]
    pub fn with_clip(mut self, voice: impl Into<String>, clip: crate::tts::ReferenceClip) -> Self {
        self.tts = self.tts.with_clip(voice, clip);
        self
    }

    pub fn performance(server: OmlxServer, subjects: Vec<Subject>) -> Self {
        Self { aspect: Aspect::ModelPerformance, contention: None, ..Self::residency(server, subjects, None) }
    }

    /// Size after the load settles: oMLX's measured `actual_size`, or its
    /// file-based estimate if the measurement never arrives.
    async fn resident_bytes(&self, model: &str) -> ModelResult<u64> {
        let t = Instant::now();
        loop {
            let s = self.server.status().await?;
            let m = s.model(model).ok_or_else(|| ModelError::Protocol(format!("{model} is not served")))?;
            if let Some(a) = m.actual_size.filter(|a| *a > 0) {
                return Ok(a);
            }
            if t.elapsed() > Duration::from_secs(10) {
                tracing::warn!(model, "no measured size; using the server's estimate");
                return Ok(m.estimated_size.unwrap_or(0));
            }
            tokio::time::sleep(Duration::from_millis(250)).await;
        }
    }

    pub async fn measure_subject(&self, subject: &Subject, cold: bool) -> ModelResult<ModelFigures> {
        let model = subject.model();
        let mut f = ModelFigures::default();
        if cold {
            self.server.unload(model).await?;
            f.cold_load_ms = Some(ms(self.server.load(model).await?));
        } else {
            self.server.load(model).await?;
        }
        f.resident_bytes = self.resident_bytes(model).await?;
        match subject {
            Subject::Chat { model } => {
                // The first request after a load compiles kernels; not warm.
                time_chat(&self.server, model, "Say hi.", 4).await?;
                let mut firsts = Vec::new();
                for _ in 0..3 {
                    firsts.push(time_chat(&self.server, model, "Say hi.", 4).await?.first_token);
                }
                f.warm_first_token_ms = median(firsts).map(ms);
                f.tokens_per_s = time_chat(&self.server, model, LONG_PROMPT, 160).await?.tokens_per_s();
            }
            Subject::Speech { voice } => {
                time_speech(&self.tts, voice, "Hello.").await?;
                let mut firsts = Vec::new();
                let mut rtf = Vec::new();
                for _ in 0..2 {
                    let s = time_speech(&self.tts, voice, SENTENCE).await?;
                    firsts.push(s.first_audio);
                    rtf.extend(s.rtf());
                }
                f.warm_first_token_ms = median(firsts).map(ms);
                f.tts_rtf = rtf.into_iter().reduce(f64::min);
            }
            Subject::Embedding { model } => {
                time_embedding(&self.server, model).await?;
                let mut firsts = Vec::new();
                for _ in 0..3 {
                    firsts.push(time_embedding(&self.server, model).await?);
                }
                f.warm_first_token_ms = median(firsts).map(ms);
            }
        }
        Ok(f)
    }

    /// Reply tokens/s and voice RTF, alone and while the guard generates.
    pub async fn measure_contention(&self, c: &ContentionSubjects) -> ModelResult<Contention> {
        for m in [Some(c.reply.as_str()), Some(c.guard.as_str()), c.voice.as_ref().map(|v| v.model.as_str())].into_iter().flatten() {
            self.server.load(m).await?;
        }
        time_chat(&self.server, &c.reply, "Say hi.", 4).await?;
        let alone = time_chat(&self.server, &c.reply, LONG_PROMPT, 160).await?;
        let voice_alone = match &c.voice {
            Some(v) => Some(time_speech(&self.tts, v, SENTENCE).await?),
            None => None,
        };

        let guard_busy = || time_chat(&self.server, &c.guard, LONG_PROMPT, 600);
        let (g, together) = tokio::join!(guard_busy(), async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            time_chat(&self.server, &c.reply, LONG_PROMPT, 160).await
        });
        g?;
        let together = together?;
        let voice_rtf_with_guard = match &c.voice {
            Some(v) => {
                let (g, s) = tokio::join!(guard_busy(), async {
                    tokio::time::sleep(Duration::from_millis(300)).await;
                    time_speech(&self.tts, v, SENTENCE).await
                });
                g?;
                s?.rtf()
            }
            None => None,
        };
        let reply_slowdown = match (alone.tokens_per_s(), together.tokens_per_s()) {
            (Some(a), Some(t)) if t > 0.0 => a / t,
            _ => 1.0,
        };
        tracing::info!(reply_slowdown, ?voice_rtf_with_guard, voice_rtf_alone = ?voice_alone.and_then(|s| s.rtf()), "GPU contention");
        Ok(Contention { reply_slowdown, voice_rtf_with_guard })
    }

    async fn kv(&self) -> BTreeMap<String, u64> {
        let Ok(status) = self.server.status().await else { return BTreeMap::new() };
        let mut out = BTreeMap::new();
        for s in &self.subjects {
            let Subject::Chat { model } = s else { continue };
            let Some(path) = status.model(model).and_then(|m| m.model_path.clone()) else { continue };
            let Ok(bytes) = tokio::fs::read(std::path::Path::new(&path).join("config.json")).await else { continue };
            if let Some(n) = serde_json::from_slice(&bytes).ok().as_ref().and_then(kv_bytes_per_token) {
                out.insert(model.clone(), n);
            }
        }
        out
    }

    /// Measures everything, then puts the resident set back as it was.
    pub async fn calibrate(&self, cancel: &CancellationToken) -> ModelResult<ModelCalibration> {
        let before = snapshot(&self.server).await?;
        let r = self.calibrate_inner(cancel).await;
        let mut touched: BTreeSet<String> = self.subjects.iter().map(|s| s.model().to_owned()).collect();
        if let Some(c) = &self.contention {
            touched.extend([c.reply.clone(), c.guard.clone()]);
            touched.extend(c.voice.as_ref().map(|v| v.model.clone()));
        }
        let restored = restore(&self.server, &before, &touched).await;
        let out = r?;
        restored?;
        Ok(out)
    }

    async fn calibrate_inner(&self, cancel: &CancellationToken) -> ModelResult<ModelCalibration> {
        let cold = self.aspect == Aspect::ModelResidency;
        let mut out = ModelCalibration { telemetry: self.server.memory().await?, ..ModelCalibration::default() };
        for s in &self.subjects {
            if cancel.is_cancelled() {
                return Err(ModelError::Cancelled);
            }
            let f = self.measure_subject(s, cold).await?;
            tracing::info!(model = s.model(), ?f, "measured");
            out.measurements.models.insert(s.model().to_owned(), f);
        }
        if let Some(c) = self.contention.as_ref().filter(|_| cold) {
            out.measurements.contention = Some(self.measure_contention(c).await?);
        }
        out.kv_bytes_per_token = self.kv().await;
        Ok(out)
    }
}

#[async_trait]
impl Probe for ModelProbe {
    fn aspect(&self) -> Aspect {
        self.aspect
    }

    async fn measure(&self, cancel: CancellationToken) -> Result<Value, CalibrationError> {
        let c = self.calibrate(&cancel).await.map_err(|e| match e {
            ModelError::Cancelled => CalibrationError::Cancelled,
            e => CalibrationError::Probe(e.to_string()),
        })?;
        serde_json::to_value(c).map_err(|e| CalibrationError::Probe(e.to_string()))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn kv_size_counts_the_largest_stack_and_skips_sliding_layers() {
        let omni = json!({"thinker_config": {"text_config": {"num_hidden_layers": 48, "num_key_value_heads": 4, "head_dim": 128}},
                          "talker_config": {"text_config": {"num_hidden_layers": 20, "num_key_value_heads": 2, "head_dim": 128}}});
        assert_eq!(kv_bytes_per_token(&omni), Some(2 * 48 * 4 * 128 * 2));
        let oss = json!({"num_hidden_layers": 4, "num_key_value_heads": 8, "head_dim": 64,
                         "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]});
        assert_eq!(kv_bytes_per_token(&oss), Some(2 * 2 * 8 * 64 * 2));
        assert_eq!(kv_bytes_per_token(&json!({"hidden_size": 8})), None);
    }

    #[test]
    fn throughput_excludes_the_first_token() {
        let t = ChatTiming { first_token: Duration::from_millis(100), total: Duration::from_millis(1100), tokens: 51, model_load: None };
        assert_eq!(t.tokens_per_s(), Some(50.0));
        assert_eq!(ChatTiming { tokens: 1, ..t }.tokens_per_s(), None);
    }
}
