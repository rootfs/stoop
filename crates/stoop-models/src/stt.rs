//! Speech recognition over OpenAI-compatible servers. The realtime
//! transcription socket (`/v1/audio/transcriptions/realtime`) is used first,
//! so text arrives while the user is still speaking; servers or models
//! without it get one `/v1/audio/transcriptions` request per utterance, built
//! in memory.

use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use futures::stream::BoxStream;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::tungstenite::Message as Ws;
use tokio_util::sync::CancellationToken;
use stoop_core::model::{AudioStream, ModelError, ModelResult, SpeechToText, Transcribe, Transcript, Transport};

use crate::endpoint::Endpoint;
use crate::openai::async_stream;

const RATE: u32 = 16_000;

#[derive(Debug)]
pub struct OpenAiStt {
    endpoint: Endpoint,
    model: String,
    language: Option<String>,
    used: Mutex<Transport>,
}

impl OpenAiStt {
    pub fn new(endpoint: Endpoint, model: impl Into<String>, language: Option<String>) -> Self {
        Self { endpoint, model: model.into(), language, used: Mutex::new(Transport::Realtime) }
    }

    fn set(&self, t: Transport) {
        *self.used.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = t;
    }
}

fn pcm16(samples: &[f32]) -> Vec<u8> {
    #[allow(clippy::cast_possible_truncation)]
    samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect()
}

/// A 16 kHz mono PCM16 WAV file in memory.
pub fn wav(samples: &[f32]) -> Vec<u8> {
    let data = pcm16(samples);
    let len = u32::try_from(data.len()).unwrap_or(u32::MAX);
    let mut w = Vec::with_capacity(44 + data.len());
    w.extend(b"RIFF");
    w.extend((36 + len).to_le_bytes());
    w.extend(b"WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00");
    w.extend(RATE.to_le_bytes());
    w.extend((RATE * 2).to_le_bytes());
    w.extend(b"\x02\x00\x10\x00data");
    w.extend(len.to_le_bytes());
    w.extend(data);
    w
}

/// Transcribes a whole utterance with one request.
async fn request(
    endpoint: &Endpoint,
    model: String,
    language: Option<String>,
    samples: &[f32],
    before: Option<&str>,
) -> ModelResult<Transcript> {
    let part = reqwest::multipart::Part::bytes(wav(samples))
        .file_name("speech.wav")
        .mime_str("audio/wav")
        .map_err(|e| ModelError::Protocol(e.to_string()))?;
    let mut form = reqwest::multipart::Form::new().text("model", model).part("file", part);
    if let Some(l) = language.clone() {
        form = form.text("language", l);
    }
    if let Some(b) = before.filter(|b| !b.trim().is_empty()) {
        form = form.text("prompt", b.to_owned());
    }
    let resp = endpoint.post_multipart("audio/transcriptions", form, Duration::from_secs(120)).await?;
    let v = resp.json::<Value>().await.map_err(|e| ModelError::Protocol(e.to_string()))?;
    Ok(Transcript {
        text: v.get("text").and_then(Value::as_str).unwrap_or_default().trim().to_owned(),
        language: v.get("language").and_then(Value::as_str).map(str::to_owned).or(language),
        is_final: true,
    })
}

impl OpenAiStt {
    /// Transcribes 16 kHz speech that is all there already. What was said
    /// `before` it tells apart words that sound alike.
    pub async fn transcribe(&self, samples: &[f32], before: &str) -> ModelResult<String> {
        Ok(request(&self.endpoint, self.model.clone(), self.language.clone(), samples, Some(before)).await?.text)
    }

    /// Opens the realtime transcription socket; `None` if this server or
    /// model does not offer one.
    async fn open_realtime(
        &self,
    ) -> Option<crate::endpoint::WebSocket> {
        let url = self.endpoint.ws_url("audio/transcriptions/realtime").ok()?;
        let (mut ws, _) = tokio::time::timeout(Duration::from_secs(5), self.endpoint.connect_ws(url.as_str()))
            .await
            .ok()?
            .ok()?;
        let mut start = json!({ "type": "start", "model": self.model });
        if let Some(l) = &self.language {
            start["language"] = json!(l);
        }
        if let Some(k) = self.endpoint.api_key() {
            start["api_key"] = json!(k);
        }
        ws.send(Ws::text(start.to_string())).await.ok()?;
        // Covers a cold model load.
        let ready = tokio::time::timeout(Duration::from_secs(60), async {
            while let Some(Ok(m)) = ws.next().await {
                if let Ws::Text(t) = m {
                    let v: Value = serde_json::from_str(&t).ok()?;
                    return Some(v.get("type").and_then(Value::as_str) == Some("ready"));
                }
            }
            None
        })
        .await;
        match ready {
            Ok(Some(true)) => Some(ws),
            _ => {
                tracing::debug!(model = %self.model, "no realtime transcription; using whole utterances");
                None
            }
        }
    }
}

#[async_trait]
impl Transcribe for OpenAiStt {
    async fn transcribe(&self, samples: &[f32], before: &str) -> ModelResult<String> {
        OpenAiStt::transcribe(self, samples, before).await
    }
}

#[async_trait]
impl SpeechToText for OpenAiStt {
    async fn stream(
        &self,
        mut audio: AudioStream,
        cancel: CancellationToken,
    ) -> ModelResult<BoxStream<'static, ModelResult<Transcript>>> {
        let language = self.language.clone();
        if let Some(ws) = self.open_realtime().await {
            self.set(Transport::Realtime);
            let (mut sink, mut source) = ws.split();
            let up = cancel.clone();
            tokio::spawn(async move {
                loop {
                    let frame = tokio::select! {
                        () = up.cancelled() => None,
                        f = audio.next() => f,
                    };
                    let Some(frame) = frame else { break };
                    if sink.send(Ws::binary(pcm16(&frame))).await.is_err() {
                        return;
                    }
                }
                if !up.is_cancelled() {
                    let _ = sink.send(Ws::text(json!({ "type": "stop" }).to_string())).await;
                } else {
                    let _ = sink.send(Ws::Close(None)).await;
                }
            });
            return Ok(async_stream(move |tx| async move {
                let mut text = String::new();
                loop {
                    let msg = tokio::select! {
                        () = cancel.cancelled() => { let _ = tx.send(Err(ModelError::Cancelled)).await; return; }
                        m = source.next() => m,
                    };
                    let v: Value = match msg {
                        Some(Ok(Ws::Text(t))) => match serde_json::from_str(&t) {
                            Ok(v) => v,
                            Err(_) => continue,
                        },
                        Some(Ok(_)) => continue,
                        None | Some(Err(_)) => {
                            let _ = tx.send(Err(ModelError::Unreachable("transcription closed early".into()))).await;
                            return;
                        }
                    };
                    let item = match v.get("type").and_then(Value::as_str) {
                        Some("transcript.delta") => {
                            text.push_str(v.get("delta").and_then(Value::as_str).unwrap_or_default());
                            Ok(Transcript { text: text.clone(), language: language.clone(), is_final: false })
                        }
                        Some("transcript.done") => {
                            let t = v.get("text").and_then(Value::as_str).map_or(text.clone(), str::to_owned);
                            let _ = tx.send(Ok(Transcript { text: t, language: language.clone(), is_final: true })).await;
                            return;
                        }
                        Some("error") => {
                            let d = v.get("detail").and_then(Value::as_str).unwrap_or_default().to_owned();
                            Err(ModelError::Protocol(d))
                        }
                        _ => continue,
                    };
                    let stop = item.is_err();
                    if tx.send(item).await.is_err() || stop {
                        return;
                    }
                }
            }));
        }

        self.set(Transport::Request);
        let endpoint = self.endpoint.clone();
        let model = self.model.clone();
        Ok(async_stream(move |tx| async move {
            let mut samples = Vec::new();
            loop {
                tokio::select! {
                    () = cancel.cancelled() => { let _ = tx.send(Err(ModelError::Cancelled)).await; return; }
                    f = audio.next() => match f { Some(f) => samples.extend(f), None => break },
                }
            }
            let out = tokio::select! {
                () = cancel.cancelled() => Err(ModelError::Cancelled),
                r = request(&endpoint, model, language, &samples, None) => r,
            };
            let _ = tx.send(out).await;
        }))
    }

    fn transport(&self) -> Transport {
        *self.used.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn utterances_become_16k_wav_in_memory() {
        let w = wav(&[0.0, 1.0, -1.0]);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(u32::from_le_bytes(w[24..28].try_into().unwrap()), 16_000);
        assert_eq!(&w[44..], [0, 0, 0xff, 0x7f, 0x01, 0x80]);
    }
}
