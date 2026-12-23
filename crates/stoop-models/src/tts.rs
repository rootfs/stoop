//! Speech synthesis over the OpenAI-compatible `/v1/audio/speech` route.
//!
//! The reply is requested as a stream: the server sends a WAV header and
//! then PCM as it is synthesised, and each chunk is played as it arrives.
//! Nothing touches the disk; reference clips for cloned voices are sent from
//! memory. Servers or models that cannot stream receive the same request
//! without `stream`, and the same parser reads the whole file.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use futures::StreamExt;
use futures::stream::BoxStream;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use stoop_core::model::{ModelError, ModelResult, Pcm, TextToSpeech, Transport, Voice};

use crate::endpoint::Endpoint;
use crate::openai::async_stream;

/// A reference recording that defines a cloned voice.
#[derive(Clone)]
pub struct ReferenceClip {
    pub wav: Arc<[u8]>,
    /// What is said in the clip, when known (improves cloning).
    pub transcript: Option<String>,
}

impl std::fmt::Debug for ReferenceClip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReferenceClip").field("bytes", &self.wav.len()).field("transcript", &self.transcript).finish()
    }
}

#[derive(Debug)]
pub struct OpenAiTts {
    /// How everything is spoken, for models that take directions.
    style: Option<String>,
    endpoint: Endpoint,
    /// Voice name → reference clip, for voices that are clones.
    clips: HashMap<String, ReferenceClip>,
    /// Per model: cleared once the model has refused to stream.
    no_stream: std::sync::Mutex<HashMap<String, Arc<AtomicBool>>>,
    /// Seconds of audio per streamed chunk (server default when `None`).
    pub streaming_interval: Option<f32>,
}

impl OpenAiTts {
    pub fn new(endpoint: Endpoint) -> Self {
        Self { style: None, endpoint, clips: HashMap::new(), no_stream: Default::default(), streaming_interval: None }
    }

    #[must_use]
    pub fn with_clip(mut self, voice: impl Into<String>, clip: ReferenceClip) -> Self {
        self.clips.insert(voice.into(), clip);
        self
    }

    /// Speaks everything in this manner, so that one sentence sounds like the
    /// next: each is made on its own.
    #[must_use]
    pub fn in_style(mut self, style: impl Into<String>) -> Self {
        self.style = Some(style.into()).filter(|s| !s.trim().is_empty());
        self
    }

    fn refused(&self, model: &str) -> Arc<AtomicBool> {
        self.no_stream
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .entry(model.to_owned())
            .or_default()
            .clone()
    }

    /// The transport the next request for `model` will use.
    pub fn transport(&self, model: &str) -> Transport {
        if self.refused(model).load(Ordering::Relaxed) { Transport::Request } else { Transport::Stream }
    }

    fn body(&self, text: &str, voice: &Voice, stream: bool) -> Value {
        let mut b = json!({ "model": voice.model, "input": text, "response_format": "wav", "stream": stream });
        if !voice.language.is_empty() {
            b["language"] = json!(voice.language);
        }
        match voice.voice.as_deref().map(|v| (v, self.clips.get(v))) {
            Some((_, Some(clip))) => {
                b["ref_audio"] = json!(base64::engine::general_purpose::STANDARD.encode(&clip.wav));
                if let Some(t) = &clip.transcript {
                    b["ref_text"] = json!(t);
                }
            }
            Some((name, None)) => b["voice"] = json!(name),
            None => {}
        }
        if let Some(s) = &self.style {
            b["instructions"] = json!(s);
        }
        if stream && let Some(i) = self.streaming_interval {
            b["streaming_interval"] = json!(i);
        }
        b
    }
}

/// Incremental WAV reader: finds the format and the data chunk, then turns
/// whatever bytes have arrived into samples, keeping any partial sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Sample {
    I16,
    I32,
    F32,
}

impl Sample {
    fn bytes(self) -> usize {
        if self == Sample::I16 { 2 } else { 4 }
    }

    fn decode(self, s: &[u8]) -> f32 {
        match self {
            Sample::I16 => f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0,
            #[allow(clippy::cast_precision_loss)]
            Sample::I32 => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0,
            Sample::F32 => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        }
    }
}

#[derive(Debug, Default)]
pub struct WavStream {
    buf: Vec<u8>,
    format: Option<(u32, u16, Sample)>,
    in_data: bool,
}

impl WavStream {
    pub fn push(&mut self, bytes: &[u8]) -> ModelResult<Option<Pcm>> {
        self.buf.extend_from_slice(bytes);
        if !self.in_data && !self.header()? {
            return Ok(None);
        }
        let Some((rate, channels, kind)) = self.format else { return Ok(None) };
        let frame = usize::from(channels) * kind.bytes();
        let usable = self.buf.len() - self.buf.len() % frame;
        if usable == 0 {
            return Ok(None);
        }
        let rest = self.buf.split_off(usable);
        let data = std::mem::replace(&mut self.buf, rest);
        let samples = data
            .chunks_exact(frame)
            .map(|f| f.chunks_exact(kind.bytes()).map(|s| kind.decode(s)).sum::<f32>() / f32::from(channels))
            .collect();
        Ok(Some(Pcm { sample_rate: rate, samples }))
    }

    /// Consumes the RIFF header; returns true once the data chunk starts.
    fn header(&mut self) -> ModelResult<bool> {
        if self.buf.len() < 12 {
            return Ok(false);
        }
        if &self.buf[0..4] != b"RIFF" || &self.buf[8..12] != b"WAVE" {
            return Err(ModelError::Protocol("speech is not WAV audio".into()));
        }
        let mut at = 12;
        while self.buf.len() >= at + 8 {
            let id = &self.buf[at..at + 4];
            let size = u32::from_le_bytes([self.buf[at + 4], self.buf[at + 5], self.buf[at + 6], self.buf[at + 7]]) as usize;
            if id == b"data" {
                if self.format.is_none() {
                    return Err(ModelError::Protocol("WAV data before its format".into()));
                }
                self.buf.drain(..at + 8);
                self.in_data = true;
                return Ok(true);
            }
            if self.buf.len() < at + 8 + size {
                return Ok(false);
            }
            if id == b"fmt " && size >= 16 {
                let f = &self.buf[at + 8..at + 8 + size];
                let mut tag = u16::from_le_bytes([f[0], f[1]]);
                let channels = u16::from_le_bytes([f[2], f[3]]);
                let rate = u32::from_le_bytes([f[4], f[5], f[6], f[7]]);
                let bits = u16::from_le_bytes([f[14], f[15]]);
                // WAVE_FORMAT_EXTENSIBLE: the real tag opens the sub-format GUID.
                if tag == 0xFFFE && size >= 26 {
                    tag = u16::from_le_bytes([f[24], f[25]]);
                }
                let kind = match (tag, bits) {
                    (1, 16) => Sample::I16,
                    (1, 32) => Sample::I32,
                    (3, 32) => Sample::F32,
                    _ => return Err(ModelError::Protocol(format!("unsupported WAV format {tag}/{bits}-bit"))),
                };
                if channels == 0 {
                    return Err(ModelError::Protocol("WAV without channels".into()));
                }
                self.format = Some((rate, channels, kind));
            }
            at += 8 + size + size % 2;
        }
        Ok(false)
    }
}

#[async_trait]
impl TextToSpeech for OpenAiTts {
    async fn speak(&self, text: &str, voice: &Voice, cancel: CancellationToken) -> ModelResult<BoxStream<'static, ModelResult<Pcm>>> {
        let refused = self.refused(&voice.model);
        let post = |stream: bool| {
            let body = self.body(text, voice, stream);
            let endpoint = self.endpoint.clone();
            let cancel = cancel.clone();
            async move {
                tokio::select! {
                    () = cancel.cancelled() => Err(ModelError::Cancelled),
                    r = endpoint.post("audio/speech", &body, Duration::from_secs(120)) => r,
                }
            }
        };
        let resp = if refused.load(Ordering::Relaxed) {
            post(false).await?
        } else {
            match post(true).await {
                Err(ModelError::Http { status: 400 | 422, .. }) => {
                    let r = post(false).await?;
                    refused.store(true, Ordering::Relaxed);
                    tracing::info!(model = %voice.model, "speech model does not stream; using whole clips");
                    r
                }
                r => r?,
            }
        };
        let mut bytes = resp.bytes_stream();
        Ok(async_stream(move |tx| async move {
            let mut wav = WavStream::default();
            loop {
                let chunk = tokio::select! {
                    () = cancel.cancelled() => return,
                    c = bytes.next() => c,
                };
                let out = match chunk {
                    None => return,
                    Some(Err(e)) => Err(ModelError::Unreachable(e.to_string())),
                    Some(Ok(b)) => wav.push(&b),
                };
                match out {
                    Ok(None) => {}
                    Ok(Some(pcm)) => {
                        if tx.send(Ok(pcm)).await.is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        let _ = tx.send(Err(e)).await;
                        return;
                    }
                }
            }
        }))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    fn header(rate: u32) -> Vec<u8> {
        let mut h = b"RIFF\xff\xff\xff\xffWAVE".to_vec();
        h.extend(b"fmt \x10\x00\x00\x00\x01\x00\x01\x00");
        h.extend(rate.to_le_bytes());
        h.extend((rate * 2).to_le_bytes());
        h.extend(b"\x02\x00\x10\x00");
        h.extend(b"LIST\x02\x00\x00\x00ab");
        h.extend(b"data\xff\xff\xff\xff");
        h
    }

    #[test]
    fn samples_flow_as_bytes_arrive_even_when_split_mid_sample() {
        let mut w = WavStream::default();
        let h = header(24_000);
        assert!(w.push(&h[..10]).unwrap().is_none());
        assert!(w.push(&h[10..]).unwrap().is_none());
        let pcm = w.push(&[0x00, 0x40, 0x00]).unwrap().unwrap();
        assert_eq!((pcm.sample_rate, pcm.samples.as_slice()), (24_000, [0.5].as_slice()));
        let pcm = w.push(&[0xC0]).unwrap().unwrap();
        assert_eq!(pcm.samples, [-0.5]);
    }

    #[test]
    fn extensible_32_bit_integer_stereo_is_decoded_as_integers() {
        let mut h = b"RIFF\xff\xff\xff\xffWAVEfmt \x28\x00\x00\x00\xfe\xff\x02\x00".to_vec();
        h.extend(16_000u32.to_le_bytes());
        h.extend((16_000u32 * 8).to_le_bytes());
        h.extend(b"\x08\x00\x20\x00\x16\x00\x20\x00\x03\x00\x00\x00");
        h.extend(b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71");
        h.extend(b"data\xff\xff\xff\xff");
        let mut w = WavStream::default();
        assert!(w.push(&h).unwrap().is_none());
        let half = (i32::MAX / 2 + 1).to_le_bytes();
        let frame: Vec<u8> = half.iter().chain(&0i32.to_le_bytes()).copied().collect();
        let pcm = w.push(&frame).unwrap().unwrap();
        assert_eq!((pcm.sample_rate, pcm.samples.as_slice()), (16_000, [0.25].as_slice()));
    }

    #[test]
    fn non_wav_bodies_are_rejected() {
        assert!(WavStream::default().push(b"{\"error\": \"nope\"}").is_err());
    }

    #[test]
    fn cloned_voices_send_their_clip_from_memory() {
        let e = Endpoint::new("http://127.0.0.1:8000/v1", false).unwrap();
        let t = OpenAiTts::new(e).with_clip("me", ReferenceClip { wav: Arc::from(vec![1u8]), transcript: Some("hi".into()) });
        let v = Voice { model: "m".into(), voice: Some("me".into()), language: "en".into(), expressive_tags: true };
        let b = t.body("Hello", &v, true);
        assert_eq!((b["ref_audio"].as_str(), b["voice"].as_str(), b["stream"].as_bool()), (Some("AQ=="), None, Some(true)));
        let named = Voice { voice: Some("Chelsie".into()), ..v };
        assert_eq!(t.body("Hello", &named, false)["voice"], "Chelsie");
    }
}
