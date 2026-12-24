//! Zero-configuration discovery (design §6.3): finds model servers on this
//! machine and what each served model is for, as reported by the server.

use std::time::Duration;

use serde_json::Value;
use stoop_core::model::{ModelError, RealtimeConfig, RealtimeModel, Transport};

use crate::endpoint::Endpoint;
use crate::realtime::OpenAiRealtime;

/// Ports used by common local servers (oMLX/MLX, llama.cpp, LM Studio,
/// Ollama, LocalAI-style defaults).
pub const DEFAULT_PORTS: [u16; 5] = [8000, 8080, 1234, 11434, 5000];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// Reads images (and, for omni models, audio).
    Vision,
    Text,
    Speech,
    Transcription,
    Embedding,
    Other,
}

#[derive(Debug, Clone)]
pub struct Served {
    pub id: String,
    pub kind: Kind,
    pub context: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct Server {
    pub endpoint: Endpoint,
    pub models: Vec<Served>,
}

/// Most servers, OpenAI's among them, only tell the names of their models.
fn by_name(id: &str) -> Kind {
    let id = id.to_lowercase();
    let has = |words: &[&str]| words.iter().any(|w| id.contains(w));
    if has(&["whisper", "transcribe", "asr", "stt", "parakeet"]) {
        Kind::Transcription
    } else if has(&["tts", "kokoro"]) {
        Kind::Speech
    } else {
        Kind::Text
    }
}

fn kind(v: &Value) -> Kind {
    let t = v.get("model_type").and_then(Value::as_str).unwrap_or_default();
    match t {
        "vlm" => Kind::Vision,
        "llm" => Kind::Text,
        "" => by_name(v.get("id").and_then(Value::as_str).unwrap_or_default()),
        "audio_tts" | "tts" => Kind::Speech,
        "audio_stt" | "stt" => Kind::Transcription,
        "embedding" | "embeddings" => Kind::Embedding,
        _ => Kind::Other,
    }
}

pub fn parse_models(v: &Value) -> Vec<Served> {
    v.get("data")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|m| {
                    Some(Served {
                        id: m.get("id")?.as_str()?.to_owned(),
                        kind: kind(m),
                        context: m.get("max_model_len").and_then(Value::as_u64).and_then(|n| u32::try_from(n).ok()),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Asks one server what it offers.
pub async fn ask(endpoint: Endpoint) -> Result<Server, ModelError> {
    let models = parse_models(&endpoint.get_json("models", Duration::from_secs(5)).await?);
    Ok(Server { endpoint, models })
}

/// Probes the loopback ports concurrently.
pub async fn discover(ports: &[u16], api_key: Option<String>) -> Vec<Server> {
    let probes = ports.iter().map(|p| {
        let key = api_key.clone();
        async move {
            let e = Endpoint::new(&format!("http://127.0.0.1:{p}/v1"), false).ok()?.with_api_key(key);
            let v = e.get_json("models", Duration::from_millis(800)).await.ok()?;
            let models = parse_models(&v);
            (!models.is_empty()).then_some(Server { endpoint: e, models })
        }
    });
    futures::future::join_all(probes).await.into_iter().flatten().collect()
}

/// The best transport a chat model offers: a realtime session if the server
/// accepts one for it, otherwise streamed HTTP. Opening a session loads the
/// model, so this runs during calibration, not per request.
pub async fn chat_transport(endpoint: &Endpoint, model: &str) -> Result<Transport, ModelError> {
    let rt = OpenAiRealtime::new(endpoint.clone(), model);
    match rt.connect(RealtimeConfig::default()).await {
        Ok(session) => {
            drop(session);
            Ok(Transport::Realtime)
        }
        Err(e) if e.falls_through() => Ok(Transport::Stream),
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roles_come_from_the_server_metadata() {
        let v = serde_json::json!({"data": [
            {"id": "omni", "model_type": "vlm", "max_model_len": 65536},
            {"id": "voice", "model_type": "audio_tts"},
            {"id": "plain"},
            {"id": "gpt-4o-mini-tts"},
            {"id": "gpt-4o-mini-transcribe"},
        ]});
        let m = parse_models(&v);
        assert_eq!((m[0].kind, m[0].context), (Kind::Vision, Some(65536)));
        assert_eq!(m[1].kind, Kind::Speech);
        assert_eq!([m[2].kind, m[3].kind, m[4].kind], [Kind::Text, Kind::Speech, Kind::Transcription]);
    }
}
