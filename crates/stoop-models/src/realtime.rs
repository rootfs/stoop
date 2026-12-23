//! Realtime sessions over WebSocket, following the OpenAI Realtime protocol
//! as served by local omni-model servers (oMLX `/v1/realtime`).
//!
//! The client streams microphone PCM up with `input_audio_buffer.append`,
//! commits each turn (turn-taking is decided locally by the turn model), and
//! receives the reply's text, audio and tool calls as they are produced.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use futures::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::{self, Message as Ws};
use stoop_core::model::{
    ModelError, ModelResult, Pcm, REALTIME_SAMPLE_RATE, RealtimeCaps, RealtimeCommand, RealtimeConfig, RealtimeEvent,
    RealtimeModel, RealtimeSession, ResponseStatus, ToolCall, Usage,
};

use crate::endpoint::Endpoint;

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

#[derive(Debug, Clone)]
pub struct OpenAiRealtime {
    endpoint: Endpoint,
    model: String,
    /// Covers a cold model load on the first connection.
    pub open_timeout: Duration,
}

impl OpenAiRealtime {
    pub fn new(endpoint: Endpoint, model: impl Into<String>) -> Self {
        Self { endpoint, model: model.into(), open_timeout: Duration::from_secs(120) }
    }
}

fn session_update(cfg: &RealtimeConfig) -> Value {
    let tools: Vec<Value> = cfg
        .tools
        .iter()
        .map(|t| json!({ "type": "function", "name": t.name, "description": t.description, "parameters": t.parameters }))
        .collect();
    let mut s = json!({
        "type": "realtime",
        "tools": tools,
        "tool_choice": "auto",
        "audio": {
            "input": { "format": { "type": "audio/pcm", "rate": REALTIME_SAMPLE_RATE }, "turn_detection": null },
            "output": { "format": { "type": "audio/pcm", "rate": REALTIME_SAMPLE_RATE } },
        },
    });
    // An empty prompt would replace the model's own persona with nothing.
    if !cfg.instructions.trim().is_empty() {
        s["instructions"] = json!(cfg.instructions);
    }
    if let Some(v) = &cfg.voice {
        s["audio"]["output"]["voice"] = json!(v);
    }
    if let Some(m) = cfg.max_output_tokens {
        s["max_output_tokens"] = json!(m);
    }
    json!({ "type": "session.update", "session": s })
}

/// The latest assistant reply, for barge-in truncation.
#[derive(Debug, Default)]
struct ReplyTrack {
    item: Option<String>,
    /// Transcript characters received.
    chars: usize,
    /// Model audio received, in samples.
    samples: usize,
    /// `(transcript chars, audio ms)` at each audio delta. The server sends a
    /// step's text just before the audio that speaks it, so each pair lines
    /// the transcript up with the model's audio timeline.
    sync: Vec<(usize, u32)>,
}

impl ReplyTrack {
    fn audio_ms(&self) -> u32 {
        u32::try_from(self.samples as u64 * 1000 / u64::from(REALTIME_SAMPLE_RATE)).unwrap_or(u32::MAX)
    }

    /// Where the model's audio reaches the end of `heard` characters of
    /// the transcript, interpolated between sync points. Text beyond the
    /// audio received so far keeps the whole reply.
    fn audio_end_for(&self, heard: usize) -> u32 {
        if heard == 0 {
            return 0;
        }
        let Some(i) = self.sync.iter().position(|&(c, _)| c >= heard) else { return u32::MAX };
        let (c1, m1) = self.sync[i];
        let (c0, m0) = if i == 0 { (0, 0) } else { self.sync[i - 1] };
        let span = u64::try_from(c1 - c0).unwrap_or(1).max(1);
        let into = u64::try_from(heard - c0).unwrap_or(0);
        let ms = u64::from(m0) + u64::from(m1 - m0) * into / span;
        u32::try_from(ms).unwrap_or(u32::MAX)
    }
}

/// Encodes one command against the latest reply.
fn encode(cmd: RealtimeCommand, reply: &mut ReplyTrack) -> Option<Value> {
    Some(match cmd {
        RealtimeCommand::Audio(samples) => {
            let bytes: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
            json!({ "type": "input_audio_buffer.append", "audio": B64.encode(bytes) })
        }
        RealtimeCommand::ClearAudio => json!({ "type": "input_audio_buffer.clear" }),
        RealtimeCommand::Commit => json!({ "type": "input_audio_buffer.commit" }),
        RealtimeCommand::Image { mime, data } => json!({
            "type": "conversation.item.create",
            "item": { "type": "message", "role": "user", "content": [
                { "type": "input_image", "image_url": format!("data:{mime};base64,{}", B64.encode(data)) }
            ] }
        }),
        RealtimeCommand::ToolOutput { call_id, output } => json!({
            "type": "conversation.item.create",
            "item": { "type": "function_call_output", "call_id": call_id, "output": output }
        }),
        RealtimeCommand::Respond => {
            // Until the new reply is announced there is nothing to truncate;
            // the old reply's id would be rejected.
            *reply = ReplyTrack::default();
            json!({ "type": "response.create" })
        }
        RealtimeCommand::Cancel => json!({ "type": "response.cancel" }),
        RealtimeCommand::Truncate { audio_end_ms, heard_text } => {
            let audio_end_ms = match heard_text {
                Some(t) => reply.audio_end_for(t.chars().count()),
                None => audio_end_ms,
            };
            json!({
                "type": "conversation.item.truncate", "item_id": reply.item.clone()?, "content_index": 0, "audio_end_ms": audio_end_ms
            })
        }
    })
}

fn pcm16(b64: &str) -> Option<Pcm> {
    let bytes = B64.decode(b64).ok()?;
    let samples = bytes.as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0).collect();
    Some(Pcm { sample_rate: REALTIME_SAMPLE_RATE, samples })
}

fn status(s: &str) -> ResponseStatus {
    match s {
        "completed" => ResponseStatus::Completed,
        "cancelled" => ResponseStatus::Cancelled,
        "incomplete" => ResponseStatus::Incomplete,
        _ => ResponseStatus::Failed,
    }
}

/// Decodes one server event; `reply` tracks the assistant item for truncation.
fn decode(v: &Value, reply: &mut ReplyTrack) -> Option<RealtimeEvent> {
    let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or_default().to_owned();
    Some(match v.get("type")?.as_str()? {
        "input_audio_buffer.committed" => RealtimeEvent::Committed,
        "response.created" => RealtimeEvent::ResponseStarted,
        "response.output_item.added" => {
            let item = v.get("item")?;
            if item.get("type").and_then(Value::as_str) == Some("message") {
                let id = item.get("id").and_then(Value::as_str).map(str::to_owned);
                *reply = ReplyTrack { item: id, ..ReplyTrack::default() };
            }
            return None;
        }
        "response.output_audio_transcript.delta" | "response.output_text.delta" | "response.audio_transcript.delta" => {
            let delta = s("delta");
            reply.chars += delta.chars().count();
            RealtimeEvent::Text(delta)
        }
        "response.output_audio.delta" | "response.audio.delta" => {
            let pcm = pcm16(v.get("delta")?.as_str()?)?;
            reply.samples += pcm.samples.len();
            let at = (reply.chars, reply.audio_ms());
            reply.sync.push(at);
            RealtimeEvent::Audio(pcm)
        }
        "response.function_call_arguments.done" => {
            RealtimeEvent::ToolCall(ToolCall { id: s("call_id"), name: s("name"), arguments: s("arguments") })
        }
        "response.done" => {
            let r = v.get("response")?;
            let usage = r.get("usage").map(|u| Usage {
                prompt_tokens: u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0).try_into().unwrap_or(u32::MAX),
                completion_tokens: u.get("output_tokens").and_then(Value::as_u64).unwrap_or(0).try_into().unwrap_or(u32::MAX),
                ..Default::default()
            });
            RealtimeEvent::ResponseDone { status: status(r.get("status")?.as_str()?), usage }
        }
        "conversation.item.truncated" => RealtimeEvent::Truncated,
        "error" => {
            let e = v.get("error")?;
            let f = |k: &str| e.get(k).and_then(Value::as_str).unwrap_or_default().to_owned();
            RealtimeEvent::Error { code: f("code"), message: f("message") }
        }
        _ => return None,
    })
}

/// Maps a connection-time rejection to an error the ladder understands.
fn rejection(code: &str, message: &str) -> ModelError {
    match code {
        "unsupported_model" | "model_not_found" | "unsupported" | "invalid_value" | "missing_model" => {
            ModelError::Unsupported(format!("{code}: {message}"))
        }
        _ => ModelError::Protocol(format!("{code}: {message}")),
    }
}

fn ws_error(e: tungstenite::Error) -> ModelError {
    match e {
        tungstenite::Error::Http(resp) => ModelError::Http { status: resp.status().as_u16(), body: String::new() },
        tungstenite::Error::Io(e) => ModelError::Unreachable(e.to_string()),
        e => ModelError::Protocol(e.to_string()),
    }
}

#[async_trait]
impl RealtimeModel for OpenAiRealtime {
    fn id(&self) -> &str {
        &self.model
    }

    async fn connect(&self, config: RealtimeConfig) -> ModelResult<RealtimeSession> {
        let mut url = self.endpoint.ws_url("realtime")?;
        url.query_pairs_mut().append_pair("model", &self.model);
        let mut req = url.as_str().into_client_request().map_err(ws_error)?;
        req.headers_mut().insert("Sec-WebSocket-Protocol", HeaderValue::from_static("realtime"));
        if let Some(key) = self.endpoint.api_key() {
            let v = HeaderValue::from_str(&format!("Bearer {key}")).map_err(|e| ModelError::Protocol(e.to_string()))?;
            req.headers_mut().insert("Authorization", v);
        }

        let handshake = async {
            let (mut ws, _) = self.endpoint.connect_ws(req).await.map_err(ws_error)?;
            let created = next_json(&mut ws).await?;
            check(&created, "session.created")?;
            ws.send(Ws::text(session_update(&config).to_string())).await.map_err(ws_error)?;
            let updated = next_json(&mut ws).await?;
            let caps = check(&updated, "session.updated")?;
            Ok::<_, ModelError>((ws, caps))
        };
        let (ws, caps) = tokio::time::timeout(self.open_timeout, handshake).await.map_err(|_| ModelError::Timeout)??;
        let (mut sink, mut stream) = ws.split();
        let (cmd_tx, mut cmd_rx) = mpsc::channel::<RealtimeCommand>(256);
        let (ev_tx, ev_rx) = mpsc::channel::<RealtimeEvent>(256);
        let reply: Arc<Mutex<ReplyTrack>> = Arc::default();

        let reply_w = reply.clone();
        tokio::spawn(async move {
            while let Some(cmd) = cmd_rx.recv().await {
                let Some(v) = encode(cmd, &mut lock(&reply_w)) else { continue };
                if sink.send(Ws::text(v.to_string())).await.is_err() {
                    return;
                }
            }
            let _ = sink.send(Ws::Close(None)).await;
        });
        tokio::spawn(async move {
            while let Some(msg) = stream.next().await {
                let text = match msg {
                    Ok(Ws::Text(t)) => t,
                    Ok(Ws::Close(_)) | Err(_) => break,
                    Ok(_) => continue,
                };
                let Ok(v) = serde_json::from_str::<Value>(&text) else { continue };
                let ev = decode(&v, &mut lock(&reply));
                if let Some(ev) = ev
                    && ev_tx.send(ev).await.is_err()
                {
                    break;
                }
            }
        });
        Ok(RealtimeSession { commands: cmd_tx, events: ev_rx, caps, config })
    }
}

fn lock(m: &Mutex<ReplyTrack>) -> std::sync::MutexGuard<'_, ReplyTrack> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

async fn next_json<S>(ws: &mut S) -> ModelResult<Value>
where
    S: futures::Stream<Item = Result<Ws, tungstenite::Error>> + Unpin,
{
    loop {
        match ws.next().await {
            None => return Err(ModelError::Unreachable("the realtime session closed".into())),
            Some(Err(e)) => return Err(ws_error(e)),
            Some(Ok(Ws::Text(t))) => return serde_json::from_str(&t).map_err(|e| ModelError::Protocol(e.to_string())),
            Some(Ok(_)) => {}
        }
    }
}

/// Reads the capabilities from a session object, or the server's rejection.
fn check(v: &Value, want: &str) -> ModelResult<RealtimeCaps> {
    match v.get("type").and_then(Value::as_str) {
        Some(t) if t == want => {
            let c = &v["session"]["capabilities"];
            Ok(RealtimeCaps {
                input_image: c.get("input_image").and_then(Value::as_bool).unwrap_or(false),
                tools: c.get("tools").and_then(Value::as_bool).unwrap_or(false),
            })
        }
        Some("error") => {
            let e = &v["error"];
            Err(rejection(
                e.get("code").and_then(Value::as_str).unwrap_or_default(),
                e.get("message").and_then(Value::as_str).unwrap_or_default(),
            ))
        }
        other => Err(ModelError::Protocol(format!("expected {want}, got {other:?}"))),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use super::*;

    fn truncate(ms: u32, heard: Option<&str>) -> RealtimeCommand {
        RealtimeCommand::Truncate { audio_end_ms: ms, heard_text: heard.map(Into::into) }
    }

    #[test]
    fn commands_encode_to_realtime_events() {
        let mut r = ReplyTrack::default();
        let a = encode(RealtimeCommand::Audio(Arc::from(vec![1i16, -1])), &mut r).unwrap();
        assert_eq!(a["type"], "input_audio_buffer.append");
        assert_eq!(B64.decode(a["audio"].as_str().unwrap()).unwrap(), [1, 0, 0xff, 0xff]);
        let t = encode(RealtimeCommand::ToolOutput { call_id: "c".into(), output: "ok".into() }, &mut r).unwrap();
        assert_eq!(t["item"]["type"], "function_call_output");
        assert!(encode(truncate(5, None), &mut r).is_none(), "nothing to truncate yet");
        r.item = Some("i".into());
        assert_eq!(encode(truncate(5, None), &mut r).unwrap()["item_id"], "i");
    }

    #[test]
    fn a_new_response_forgets_the_previous_reply() {
        let mut r = ReplyTrack { item: Some("old".into()), ..ReplyTrack::default() };
        encode(RealtimeCommand::Respond, &mut r).unwrap();
        assert!(encode(truncate(5, None), &mut r).is_none(), "the server only truncates its latest reply");
    }

    #[test]
    fn empty_instructions_keep_the_model_persona() {
        assert!(session_update(&RealtimeConfig::default())["session"].get("instructions").is_none());
        let cfg = RealtimeConfig { instructions: "Be brief.".into(), ..RealtimeConfig::default() };
        assert_eq!(session_update(&cfg)["session"]["instructions"], "Be brief.");
    }

    /// 0.5 s of model audio per delta, 10 transcript characters ahead of each.
    fn spoken_reply() -> ReplyTrack {
        let mut r = ReplyTrack::default();
        let added = json!({"type": "response.output_item.added", "item": {"id": "item_1", "type": "message"}});
        decode(&added, &mut r);
        let half_second = B64.encode(vec![0u8; REALTIME_SAMPLE_RATE as usize]);
        for _ in 0..2 {
            decode(&json!({"type": "response.output_audio_transcript.delta", "delta": "Hello, wor"}), &mut r);
            decode(&json!({"type": "response.output_audio.delta", "delta": half_second}), &mut r);
        }
        decode(&json!({"type": "response.output_audio_transcript.delta", "delta": "ld again"}), &mut r);
        r
    }

    #[test]
    fn heard_text_maps_onto_the_model_audio() {
        let mut r = spoken_reply();
        assert_eq!(r.sync, [(10, 500), (20, 1000)]);
        let ms = |r: &mut ReplyTrack, heard: &str| encode(truncate(7, Some(heard)), r).unwrap()["audio_end_ms"].as_u64().unwrap();
        assert_eq!(ms(&mut r, ""), 0, "nothing heard drops the reply");
        assert_eq!(ms(&mut r, "Hello"), 250);
        assert_eq!(ms(&mut r, "Hello, wor"), 500);
        assert_eq!(ms(&mut r, "Hello, worHello"), 750);
        assert_eq!(ms(&mut r, "Hello, worHello, wo"), 950);
        assert_eq!(ms(&mut r, "Hello, worHello, world"), u64::from(u32::MAX), "text past the audio keeps everything");
        assert_eq!(encode(truncate(7, None), &mut r).unwrap()["audio_end_ms"], 7, "played model audio is used as is");
    }

    #[test]
    fn heard_text_counts_characters_not_bytes() {
        let mut r = ReplyTrack::default();
        decode(&json!({"type": "response.output_audio_transcript.delta", "delta": "巴黎是法国"}), &mut r);
        decode(&json!({"type": "response.output_audio.delta", "delta": B64.encode(vec![0u8; 48_000])}), &mut r);
        assert_eq!(r.audio_end_for("巴黎".chars().count()), 400);
    }

    #[test]
    fn server_events_decode_and_track_the_reply_item() {
        let mut reply = ReplyTrack::default();
        let added = json!({"type": "response.output_item.added", "item": {"id": "item_1", "type": "message"}});
        assert!(decode(&added, &mut reply).is_none());
        assert_eq!(reply.item.as_deref(), Some("item_1"));
        let call_item = json!({"type": "response.output_item.added", "item": {"id": "item_2", "type": "function_call"}});
        decode(&call_item, &mut reply);
        assert_eq!(reply.item.as_deref(), Some("item_1"), "only the spoken message can be truncated");
        let call = json!({"type": "response.function_call_arguments.done", "call_id": "c1", "name": "click", "arguments": "{}"});
        assert!(matches!(decode(&call, &mut reply), Some(RealtimeEvent::ToolCall(c)) if c.id == "c1"));
        let done = json!({"type": "response.done", "response": {"status": "cancelled", "usage": {"input_tokens": 3}}});
        assert!(matches!(decode(&done, &mut reply), Some(RealtimeEvent::ResponseDone { status: ResponseStatus::Cancelled, .. })));
        let audio = json!({"type": "response.output_audio.delta", "delta": B64.encode([0u8, 0x40])});
        assert!(matches!(decode(&audio, &mut reply), Some(RealtimeEvent::Audio(p)) if p.samples == [0.5]));
    }

    #[test]
    fn unsupported_models_fall_through_to_http() {
        let e = check(&json!({"type": "error", "error": {"code": "unsupported_model", "message": "no"}}), "session.created");
        assert!(e.unwrap_err().falls_through());
    }
}
