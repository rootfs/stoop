//! OpenAI-compatible chat over HTTP + SSE (MLX servers, llama.cpp, LM Studio,
//! vLLM, Ollama's `/v1`).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use eventsource_stream::Eventsource;
use futures::StreamExt;
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use stoop_core::model::{
    ChatDelta, ChatModel, ChatRequest, DeltaStream, Message, ModelCaps, ModelError, ModelResult, Part, Role, ToolCall,
    Transport, Usage,
};

use crate::endpoint::Endpoint;

#[derive(Debug, Clone)]
pub struct OpenAiChat {
    endpoint: Endpoint,
    model: String,
    caps: ModelCaps,
    /// Cleared once the server has refused a streamed request; later
    /// requests then go out whole.
    streams: Arc<AtomicBool>,
}

impl OpenAiChat {
    pub fn new(endpoint: Endpoint, model: impl Into<String>, caps: ModelCaps) -> Self {
        Self { endpoint, model: model.into(), caps, streams: Arc::new(AtomicBool::new(true)) }
    }

    /// The transport the next request will use.
    pub fn transport(&self) -> Transport {
        if self.streams.load(Ordering::Relaxed) { Transport::Stream } else { Transport::Request }
    }

    pub fn body(&self, req: &ChatRequest, stream: bool) -> Value {
        let mut b = json!({
            "model": self.model,
            "messages": req.messages.iter().map(encode_message).collect::<Vec<_>>(),
            "stream": stream,
        });
        if stream {
            b["stream_options"] = json!({ "include_usage": true });
        }
        if !req.tools.is_empty() {
            b["tools"] = req
                .tools
                .iter()
                .map(|t| json!({ "type": "function", "function": { "name": t.name, "description": t.description, "parameters": t.parameters } }))
                .collect();
        }
        if let Some(t) = req.temperature {
            b["temperature"] = json!(t);
        }
        if let Some(m) = req.max_tokens {
            b["max_tokens"] = json!(m);
        }
        if let Some(e) = &req.reasoning_effort {
            b["reasoning_effort"] = json!(e);
        }
        if let Some(schema) = &req.json_schema {
            b["response_format"] = json!({ "type": "json_schema", "json_schema": { "name": "output", "schema": schema, "strict": true } });
        }
        b
    }
}

fn encode_message(m: &Message) -> Value {
    let role = match m.role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    };
    let simple = m.parts.iter().all(|p| matches!(p, Part::Text { .. }));
    let content = if simple {
        json!(m.text_content())
    } else {
        Value::Array(
            m.parts
                .iter()
                .map(|p| match p {
                    Part::Text { text } => json!({ "type": "text", "text": text }),
                    Part::Image { mime, data } => json!({
                        "type": "image_url",
                        "image_url": { "url": format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(data)) }
                    }),
                    Part::Audio { wav } => json!({
                        "type": "input_audio",
                        "input_audio": { "data": base64::engine::general_purpose::STANDARD.encode(wav), "format": "wav" }
                    }),
                })
                .collect(),
        )
    };
    let mut v = json!({ "role": role, "content": content });
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = m
            .tool_calls
            .iter()
            .map(|c| json!({ "id": c.id, "type": "function", "function": { "name": c.name, "arguments": c.arguments } }))
            .collect();
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = json!(id);
    }
    v
}

#[derive(Debug, Deserialize)]
struct Chunk {
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<RawUsage>,
    error: Option<ApiError>,
}

/// An error sent mid-stream in place of a delta.
#[derive(Debug, Deserialize)]
struct ApiError {
    #[serde(default)]
    message: String,
    #[serde(default)]
    code: Option<String>,
}

impl From<ApiError> for ModelError {
    fn from(e: ApiError) -> Self {
        match e.code.as_deref() {
            Some("invalid_tool_call" | "incomplete_tool_call") => ModelError::BadToolCall(e.message),
            _ => ModelError::Protocol(e.message),
        }
    }
}

#[derive(Debug, Deserialize)]
struct Choice {
    #[serde(default)]
    delta: Delta,
    finish_reason: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Completion {
    #[serde(default)]
    choices: Vec<WholeChoice>,
    usage: Option<RawUsage>,
}

#[derive(Debug, Deserialize)]
struct WholeChoice {
    message: Delta,
}

#[derive(Debug, Default, Deserialize)]
struct Delta {
    content: Option<String>,
    #[serde(default)]
    tool_calls: Vec<ToolDelta>,
}

#[derive(Debug, Deserialize)]
struct ToolDelta {
    #[serde(default)]
    index: usize,
    id: Option<String>,
    function: Option<FnDelta>,
}

#[derive(Debug, Deserialize)]
struct FnDelta {
    name: Option<String>,
    arguments: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawUsage {
    #[serde(default)]
    prompt_tokens: u32,
    #[serde(default)]
    completion_tokens: u32,
    /// Seconds (oMLX extension).
    model_load_duration: Option<f64>,
    /// Seconds (oMLX extension).
    time_to_first_token: Option<f64>,
}

#[derive(Default)]
struct Assembler {
    calls: BTreeMap<usize, (String, String, String)>,
}

impl Assembler {
    /// Calls before index `i` are complete once a later call has started.
    fn complete_before(&mut self, i: usize) -> Vec<ToolCall> {
        let rest = self.calls.split_off(&i);
        std::mem::replace(&mut self.calls, rest).into_iter().filter_map(finish_one).collect()
    }

    fn push(&mut self, d: ToolDelta) {
        let e = self.calls.entry(d.index).or_default();
        if let Some(id) = d.id {
            e.0 = id;
        }
        if let Some(f) = d.function {
            if let Some(n) = f.name {
                e.1.push_str(&n);
            }
            if let Some(a) = f.arguments {
                e.2.push_str(&a);
            }
        }
    }
    fn finish(&mut self) -> Vec<ToolCall> {
        std::mem::take(&mut self.calls).into_iter().filter_map(finish_one).collect()
    }
}

fn finish_one((i, (id, name, arguments)): (usize, (String, String, String))) -> Option<ToolCall> {
    (!name.is_empty()).then(|| ToolCall { id: if id.is_empty() { format!("call_{i}") } else { id }, name, arguments })
}

fn usage(u: RawUsage) -> Usage {
    Usage {
        prompt_tokens: u.prompt_tokens,
        completion_tokens: u.completion_tokens,
        model_load_ms: u.model_load_duration.map(|s| s * 1000.0),
        time_to_first_token_ms: u.time_to_first_token.map(|s| s * 1000.0),
    }
}

/// A whole (non-streamed) completion as deltas.
fn whole(c: Completion) -> Vec<ModelResult<ChatDelta>> {
    let mut out = Vec::new();
    let mut asm = Assembler::default();
    for ch in c.choices {
        if let Some(t) = ch.message.content.filter(|t| !t.is_empty()) {
            out.push(Ok(ChatDelta::Text(t)));
        }
        for (i, mut d) in ch.message.tool_calls.into_iter().enumerate() {
            d.index = i;
            asm.push(d);
        }
    }
    out.extend(asm.finish().into_iter().map(|c| Ok(ChatDelta::ToolCall(c))));
    out.extend(c.usage.map(|u| Ok(ChatDelta::Usage(usage(u)))));
    out
}

#[async_trait]
impl ChatModel for OpenAiChat {
    fn id(&self) -> &str {
        &self.model
    }

    fn caps(&self) -> ModelCaps {
        self.caps
    }

    async fn stream(&self, req: ChatRequest, cancel: CancellationToken) -> ModelResult<DeltaStream> {
        let post = |stream: bool| {
            let body = self.body(&req, stream);
            let cancel = cancel.clone();
            let endpoint = self.endpoint.clone();
            async move {
                tokio::select! {
                    () = cancel.cancelled() => Err(ModelError::Cancelled),
                    r = endpoint.post("chat/completions", &body, Duration::from_secs(600)) => r,
                }
            }
        };
        let resp = if self.streams.load(Ordering::Relaxed) {
            match post(true).await {
                Err(ModelError::Http { status: 400 | 415 | 422, .. }) => {
                    // The server refused to stream: fall back to one response.
                    let r = post(false).await?;
                    self.streams.store(false, Ordering::Relaxed);
                    tracing::info!(model = %self.model, "server does not stream; using single responses");
                    r
                }
                r => r?,
            }
        } else {
            post(false).await?
        };
        let is_sse = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("text/event-stream"));
        if !is_sse {
            let c: Completion = tokio::select! {
                () = cancel.cancelled() => return Err(ModelError::Cancelled),
                r = resp.json() => r.map_err(|e| ModelError::Protocol(e.to_string()))?,
            };
            return Ok(Box::pin(futures::stream::iter(whole(c))));
        }
        let mut events = resp.bytes_stream().eventsource();
        let out = async_stream(move |tx| async move {
            let mut asm = Assembler::default();
            loop {
                let ev = tokio::select! {
                    () = cancel.cancelled() => { let _ = tx.send(Err(ModelError::Cancelled)).await; return; }
                    ev = events.next() => ev,
                };
                let Some(ev) = ev else { break };
                let ev = match ev {
                    Ok(ev) => ev,
                    Err(e) => {
                        let _ = tx.send(Err(ModelError::Protocol(e.to_string()))).await;
                        return;
                    }
                };
                if ev.data.trim() == "[DONE]" {
                    break;
                }
                let chunk: Chunk = match serde_json::from_str(&ev.data) {
                    Ok(c) => c,
                    Err(e) => {
                        tracing::debug!(error = %e, "skipping unparsable chunk");
                        continue;
                    }
                };
                if let Some(e) = chunk.error {
                    let _ = tx.send(Err(e.into())).await;
                    return;
                }
                let mut ready = Vec::new();
                for c in chunk.choices {
                    if let Some(t) = c.delta.content.filter(|t| !t.is_empty())
                        && tx.send(Ok(ChatDelta::Text(t))).await.is_err()
                    {
                        return;
                    }
                    for d in c.delta.tool_calls {
                        ready.extend(asm.complete_before(d.index));
                        asm.push(d);
                    }
                    if c.finish_reason.is_some() {
                        ready.extend(asm.finish());
                    }
                }
                for call in ready {
                    if tx.send(Ok(ChatDelta::ToolCall(call))).await.is_err() {
                        return;
                    }
                }
                if let Some(u) = chunk.usage {
                    let _ = tx.send(Ok(ChatDelta::Usage(usage(u)))).await;
                }
            }
            for call in asm.finish() {
                if tx.send(Ok(ChatDelta::ToolCall(call))).await.is_err() {
                    return;
                }
            }
        });
        Ok(out)
    }
}

/// A stream fed by a spawned task through a bounded channel.
pub(crate) fn async_stream<T, F, Fut>(f: F) -> futures::stream::BoxStream<'static, T>
where
    T: Send + 'static,
    F: FnOnce(tokio::sync::mpsc::Sender<T>) -> Fut,
    Fut: std::future::Future<Output = ()> + Send + 'static,
{
    let (tx, rx) = tokio::sync::mpsc::channel(64);
    tokio::spawn(f(tx));
    Box::pin(tokio_stream_from(rx))
}

fn tokio_stream_from<T: Send + 'static>(mut rx: tokio::sync::mpsc::Receiver<T>) -> impl futures::Stream<Item = T> {
    futures::stream::poll_fn(move |cx| rx.poll_recv(cx))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[test]
    fn tool_call_fragments_are_assembled_in_order() {
        let mut a = Assembler::default();
        let d = |i, id: Option<&str>, n: Option<&str>, args: &str| ToolDelta {
            index: i,
            id: id.map(Into::into),
            function: Some(FnDelta { name: n.map(Into::into), arguments: Some(args.into()) }),
        };
        a.push(d(1, Some("b"), Some("press"), "{\"keys\":"));
        a.push(d(0, Some("a"), Some("click"), "{\"target\""));
        a.push(d(0, None, None, ":\"e1\"}"));
        a.push(d(1, None, None, "[\"return\"]}"));
        let calls = a.finish();
        assert_eq!(calls[0], ToolCall { id: "a".into(), name: "click".into(), arguments: "{\"target\":\"e1\"}".into() });
        assert_eq!(calls[1].arguments, "{\"keys\":[\"return\"]}");
    }

    #[test]
    fn a_call_is_released_as_soon_as_the_next_one_starts() {
        let mut a = Assembler::default();
        let d = |i, n: Option<&str>, args: &str| ToolDelta {
            index: i,
            id: None,
            function: Some(FnDelta { name: n.map(Into::into), arguments: Some(args.into()) }),
        };
        a.push(d(0, Some("click"), "{}"));
        assert!(a.complete_before(0).is_empty(), "the call may still grow");
        let first = a.complete_before(1);
        assert_eq!(first.len(), 1);
        a.push(d(1, Some("press"), "{}"));
        assert_eq!(a.finish()[0].name, "press");
    }

    #[test]
    fn a_tool_call_error_in_the_stream_is_reported_as_one() {
        let chunk = |code: &str| -> ModelError {
            let c: Chunk = serde_json::from_value(serde_json::json!({
                "error": {"message": "Model output contains an unrecoverable tool call", "code": code}
            }))
            .expect("chunk");
            c.error.expect("error").into()
        };
        assert!(matches!(chunk("invalid_tool_call"), ModelError::BadToolCall(_)));
        assert!(matches!(chunk("incomplete_tool_call"), ModelError::BadToolCall(_)));
        assert!(matches!(chunk("server_error"), ModelError::Protocol(_)));
    }

    #[test]
    fn a_whole_completion_becomes_the_same_deltas() {
        let c: Completion = serde_json::from_value(serde_json::json!({
            "choices": [{"message": {"content": "Sure.", "tool_calls": [
                {"id": "t1", "type": "function", "function": {"name": "done", "arguments": "{}"}}
            ]}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2}
        }))
        .expect("completion");
        let d: Vec<ChatDelta> = whole(c).into_iter().map(|x| x.expect("delta")).collect();
        assert_eq!(d[0], ChatDelta::Text("Sure.".into()));
        assert!(matches!(&d[1], ChatDelta::ToolCall(c) if c.id == "t1" && c.name == "done"));
        assert!(matches!(&d[2], ChatDelta::Usage(u) if u.prompt_tokens == 5));
    }

    #[test]
    fn messages_encode_images_tool_calls_and_results() {
        let m = Message {
            role: Role::User,
            parts: vec![Part::Image { mime: "image/png".into(), data: Arc::from(vec![0u8, 1]) }, Part::Text { text: "hi".into() }],
            tool_calls: vec![],
            tool_call_id: None,
        };
        let v = encode_message(&m);
        assert_eq!(v["content"][0]["image_url"]["url"], "data:image/png;base64,AAE=");
        let a = encode_message(&Message::assistant(String::new(), vec![ToolCall { id: "x".into(), name: "done".into(), arguments: "{}".into() }]));
        assert_eq!(a["tool_calls"][0]["function"]["name"], "done");
        assert_eq!(encode_message(&Message::tool_result("x", "ok"))["tool_call_id"], "x");
    }
}
