//! Model roles as traits (design §6.1). Providers live in `stoop-models`;
//! the core only sees these interfaces.

use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Clone, thiserror::Error)]
pub enum ModelError {
    #[error("model server unreachable: {0}")]
    Unreachable(String),
    #[error("model server returned {status}: {body}")]
    Http { status: u16, body: String },
    #[error("malformed model output: {0}")]
    Protocol(String),
    /// The server could not parse a tool call the model wrote. The model
    /// may write a valid one if asked again.
    #[error("malformed tool call: {0}")]
    BadToolCall(String),
    #[error("cancelled")]
    Cancelled,
    #[error("timed out")]
    Timeout,
    /// This transport cannot carry the request; the caller should try the
    /// next one on the ladder. Never used for refusals or safety outcomes.
    #[error("not supported by this transport: {0}")]
    Unsupported(String),
}

impl ModelError {
    /// Whether a lower transport could still serve the request. Cancellation
    /// and timeouts are final: retrying them would only add latency.
    pub fn falls_through(&self) -> bool {
        match self {
            ModelError::Unsupported(_) | ModelError::Unreachable(_) => true,
            // 404/405/501: the route or method is missing; 400/422: the
            // server rejected a field such as `stream`.
            ModelError::Http { status, .. } => matches!(status, 400 | 404 | 405 | 415 | 422 | 501),
            ModelError::Protocol(_) | ModelError::BadToolCall(_) | ModelError::Cancelled | ModelError::Timeout => false,
        }
    }
}

/// How an interaction reaches a model, in order of preference. Every role is
/// tried on a persistent bidirectional session first, then on a streamed
/// HTTP response, and only then as a single request/response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    Realtime,
    Stream,
    Request,
}

pub type ModelResult<T> = Result<T, ModelError>;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Part {
    Text { text: String },
    /// Encoded image held in memory.
    Image { mime: String, #[serde(skip)] data: Arc<[u8]> },
    /// WAV audio held in memory.
    Audio { #[serde(skip)] wav: Arc<[u8]> },
}

impl std::fmt::Debug for Part {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Part::Text { text } => f.debug_tuple("Text").field(text).finish(),
            Part::Image { mime, data } => write!(f, "Image({mime}, {} bytes)", data.len()),
            Part::Audio { wav } => write!(f, "Audio({} bytes)", wav.len()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Raw JSON arguments as produced by the model.
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub parts: Vec<Part>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self { role, parts: vec![Part::Text { text: text.into() }], tool_calls: Vec::new(), tool_call_id: None }
    }
    pub fn tool_result(call_id: &str, text: impl Into<String>) -> Self {
        Self { tool_call_id: Some(call_id.to_owned()), ..Self::text(Role::Tool, text) }
    }
    pub fn assistant(text: String, tool_calls: Vec<ToolCall>) -> Self {
        let parts = if text.is_empty() { Vec::new() } else { vec![Part::Text { text }] };
        Self { role: Role::Assistant, parts, tool_calls, tool_call_id: None }
    }
    pub fn text_content(&self) -> String {
        self.parts
            .iter()
            .filter_map(|p| match p {
                Part::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema of the arguments object.
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Default)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    /// Constrain output to this JSON Schema when the server supports it.
    pub json_schema: Option<serde_json::Value>,
    pub reasoning_effort: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Time the server spent loading the model for this request; non-zero
    /// means it was not resident (a calibration signal).
    pub model_load_ms: Option<f64>,
    pub time_to_first_token_ms: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChatDelta {
    Text(String),
    /// A complete tool call (argument fragments are assembled by the provider).
    ToolCall(ToolCall),
    Usage(Usage),
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelCaps {
    pub vision: bool,
    pub audio_in: bool,
    pub tools: bool,
    pub json_schema: bool,
    pub logprobs: bool,
    pub realtime: bool,
}

pub type DeltaStream = BoxStream<'static, ModelResult<ChatDelta>>;

#[async_trait]
pub trait ChatModel: Send + Sync {
    fn id(&self) -> &str;
    fn caps(&self) -> ModelCaps;
    async fn stream(&self, req: ChatRequest, cancel: CancellationToken) -> ModelResult<DeltaStream>;
}

/// No model, for what is made with one and does not use it.
#[derive(Debug, Clone, Copy)]
pub struct NoModel;

#[async_trait]
impl ChatModel for NoModel {
    fn id(&self) -> &str {
        "none"
    }
    fn caps(&self) -> ModelCaps {
        ModelCaps::default()
    }
    async fn stream(&self, _: ChatRequest, _: CancellationToken) -> ModelResult<DeltaStream> {
        Err(ModelError::Protocol("there is no model here".into()))
    }
}

/// Collects a whole reply: text and tool calls.
pub async fn complete(
    model: &dyn ChatModel,
    req: ChatRequest,
    cancel: CancellationToken,
) -> ModelResult<(String, Vec<ToolCall>, Option<Usage>)> {
    use futures::StreamExt;
    let mut s = model.stream(req, cancel.clone()).await?;
    let (mut text, mut calls, mut usage) = (String::new(), Vec::new(), None);
    loop {
        tokio::select! {
            () = cancel.cancelled() => return Err(ModelError::Cancelled),
            d = s.next() => match d {
                None => break,
                Some(Err(e)) => return Err(e),
                Some(Ok(ChatDelta::Text(t))) => text.push_str(&t),
                Some(Ok(ChatDelta::ToolCall(c))) => calls.push(c),
                Some(Ok(ChatDelta::Usage(u))) => usage = Some(u),
            }
        }
    }
    Ok((text, calls, usage))
}

/// Mono f32 PCM.
#[derive(Debug, Clone)]
pub struct Pcm {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Voice {
    /// Model serving this voice.
    pub model: String,
    /// Provider voice name or reference-clip id.
    pub voice: Option<String>,
    /// BCP-47 language the voice speaks.
    pub language: String,
    /// Whether paralinguistic tags such as `[laugh]` are rendered.
    pub expressive_tags: bool,
    /// How it speaks, in plain words. Empty for as it is.
    #[serde(default)]
    pub style: String,
    /// What is different this time, such as "gently". Empty for nothing.
    #[serde(default)]
    pub tone: String,
}

#[async_trait]
pub trait TextToSpeech: Send + Sync {
    /// Streams speech for one speakable unit (a sentence).
    async fn speak(&self, text: &str, voice: &Voice, cancel: CancellationToken)
    -> ModelResult<BoxStream<'static, ModelResult<Pcm>>>;
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Transcript {
    pub text: String,
    pub language: Option<String>,
    pub is_final: bool,
}

/// Audio pushed to a streaming recogniser: 16 kHz mono f32 frames. The
/// stream ending marks the end of the utterance.
pub type AudioStream = BoxStream<'static, Vec<f32>>;

#[async_trait]
pub trait SpeechToText: Send + Sync {
    /// Transcribes audio while it is being spoken: partial transcripts arrive
    /// as the recogniser commits text, and the last item has `is_final`.
    async fn stream(&self, audio: AudioStream, cancel: CancellationToken)
    -> ModelResult<BoxStream<'static, ModelResult<Transcript>>>;

    /// The transport the last `stream` call used (for calibration).
    fn transport(&self) -> Transport;
}

/// Turns speech that is all there into words.
#[async_trait]
pub trait Transcribe: Send + Sync {
    /// `samples` are 16 kHz mono. What was said `before` tells apart words
    /// that sound alike.
    async fn transcribe(&self, samples: &[f32], before: &str) -> ModelResult<String>;

    /// The same, and which of the words are doubtful, if it can tell.
    async fn hear(&self, samples: &[f32], before: &str) -> ModelResult<Words> {
        Ok(Words { text: self.transcribe(samples, before).await?, doubtful: Vec::new() })
    }

    /// Nothing will be said for a while: memory can be given back.
    fn rest(&self) {}

    /// Something will be said soon.
    fn wake(&self) {}
}

/// What was heard.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Words {
    pub text: String,
    /// Names and numbers in it that may well be others.
    pub doubtful: Vec<String>,
}

/// Sample rate of the realtime voice protocol.
pub const REALTIME_SAMPLE_RATE: u32 = 24_000;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RealtimeConfig {
    pub instructions: String,
    pub tools: Vec<ToolSpec>,
    /// The model's own voice, when its audio is played.
    pub voice: Option<String>,
    pub max_output_tokens: Option<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealtimeCaps {
    pub input_image: bool,
    pub tools: bool,
}

/// Client-to-model events of a realtime session.
#[derive(Clone)]
pub enum RealtimeCommand {
    /// Microphone audio, mono PCM16 at [`REALTIME_SAMPLE_RATE`].
    Audio(Arc<[i16]>),
    ClearAudio,
    /// Ends the user's spoken turn.
    Commit,
    /// An encoded image for the next reply (a screenshot).
    Image { mime: String, data: Arc<[u8]> },
    ToolOutput { call_id: String, output: String },
    /// Asks for a reply to everything committed so far.
    Respond,
    /// Barge-in: stops the reply being generated.
    Cancel,
    /// Barge-in: keeps only the part of the last reply the user heard.
    /// `audio_end_ms` counts the model's own audio that was played. When the
    /// reply was spoken by a separate TTS instead, `heard_text` is the prefix
    /// of the reply text that was spoken; the session maps it onto the
    /// model's audio and `audio_end_ms` is ignored.
    Truncate { audio_end_ms: u32, heard_text: Option<String> },
}

impl std::fmt::Debug for RealtimeCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RealtimeCommand::Audio(a) => write!(f, "Audio({} samples)", a.len()),
            RealtimeCommand::Image { mime, data } => write!(f, "Image({mime}, {} bytes)", data.len()),
            RealtimeCommand::ToolOutput { call_id, output } => write!(f, "ToolOutput({call_id}, {} chars)", output.len()),
            RealtimeCommand::ClearAudio => f.write_str("ClearAudio"),
            RealtimeCommand::Commit => f.write_str("Commit"),
            RealtimeCommand::Respond => f.write_str("Respond"),
            RealtimeCommand::Cancel => f.write_str("Cancel"),
            RealtimeCommand::Truncate { audio_end_ms, heard_text: None } => write!(f, "Truncate({audio_end_ms} ms)"),
            RealtimeCommand::Truncate { heard_text: Some(t), .. } => write!(f, "Truncate({} chars heard)", t.chars().count()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResponseStatus {
    Completed,
    Cancelled,
    Incomplete,
    Failed,
}

/// Model-to-client events of a realtime session.
#[derive(Debug, Clone)]
pub enum RealtimeEvent {
    Committed,
    ResponseStarted,
    /// Text of the reply as the model writes it.
    Text(String),
    /// The model's own speech for the reply.
    Audio(Pcm),
    ToolCall(ToolCall),
    ResponseDone { status: ResponseStatus, usage: Option<Usage> },
    Truncated,
    /// A recoverable protocol error reported by the server.
    Error { code: String, message: String },
}

/// An open realtime session. Commands and events are independent channels so
/// audio can be streamed up while a reply streams down (full duplex). Dropping
/// the command sender closes the session.
pub struct RealtimeSession {
    pub commands: tokio::sync::mpsc::Sender<RealtimeCommand>,
    pub events: tokio::sync::mpsc::Receiver<RealtimeEvent>,
    pub caps: RealtimeCaps,
    pub config: RealtimeConfig,
}

impl std::fmt::Debug for RealtimeSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeSession").field("caps", &self.caps).finish_non_exhaustive()
    }
}

#[async_trait]
pub trait RealtimeModel: Send + Sync {
    fn id(&self) -> &str;
    async fn connect(&self, config: RealtimeConfig) -> ModelResult<RealtimeSession>;
}

/// Model-driven end-of-turn detection.
pub trait TurnDetector: Send + Sync {
    /// Probability that the speaker has finished, given the most recent audio
    /// (16 kHz mono, up to eight seconds).
    fn end_probability(&self, window: &[f32]) -> ModelResult<f32>;
}
