//! Model providers for OpenAI-compatible local servers. Every role prefers a
//! realtime session, then a streamed response, then a single request.

pub mod calibrate;
pub mod discovery;
pub mod embed;
pub mod endpoint;
pub mod omlx;
pub mod openai;
pub mod realtime;
pub mod review;
pub mod stt;
pub mod tts;

pub use embed::OpenAiEmbedder;
pub use endpoint::{Endpoint, EndpointError};
pub use omlx::OmlxServer;
pub use openai::OpenAiChat;
pub use realtime::OpenAiRealtime;
pub use review::{CascadeReviewer, PolicyReviewer};
pub use stt::OpenAiStt;
pub use tts::{OpenAiTts, ReferenceClip};
