//! Memory across turns and sessions.
//!
//! - [`Conversation`]: the working context of one session. Turns are
//!   appended; older turns are folded into a running summary when the
//!   prompt approaches the model's window, so the prompt prefix stays stable
//!   (and cached by the server) between compactions.
//! - [`MemoryStore`]: facts about the user and summaries of past sessions,
//!   searched by the `recall` tool and summarised into a profile at session
//!   start.
//! - [`update_facts`]: keeps the facts current from the user's own words
//!   only, so nothing shown on screen can write to memory.
//! - [`Session`]: ties these together over one conversation.

mod context;
mod extract;
mod session;
mod store;

pub use context::{ContextBudget, Conversation, estimate_tokens};
pub use session::{Session, SessionConfig};
pub use extract::{FactChange, looks_secret, update_facts};
pub use store::{Embedder, Memory, MemoryError, MemoryKind, MemoryResult, MemoryStore, profile_block, recall_text};
