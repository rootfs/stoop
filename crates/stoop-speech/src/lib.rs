//! Full-duplex, interruptible voice for Stoop (design §5).
//!
//! - [`vad`]: streaming voice activity detection (`earshot`) on 16 kHz
//!   echo-cancelled audio; it gates compute and proposes barge-in candidates.
//! - [`smart_turn`]: the Smart Turn v3 end-of-turn model through `ort`,
//!   with its Whisper log-mel front end in [`features`] and pinned model
//!   downloads in [`download`].
//! - [`turn`]: [`TurnManager`], a pure state machine that turns VAD frames,
//!   end-of-turn probabilities, playback progress and transcripts into
//!   actions: respond, barge in (flush, cancel, truncate to what was heard),
//!   or let a backchannel pass.
//! - [`judge`]: the model that decides whether speech over the assistant asks
//!   it to stop.
//! - [`speaker`]: tells one person's voice from another's.
//! - [`voice`]: sentence segmentation and per-script voice routing for
//!   streamed TTS.
//! - [`driver`]: [`VoiceLoop`], gluing capture, VAD, the turn model and the
//!   turn manager to a realtime session. Audio stays in memory throughout.

pub mod download;
pub mod driver;
pub mod features;
pub mod judge;
pub mod resample;
#[cfg(feature = "smart-turn")]
pub mod smart_turn;
#[cfg(feature = "smart-turn")]
pub mod speaker;
pub mod turn;
pub mod vad;
pub mod voice;

pub use driver::{Cut, SpeechOutput, Strangers, VoiceControl, VoiceEvent, VoiceLoop, VoiceLoopConfig};
pub use judge::{ChatJudge, Interruption, InterruptionJudge, JudgeContext};
#[cfg(feature = "smart-turn")]
pub use smart_turn::{Accelerator, SmartTurn, SmartTurnOptions};
pub use turn::{TurnAction, TurnConfig, TurnEvent, TurnManager, Whose};
pub use vad::{SpeechClassifier, Vad, VadConfig, VadFrame};
pub use voice::{Script, SentenceSplitter, VoiceRouter, dominant_script};

use std::path::Path;

#[derive(Debug, thiserror::Error)]
pub enum SpeechError {
    #[error("{path}: {source}")]
    Io {
        path: String,
        source: std::io::Error,
    },
    #[error("download failed: {0}")]
    Download(String),
    #[error("{file} has SHA-256 {actual}, expected {expected}")]
    Checksum {
        file: String,
        expected: String,
        actual: String,
    },
    #[error("model error: {0}")]
    Model(String),
    #[error("audio device: {0}")]
    Audio(#[from] stoop_platform::PlatformError),
    #[error(transparent)]
    Resample(#[from] resample::ResampleError),
    #[error("realtime session: {0}")]
    Session(String),
}

impl SpeechError {
    pub(crate) fn io(path: &Path, source: std::io::Error) -> Self {
        Self::Io {
            path: path.display().to_string(),
            source,
        }
    }
}
