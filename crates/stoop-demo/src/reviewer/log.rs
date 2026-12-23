//! Evidence log: every decision with exactly what was seen and heard when it
//! was made, so each critique can be traced to real content.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::Serialize;

use super::{Decision, Heard, Screenshot};

#[derive(Debug, Clone, Serialize)]
pub struct ObservedScreen {
    pub id: String,
    pub at_ms: u64,
    pub window: String,
    pub sha256: String,
    pub text: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ObservedHeard {
    pub id: String,
    pub at_ms: u64,
    pub text: String,
    pub cut_off: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "entry", rename_all = "snake_case")]
pub enum LogEntry {
    Opening { at_ms: u64, said: String, model_output: String, notes: Vec<String> },
    Decision {
        at_ms: u64,
        heard: Vec<ObservedHeard>,
        screens: Vec<ObservedScreen>,
        model_output: String,
        decision: Decision,
    },
}

impl LogEntry {
    pub(crate) fn opening(at_ms: u64, said: &str, model_output: &str, notes: Vec<String>) -> Self {
        Self::Opening { at_ms, said: said.to_owned(), model_output: model_output.to_owned(), notes }
    }

    pub(crate) fn decision(
        at_ms: u64,
        heard: Vec<(String, Heard)>,
        screens: Vec<ObservedScreen>,
        model_output: String,
        decision: &Decision,
    ) -> Self {
        let heard = heard
            .into_iter()
            .map(|(id, h)| ObservedHeard { id, at_ms: super::ms(h.at), text: h.text, cut_off: h.cut_off })
            .collect();
        Self::Decision { at_ms, heard, screens, model_output, decision: decision.clone() }
    }
}

/// Where decisions are recorded.
pub trait EvidenceSink: Send + Sync {
    fn record(&self, entry: &LogEntry);
    /// A screenshot was shown to the reviewer under `id`.
    fn screenshot(&self, _id: &str, _shot: &Screenshot) {}
}

/// Appends one JSON line per entry; optionally keeps every screenshot the
/// reviewer saw, named by its id.
#[derive(Debug)]
pub struct JsonlEvidenceLog {
    file: Mutex<std::fs::File>,
    frames: Option<PathBuf>,
}

impl JsonlEvidenceLog {
    pub fn create(path: &Path, frames: Option<PathBuf>) -> std::io::Result<Self> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        if let Some(f) = &frames {
            std::fs::create_dir_all(f)?;
        }
        let file = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self { file: Mutex::new(file), frames })
    }
}

impl EvidenceSink for JsonlEvidenceLog {
    fn record(&self, entry: &LogEntry) {
        let Ok(line) = serde_json::to_string(entry) else { return };
        let mut f = self.file.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Err(e) = writeln!(f, "{line}") {
            tracing::warn!("evidence log: {e}");
        }
    }

    fn screenshot(&self, id: &str, shot: &Screenshot) {
        let Some(dir) = &self.frames else { return };
        let ext = if shot.mime.contains("png") { "png" } else { "jpg" };
        if let Err(e) = std::fs::write(dir.join(format!("{id}.{ext}")), &shot.image) {
            tracing::warn!("evidence frame {id}: {e}");
        }
    }
}
