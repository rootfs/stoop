//! Local audit of flagged actions.
//!
//! Only flagged outcomes are recorded (a block, a countdown, a presence
//! request, or any flag). Entries hold the decision, the flags and a hash of
//! the action, never screen content, typed text or audio. The file is pruned
//! to a retention window each time it is opened.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::gate::{Decision, Flag, GateOutcome};
use super::origin::Origin;
use super::policy::{ActionClass, ProposedAction};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditEntry {
    pub unix_ms: u128,
    pub tool: String,
    pub app_id: String,
    pub sink: Origin,
    /// SHA-256 of the action summary (which may contain typed text).
    pub action_sha256: String,
    pub class: ActionClass,
    pub decision: Decision,
    pub flags: Vec<Flag>,
    /// Whether the user approved a held action (`None` when not asked).
    pub user_approved: Option<bool>,
}

impl AuditEntry {
    pub fn new(a: &ProposedAction, o: &GateOutcome, user_approved: Option<bool>) -> Self {
        Self {
            unix_ms: now_ms(),
            tool: a.tool.clone(),
            app_id: a.app_id.clone(),
            sink: a.sink.clone(),
            action_sha256: hex::encode(Sha256::digest(a.summary.as_bytes())),
            class: o.class,
            decision: redact(&o.decision),
            flags: o.flags.iter().map(redact_flag).collect(),
            user_approved,
        }
    }
}

/// Reasons written by models or derived from the action may quote content;
/// the log keeps their length-bounded form only.
fn redact(d: &Decision) -> Decision {
    match d {
        Decision::Block { reason } => Decision::Block { reason: bounded(reason) },
        Decision::Presence { reason } => Decision::Presence { reason: bounded(reason) },
        other => other.clone(),
    }
}

fn redact_flag(f: &Flag) -> Flag {
    match f {
        Flag::GuardUnavailable { stage, error } => Flag::GuardUnavailable { stage: stage.clone(), error: bounded(error) },
        other => other.clone(),
    }
}

fn bounded(s: &str) -> String {
    s.chars().take(160).collect()
}

fn now_ms() -> u128 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0)
}

pub trait AuditSink: Send + Sync {
    fn record(&self, entry: &AuditEntry);
}

/// JSON-lines file with a retention window, created with owner-only access.
#[derive(Debug)]
pub struct FileAudit {
    path: PathBuf,
    file: Mutex<File>,
}

impl FileAudit {
    pub fn open(path: &Path, retention: Duration) -> std::io::Result<Self> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        prune(path, retention)?;
        let mut opts = OpenOptions::new();
        opts.create(true).append(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let file = opts.open(path)?;
        Ok(Self { path: path.to_owned(), file: Mutex::new(file) })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl AuditSink for FileAudit {
    fn record(&self, entry: &AuditEntry) {
        let Ok(line) = serde_json::to_string(entry) else { return };
        if let Ok(mut f) = self.file.lock()
            && let Err(e) = writeln!(f, "{line}")
        {
            tracing::warn!(error = %e, "audit write failed");
        }
    }
}

fn prune(path: &Path, retention: Duration) -> std::io::Result<()> {
    let Ok(f) = File::open(path) else { return Ok(()) };
    let cutoff = now_ms().saturating_sub(retention.as_millis());
    let kept: Vec<String> = BufReader::new(f)
        .lines()
        .map_while(Result::ok)
        .filter(|l| serde_json::from_str::<AuditEntry>(l).is_ok_and(|e| e.unix_ms >= cutoff))
        .collect();
    let tmp = path.with_extension("tmp");
    {
        let mut opts = OpenOptions::new();
        opts.create(true).write(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut out = opts.open(&tmp)?;
        for l in kept {
            writeln!(out, "{l}")?;
        }
    }
    fs::rename(tmp, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(summary: &str) -> (ProposedAction, GateOutcome) {
        let a = ProposedAction {
            tool: "type_text".into(),
            args: serde_json::json!({ "text": summary }),
            summary: summary.into(),
            app_id: "com.apple.Safari".into(),
            sink: Origin::Web("forms.example".into()),
            target: None,
            focus_secure: false,
            payload: Some(summary.into()),
            chord: None,
            stays_local: false,
        };
        let o = GateOutcome {
            decision: Decision::Presence { reason: "x".repeat(500) },
            class: ActionClass::Destructive,
            flags: vec![],
            review: None,
        };
        (a, o)
    }

    #[test]
    fn the_log_holds_no_typed_text_and_is_owner_only() {
        let dir = std::env::temp_dir().join(format!("stoop-audit-{}", std::process::id()));
        let path = dir.join("audit.jsonl");
        let log = FileAudit::open(&path, Duration::from_secs(3600)).expect("open");
        let (a, o) = sample("my secret IBAN DE44500105175407324931");
        log.record(&AuditEntry::new(&a, &o, Some(false)));
        let text = fs::read_to_string(&path).expect("read");
        assert!(!text.contains("DE445001"));
        assert!(text.contains("action_sha256"));
        let e: AuditEntry = serde_json::from_str(text.trim()).expect("parse");
        assert!(matches!(e.decision, Decision::Presence { reason } if reason.len() == 160));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&path).expect("meta").permissions().mode() & 0o777, 0o600);
        }
        drop(log);
        // Entries older than the retention window are dropped on open.
        let _ = FileAudit::open(&path, Duration::ZERO).expect("reopen");
        std::thread::sleep(Duration::from_millis(2));
        let _ = FileAudit::open(&path, Duration::ZERO).expect("reopen");
        assert_eq!(fs::read_to_string(&path).expect("read").trim(), "");
        let _ = fs::remove_dir_all(dir);
    }
}
