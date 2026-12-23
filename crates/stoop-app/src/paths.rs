//! Where Stoop keeps its things: the data folder (settings, audit log) and
//! the model cache.

use std::path::PathBuf;
use std::sync::OnceLock;

use anyhow::{Context, Result, bail};

static PROFILE: OnceLock<String> = OnceLock::new();

/// Uses a separate, named profile (its own app tools and audit log) for the
/// rest of this process, for example for a demo. Call before building the
/// stack.
pub fn set_profile(name: &str) -> Result<()> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        bail!("a profile name uses only letters, digits, '-' and '_'");
    }
    if PROFILE.get().is_some_and(|p| p != name) {
        bail!("a different profile is already in use");
    }
    let _ = PROFILE.set(name.to_owned());
    Ok(())
}

/// `STOOP_DATA_DIR` if set, else the application data folder; under
/// `profiles/<name>` when a profile was chosen.
pub fn data_dir() -> Result<PathBuf> {
    let base = match std::env::var_os("STOOP_DATA_DIR") {
        Some(p) => PathBuf::from(p),
        None => dirs::data_dir().context("no application data folder")?.join("Stoop"),
    };
    let dir = match PROFILE.get() {
        Some(p) => base.join("profiles").join(p),
        None => base,
    };
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// Downloaded on-device models (the safety classifiers, the turn model).
pub fn model_cache() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("STOOP_MODEL_CACHE") {
        return Ok(PathBuf::from(p));
    }
    Ok(dirs::cache_dir().context("no cache folder")?.join("Stoop").join("models"))
}
