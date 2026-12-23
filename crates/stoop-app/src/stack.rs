//! Builds the assistant from what this machine has: the platform, the models
//! the local server offers, the on-device safety checks and memory.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use stoop_core::safety::{AlignmentReviewer, FileAudit, Gate, GateConfig, InjectionDetector, PiiDetector, Policy};
use stoop_guard::{
    CachedInjection, InjectionClassifier, InjectionClassifierConfig, ModelSpec, PatternPiiDetector, PrivacyFilter,
    PrivacyFilterConfig, UnionPiiDetector,
};
use stoop_models::discovery::{Kind, Server, discover};
use stoop_platform::Platform;

/// Distinct screen chunks whose injection score is remembered.
const INJECTION_CACHE: usize = 512;
const AUDIT_RETENTION: Duration = Duration::from_secs(30 * 24 * 3600);
/// Default seconds a risky action waits for the user to stop it.
pub const COUNTDOWN_SECONDS: u32 = 3;

#[derive(Clone)]
pub struct Stack {
    pub platform: Arc<dyn Platform>,
    pub gate: Arc<Gate>,
    pub pii: Arc<dyn PiiDetector>,
    pub injection: Arc<dyn InjectionDetector>,
    pub audit: Arc<FileAudit>,
    /// The model server and what it offers (for the voice models).
    pub server: Server,
}

impl std::fmt::Debug for Stack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Stack").field("platform", &self.platform.name()).finish_non_exhaustive()
    }
}

/// Actions that work on no app in particular: the built-in ones, and those
/// of configured servers that name no app. Not Shortcuts, which can do
/// anything to any app.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn general_actions() -> Result<Vec<String>> {
    let config = stoop_mcp::Config::load(&crate::paths::data_dir()?.join("mcp.toml")).map_err(|e| anyhow!(e))?;
    let servers = config.servers.iter().filter(|s| s.app.is_none()).map(|s| format!("{}{}.", stoop_mcp::PREFIX, s.name));
    Ok(std::iter::once(stoop_web::PREFIX.to_owned()).chain(servers).collect())
}

/// Web pages without a browser; saved pictures go to a folder of their own.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn web() -> Result<stoop_web::WebActions> {
    let folder = dirs::cache_dir().context("no cache folder")?.join("Stoop").join("pictures");
    stoop_web::WebActions::new(folder).map_err(|e| anyhow!("web pages: {e}"))
}

/// App-control servers the user configured in `mcp.toml` in the data folder.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
async fn mcp_servers() -> Result<Vec<(&'static str, Arc<dyn stoop_platform::AppActions>)>> {
    let path = crate::paths::data_dir()?.join("mcp.toml");
    let config = stoop_mcp::Config::load(&path).map_err(|e| anyhow!(e))?;
    if config.servers.is_empty() {
        return Ok(Vec::new());
    }
    let (actions, failed) = stoop_mcp::McpActions::start(&config).await;
    for (name, e) in failed {
        eprintln!("The {name} app-control server did not start: {e}");
    }
    if actions.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![(stoop_mcp::PREFIX, Arc::new(actions))])
}

async fn platform() -> Result<Arc<dyn Platform>> {
    #[cfg(target_os = "macos")]
    {
        let mut actions = mcp_servers().await?;
        actions.push((stoop_web::PREFIX, Arc::new(web()?)));
        Ok(stoop_platform::compose::with_app_actions(Arc::new(stoop_macos::MacPlatform::new()), actions))
    }
    #[cfg(not(target_os = "macos"))]
    {
        bail!("this platform is not supported yet")
    }
}

/// The on-device privacy and injection checks. Without them nothing may act,
/// so a failure here is fatal rather than a silent downgrade.
pub async fn guards() -> Result<Guards> {
    let cache = crate::paths::model_cache()?;
    let guard_err = |what: &str, e: stoop_core::safety::GuardError| anyhow!("{what}: {}", e.0);
    let (pii_spec, inj_spec) = (ModelSpec::privacy_filter(), ModelSpec::injection_guard());
    if !pii_spec.is_cached(&cache) || !inj_spec.is_cached(&cache) {
        eprintln!("Downloading the on-device safety checks (about 1.2 GB, once)…");
    }
    // `fetch` checks every cached file's SHA-256 before it is loaded.
    let (pii_dir, inj_dir) =
        tokio::try_join!(stoop_guard::fetch::fetch(&pii_spec, &cache), stoop_guard::fetch::fetch(&inj_spec, &cache))
            .map_err(|e| guard_err("safety checks unavailable", e))?;
    let (filter, classifier) = tokio::try_join!(
        PrivacyFilter::load(&pii_dir, PrivacyFilterConfig::default()),
        InjectionClassifier::load(&inj_dir, InjectionClassifierConfig::default()),
    )
    .map_err(|e| guard_err("safety checks failed to load", e))?;
    let patterns = PatternPiiDetector::new().map_err(|e| guard_err("pattern checks", e))?;
    let pii: Arc<dyn PiiDetector> = Arc::new(UnionPiiDetector::new(vec![Arc::new(filter), Arc::new(patterns)]));
    let injection: Arc<dyn InjectionDetector> = Arc::new(CachedInjection::new(Arc::new(classifier), INJECTION_CACHE));
    Ok((pii, injection))
}

/// The on-device detectors, as [`guards`] loads them.
pub type Guards = (Arc<dyn PiiDetector>, Arc<dyn InjectionDetector>);

pub async fn build(server_port: u16, countdown_seconds: u32, (pii, injection): Guards, reviewer: Arc<dyn AlignmentReviewer>) -> Result<Stack> {
    let platform = platform().await?;
    let Some(server) = discover(&[server_port], None).await.into_iter().next() else {
        bail!("no speech server is answering on port {server_port}");
    };
    for (kind, what) in [(Kind::Transcription, "recogniser"), (Kind::Speech, "voice")] {
        if !server.models.iter().any(|m| m.kind == kind) {
            bail!("the speech server on port {server_port} has no {what}");
        }
    }
    let gate = Arc::new(Gate::new(Policy::builtin(), pii.clone(), reviewer, GateConfig { countdown_seconds, ..GateConfig::default() }));
    let audit = FileAudit::open(&crate::paths::data_dir()?.join("audit.jsonl"), AUDIT_RETENTION).context("opening the audit log")?;
    Ok(Stack { platform, gate, pii, injection, audit: Arc::new(audit), server })
}
