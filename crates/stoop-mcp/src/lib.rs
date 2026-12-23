//! Model Context Protocol servers as app actions.
//!
//! Apps are driven through off-the-shelf MCP servers (Keynote, a browser, …)
//! that the user lists in a config file. Each server's tools become app
//! actions named `mcp.<server>.<tool>`, offered to the model as tools of their
//! own with the server's schema, and go through the same safety gate as every
//! other action. The server's annotations say which tools only read
//! (`readOnlyHint`) and which destroy (`destructiveHint`, always held for the
//! countdown); the safety reviewer judges the rest by their description.
//! Tools declared closed-world (`openWorldHint: false`) keep what they are
//! given on this computer, so the gate does not treat it as data leaving. The
//! user trusts a server's annotations by listing it, and can opt out.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use rmcp::model::{CallToolRequestParams, CallToolResult, ContentBlock, JsonObject, Tool, ToolAnnotations};
use rmcp::service::{RoleClient, RunningService};
use rmcp::transport::{IntoTransport, TokioChildProcess};
use rmcp::ServiceExt;
use serde::Deserialize;
use serde_json::Value;
use stoop_platform::{AppAction, AppActions, PlatformError, Result};

/// Prefix of every MCP action id.
pub const PREFIX: &str = "mcp.";
/// Longest tool result handed back, in characters: a bound on memory, not
/// on what the model reads, which the agent shows a part at a time.
const MAX_OUTPUT: usize = 400_000;
/// Environment passed through to servers; everything else (API keys, tokens)
/// stays with Stoop.
const PASS_ENV: &[&str] = &["PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "USER", "SHELL"];

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    #[serde(default, rename = "server")]
    pub servers: Vec<ServerConfig>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerConfig {
    /// Short name used in action ids: letters, digits, `-` and `_`.
    pub name: String,
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Extra environment for the server (on top of [`PASS_ENV`]).
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    /// The app the server works on (bundle id on macOS), if it works on one.
    #[serde(default)]
    pub app: Option<String>,
    /// Folders the server may write files to (MCP roots), created if missing.
    #[serde(default)]
    pub roots: Vec<PathBuf>,
    /// Tools to offer; empty offers all except `deny`.
    #[serde(default)]
    pub tools: Vec<String>,
    #[serde(default)]
    pub deny: Vec<String>,
    /// Whether to believe the server's tool annotations. When false, every
    /// tool waits for the countdown.
    #[serde(default = "yes")]
    pub trust_annotations: bool,
    #[serde(default = "default_timeout")]
    pub timeout_secs: u64,
}

fn default_timeout() -> u64 {
    60
}

fn yes() -> bool {
    true
}

impl Config {
    pub fn parse(text: &str) -> std::result::Result<Self, String> {
        let c: Config = toml::from_str(text).map_err(|e| e.to_string())?;
        let mut seen = HashSet::new();
        for s in &c.servers {
            if s.name.is_empty() || !s.name.chars().all(|ch| ch.is_ascii_alphanumeric() || ch == '-' || ch == '_') {
                return Err(format!("server name {:?} must be letters, digits, - or _", s.name));
            }
            if !seen.insert(s.name.as_str()) {
                return Err(format!("server {:?} is listed twice", s.name));
            }
        }
        Ok(c)
    }

    /// Reads `path`; a missing file means no servers.
    pub fn load(path: &Path) -> std::result::Result<Self, String> {
        match std::fs::read_to_string(path) {
            Ok(t) => Self::parse(&t).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }
}

/// Answers the server's questions: only which folders it may use.
///
/// Roots are deprecated by SEP-2577 but are still how servers such as
/// chrome-devtools-mcp decide where they may write files.
#[allow(deprecated)]
mod client {
    use rmcp::ClientHandler;
    use rmcp::model::{ClientConfig, ErrorData, ListRootsResult, Root, RootsCapabilities};
    use rmcp::service::{RequestContext, RoleClient};

    use super::ServerConfig;

    #[derive(Clone)]
    pub(crate) struct Client {
        roots: Vec<Root>,
        pub(crate) dirs: Vec<String>,
    }

    impl Client {
        pub(crate) fn new(c: &ServerConfig) -> Result<Self, String> {
            let dirs: Vec<String> = c
                .roots
                .iter()
                .map(|p| {
                    std::fs::create_dir_all(p)
                        .and_then(|()| p.canonicalize())
                        .map(|p| p.display().to_string())
                        .map_err(|e| format!("root {}: {e}", p.display()))
                })
                .collect::<Result<_, _>>()?;
            let roots = dirs.iter().map(|d| Root::new(format!("file://{d}"))).collect();
            Ok(Self { roots, dirs })
        }
    }

    impl ClientHandler for Client {
        fn get_info(&self) -> ClientConfig {
            let mut info = ClientConfig::default();
            if !self.roots.is_empty() {
                info.capabilities.roots = Some(RootsCapabilities::default());
            }
            info
        }

        async fn list_roots(&self, _: RequestContext<RoleClient>) -> Result<ListRootsResult, ErrorData> {
            Ok(ListRootsResult::new(self.roots.clone()))
        }
    }
}
use client::Client;

struct Server {
    config: ServerConfig,
    client: RunningService<RoleClient, Client>,
    tools: Vec<Tool>,
    /// The canonical folders the server may write to.
    dirs: Vec<String>,
    read_only: HashSet<String>,
    destructive: HashSet<String>,
    /// Tools declared closed-world (`openWorldHint: false`).
    local: HashSet<String>,
}

/// The tools of every connected server.
pub struct McpActions {
    servers: Vec<Server>,
}

impl std::fmt::Debug for McpActions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpActions")
            .field("servers", &self.servers.iter().map(|s| (&s.config.name, s.tools.len())).collect::<Vec<_>>())
            .finish()
    }
}

impl McpActions {
    /// Starts every configured server. One that fails to start is left out
    /// and reported, rather than taking the others down.
    pub async fn start(config: &Config) -> (Self, Vec<(String, String)>) {
        let mut servers = Vec::new();
        let mut failed = Vec::new();
        for c in &config.servers {
            match spawn(c).await {
                Ok(s) => servers.push(s),
                Err(e) => {
                    tracing::warn!(server = %c.name, error = %e, "MCP server did not start");
                    failed.push((c.name.clone(), e));
                }
            }
        }
        (Self { servers }, failed)
    }

    /// Connects to one server over an existing transport.
    pub async fn connect<T, E, A>(config: ServerConfig, transport: T) -> std::result::Result<Self, String>
    where
        T: IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        Ok(Self { servers: vec![handshake(config, transport).await?] })
    }

    pub fn is_empty(&self) -> bool {
        self.servers.is_empty()
    }

    fn find(&self, id: &str) -> Option<(&Server, &Tool)> {
        let rest = id.strip_prefix(PREFIX)?;
        let (server, tool) = rest.split_once('.')?;
        let s = self.servers.iter().find(|s| s.config.name == server)?;
        let t = s.tools.iter().find(|t| t.name == tool)?;
        Some((s, t))
    }
}

async fn spawn(c: &ServerConfig) -> std::result::Result<Server, String> {
    let mut cmd = tokio::process::Command::new(&c.command);
    cmd.args(&c.args).env_clear();
    for k in PASS_ENV {
        if let Ok(v) = std::env::var(k) {
            cmd.env(k, v);
        }
    }
    cmd.envs(&c.env);
    if let Some(dir) = &c.cwd {
        cmd.current_dir(dir);
    }
    let (proc, _) = TokioChildProcess::builder(cmd)
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("could not run {:?}: {e}", c.command))?;
    handshake(c.clone(), proc).await
}

async fn handshake<T, E, A>(config: ServerConfig, transport: T) -> std::result::Result<Server, String>
where
    T: IntoTransport<RoleClient, E, A>,
    E: std::error::Error + Send + Sync + 'static,
{
    let timeout = Duration::from_secs(config.timeout_secs);
    let handler = Client::new(&config)?;
    let dirs = handler.dirs.clone();
    let client = tokio::time::timeout(timeout, handler.serve(transport))
        .await
        .map_err(|_| "the server did not answer".to_owned())?
        .map_err(|e| e.to_string())?;
    let all = tokio::time::timeout(timeout, client.list_all_tools())
        .await
        .map_err(|_| "the server did not list its tools".to_owned())?
        .map_err(|e| e.to_string())?;
    let tools: Vec<Tool> = all
        .into_iter()
        .filter(|t| {
            (config.tools.is_empty() || config.tools.iter().any(|n| n == &t.name))
                && !config.deny.iter().any(|n| n == &t.name)
        })
        .collect();
    let hinted = |hint: fn(&ToolAnnotations) -> Option<bool>| -> HashSet<String> {
        tools
            .iter()
            .filter(|t| config.trust_annotations && t.annotations.as_ref().and_then(hint).unwrap_or(false))
            .map(|t| t.name.to_string())
            .collect()
    };
    let read_only = hinted(|a| a.read_only_hint);
    let destructive = hinted(|a| a.destructive_hint.filter(|_| a.read_only_hint != Some(true)));
    let local = hinted(|a| a.open_world_hint.map(|open| !open));
    Ok(Server { config, client, tools, dirs, read_only, destructive, local })
}

#[async_trait]
impl AppActions for McpActions {
    async fn list(&self) -> Result<Vec<AppAction>> {
        Ok(self
            .servers
            .iter()
            .flat_map(|s| {
                s.tools.iter().map(|t| AppAction {
                    id: format!("{PREFIX}{}.{}", s.config.name, t.name),
                    name: t.title.clone().unwrap_or_else(|| t.name.to_string()),
                    description: describe(t, &s.dirs),
                    input_schema: Some(Value::Object(t.input_schema.as_ref().clone())),
                    app: s.config.app.clone(),
                })
            })
            .collect())
    }

    fn read_only(&self, id: &str) -> bool {
        self.find(id).is_some_and(|(s, t)| s.read_only.contains(t.name.as_ref()))
    }

    fn hold(&self, id: &str) -> bool {
        self.find(id).is_none_or(|(s, t)| !s.config.trust_annotations || s.destructive.contains(t.name.as_ref()))
    }

    fn stays_local(&self, id: &str) -> bool {
        self.find(id).is_some_and(|(s, t)| s.local.contains(t.name.as_ref()))
    }

    async fn run(&self, id: &str, input: Option<String>) -> Result<String> {
        let (s, t) = self.find(id).ok_or_else(|| PlatformError::Refused(format!("no app action {id:?}")))?;
        let mut params = CallToolRequestParams::new(t.name.clone());
        if let Some(args) = arguments(id, input.as_deref())? {
            params = params.with_arguments(args);
        }
        let r = tokio::time::timeout(Duration::from_secs(s.config.timeout_secs), s.client.call_tool(params))
            .await
            .map_err(|_| PlatformError::Os(format!("{id} took too long")))?
            .map_err(|e| PlatformError::Os(format!("{id}: {e}")))?;
        let text = result_text(&r);
        if r.is_error == Some(true) {
            return Err(PlatformError::Refused(format!("{id}: {text}")));
        }
        Ok(text)
    }
}

/// The server's description, plus the folders it may write to, which the
/// server does not say itself.
fn describe(t: &Tool, dirs: &[String]) -> String {
    let mut d = t.description.as_deref().unwrap_or("").trim().to_owned();
    let paths = t.input_schema.get("properties").and_then(Value::as_object).is_some_and(|p| {
        p.keys().any(|k| k.to_lowercase().contains("path"))
    });
    if paths && !dirs.is_empty() {
        d.push_str(&format!(" Files only under {}.", dirs.join(" or ")));
    }
    d
}

fn arguments(id: &str, input: Option<&str>) -> Result<Option<JsonObject>> {
    let Some(input) = input.map(str::trim).filter(|i| !i.is_empty()) else { return Ok(None) };
    match serde_json::from_str::<Value>(input) {
        Ok(Value::Object(o)) => Ok(Some(o)),
        _ => Err(PlatformError::Refused(format!("{id}: arguments must be a JSON object"))),
    }
}

fn result_text(r: &CallToolResult) -> String {
    let mut parts: Vec<String> = r
        .content
        .iter()
        .map(|c| match c {
            ContentBlock::Text(t) => t.text.clone(),
            ContentBlock::Image(_) => "[image]".to_owned(),
            _ => "[non-text content]".to_owned(),
        })
        .collect();
    if parts.is_empty()
        && let Some(v) = &r.structured_content
    {
        parts.push(v.to_string());
    }
    let s = parts.join("\n");
    if s.chars().count() > MAX_OUTPUT {
        let mut t: String = s.chars().take(MAX_OUTPUT).collect();
        t.push_str(" …(cut)");
        t
    } else {
        s
    }
}

#[cfg(test)]
mod tests;
