//! Questions to Copilot beside the conversation: one answer in text each,
//! without tools, and without the conversation knowing.
//!
//! A new session's first answer takes twice as long as its next ones, so one
//! is always kept warm, and questions on one topic share a session.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    ContentBlock, ImageContent, Implementation, InitializeRequest, NewSessionRequest, PromptRequest, RequestPermissionOutcome,
    RequestPermissionRequest, RequestPermissionResponse, SessionId, SessionNotification, SessionUpdate, TextContent,
};
use agent_client_protocol::{AcpAgent, AcpAgentConfig, Agent, UntypedMessage};
use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use serde_json::json;
use stoop_core::model::{ChatDelta, ChatModel, ChatRequest, DeltaStream, ModelCaps, ModelError, ModelResult, Part, Role};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::{CancellationToken, DropGuard};

const START: Duration = Duration::from_secs(60);
const WARM_UP: &str = "(Nothing to do yet. Answer only: ready)";

#[derive(Debug, Clone)]
pub struct Setup {
    pub command: PathBuf,
    pub model: String,
    pub effort: Option<String>,
    /// A folder of its own, for the agent's definition.
    pub folder: PathBuf,
    /// The agent's name and what it is told once and for all.
    pub agent: String,
    pub instructions: String,
}

/// Where the words of each session go.
type Routes = Arc<Mutex<HashMap<String, mpsc::UnboundedSender<String>>>>;

struct Sessions {
    now: Option<(String, SessionId)>,
    next: Option<JoinHandle<Result<SessionId>>>,
}

pub struct Aside {
    link: Link,
    sessions: tokio::sync::Mutex<Sessions>,
    _stop: DropGuard,
}

impl std::fmt::Debug for Aside {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Aside").field("model", &self.link.model).finish_non_exhaustive()
    }
}

#[derive(Clone)]
struct Link {
    cx: ConnectionTo<Agent>,
    routes: Routes,
    folder: PathBuf,
    model: String,
    effort: Option<String>,
}

impl Link {
    async fn say(&self, to: &SessionId, parts: Vec<ContentBlock>) -> Result<String> {
        let (tx, mut rx) = mpsc::unbounded_channel();
        self.routes.lock().unwrap_or_else(PoisonError::into_inner).insert(to.to_string(), tx);
        let r = self.cx.send_request(PromptRequest::new(to.clone(), parts)).block_task().await;
        self.routes.lock().unwrap_or_else(PoisonError::into_inner).remove(&to.to_string());
        r.map_err(|e| anyhow!("{e}"))?;
        let mut said = String::new();
        while let Ok(t) = rx.try_recv() {
            said.push_str(&t);
        }
        Ok(said)
    }

    /// A session that has answered once already.
    async fn fresh(&self) -> Result<SessionId> {
        let r = self.cx.send_request(NewSessionRequest::new(&self.folder)).block_task().await;
        let id = r.map_err(|e| anyhow!("{e}"))?.session_id;
        if let Some(effort) = &self.effort {
            let params = json!({ "sessionId": id, "configId": "reasoning_effort", "value": effort });
            let m = UntypedMessage::new("session/set_config_option", params).map_err(|e| anyhow!("{e}"))?;
            self.cx.send_request(m).block_task().await.map_err(|e| anyhow!("{} does not take effort {effort:?}: {e}", self.model))?;
        }
        self.say(&id, vec![ContentBlock::Text(TextContent::new(WARM_UP))]).await?;
        Ok(id)
    }

    fn prepare(&self) -> JoinHandle<Result<SessionId>> {
        let link = self.clone();
        tokio::spawn(async move { link.fresh().await })
    }
}

impl Aside {
    pub async fn start(s: Setup) -> Result<Self> {
        let agents = s.folder.join(".github").join("agents");
        std::fs::create_dir_all(&agents).with_context(|| format!("creating {}", agents.display()))?;
        let definition = format!(
            "---\ndescription: Answers one question at a time.\ntools: []\ninclude-custom-instructions: false\n---\n{}\n",
            s.instructions
        );
        std::fs::write(agents.join(format!("{}.agent.md", s.agent)), definition).context("writing the agent's definition")?;
        let config = AcpAgentConfig::new(&s.command)
            .args(["--acp", "--agent", &s.agent, "--model", &s.model, "--disable-builtin-mcps", "--no-custom-instructions"])
            .args(["--excluded-tools", "skill"]);
        let routes: Routes = Arc::default();
        let heard = routes.clone();
        let client = agent_client_protocol::Client
            .v1()
            .name("stoop")
            .on_receive_notification(
                async move |n: SessionNotification, _cx| {
                    if let SessionUpdate::AgentMessageChunk(c) = n.update
                        && c.message_id.is_some()
                        && let ContentBlock::Text(t) = c.content
                        && let Some(tx) = heard.lock().unwrap_or_else(PoisonError::into_inner).get(&n.session_id.to_string())
                    {
                        let _ = tx.send(t.text);
                    }
                    Ok(())
                },
                agent_client_protocol::on_receive_notification!(),
            )
            .on_receive_request(
                // It has no tools, so there is nothing to permit.
                async move |_: RequestPermissionRequest, responder, _cx| {
                    let _ = responder.respond(RequestPermissionResponse::new(RequestPermissionOutcome::Cancelled));
                    Ok(())
                },
                agent_client_protocol::on_receive_request!(),
            );
        let stop = CancellationToken::new();
        let stopped = stop.clone();
        let (ready_tx, ready_rx) = oneshot::channel();
        tokio::spawn(async move {
            let r = client
                .connect_with(AcpAgent::new(config), |cx: ConnectionTo<Agent>| async move {
                    let init = InitializeRequest::new(ProtocolVersion::V1).client_info(Implementation::new("stoop", env!("CARGO_PKG_VERSION")));
                    let up = cx.send_request(init).block_task().await.map(|_| cx.clone()).map_err(|e| anyhow!("Copilot CLI: {e}"));
                    let failed = up.is_err();
                    let _ = ready_tx.send(up);
                    if !failed {
                        stopped.cancelled().await;
                    }
                    Ok(())
                })
                .await;
            if let Err(e) = r {
                tracing::warn!(error = %e, "copilot ended");
            }
        });
        let cx = tokio::time::timeout(START, ready_rx).await.context("Copilot CLI took too long to start")?.map_err(|_| anyhow!("Copilot CLI ended while starting"))??;
        let link = Link { cx, routes, folder: s.folder, model: s.model, effort: s.effort };
        let next = Some(link.prepare());
        Ok(Self { link, sessions: tokio::sync::Mutex::new(Sessions { now: None, next }), _stop: stop.drop_guard() })
    }

    /// Asks one thing. Questions on one `topic` see each other; others do not.
    pub async fn ask(&self, topic: &str, parts: Vec<ContentBlock>) -> Result<String> {
        // One at a time: they are quick, and a session takes no more.
        let mut s = self.sessions.lock().await;
        let id = match &s.now {
            Some((t, id)) if t == topic => id.clone(),
            _ => {
                let ready = s.next.take().unwrap_or_else(|| self.link.prepare());
                s.next = Some(self.link.prepare());
                let id = match ready.await? {
                    Ok(id) => id,
                    // It may have failed long ago, for a passing reason.
                    Err(_) => self.link.fresh().await?,
                };
                s.now = Some((topic.to_owned(), id.clone()));
                id
            }
        };
        let answer = self.link.say(&id, parts).await;
        if answer.is_err() {
            s.now = None;
        }
        answer
    }

    pub async fn ask_text(&self, topic: &str, text: String) -> Result<String> {
        self.ask(topic, vec![ContentBlock::Text(TextContent::new(text))]).await
    }
}

/// As a chat model, for what expects one: each request on its own.
#[async_trait]
impl ChatModel for Aside {
    fn id(&self) -> &str {
        &self.link.model
    }
    fn caps(&self) -> ModelCaps {
        ModelCaps { vision: true, ..Default::default() }
    }
    async fn stream(&self, req: ChatRequest, cancel: CancellationToken) -> ModelResult<DeltaStream> {
        let mut parts = Vec::new();
        let mut text = String::new();
        for m in &req.messages {
            let who = match m.role {
                Role::System => "Instructions",
                Role::Assistant => "You said",
                Role::User => "Given",
                Role::Tool => "Tool",
            };
            text.push_str(&format!("\n\n## {who}\n"));
            for p in &m.parts {
                match p {
                    Part::Text { text: t } => text.push_str(t),
                    Part::Image { mime, data } => parts.push(ContentBlock::Image(ImageContent::new(BASE64.encode(data), mime.clone()))),
                    Part::Audio { .. } => return Err(ModelError::Protocol("Copilot takes no audio".into())),
                }
            }
        }
        if let Some(schema) = &req.json_schema {
            text.push_str(&format!("\n\nAnswer with JSON only, of this shape: {schema}"));
        }
        parts.push(ContentBlock::Text(TextContent::new(text.trim().to_owned())));
        let topic = format!("{:x}", rand::random::<u64>());
        let answer = tokio::select! {
            r = self.ask(&topic, parts) => r.map_err(|e| ModelError::Protocol(format!("{e:#}")))?,
            () = cancel.cancelled() => return Err(ModelError::Cancelled),
        };
        Ok(Box::pin(futures::stream::iter([Ok(ChatDelta::Text(answer))])))
    }
}
