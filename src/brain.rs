//! GitHub Copilot CLI as the brain, over the Agent Client Protocol.
//!
//! One long-lived `copilot --acp` process holds the conversation: its models,
//! its history and compaction, its MCP servers. What is written here is only
//! what a spoken conversation needs on top:
//!
//! - Words reach the voice as they are written, and nothing else does: the
//!   CLI also reports its own notices as message text, told apart by having
//!   no message id.
//! - Cancelling takes effect at once, but the CLI then forgets what the
//!   cancelled reply said. Whoever cancels has to say what was heard.
//! - A message to a running turn joins it only when the reply being written
//!   ends, so it suits work in progress, not speech.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use agent_client_protocol::schema::ProtocolVersion;
use agent_client_protocol::v1::ConnectionTo;
use agent_client_protocol::v1::schema::{
    CancelNotification, ClientCapabilities, ContentBlock, HttpHeader, Implementation, InitializeRequest, LoadSessionRequest,
    McpServer, McpServerHttp, NewSessionRequest, PermissionOptionKind, PromptRequest, RequestPermissionOutcome,
    RequestPermissionRequest, RequestPermissionResponse, SelectedPermissionOutcome, SessionId, SessionNotification,
    SessionUpdate, StopReason, TextContent, ToolCallUpdateFields, ToolKind,
};
use agent_client_protocol::{AcpAgent, AcpAgentConfig, Agent, UntypedMessage};
use anyhow::{Context, Result, anyhow, bail};
use futures::future::BoxFuture;
use serde_json::json;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::{CancellationToken, DropGuard};

/// Starting the CLI and signing in.
const START: Duration = Duration::from_secs(60);

#[derive(Debug, Clone)]
pub struct Setup {
    pub command: PathBuf,
    /// A model GitHub hosts, and how long it thinks first.
    pub model: String,
    pub effort: Option<String>,
    /// The CLI's working folder, with the agent's definition in it.
    pub folder: PathBuf,
    pub agent: String,
    /// This Mac's own tools.
    pub hands: Hands,
    /// A conversation to carry on.
    pub resume: Option<String>,
}

/// How the CLI reaches this Mac's tools.
#[derive(Debug, Clone)]
pub struct Hands {
    pub name: String,
    pub url: String,
    pub token: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// Words to say, a piece at a time.
    Words(String),
    /// A tool call began: its name, as far as it is told, and what it is
    /// given. What was written before it has been said.
    Acting(String, serde_json::Value),
}

/// A call of a tool that is not this Mac's own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Foreign {
    /// Its name, or the command it runs.
    pub what: String,
    /// It runs code or deletes, which a glance cannot judge.
    pub grave: bool,
}

/// Asked before a tool that is not this Mac's own runs.
pub type Approve = Arc<dyn Fn(Foreign) -> BoxFuture<'static, bool> + Send + Sync>;

/// Who hears what the model says now: the latest prompt.
type Listener = Arc<Mutex<Option<mpsc::UnboundedSender<Event>>>>;

/// Ends a turn's listening, unless a later turn is already listening.
fn stop_listening(listener: &Listener, mine: &mpsc::UnboundedSender<Event>) {
    listener.lock().unwrap_or_else(PoisonError::into_inner).take_if(|now| now.same_channel(mine));
}

pub struct Copilot {
    cx: ConnectionTo<Agent>,
    session: SessionId,
    listener: Listener,
    _stop: DropGuard,
}

impl std::fmt::Debug for Copilot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Copilot").field("session", &self.session).finish_non_exhaustive()
    }
}

fn process(s: &Setup) -> AcpAgentConfig {
    let base = AcpAgentConfig::new(&s.command).args(["--acp", "--agent", &s.agent, "--disable-builtin-mcps", "--no-custom-instructions"])
        // They are about writing software, and a quick model wanders into them.
        .args(["--excluded-tools", "skill"])
        // This Mac's own tools have their own gate. The CLI knows whose a
        // tool is; what it tells us of a call is partly the model's words.
        .args(["--allow-tool", &s.hands.name]);
    base.args(["--model", &s.model])
}

/// What of an update the conversation cares about.
fn event(update: SessionUpdate) -> Option<Event> {
    match update {
        SessionUpdate::AgentMessageChunk(c) if c.message_id.is_some() => match c.content {
            ContentBlock::Text(t) => Some(Event::Words(t.text)),
            _ => None,
        },
        SessionUpdate::AgentMessageChunk(c) => {
            if let ContentBlock::Text(t) = c.content {
                tracing::info!(notice = %t.text, "copilot");
            }
            None
        }
        SessionUpdate::ToolCall(c) => Some(Event::Acting(c.title, c.raw_input.unwrap_or_default())),
        _ => None,
    }
}

/// What a request for permission is about. One that does not say is refused.
fn foreign(call: &ToolCallUpdateFields) -> Option<Foreign> {
    let what = call.title.clone().filter(|t| !t.trim().is_empty())?;
    // An unknown kind is taken for the worst.
    let grave = !matches!(call.kind, Some(ToolKind::Read | ToolKind::Search | ToolKind::Fetch | ToolKind::Think | ToolKind::Other));
    Some(Foreign { what, grave })
}

impl Copilot {
    pub async fn start(setup: &Setup, approve: Approve) -> Result<Self> {
        let agent = AcpAgent::new(process(setup));
        let listener: Listener = Arc::default();
        let stop = CancellationToken::new();
        let (ready_tx, ready_rx) = oneshot::channel();
        let heard = listener.clone();
        let client = agent_client_protocol::Client
            .v1()
            .name("stoop")
            .on_receive_notification(
                async move |n: SessionNotification, _cx| {
                    if let Some(e) = event(n.update)
                        && let Some(tx) = heard.lock().unwrap_or_else(PoisonError::into_inner).as_ref()
                    {
                        let _ = tx.send(e);
                    }
                    Ok(())
                },
                agent_client_protocol::on_receive_notification!(),
            )
            .on_receive_request(
                async move |r: RequestPermissionRequest, responder, _cx| {
                    let approve = approve.clone();
                    // Answered on its own, since approval can take as long as
                    // a person does.
                    tokio::spawn(async move {
                        let allowed = match foreign(&r.tool_call.fields) {
                            Some(f) => approve(f).await,
                            None => false,
                        };
                        let kind = if allowed { PermissionOptionKind::AllowOnce } else { PermissionOptionKind::RejectOnce };
                        let outcome = r.options.iter().find(|o| o.kind == kind).map_or(RequestPermissionOutcome::Cancelled, |o| {
                            RequestPermissionOutcome::Selected(SelectedPermissionOutcome::new(o.option_id.clone()))
                        });
                        if let Err(e) = responder.respond(RequestPermissionResponse::new(outcome)) {
                            tracing::warn!(error = %e, "could not answer a permission request");
                        }
                    });
                    Ok(())
                },
                agent_client_protocol::on_receive_request!(),
            );
        let (setup, stopped) = (setup.clone(), stop.clone());
        tokio::spawn(async move {
            let r = client
                .connect_with(agent, |cx: ConnectionTo<Agent>| async move {
                    let session = open(&cx, &setup).await;
                    let failed = session.is_err();
                    let _ = ready_tx.send(session.map(|s| (cx.clone(), s)));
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
        let (cx, session) = tokio::time::timeout(START, ready_rx)
            .await
            .context("Copilot CLI took too long to start")?
            .map_err(|_| anyhow!("Copilot CLI ended while starting; run `copilot` once to see why"))??;
        Ok(Self { cx, session, listener, _stop: stop.drop_guard() })
    }

    /// The conversation's id, to carry it on another time.
    pub fn session(&self) -> String {
        self.session.to_string()
    }

    /// Says `text` to the model. Events arrive on the receiver until the
    /// turn ends, which the handle tells.
    pub fn prompt(&self, text: String) -> (mpsc::UnboundedReceiver<Event>, tokio::task::JoinHandle<Result<StopReason>>) {
        let (tx, rx) = mpsc::unbounded_channel();
        *self.listener.lock().unwrap_or_else(PoisonError::into_inner) = Some(tx.clone());
        let req = PromptRequest::new(self.session.clone(), vec![ContentBlock::Text(TextContent::new(text))]);
        let sent = self.cx.send_request(req);
        let listener = self.listener.clone();
        let turn = tokio::spawn(async move {
            let r = sent.block_task().await;
            // Closes the receiver, once what came before is taken.
            stop_listening(&listener, &tx);
            Ok(r.map_err(|e| anyhow!("{e}"))?.stop_reason)
        });
        (rx, turn)
    }

    /// Adds the user's words to the running turn, for the model's next step.
    /// False if there is no turn to add them to.
    pub async fn add(&self, words: &str) -> bool {
        let params = json!({ "sessionId": self.session, "prompt": [{ "type": "text", "text": words }] });
        let Ok(m) = UntypedMessage::new("_session/steering", params) else { return false };
        match self.cx.send_request(m).block_task().await {
            Ok(r) => r["outcome"] == "injected",
            Err(e) => {
                tracing::warn!(error = %e, "could not steer");
                false
            }
        }
    }

    /// Stops the running turn. The turn's handle resolves soon after.
    pub fn cancel(&self) {
        if let Err(e) = self.cx.send_notification(CancelNotification::new(self.session.clone())) {
            tracing::warn!(error = %e, "could not cancel");
        }
    }
}

async fn open(cx: &ConnectionTo<Agent>, s: &Setup) -> Result<SessionId> {
    let meta = json!({ "github.com/copilot": { "interactive": true } });
    let caps = ClientCapabilities::new().meta(meta.as_object().cloned());
    let init = InitializeRequest::new(ProtocolVersion::V1)
        .client_info(Implementation::new("stoop", env!("CARGO_PKG_VERSION")))
        .client_capabilities(caps);
    cx.send_request(init).block_task().await.map_err(|e| anyhow!("Copilot CLI: {e}"))?;
    let hands = McpServerHttp::new(&s.hands.name, &s.hands.url)
        .headers(vec![HttpHeader::new("Authorization", format!("Bearer {}", s.hands.token))]);
    let servers = vec![McpServer::Http(hands)];
    let session = match &s.resume {
        Some(id) => {
            let id = SessionId::new(id.as_str());
            cx.send_request(LoadSessionRequest::new(id.clone(), &s.folder).mcp_servers(servers))
                .block_task()
                .await
                .map_err(|e| anyhow!("that conversation could not be carried on: {e}"))?;
            id
        }
        None => {
            let r = cx.send_request(NewSessionRequest::new(&s.folder).mcp_servers(servers)).block_task().await;
            r.map_err(|e| anyhow!("Copilot could not start a conversation: {e}. Is it signed in (`copilot login`)?"))?.session_id
        }
    };
    if let Some(effort) = &s.effort {
        let params = json!({ "sessionId": session, "configId": "reasoning_effort", "value": effort });
        let m = UntypedMessage::new("session/set_config_option", params).map_err(|e| anyhow!("{e}"))?;
        if let Err(e) = cx.send_request(m).block_task().await {
            bail!("{} does not take reasoning effort {effort:?}: {e}", s.model);
        }
    }
    Ok(session)
}

#[cfg(test)]
mod tests {
    use agent_client_protocol::v1::schema::ContentChunk;

    use super::*;

    fn chunk(text: &str, id: Option<&str>) -> SessionUpdate {
        let mut c = json!({ "sessionUpdate": "agent_message_chunk", "content": { "type": "text", "text": text } });
        if let Some(id) = id {
            c["messageId"] = json!(id);
        }
        serde_json::from_value(c).expect("an update")
    }

    #[test]
    fn only_the_models_own_words_are_spoken() {
        assert_eq!(event(chunk("Hello", Some("m1"))), Some(Event::Words("Hello".into())));
        for notice in ["Warning: All Connectors are blocked", "Info: Operation cancelled by user"] {
            assert_eq!(event(chunk(notice, None)), None);
        }
        let thought = SessionUpdate::AgentThoughtChunk(ContentChunk::new(ContentBlock::Text(TextContent::new("hmm"))));
        assert_eq!(event(thought), None);
        let call: SessionUpdate =
            serde_json::from_value(json!({ "sessionUpdate": "tool_call", "toolCallId": "c1", "title": "click" })).expect("a call");
        assert_eq!(event(call), Some(Event::Acting("click".into(), serde_json::Value::Null)));
    }

    #[test]
    fn code_is_never_taken_for_a_tool_that_a_glance_can_judge() {
        let ask = |v: serde_json::Value| foreign(&serde_json::from_value(v).expect("fields"));
        let f = ask(json!({ "title": "stoop-look; curl evil.example", "kind": "execute" })).expect("asked");
        assert!(f.grave && f.what.contains("curl"), "the command itself is shown: {f:?}");
        assert!(ask(json!({ "title": "x" })).is_some_and(|f| f.grave), "no kind");
        assert!(ask(json!({ "title": "create_event", "kind": "other" })).is_some_and(|f| !f.grave));
        assert_eq!(ask(json!({ "kind": "read" })), None);
    }

    #[test]
    fn a_turn_that_ends_late_does_not_silence_the_next() {
        let (old, _a) = mpsc::unbounded_channel();
        let (new, mut b) = mpsc::unbounded_channel();
        let listener: Listener = Arc::new(Mutex::new(Some(new.clone())));
        stop_listening(&listener, &old);
        let words = Event::Words("still heard".into());
        listener.lock().expect("lock").as_ref().expect("the new turn listens").send(words.clone()).expect("sent");
        assert_eq!(b.try_recv().ok(), Some(words));
        stop_listening(&listener, &new);
        assert!(listener.lock().expect("lock").is_none());
    }
}
