//! Transport selection (design §6.1): every model interaction is tried on a
//! realtime session first, then as a streamed response, and only then as a
//! single request. [`Ladder`] walks the rungs; [`RealtimeChat`] lets the
//! agent loop run its steps on the live voice session.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use tokio::sync::mpsc::error::TryRecvError;
use tokio_util::sync::CancellationToken;

use crate::model::{
    ChatDelta, ChatModel, ChatRequest, DeltaStream, Message, ModelCaps, ModelError, ModelResult, Part, Pcm,
    RealtimeCommand, RealtimeEvent, RealtimeSession, ResponseStatus, Role, Transport,
};

/// One chat model reached through several transports, best first.
pub struct Ladder {
    id: String,
    rungs: Vec<(Transport, Arc<dyn ChatModel>)>,
    used: Mutex<Option<Transport>>,
}

impl std::fmt::Debug for Ladder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let rungs: Vec<_> = self.rungs.iter().map(|(t, m)| (*t, m.id().to_owned())).collect();
        f.debug_struct("Ladder").field("rungs", &rungs).finish_non_exhaustive()
    }
}

impl Ladder {
    /// Rungs are sorted by transport preference regardless of the order given.
    pub fn new(mut rungs: Vec<(Transport, Arc<dyn ChatModel>)>) -> Self {
        rungs.sort_by_key(|(t, _)| *t);
        let id = rungs.first().map(|(_, m)| m.id().to_owned()).unwrap_or_default();
        Self { id, rungs, used: Mutex::new(None) }
    }

    /// The transport that served the last request.
    pub fn transport(&self) -> Option<Transport> {
        *self.used.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[async_trait]
impl ChatModel for Ladder {
    fn id(&self) -> &str {
        &self.id
    }

    fn caps(&self) -> ModelCaps {
        self.rungs.iter().fold(ModelCaps::default(), |a, (_, m)| {
            let c = m.caps();
            ModelCaps {
                vision: a.vision || c.vision,
                audio_in: a.audio_in || c.audio_in,
                tools: a.tools || c.tools,
                json_schema: a.json_schema || c.json_schema,
                logprobs: a.logprobs || c.logprobs,
                realtime: a.realtime || c.realtime,
            }
        })
    }

    async fn stream(&self, req: ChatRequest, cancel: CancellationToken) -> ModelResult<DeltaStream> {
        let mut last = ModelError::Unsupported("no transport configured".into());
        for (transport, model) in &self.rungs {
            match model.stream(req.clone(), cancel.clone()).await {
                Ok(s) => {
                    *self.used.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(*transport);
                    return Ok(s);
                }
                Err(e) if e.falls_through() => {
                    tracing::debug!(?transport, error = %e, "transport unavailable, trying the next");
                    last = e;
                }
                Err(e) => return Err(e),
            }
        }
        Err(last)
    }
}

struct Bridge {
    session: RealtimeSession,
    /// Messages of the agent's conversation already held by the session.
    synced: Option<usize>,
    /// Set once the session and the conversation diverge; the ladder then
    /// serves the rest of the task over HTTP with the full history.
    detached: bool,
}

/// The agent's chat model on a realtime session that has just committed the
/// user's spoken request. The server keeps the conversation, so each step
/// sends only what is new: the tool outputs (with the new screen outline
/// appended to the last one) and the new screenshot.
///
/// The protocol starts turns from audio, so the first step carries the
/// screenshot but not the outline; later steps carry both. A typed message,
/// different instructions or tools, or any failure detaches the bridge and
/// returns [`ModelError::Unsupported`], so the next rung takes over.
pub struct RealtimeChat {
    id: String,
    caps: ModelCaps,
    bridge: Arc<tokio::sync::Mutex<Bridge>>,
    /// Receives the model's own speech when it is the selected voice.
    voice: Option<tokio::sync::mpsc::Sender<Pcm>>,
}

impl std::fmt::Debug for RealtimeChat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RealtimeChat").field("id", &self.id).finish_non_exhaustive()
    }
}

impl RealtimeChat {
    pub fn after_spoken_turn(
        id: impl Into<String>,
        caps: ModelCaps,
        session: RealtimeSession,
        voice: Option<tokio::sync::mpsc::Sender<Pcm>>,
    ) -> Self {
        let caps = ModelCaps { realtime: true, vision: caps.vision && session.caps.input_image, ..caps };
        Self {
            id: id.into(),
            caps,
            bridge: Arc::new(tokio::sync::Mutex::new(Bridge { session, synced: None, detached: false })),
            voice,
        }
    }

    /// Returns the session once the agent no longer needs it.
    pub fn into_session(self) -> Option<RealtimeSession> {
        Arc::into_inner(self.bridge).map(|b| b.into_inner().session)
    }
}

fn unsupported(why: &str) -> ModelError {
    ModelError::Unsupported(why.to_owned())
}

fn images(m: &Message) -> Vec<RealtimeCommand> {
    m.parts
        .iter()
        .filter_map(|p| match p {
            Part::Image { mime, data } => Some(RealtimeCommand::Image { mime: mime.clone(), data: data.clone() }),
            _ => None,
        })
        .collect()
}

/// The commands that bring the session up to date with `messages`.
fn plan(b: &Bridge, req: &ChatRequest) -> Result<Vec<RealtimeCommand>, ModelError> {
    let cfg = &b.session.config;
    let msgs = &req.messages;
    match b.synced {
        None => {
            let system = msgs.first().filter(|m| m.role == Role::System).map(Message::text_content);
            if system.as_deref() != Some(cfg.instructions.as_str()) || req.tools != cfg.tools {
                return Err(unsupported("the session was opened with other instructions or tools"));
            }
            if req.json_schema.is_some() {
                return Err(unsupported("structured output"));
            }
            let last = msgs.last().filter(|m| m.role == Role::User).ok_or_else(|| unsupported("no user turn"))?;
            let cmds = images(last);
            if !cmds.is_empty() && !b.session.caps.input_image {
                return Err(unsupported("images"));
            }
            Ok(cmds)
        }
        Some(n) => {
            let mut new = msgs.get(n..).ok_or_else(|| unsupported("the conversation was rewritten"))?;
            if new.first().is_some_and(|m| m.role == Role::Assistant) {
                new = &new[1..];
            }
            let tools: Vec<&Message> = new.iter().take_while(|m| m.role == Role::Tool).collect();
            let rest = &new[tools.len()..];
            let observation = match rest {
                [] => None,
                [m] if m.role == Role::User => Some(m),
                _ => return Err(unsupported("a new user message")),
            };
            if tools.is_empty() {
                return Err(unsupported("a turn without tool outputs"));
            }
            let mut cmds = Vec::new();
            let last = tools.len() - 1;
            for (i, t) in tools.iter().enumerate() {
                let call_id = t.tool_call_id.clone().ok_or_else(|| unsupported("a tool result without a call id"))?;
                let mut output = t.text_content();
                if i == last && let Some(o) = observation {
                    let text = o.text_content();
                    if !text.is_empty() {
                        output.push_str("\n\n");
                        output.push_str(&text);
                    }
                }
                cmds.push(RealtimeCommand::ToolOutput { call_id, output });
            }
            if let Some(o) = observation {
                let imgs = images(o);
                if !imgs.is_empty() && !b.session.caps.input_image {
                    return Err(unsupported("images"));
                }
                cmds.extend(imgs);
            }
            Ok(cmds)
        }
    }
}

#[async_trait]
impl ChatModel for RealtimeChat {
    fn id(&self) -> &str {
        &self.id
    }

    fn caps(&self) -> ModelCaps {
        self.caps
    }

    async fn stream(&self, req: ChatRequest, cancel: CancellationToken) -> ModelResult<DeltaStream> {
        let mut b = self.bridge.clone().lock_owned().await;
        if b.detached {
            return Err(unsupported("the session left this conversation"));
        }
        let cmds = match plan(&b, &req) {
            Ok(c) => c,
            Err(e) => {
                b.detached = true;
                return Err(e);
            }
        };
        // Events left over from the spoken turn (commit acknowledgements).
        loop {
            match b.session.events.try_recv() {
                Ok(RealtimeEvent::Error { code, message }) => {
                    b.detached = true;
                    return Err(ModelError::Protocol(format!("{code}: {message}")));
                }
                Ok(_) => {}
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    b.detached = true;
                    return Err(ModelError::Unreachable("the realtime session closed".into()));
                }
            }
        }
        for c in cmds.into_iter().chain([RealtimeCommand::Respond]) {
            if b.session.commands.send(c).await.is_err() {
                b.detached = true;
                return Err(ModelError::Unreachable("the realtime session closed".into()));
            }
        }
        b.synced = Some(req.messages.len());
        let voice = self.voice.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(64);
        tokio::spawn(async move {
            let fail = |b: &mut Bridge| b.detached = true;
            loop {
                let ev = tokio::select! {
                    () = cancel.cancelled() => {
                        let _ = b.session.commands.send(RealtimeCommand::Cancel).await;
                        // Let the server settle so the next turn starts clean.
                        let settle = tokio::time::timeout(std::time::Duration::from_secs(2), async {
                            while let Some(ev) = b.session.events.recv().await {
                                if matches!(ev, RealtimeEvent::ResponseDone { .. }) { return true; }
                            }
                            false
                        }).await;
                        if !matches!(settle, Ok(true)) { fail(&mut b); }
                        let _ = tx.send(Err(ModelError::Cancelled)).await;
                        return;
                    }
                    ev = b.session.events.recv() => ev,
                };
                let out = match ev {
                    None => {
                        fail(&mut b);
                        Err(ModelError::Unreachable("the realtime session closed".into()))
                    }
                    Some(RealtimeEvent::Text(t)) => Ok(ChatDelta::Text(t)),
                    Some(RealtimeEvent::ToolCall(c)) => Ok(ChatDelta::ToolCall(c)),
                    Some(RealtimeEvent::Audio(pcm)) => {
                        if let Some(v) = &voice {
                            let _ = v.send(pcm).await;
                        }
                        continue;
                    }
                    Some(RealtimeEvent::ResponseDone { status, usage }) => {
                        match status {
                            ResponseStatus::Completed | ResponseStatus::Incomplete => {
                                if let Some(u) = usage {
                                    let _ = tx.send(Ok(ChatDelta::Usage(u))).await;
                                }
                            }
                            ResponseStatus::Cancelled => {
                                fail(&mut b);
                                let _ = tx.send(Err(ModelError::Cancelled)).await;
                            }
                            ResponseStatus::Failed => {
                                fail(&mut b);
                                let _ = tx.send(Err(ModelError::Protocol("the realtime reply failed".into()))).await;
                            }
                        }
                        return;
                    }
                    Some(RealtimeEvent::Error { code, message }) => {
                        fail(&mut b);
                        Err(ModelError::Protocol(format!("{code}: {message}")))
                    }
                    Some(_) => continue,
                };
                let stop = out.is_err();
                if tx.send(out).await.is_err() || stop {
                    if !stop {
                        // The consumer went away mid-reply: stop generating.
                        let _ = b.session.commands.send(RealtimeCommand::Cancel).await;
                        fail(&mut b);
                    }
                    return;
                }
            }
        });
        Ok(Box::pin(futures::stream::unfold(rx, |mut rx| async move { rx.recv().await.map(|x| (x, rx)) })))
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests {
    use futures::StreamExt;
    use tokio::sync::mpsc;

    use super::*;
    use crate::model::{RealtimeCaps, RealtimeConfig, ToolCall, ToolSpec, Usage, complete};

    struct Fixed(&'static str, Result<(), ModelError>);

    #[async_trait]
    impl ChatModel for Fixed {
        fn id(&self) -> &str {
            self.0
        }
        fn caps(&self) -> ModelCaps {
            ModelCaps::default()
        }
        async fn stream(&self, _: ChatRequest, _: CancellationToken) -> ModelResult<DeltaStream> {
            self.1.clone()?;
            Ok(Box::pin(futures::stream::iter([Ok(ChatDelta::Text(self.0.into()))])))
        }
    }

    fn rung(t: Transport, name: &'static str, r: Result<(), ModelError>) -> (Transport, Arc<dyn ChatModel>) {
        (t, Arc::new(Fixed(name, r)))
    }

    #[tokio::test]
    async fn the_ladder_prefers_realtime_then_stream_then_request() {
        let l = Ladder::new(vec![
            rung(Transport::Request, "request", Ok(())),
            rung(Transport::Stream, "stream", Ok(())),
            rung(Transport::Realtime, "realtime", Err(ModelError::Unsupported("typed".into()))),
        ]);
        let (text, _, _) = complete(&l, ChatRequest::default(), CancellationToken::new()).await.unwrap();
        assert_eq!(text, "stream");
        assert_eq!(l.transport(), Some(Transport::Stream));
    }

    #[tokio::test]
    async fn final_errors_do_not_fall_through() {
        for e in [ModelError::Cancelled, ModelError::Timeout, ModelError::Http { status: 500, body: String::new() }] {
            let l = Ladder::new(vec![rung(Transport::Stream, "s", Err(e.clone())), rung(Transport::Request, "r", Ok(()))]);
            assert!(complete(&l, ChatRequest::default(), CancellationToken::new()).await.is_err(), "{e}");
        }
    }

    fn spec() -> ToolSpec {
        ToolSpec { name: "click".into(), description: String::new(), parameters: serde_json::json!({}) }
    }

    type Log = Arc<std::sync::Mutex<Vec<RealtimeCommand>>>;

    /// A scripted server: each `Respond` plays the next reply; `Cancel` ends
    /// the reply in flight as cancelled. Nothing is emitted unprompted.
    fn session(replies: Vec<Vec<RealtimeEvent>>) -> (RealtimeSession, Log) {
        let (ctx, mut crx) = mpsc::channel::<RealtimeCommand>(64);
        let (etx, erx) = mpsc::channel(64);
        let config = RealtimeConfig { instructions: "sys".into(), tools: vec![spec()], ..Default::default() };
        let s = RealtimeSession { commands: ctx, events: erx, caps: RealtimeCaps { input_image: true, tools: true }, config };
        let log = Log::default();
        let seen = log.clone();
        tokio::spawn(async move {
            let mut replies = std::collections::VecDeque::from(replies);
            while let Some(c) = crx.recv().await {
                seen.lock().unwrap().push(c.clone());
                let out = match c {
                    RealtimeCommand::Respond => replies.pop_front().unwrap_or_default(),
                    RealtimeCommand::Cancel => {
                        vec![RealtimeEvent::ResponseDone { status: ResponseStatus::Cancelled, usage: None }]
                    }
                    _ => vec![],
                };
                for e in out {
                    let _ = etx.send(e).await;
                }
            }
        });
        (s, log)
    }

    fn done() -> RealtimeEvent {
        RealtimeEvent::ResponseDone { status: ResponseStatus::Completed, usage: None }
    }

    fn observation(text: &str) -> Message {
        Message {
            role: Role::User,
            parts: vec![Part::Image { mime: "image/png".into(), data: Arc::from(vec![1u8]) }, Part::Text { text: text.into() }],
            tool_calls: vec![],
            tool_call_id: None,
        }
    }

    fn drain(log: &Log) -> Vec<String> {
        log.lock().unwrap().drain(..).map(|c| format!("{c:?}")).collect()
    }

    #[tokio::test]
    async fn agent_steps_send_only_what_is_new() {
        let call = ToolCall { id: "c1".into(), name: "click".into(), arguments: "{}".into() };
        let first = vec![
            RealtimeEvent::Text("Opening".into()),
            RealtimeEvent::ToolCall(call.clone()),
            RealtimeEvent::ResponseDone { status: ResponseStatus::Completed, usage: Some(Usage::default()) },
        ];
        let (s, log) = session(vec![first, vec![done()]]);
        let chat = RealtimeChat::after_spoken_turn("omni", ModelCaps { vision: true, ..Default::default() }, s, None);
        let mut msgs = vec![Message::text(Role::System, "sys"), Message::text(Role::User, "User: open mail"), observation("e1 Mail")];
        let req = |m: &Vec<Message>| ChatRequest { messages: m.clone(), tools: vec![spec()], ..Default::default() };

        let (text, calls, _) = complete(&chat, req(&msgs), CancellationToken::new()).await.unwrap();
        assert_eq!((text.as_str(), calls), ("Opening", vec![call.clone()]));
        assert_eq!(drain(&log), ["Image(image/png, 1 bytes)", "Respond"]);

        msgs.push(Message::assistant("Opening".into(), vec![call]));
        msgs.push(Message::tool_result("c1", "Clicked."));
        msgs.push(observation("e2 Inbox"));
        complete(&chat, req(&msgs), CancellationToken::new()).await.unwrap();
        let sent: Vec<RealtimeCommand> = log.lock().unwrap().drain(..).collect();
        assert_eq!(sent.len(), 3, "{sent:?}");
        assert!(matches!(&sent[0], RealtimeCommand::ToolOutput { call_id, output } if call_id == "c1" && output == "Clicked.\n\ne2 Inbox"));
        assert!(matches!(&sent[1], RealtimeCommand::Image { .. }));
        assert!(matches!(&sent[2], RealtimeCommand::Respond));
    }

    #[tokio::test]
    async fn divergence_detaches_and_falls_through_for_good() {
        let (s, log) = session(vec![]);
        let chat = RealtimeChat::after_spoken_turn("omni", ModelCaps::default(), s, None);
        let other = ChatRequest {
            messages: vec![Message::text(Role::System, "different"), Message::text(Role::User, "hi")],
            tools: vec![spec()],
            ..Default::default()
        };
        assert!(matches!(chat.stream(other, CancellationToken::new()).await, Err(ModelError::Unsupported(_))));
        let same = ChatRequest {
            messages: vec![Message::text(Role::System, "sys"), Message::text(Role::User, "hi")],
            tools: vec![spec()],
            ..Default::default()
        };
        assert!(matches!(chat.stream(same, CancellationToken::new()).await, Err(ModelError::Unsupported(_))));
        tokio::task::yield_now().await;
        assert!(drain(&log).is_empty(), "nothing may reach a diverged session");
    }

    #[tokio::test]
    async fn a_typed_follow_up_is_not_sent_over_the_spoken_session() {
        let (s, log) = session(vec![vec![done()]]);
        let chat = RealtimeChat::after_spoken_turn("omni", ModelCaps::default(), s, None);
        let mut msgs = vec![Message::text(Role::System, "sys"), Message::text(Role::User, "hi")];
        let req = |m: &Vec<Message>| ChatRequest { messages: m.clone(), tools: vec![spec()], ..Default::default() };
        complete(&chat, req(&msgs), CancellationToken::new()).await.unwrap();
        drain(&log);
        msgs.push(Message::assistant("Hello".into(), vec![]));
        msgs.push(Message::text(Role::User, "now type this"));
        assert!(matches!(chat.stream(req(&msgs), CancellationToken::new()).await, Err(ModelError::Unsupported(_))));
        tokio::task::yield_now().await;
        assert!(drain(&log).is_empty());
    }

    #[tokio::test]
    async fn a_message_typed_during_a_task_is_not_dropped() {
        let call = ToolCall { id: "c1".into(), name: "click".into(), arguments: "{}".into() };
        let (s, log) = session(vec![vec![RealtimeEvent::ToolCall(call.clone()), done()]]);
        let chat = RealtimeChat::after_spoken_turn("omni", ModelCaps::default(), s, None);
        let mut msgs = vec![Message::text(Role::System, "sys"), Message::text(Role::User, "hi")];
        let req = |m: &Vec<Message>| ChatRequest { messages: m.clone(), tools: vec![spec()], ..Default::default() };
        complete(&chat, req(&msgs), CancellationToken::new()).await.unwrap();
        drain(&log);
        msgs.push(Message::assistant(String::new(), vec![call]));
        msgs.push(Message::tool_result("c1", "Clicked."));
        msgs.push(observation("e2 Inbox"));
        msgs.push(Message::text(Role::User, "actually, stop after this"));
        assert!(matches!(chat.stream(req(&msgs), CancellationToken::new()).await, Err(ModelError::Unsupported(_))));
        tokio::task::yield_now().await;
        assert!(drain(&log).is_empty());
    }

    #[tokio::test]
    async fn cancelling_a_reply_cancels_it_on_the_server() {
        // The reply never finishes on its own; only the cancel ends it.
        let (s, log) = session(vec![vec![RealtimeEvent::Text("Sure".into())]]);
        let chat = RealtimeChat::after_spoken_turn("omni", ModelCaps::default(), s, None);
        let msgs = vec![Message::text(Role::System, "sys"), Message::text(Role::User, "hi")];
        let cancel = CancellationToken::new();
        let mut st = chat.stream(ChatRequest { messages: msgs, tools: vec![spec()], ..Default::default() }, cancel.clone()).await.unwrap();
        assert!(matches!(st.next().await, Some(Ok(ChatDelta::Text(_)))));
        cancel.cancel();
        let end = tokio::time::timeout(std::time::Duration::from_secs(5), st.next()).await.expect("cancel must end the reply");
        assert!(matches!(end, Some(Err(ModelError::Cancelled))));
        assert_eq!(drain(&log), ["Respond", "Cancel"]);
        // The server settled, so the session is still usable.
        assert!(!chat.bridge.lock().await.detached);
    }
}
