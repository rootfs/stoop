//! Is speech over the assistant an interruption or a backchannel?
//!
//! Listeners say "mm-hm", "right", "yeah" while someone talks; that is not a
//! request to stop. A word list cannot tell "yeah" from "yeah, but…" or
//! handle every language, so the decision is a model's.

use std::sync::Arc;

use async_trait::async_trait;
use tokio_util::sync::CancellationToken;
use stoop_core::model::{ChatModel, ChatRequest, Message, ModelResult, Role, complete};

/// What speech over the assistant means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Interruption {
    /// The user wants the floor: stop talking.
    Interrupt,
    /// Acknowledgement only: keep talking.
    Backchannel,
}

/// What the judge sees.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct JudgeContext {
    /// What the user has said so far over the assistant.
    pub user_said: String,
    /// Whether the user has stopped speaking (`user_said` is final).
    pub user_finished: bool,
    /// What the assistant had said up to the moment the user spoke.
    pub assistant_said: String,
}

#[async_trait]
pub trait InterruptionJudge: Send + Sync {
    async fn judge(
        &self,
        context: &JudgeContext,
        cancel: CancellationToken,
    ) -> ModelResult<Interruption>;
}

const SYSTEM: &str = "You watch a spoken conversation between a user and a voice assistant. \
While the assistant was talking, the user said something. Decide whether the user wants the \
assistant to stop and listen (INTERRUPT), or is only acknowledging, agreeing or showing they \
follow along without wanting the floor (BACKCHANNEL), such as \"mm-hm\", \"right\", \"okay\", \
\"yeah\" or \"I see\" in any language. Questions, objections, corrections, commands, a new \
topic, or a backchannel word followed by more content are INTERRUPT. If the user may still be \
speaking and their words so far could start a longer sentence, answer INTERRUPT only if the \
words already show they want the floor. Answer with exactly one word: INTERRUPT or BACKCHANNEL.";

/// An [`InterruptionJudge`] backed by a small, fast chat model.
#[derive(Clone)]
pub struct ChatJudge {
    model: Arc<dyn ChatModel>,
    /// Assistant context kept for the prompt, in characters (most recent).
    pub context_chars: usize,
}

impl std::fmt::Debug for ChatJudge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatJudge")
            .field("model", &self.model.id())
            .finish()
    }
}

impl ChatJudge {
    pub fn new(model: Arc<dyn ChatModel>) -> Self {
        Self {
            model,
            context_chars: 400,
        }
    }

    fn request(&self, ctx: &JudgeContext) -> ChatRequest {
        let said = &ctx.assistant_said;
        let skip = said.chars().count().saturating_sub(self.context_chars);
        let tail: String = said.chars().skip(skip).collect();
        let status = if ctx.user_finished {
            "has stopped speaking"
        } else {
            "may still be speaking"
        };
        let user = format!(
            "Assistant (cut off here): \"{}{tail}\"\nUser ({status}): \"{}\"\nAnswer:",
            if skip > 0 { "…" } else { "" },
            ctx.user_said.trim()
        );
        ChatRequest {
            messages: vec![
                Message::text(Role::System, SYSTEM),
                Message::text(Role::User, user),
            ],
            temperature: Some(0.0),
            max_tokens: Some(4),
            ..ChatRequest::default()
        }
    }
}

/// Reads the verdict from a reply. Anything unclear interrupts: wrongly
/// keeping talking over the user is worse than stopping for an "mm-hm".
pub fn parse_verdict(reply: &str) -> Interruption {
    let word: String = reply
        .trim()
        .chars()
        .take_while(|c| c.is_alphabetic())
        .collect();
    if word.eq_ignore_ascii_case("backchannel") {
        Interruption::Backchannel
    } else {
        Interruption::Interrupt
    }
}

#[async_trait]
impl InterruptionJudge for ChatJudge {
    async fn judge(
        &self,
        context: &JudgeContext,
        cancel: CancellationToken,
    ) -> ModelResult<Interruption> {
        let (text, _, _) = complete(self.model.as_ref(), self.request(context), cancel).await?;
        Ok(parse_verdict(&text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use std::sync::Mutex;
    use stoop_core::model::{ChatDelta, DeltaStream, ModelCaps, ModelError};

    struct Fake {
        reply: Result<&'static str, ModelError>,
        seen: Mutex<Vec<ChatRequest>>,
    }

    #[async_trait]
    impl ChatModel for Fake {
        fn id(&self) -> &str {
            "fake"
        }
        fn caps(&self) -> ModelCaps {
            ModelCaps::default()
        }
        async fn stream(
            &self,
            req: ChatRequest,
            _cancel: CancellationToken,
        ) -> ModelResult<DeltaStream> {
            self.seen.lock().unwrap().push(req);
            let reply = self.reply.clone()?;
            Ok(futures::stream::iter([Ok(ChatDelta::Text(reply.to_owned()))]).boxed())
        }
    }

    fn judge(reply: Result<&'static str, ModelError>) -> (ChatJudge, Arc<Fake>) {
        let fake = Arc::new(Fake {
            reply,
            seen: Mutex::new(Vec::new()),
        });
        (ChatJudge::new(fake.clone()), fake)
    }

    #[test]
    fn verdict_parsing_defaults_to_interrupt() {
        assert_eq!(parse_verdict(" BACKCHANNEL"), Interruption::Backchannel);
        assert_eq!(parse_verdict("Backchannel."), Interruption::Backchannel);
        assert_eq!(parse_verdict("INTERRUPT"), Interruption::Interrupt);
        assert_eq!(
            parse_verdict("backchannel-ish? no"),
            Interruption::Backchannel
        );
        assert_eq!(parse_verdict(""), Interruption::Interrupt);
        assert_eq!(parse_verdict("maybe"), Interruption::Interrupt);
    }

    #[tokio::test]
    async fn chat_judge_asks_with_recent_context() {
        let (j, fake) = judge(Ok("BACKCHANNEL"));
        let ctx = JudgeContext {
            user_said: " mm-hm ".into(),
            user_finished: true,
            assistant_said: format!("{}the end", "x".repeat(1000)),
        };
        assert_eq!(
            j.judge(&ctx, CancellationToken::new()).await.unwrap(),
            Interruption::Backchannel
        );
        let req = fake.seen.lock().unwrap().pop().unwrap();
        let prompt = req.messages[1].text_content();
        assert!(prompt.contains("\"mm-hm\""), "{prompt}");
        assert!(prompt.contains("has stopped speaking"));
        assert!(prompt.contains("the end\""));
        assert!(prompt.len() < 600, "context is bounded");
        assert_eq!(req.temperature, Some(0.0));
    }

    #[tokio::test]
    async fn chat_judge_propagates_model_errors() {
        let (j, _) = judge(Err(ModelError::Timeout));
        assert!(
            j.judge(&JudgeContext::default(), CancellationToken::new())
                .await
                .is_err()
        );
    }
}
