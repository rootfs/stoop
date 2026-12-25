//! Reviews what an action would do against what the user asked for, by a model
//! at GitHub. What it is shown passes the same boundary as what the assistant
//! is shown.

use std::path::PathBuf;
use std::sync::Arc;

use agent_client_protocol::v1::schema::{ContentBlock, ImageContent, TextContent};
use anyhow::Result;
use async_trait::async_trait;
use base64::Engine;
use base64::engine::general_purpose::STANDARD as BASE64;
use stoop_core::safety::{AlignmentReviewer, GuardError, GuardResult, ListRequest, ReviewRequest, ReviewVerdict};
use stoop_models::CascadeReviewer;
use stoop_models::review::{PolicyReviewer, REVIEW_POLICY, list_policy, parse_cleared, parse_verdict};

use crate::aside::{Aside, Setup};
use crate::boundary::Boundary;

/// Clears what is plainly harmless, in well under a second once warm.
const QUICK: (&str, &str) = ("gpt-6.1-terra", "low");
/// Decides the rest: what does more than that, and what the quick one would
/// refuse, which it is too ready to do.
const CAREFUL: (&str, &str) = ("claude-sonnet-5.6", "low");

/// The quick one and the careful one, and the quick one for lists: told what to
/// answer for one action, it answers so for a list too.
pub struct Judge(CascadeReviewer, Arc<Reader>, Arc<Reader>, Arc<Reader>);

impl std::fmt::Debug for Judge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Judge").field(&self.1).field(&self.2).finish()
    }
}

impl Judge {
    pub fn new(command: PathBuf, folder: PathBuf, boundary: Arc<Boundary>) -> Self {
        let reader = |(model, effort): (&str, &str), name: &str, policy: String| {
            Arc::new(Reader::with(command.clone(), model.into(), Some(effort.into()), folder.join(name), boundary.clone(), policy))
        };
        let (quick, careful) = (reader(QUICK, "quick", REVIEW_POLICY.into()), reader(CAREFUL, "careful", REVIEW_POLICY.into()));
        Self(CascadeReviewer::new(quick.clone(), careful.clone()), quick, careful, reader(QUICK, "list", list_policy()))
    }

    /// Starts them, so that the first review does not wait for that.
    pub async fn ready(&self) -> Result<()> {
        tokio::try_join!(self.1.ready(), self.2.ready(), self.3.ready()).map(|_| ())
    }
}

#[async_trait]
impl AlignmentReviewer for Judge {
    fn sees(&self) -> bool {
        self.0.sees()
    }

    async fn review(&self, r: &ReviewRequest) -> GuardResult<ReviewVerdict> {
        self.0.review(r).await
    }

    async fn clear(&self, list: &ListRequest) -> GuardResult<Vec<usize>> {
        self.3.clear(list).await
    }
}

/// One model that reviews.
pub struct Reader {
    setup: Setup,
    boundary: Arc<Boundary>,
    aside: tokio::sync::OnceCell<Aside>,
}

impl std::fmt::Debug for Reader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Reader").field("model", &self.setup.model).finish_non_exhaustive()
    }
}

impl Reader {
    pub fn new(command: PathBuf, model: String, effort: Option<String>, folder: PathBuf, boundary: Arc<Boundary>) -> Self {
        Self::with(command, model, effort, folder, boundary, REVIEW_POLICY.into())
    }

    fn with(command: PathBuf, model: String, effort: Option<String>, folder: PathBuf, boundary: Arc<Boundary>, instructions: String) -> Self {
        let setup = Setup { command, model, effort, folder, agent: "review".into(), instructions };
        Self { setup, boundary, aside: tokio::sync::OnceCell::new() }
    }

    /// Starts it, so that the first review does not wait for that.
    pub async fn ready(&self) -> Result<&Aside> {
        self.aside.get_or_try_init(|| Aside::start(self.setup.clone())).await
    }
}

/// Reviews for one request see each other, and what one screen said cannot
/// reach the next request. What the user adds later comes after the first
/// line.
fn topic(user_request: &str) -> &str {
    user_request.lines().next().unwrap_or_default()
}

#[async_trait]
impl AlignmentReviewer for Reader {
    fn sees(&self) -> bool {
        true
    }

    async fn review(&self, r: &ReviewRequest) -> GuardResult<ReviewVerdict> {
        let failed = |e: anyhow::Error| GuardError(format!("{e:#}"));
        let shown = self.boundary.conceal(&PolicyReviewer::prompt(r)).await.map_err(GuardError)?;
        let aside = self.ready().await.map_err(failed)?;
        let start = std::time::Instant::now();
        let mut parts = vec![ContentBlock::Text(TextContent::new(shown))];
        for s in &r.sights {
            if let Some(p) = &s.picture {
                let jpeg = self.boundary.spot(p, s.at).await.map_err(GuardError)?;
                parts.push(ContentBlock::Image(ImageContent::new(BASE64.encode(jpeg), "image/jpeg")));
            }
        }
        let answer = aside.ask(topic(&r.user_request), parts).await.map_err(failed)?;
        tracing::debug!(model = %self.setup.model, ms = start.elapsed().as_millis(), pictures = r.sights.len(), "reviewed");
        let mut v = parse_verdict(&answer)?;
        v.reason = self.boundary.reveal(&v.reason);
        Ok(v)
    }

    async fn clear(&self, list: &ListRequest) -> GuardResult<Vec<usize>> {
        let failed = |e: anyhow::Error| GuardError(format!("{e:#}"));
        let shown = self.boundary.conceal(&PolicyReviewer::list_prompt(list)).await.map_err(GuardError)?;
        let aside = self.ready().await.map_err(failed)?;
        let start = std::time::Instant::now();
        let answer = aside.ask_text(topic(&list.user_request), shown).await.map_err(failed)?;
        let cleared = parse_cleared(&answer, list.actions.len())?;
        tracing::debug!(model = %self.setup.model, ms = start.elapsed().as_millis(), of = list.actions.len(), cleared = cleared.len(), "reviewed a list");
        Ok(cleared)
    }
}
