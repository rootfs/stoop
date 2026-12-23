//! Reviews what an action would do against what the user asked for, by a model
//! at GitHub. What it is shown passes the same boundary as what the assistant
//! is shown.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use async_trait::async_trait;
use stoop_core::safety::{AlignmentReviewer, GuardError, GuardResult, ReviewRequest, ReviewVerdict};
use stoop_models::CascadeReviewer;
use stoop_models::review::{PolicyReviewer, REVIEW_POLICY, parse_verdict};

use crate::aside::{Aside, Setup};
use crate::boundary::Boundary;

/// Clears what is plainly harmless, in well under a second once warm.
const QUICK: (&str, &str) = ("gpt-6.1-terra", "low");
/// Decides the rest: what does more than that, and what the quick one would
/// refuse, which it is too ready to do.
const CAREFUL: (&str, &str) = ("claude-sonnet-5.6", "low");

/// The quick one and the careful one.
pub struct Judge(CascadeReviewer, Arc<Reader>, Arc<Reader>);

impl std::fmt::Debug for Judge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Judge").field(&self.1).field(&self.2).finish()
    }
}

impl Judge {
    pub fn new(command: PathBuf, folder: PathBuf, boundary: Arc<Boundary>) -> Self {
        let reader = |(model, effort): (&str, &str), name: &str| {
            Arc::new(Reader::new(command.clone(), model.into(), Some(effort.into()), folder.join(name), boundary.clone()))
        };
        let (quick, careful) = (reader(QUICK, "quick"), reader(CAREFUL, "careful"));
        Self(CascadeReviewer::new(quick.clone(), careful.clone()), quick, careful)
    }

    /// Starts both, so that the first review does not wait for that.
    pub async fn ready(&self) -> Result<()> {
        tokio::try_join!(self.1.ready(), self.2.ready()).map(|_| ())
    }
}

#[async_trait]
impl AlignmentReviewer for Judge {
    async fn review(&self, r: &ReviewRequest) -> GuardResult<ReviewVerdict> {
        self.0.review(r).await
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
        let setup = Setup { command, model, effort, folder, agent: "review".into(), instructions: REVIEW_POLICY.into() };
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
fn topic(r: &ReviewRequest) -> &str {
    r.user_request.lines().next().unwrap_or_default()
}

#[async_trait]
impl AlignmentReviewer for Reader {
    async fn review(&self, r: &ReviewRequest) -> GuardResult<ReviewVerdict> {
        let failed = |e: anyhow::Error| GuardError(format!("{e:#}"));
        let shown = self.boundary.conceal(&PolicyReviewer::prompt(r)).await.map_err(GuardError)?;
        let aside = self.ready().await.map_err(failed)?;
        let start = std::time::Instant::now();
        let answer = aside.ask_text(topic(r), shown).await.map_err(failed)?;
        tracing::debug!(model = %self.setup.model, ms = start.elapsed().as_millis(), "reviewed");
        let mut v = parse_verdict(&answer)?;
        v.reason = self.boundary.reveal(&v.reason);
        Ok(v)
    }
}
