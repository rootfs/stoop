//! Does one typed request with nobody there to answer, and says how it went.
//!
//! ```sh
//! echo "make the first row bold" | once SECONDS
//! ```
//!
//! For measuring it on tasks: what is asked comes in, what was done stays, and
//! the last line that goes out is JSON with what it said and how long it took.
//! It is the assistant as it ships, without the voice.
#![allow(clippy::unwrap_used, clippy::print_stdout, missing_docs)]

use std::io::Read as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use stoop::assistant::{Assistant, prepare};
use stoop::config::Config;
use stoop::doing::Watch;
use stoop_app::talk::{Brain as _, Job, Request};
use stoop_core::agent::{AgentEvent, AgentUi, CountdownEnd};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

#[derive(Default)]
struct Page(Mutex<Vec<String>>);

#[async_trait]
impl AgentUi for Page {
    async fn say(&self, t: &str) {
        self.0.lock().unwrap().push(t.into());
    }
    // Nobody is there to stop it.
    async fn countdown(&self, _: &str, seconds: u32, cancel: CancellationToken) -> CountdownEnd {
        tokio::select! {
            () = cancel.cancelled() => CountdownEnd::Stopped,
            () = tokio::time::sleep(Duration::from_secs(seconds.into())) => CountdownEnd::Elapsed,
        }
    }
    fn event(&self, _: AgentEvent) {}
}

fn main() -> anyhow::Result<()> {
    let most = Duration::from_secs(std::env::args().nth(1).and_then(|n| n.parse().ok()).unwrap_or(600));
    let mut asked = String::new();
    std::io::stdin().read_to_string(&mut asked)?;
    let config = Config::load()?;
    stoop::path::adopt(&config.copilot)?;
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "stoop=debug,stoop_core=debug".into()))
        .init();
    let work = std::thread::spawn(move || tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(once(asked, most, config)));
    stoop_app::speech::main_loop(|| work.is_finished());
    work.join().unwrap()
}

async fn once(asked: String, most: Duration, config: Config) -> anyhow::Result<()> {
    let (stack, boundary) = prepare(&config).await?;
    let watch = Arc::new(Watch::default());
    let assistant = Assistant::new(stack.clone(), config, boundary).watched(watch.clone());
    assistant.warm_up(stack.platform.clone()).await?;
    println!("{}", serde_json::json!({ "ready": assistant.session() }));
    let (page, start) = (Arc::new(Page::default()), Instant::now());
    let mut request = Request::Text(asked);
    let (mut outcomes, mut in_time) = (Vec::new(), true);
    loop {
        let (_steer, steer) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let job = Job {
            request,
            steer,
            cancel: cancel.clone(),
            went_on: Arc::default(),
            user_speaking: watch::channel(false).1,
            platform: stack.platform.clone(),
            ui: page.clone(),
        };
        let run = assistant.run(job);
        tokio::pin!(run);
        let o = tokio::select! {
            o = &mut run => o,
            () = tokio::time::sleep(most.saturating_sub(start.elapsed())) => {
                in_time = false;
                cancel.cancel();
                run.await
            }
        };
        outcomes.push(format!("{o:?}"));
        while in_time && !assistant.has_news() && !watch.at_work().is_empty() {
            tokio::time::sleep(Duration::from_millis(100)).await;
            in_time = start.elapsed() < most;
        }
        if !in_time || !assistant.has_news() {
            break;
        }
        request = Request::News;
    }
    assistant.stop_helpers();
    let said = page.0.lock().unwrap().join(" ");
    println!("{}", serde_json::json!({ "seconds": start.elapsed().as_secs_f64(), "in_time": in_time, "said": said, "outcomes": outcomes }));
    Ok(())
}
