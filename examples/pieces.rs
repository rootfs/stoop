//! Asks for things in pieces, as someone does who pauses, and measures how long
//! the answer to all of it takes once the last piece is there.
//!
//! ```sh
//! cargo run --release --example pieces -- [ROUNDS]
//! ```
//!
//! Each request is asked as when the user had not finished, and as if they had
//! cut in on an answer. The first piece
//! alone has another answer, so words meant for it are told apart. Nothing is
//! spoken.
#![allow(clippy::unwrap_used, clippy::print_stdout, missing_docs)]

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use stoop::assistant::{Assistant, prepare};
use stoop::config::Config;
use stoop_app::talk::{Brain as _, Job, Request};
use stoop_core::agent::{AgentEvent, AgentUi, CountdownEnd};
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

/// The pieces, a word of the right answer, and one of the answer to the first.
/// The first four have a short answer to the first piece, the others a long one.
const ASKED: &[(&[&str], &str, &str)] = &[
    (&["What is the capital of France,", "no, I mean of Australia?"], "canberra", "paris"),
    (&["Who painted the Mona Lisa,", "or rather, who painted The Night Watch?"], "rembrandt", "leonardo"),
    (&["Can you help me with something,", "namely, what is seven times eight?"], "56|fifty", "of course"),
    (&["I would like to know,", "how many legs does a spider have?"], "eight|8", "what would"),
    (&["Tell me a long story about a fox,", "or no,", "just tell me what seven times six is."], "42|forty", "fox"),
    (&["Explain in detail how photosynthesis works,", "or just name the gas that plants take in."], "carbon dioxide", "chlorophyll"),
    (&["Go through the history of Rome step by step,", "well, just tell me who its first emperor was."], "augustus", "romulus"),
    (&["Compare Python and Rust at length,", "or only tell me which of them has a borrow checker."], "rust", "garbage"),
];
const GAPS: [u64; 2] = [800, 1800];

#[derive(Default)]
struct Ear(Mutex<Vec<(Instant, String)>>);

#[async_trait]
impl AgentUi for Ear {
    async fn say(&self, t: &str) {
        self.0.lock().unwrap().push((Instant::now(), t.into()));
    }
    fn speak_delta(&self, t: &str) -> bool {
        self.0.lock().unwrap().push((Instant::now(), t.into()));
        true
    }
    async fn countdown(&self, _: &str, _: u32, _: CancellationToken) -> CountdownEnd {
        CountdownEnd::Stopped
    }
    fn event(&self, _: AgentEvent) {}
}

fn main() -> anyhow::Result<()> {
    if let Some(code) = stoop_app::identity::relaunch_as_own_app()? {
        std::process::exit(code);
    }
    let rounds = std::env::args().nth(1).and_then(|n| n.parse().ok()).unwrap_or(1);
    let config = Config::load()?;
    stoop::path::adopt(&config.copilot)?;
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "stoop=debug,stoop_core=debug".into()))
        .init();
    let work = std::thread::spawn(move || tokio::runtime::Builder::new_multi_thread().enable_all().build()?.block_on(ask(rounds, config)));
    stoop_app::speech::main_loop(|| work.is_finished());
    work.join().unwrap()
}

/// Which way comes first, so that neither always follows the other.
fn coin(round: usize, gap: usize, case: usize) -> bool {
    use std::hash::{BuildHasher as _, RandomState};
    RandomState::new().hash_one((round, gap, case)) & 1 == 1
}

async fn ask(rounds: usize, config: Config) -> anyhow::Result<()> {
    let (stack, boundary) = prepare(&config).await?;
    let assistant = Arc::new(Assistant::new(stack.clone(), config, boundary));
    assistant.warm_up(stack.platform.clone()).await?;
    println!("how,gap,case,first,all,right,stale,text");
    for round in 0..rounds {
        for (g, gap) in GAPS.iter().enumerate() {
            for (c, (pieces, right, stale)) in ASKED.iter().enumerate() {
                let begins = usize::from(coin(round, g, c));
                for k in 0..2 {
                    let how = ["went on", "stopped"][(k + begins) % 2];
                    let mut before: Option<CancellationToken> = None;
                    for n in 1..=pieces.len() {
                        if let Some(cancel) = before.take() {
                            tokio::time::sleep(Duration::from_millis(*gap)).await;
                            cancel.cancel();
                        }
                        let (ear, cancel) = (Arc::new(Ear::default()), CancellationToken::new());
                        let last = n == pieces.len();
                        let (steer_tx, steer) = mpsc::unbounded_channel();
                        let job = Job {
                            request: Request::Text(pieces[..n].join(" ")),
                            steer,
                            cancel: cancel.clone(),
                            went_on: Arc::new(AtomicBool::new(how == "went on" && !last)),
                            user_speaking: watch::channel(false).1,
                            platform: stack.platform.clone(),
                            ui: ear.clone(),
                        };
                        let (a, t) = (assistant.clone(), Instant::now());
                        let running = tokio::spawn(async move {
                            let _steer = steer_tx;
                            a.run(job).await
                        });
                        if !last {
                            before = Some(cancel);
                            continue;
                        }
                        let _ = tokio::time::timeout(Duration::from_secs(90), running).await;
                        let all = t.elapsed().as_secs_f64();
                        let heard = ear.0.lock().unwrap().clone();
                        let first = heard.iter().find(|h| !h.1.trim().is_empty()).map_or(-1.0, |h| (h.0 - t).as_secs_f64());
                        let text: String = heard.into_iter().map(|h| h.1).collect::<Vec<_>>().join(" ").replace('\n', " ");
                        let low = text.to_lowercase();
                        let has = |w: &str| w.split('|').any(|w| low.contains(w));
                        println!("{how},{gap},{c},{first:.2},{all:.2},{},{},{text:?}", has(right), has(stale));
                    }
                    tokio::time::sleep(Duration::from_millis(1500)).await;
                }
            }
        }
    }
    Ok(())
}
