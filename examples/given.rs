//! Shows a picture as it would be sent, without sending it: `given IN OUT.jpg`.
#![allow(clippy::unwrap_used, clippy::print_stdout)]

use stoop::assistant::prepare;
use stoop::config::Config;
use stoop_core::agent::WholeScreen;
use stoop_core::safety::Checks;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let (from, to) = (args.next().unwrap(), args.next().unwrap());
    // Without the reviewer, Copilot is not even started.
    let (stack, boundary) = prepare(&Config { safety: Checks::Quick, ..Config::default() }).await?;
    let frame = stoop::given::upright(&std::fs::read(from)?)?;
    let size = stoop::given::sent_size(&frame);
    let start = std::time::Instant::now();
    let lines = stack.platform.screen().unwrap().read_text(&frame).await?;
    let read = start.elapsed();
    let (sent, written) = boundary.given(&WholeScreen { frame, lines }, size).await.map_err(anyhow::Error::msg)?;
    println!("{size:?}, {} KB, read in {read:?}, all in {:?}\n{written}", sent.len() / 1024, start.elapsed());
    std::fs::write(to, sent)?;
    Ok(())
}
