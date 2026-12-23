//! Lists the app actions from an `mcp.toml`, or runs one:
//! `cargo run -p stoop-mcp --example mcp-probe -- mcp.toml [id input]...`
//! (several calls run in one session, so element ids from one carry over).
#![allow(clippy::print_stdout)]

use stoop_mcp::{Config, McpActions};
use stoop_platform::AppActions;

#[tokio::main]
async fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("usage: mcp-probe <mcp.toml> [id input]...")?;
    let config = Config::load(std::path::Path::new(&path))?;
    let (actions, failed) = McpActions::start(&config).await;
    for (name, e) in failed {
        println!("FAILED {name}: {e}");
    }
    match args.next() {
        None => {
            for a in actions.list().await.map_err(|e| e.to_string())? {
                let ro = if actions.read_only(&a.id) { " [read-only]" } else { "" };
                println!("{}{ro}: {}", a.id, a.description);
            }
        }
        Some(first) => {
            let mut id = Some(first);
            while let Some(i) = id {
                let input = args.next().filter(|s| !s.is_empty());
                println!("{}", actions.run(&i, input).await.map_err(|e| e.to_string())?);
                id = args.next();
            }
        }
    }
    Ok(())
}
