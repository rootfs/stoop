//! `stoop`: talk to your Mac and have it done.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand};
use stoop::aside::{self, Aside};
use stoop::assistant::{Assistant, prepare};
use stoop::config::Config;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use stoop_app::demo;
use stoop_app::permissions::{self, App};
use stoop_app::talk::{self, Brain, ConfirmKind, Job, Request, TalkEvent, TalkOptions};
use stoop_app::term::{Input, TerminalUi};
use stoop_app::stack;
use stoop_core::agent::{Outcome, StopReason};
use stoop_core::safety::Checks;

const STOOP: App = App {
    name: "Stoop",
    bundle_id: "app.stoop",
    command: "stoop permissions",
    audio: "Audio stays on this Mac.",
    screen: "What it shows goes to the model you chose, without private apps and personal data.",
};

/// Judges the windows of a demo for the synthetic user, who has to be harder
/// to please than to be.
const VIEWER: &str = "claude-sonnet-5.6";

#[derive(Parser)]
#[command(name = "stoop", version, about = "Talk to your Mac and have it done")]
struct Cli {
    /// Without one, the app with its panel.
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Args)]
struct Choices {
    /// The GitHub-hosted model that does the thinking.
    #[arg(long)]
    model: Option<String>,
    /// Its reasoning effort; "none" answers soonest.
    #[arg(long)]
    effort: Option<String>,
    /// Carry on an earlier conversation, by its id.
    #[arg(long, value_name = "ID")]
    resume: Option<String>,
    /// Work in this app only; may be repeated. Default: any app.
    #[arg(long = "app", value_name = "NAME")]
    apps: Vec<String>,
    /// Check every action but perform none.
    #[arg(long)]
    dry_run: bool,
    /// How much is checked before an action runs.
    #[arg(long, value_enum)]
    safety: Option<Safety>,
    /// Seconds a risky action waits for you to stop it.
    #[arg(long)]
    countdown: Option<u32>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Safety {
    /// Rules, detectors, and a model that reviews each risky action.
    Full,
    /// Rules and detectors only.
    Quick,
    /// Nothing waits and nothing asks.
    Off,
}

#[derive(Subcommand)]
enum Command {
    /// A spoken conversation you can cut into at any time.
    Talk {
        #[command(flatten)]
        choices: Choices,
    },
    /// The same by typing. Without a request, until end of input.
    Ask {
        request: Vec<String>,
        /// Ask about this picture, a PNG or JPEG, such as a screenshot of your
        /// phone. Personal data found in it is painted over before it is sent.
        #[arg(long, value_name = "FILE", requires = "request")]
        picture: Option<std::path::PathBuf>,
        #[command(flatten)]
        choices: Choices,
    },
    /// Let your iPhone ask, with the Stoop app on it. Until you press Ctrl-C,
    /// phones that you let in can have this Mac do things. What is risky waits
    /// for a tap on the phone.
    Phone {
        /// Show the code that lets in one more phone.
        #[arg(long)]
        pair: bool,
        /// First forget every phone that was let in.
        #[arg(long)]
        forget: bool,
        /// The address to be reached at, such as the one of a private network.
        #[arg(long, value_name = "IP:PORT", default_value_t = std::net::SocketAddr::from(([0, 0, 0, 0], stoop::phone::PORT)))]
        listen: std::net::SocketAddr,
        #[command(flatten)]
        choices: Choices,
    },
    /// Record a demo: a synthetic user asks, by voice and through a virtual
    /// microphone, for a tutorial in Keynote about a page in a Chrome Guest
    /// window. Only those two windows and both voices are recorded.
    Demo {
        #[command(flatten)]
        choices: Choices,
        /// Page the Chrome Guest window opens on.
        #[arg(long, default_value = demo::START_URL)]
        url: String,
        /// Stop after this many minutes.
        #[arg(long, default_value_t = 25)]
        max_minutes: u64,
        /// Folder for the take (default: ~/Movies/Stoop Demo/take-<time>).
        #[arg(long)]
        out: Option<std::path::PathBuf>,
        /// Also draw the captions into the picture.
        #[arg(long)]
        burn_captions: bool,
    },
    /// Show what macOS lets Stoop do, and ask for anything missing.
    Permissions {
        /// Only show the current state.
        #[arg(long)]
        status: bool,
    },
}

fn main() -> Result<()> {
    if let Some(code) = stoop_app::identity::relaunch_as_own_app()? {
        std::process::exit(code);
    }
    stoop::path::adopt(&Config::load()?.copilot)?;
    tracing_subscriber::fmt()
        .with_writer(std::io::stderr)
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "warn,ort=error".into()))
        .init();
    match Cli::parse().command {
        None => stoop::ui::run(Config::load()?),
        Some(c) => {
            if !matches!(c, Command::Permissions { .. }) {
                stoop::notice::ask_in_terminal()?;
            }
            // The voice of macOS needs the main thread to itself.
            let work = std::thread::spawn(|| {
                let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
                let done = runtime.block_on(run(c));
                // It may still wait for a line in the terminal.
                runtime.shutdown_timeout(std::time::Duration::from_secs(2));
                done
            });
            stoop_app::speech::main_loop(|| work.is_finished());
            work.join().unwrap_or_else(|e| std::panic::resume_unwind(e))
        }
    }
}

fn configured(c: Choices) -> Result<Config> {
    let mut config = Config::load()?;
    if let Some(m) = c.model {
        config.model = m;
        // Not every model takes every effort, so a default is not assumed.
        config.effort = c.effort.clone();
    }
    if c.effort.is_some() {
        config.effort = c.effort;
    }
    config.resume = c.resume;
    config.dry_run = c.dry_run;
    config.apps = c.apps;
    if let Some(s) = c.safety {
        config.safety = match s {
            Safety::Full => Checks::Full,
            Safety::Quick => Checks::Quick,
            Safety::Off => Checks::Off,
        };
    }
    config.countdown = c.countdown.unwrap_or(config.countdown);
    Ok(config)
}

async fn run(command: Command) -> Result<()> {
    match command {
        Command::Permissions { status } => permissions::run(&STOOP, status),
        Command::Demo { choices, url, max_minutes, out, burn_captions } => {
            let config = configured(choices)?;
            // Its own app tools and audit log.
            stoop_app::paths::set_profile("demo")?;
            let (stack, boundary) = prepare(&config).await?;
            let viewer = Aside::start(aside::Setup {
                command: config.copilot.clone(),
                model: VIEWER.into(),
                effort: Some("low".into()),
                folder: stoop::config::folder()?.join("viewer"),
                agent: "viewer".into(),
                instructions: "You answer one question at a time, as it says.".into(),
            })
            .await?;
            let brain: demo::MakeBrain = Box::new(move |stack| {
                Box::pin(async move {
                    let platform = stack.platform.clone();
                    let assistant = Arc::new(Assistant::new(stack, config, boundary));
                    assistant.warm_up(platform).await?;
                    Ok(assistant as Arc<dyn Brain>)
                })
            });
            demo::run(demo::DemoArgs { name: "Stoop", stack, viewer: Arc::new(viewer), max_minutes, out, url, burn_captions, brain }).await
        }
        Command::Ask { request, picture, choices } => ask(&request.join(" "), picture.as_deref(), configured(choices)?).await,
        Command::Talk { choices } => converse(configured(choices)?).await,
        Command::Phone { pair, forget, listen, choices } => serve_phone(pair, forget, listen, configured(choices)?).await,
    }
}

async fn serve_phone(pair: bool, forget: bool, listen: std::net::SocketAddr, mut config: Config) -> Result<()> {
    if config.safety == Checks::Off {
        eprintln!("Safety checks are off. For a phone they are on.");
        config.safety = Checks::Full;
    }
    let known = stoop::phone::Known::in_folder(stoop::config::folder()?)?;
    if forget {
        known.forget_all()?;
        eprintln!("Every phone is forgotten.");
    }
    if let Some(missing) = permissions::missing_summary() {
        eprintln!("Stoop can't yet use {missing}. Run `stoop permissions` to allow it.");
    }
    let (stack, boundary) = prepare(&config).await?;
    let platform = stack.platform.clone();
    let mouth = stoop::phone::Mouth { tts: Arc::new(stack.speech.speaking.clone()), voice: stoop_app::talk::voice(&config.voice, &config.voice_style) };
    let watch = Arc::new(stoop::doing::Watch::default());
    let assistant = Arc::new(Assistant::new(stack, config, boundary).watched(watch.clone()));
    assistant.warm_up(platform.clone()).await?;
    let stop = assistant.clone();
    let worker = stoop::phone::Worker {
        brain: assistant.clone(),
        helpers: Arc::new(move || !watch.at_work().is_empty()),
        stop_helpers: Arc::new(move || stop.stop_helpers()),
    };
    let first = known.names().is_empty();
    let door = stoop::phone::open(known, listen, worker, Some(mouth), platform).await?;
    if pair || first {
        let link = door.invite();
        println!("{}\nPoint the camera of your iPhone at this, with the Stoop app installed. It lets in one phone and is good for 5 minutes.\nAnyone who has it can use this Mac, so do not share it. As a link:\n{link}\n", stoop::phone::square(&link)?);
    } else {
        println!("Let in: {}. For one more: stoop phone --pair", door.known.names().join(", "));
    }
    println!("Waiting for the phone at {}. Ctrl-C ends it.", door.at);
    tokio::signal::ctrl_c().await?;
    drop(door);
    farewell(&assistant);
    Ok(())
}

async fn assistant(config: Config) -> Result<(stack::Stack, Assistant)> {
    if let Some(missing) = permissions::missing_summary() {
        eprintln!("Stoop can't yet use {missing}. Run `stoop permissions` to allow it.");
    }
    let (stack, boundary) = prepare(&config).await?;
    let a = Assistant::new(stack.clone(), config, boundary);
    Ok((stack, a))
}

fn farewell(a: &Assistant) {
    if let Some(id) = a.session() {
        eprintln!("\x1b[2mCarry on with --resume {id}\x1b[0m");
    }
}

async fn ask(first: &str, picture: Option<&std::path::Path>, config: Config) -> Result<()> {
    let mut picture = match picture {
        Some(p) => Some(stoop::given::upright(&std::fs::read(p).with_context(|| format!("reading {}", p.display()))?)?),
        None => None,
    };
    let (stack, assistant) = assistant(config).await?;
    let platform = stack.platform;
    let input = Arc::new(Input::stdin());
    let ui = Arc::new(TerminalUi::new(input.clone()));
    let one_shot = !first.trim().is_empty();
    if !one_shot {
        assistant.warm_up(platform.clone()).await?;
    }
    let mut next = one_shot.then(|| first.to_owned());
    loop {
        let words = match next.take() {
            Some(w) => w,
            None => {
                eprint!("\x1b[1m›\x1b[0m ");
                match input.line().await {
                    Some(l) if l.trim().is_empty() => continue,
                    Some(l) => l,
                    None => break,
                }
            }
        };
        let cancel = CancellationToken::new();
        let (_steer, steer) = mpsc::unbounded_channel();
        let silent = tokio::sync::watch::channel(false).1;
        let request = match picture.take() {
            Some(p) => Request::Pictured(words, p),
            None => Request::Text(words),
        };
        let job = Job { request, steer, cancel: cancel.clone(), went_on: Arc::default(), user_speaking: silent, platform: platform.clone(), ui: ui.clone() };
        let running = assistant.run(job);
        tokio::pin!(running);
        let outcome = tokio::select! {
            o = &mut running => o,
            _ = tokio::signal::ctrl_c() => {
                cancel.cancel();
                assistant.interrupted(&ui.take_turn().0);
                running.await
            }
        };
        ui.take_turn();
        if let Outcome::Stopped(StopReason::Model(e) | StopReason::Platform(e)) = &outcome {
            eprintln!("Stopped: {e}");
        }
        if one_shot {
            break;
        }
    }
    farewell(&assistant);
    Ok(())
}

async fn converse(config: Config) -> Result<()> {
    let (voice, style) = (config.voice.clone(), config.voice_style.clone());
    let (stack, assistant) = assistant(config).await?;
    let audio = stack.platform.audio().context("this Mac has no audio")?;
    let assistant = Arc::new(assistant);
    // The first answer should not wait for the CLI to start.
    assistant.warm_up(stack.platform.clone()).await?;
    let opts = TalkOptions { voice, style, ..TalkOptions::default() };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        stop.cancel();
    });
    let captions = tokio::spawn(async move {
        while let Some(e) = rx.recv().await {
            caption(&e);
        }
    });
    let r = talk::run(stack, audio, assistant.clone(), opts, Some(tx), cancel).await;
    let _ = captions.await;
    farewell(&assistant);
    r
}

fn caption(e: &TalkEvent) {
    match e {
        TalkEvent::Ready => eprintln!("Listening. Press Ctrl-C to stop."),
        TalkEvent::UserTranscript { text, .. } => eprintln!("\x1b[1myou:\x1b[0m {text}"),
        TalkEvent::AssistantSpeaking { text, .. } => eprintln!("stoop: {text}"),
        TalkEvent::Interrupted { .. } => eprintln!("\x1b[2m(cut off)\x1b[0m"),
        TalkEvent::TaskSteered { text, .. } => eprintln!("\x1b[2m(added: {text})\x1b[0m"),
        TalkEvent::TaskFinished { outcome: Outcome::Stopped(r), .. } => eprintln!("\x1b[2m(stopped: {r:?})\x1b[0m"),
        TalkEvent::ConfirmationRequested { summary, kind: ConfirmKind::Presence, .. } => eprintln!("[Touch ID] {summary}"),
        TalkEvent::ConfirmationRequested { summary, kind: ConfirmKind::Countdown { seconds }, .. } => {
            eprintln!("[{seconds} s, speak to stop it] {summary}");
        }
        TalkEvent::Error(e) => eprintln!("error: {e}"),
        _ => {}
    }
}
