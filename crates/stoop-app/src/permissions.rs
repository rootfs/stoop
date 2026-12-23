//! `stoop permissions`: shows what macOS lets Stoop do, then asks for each
//! missing permission in turn, with the reason, the way a Mac app's first
//! run does.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::time::{Duration, Instant};

use anyhow::Result;
use stoop_macos::{uses_protection_override, MacPermissions};
use stoop_platform::{Grant, Permission, Permissions};

const WAIT: Duration = Duration::from_secs(90);
const POLL: Duration = Duration::from_millis(500);

/// In the order they are asked for: hearing first, then seeing, then acting.
const ORDER: [Permission; 4] =
    [Permission::Microphone, Permission::ScreenRecording, Permission::Accessibility, Permission::InputMonitoring];

fn name(p: Permission) -> &'static str {
    match p {
        Permission::Microphone => "Microphone",
        Permission::ScreenRecording => "Screen & System Audio Recording",
        Permission::Accessibility if uses_protection_override() => "System & App Protection Override",
        Permission::Accessibility => "Accessibility",
        Permission::InputMonitoring => "Input Monitoring",
    }
}

/// Whose permissions these are, and what it does with them.
#[derive(Debug, Clone, Copy)]
pub struct App {
    pub name: &'static str,
    pub bundle_id: &'static str,
    /// The command that asks for them.
    pub command: &'static str,
    /// What becomes of what it hears and sees: a promise, so it is the
    /// app's own to make.
    pub audio: &'static str,
    pub screen: &'static str,
}

pub const STOOP: App = App {
    name: "Stoop",
    bundle_id: "app.stoop",
    command: "stoop permissions",
    audio: "Audio stays on this Mac.",
    screen: "Nothing is uploaded.",
};

fn why(app: &App, p: Permission) -> String {
    match p {
        Permission::Microphone => format!("to hear you. {}", app.audio),
        Permission::ScreenRecording => format!("to see the window it is working in. {}", app.screen),
        Permission::Accessibility => "to click and type for you, and to read buttons and labels.".into(),
        Permission::InputMonitoring => {
            "to notice the moment you touch the mouse or keyboard, so it stops and hands control back.".into()
        }
    }
}

/// Screen recording is read once per process; a grant shows only after restarting.
fn needs_restart(p: Permission) -> bool {
    matches!(p, Permission::ScreenRecording | Permission::InputMonitoring)
}

fn mark(g: Grant) -> &'static str {
    match g {
        Grant::Granted => "✓ allowed",
        Grant::Denied => "✗ not allowed",
        Grant::NotDetermined => "· not asked yet",
    }
}

/// The permissions not yet granted, as a readable list, if any.
pub fn missing_summary() -> Option<String> {
    let missing: Vec<_> = MacPermissions
        .status()
        .into_iter()
        .filter(|(_, g)| *g != Grant::Granted)
        .map(|(p, _)| name(p))
        .collect();
    (!missing.is_empty()).then(|| missing.join(", "))
}

pub fn run(app: &App, status_only: bool) -> Result<()> {
    let App { name: me, bundle_id, command, .. } = *app;
    let perms = MacPermissions;
    let identity = perms.identity();
    println!("macOS records these permissions for: {identity}");
    if !identity.starts_with(bundle_id) {
        println!(
            "  This is not {me}.app, so a grant here would go to another app. Install the app\n  \
             (scripts/macos-app.sh) and run it from there."
        );
    }
    println!();
    for (p, g) in perms.status() {
        println!("  {:<32} {}", name(p), mark(g));
    }
    if status_only || !identity.starts_with(bundle_id) {
        return Ok(());
    }

    let mut restart = false;
    for p in ORDER {
        let grant = || perms.status().into_iter().find(|(q, _)| *q == p).map_or(Grant::NotDetermined, |(_, g)| g);
        if grant() == Grant::Granted {
            continue;
        }
        println!("\n{me} needs {} {}", name(p), why(app, p));
        if p == Permission::Accessibility && uses_protection_override() {
            println!(
                "In the System Settings page that opens: click +, pick {me} under Recently Requested,\n\
                 then Choose Apps and select only the apps you want {me} to work in (for example\n\
                 your browser and editor). Avoid Bypass System Protections: it lets {me} control everything."
            );
        } else if grant() == Grant::Denied {
            println!("Opening System Settings. Turn on {me}, then come back here.");
        }
        perms.request(p)?;
        let start = Instant::now();
        while grant() != Grant::Granted && start.elapsed() < WAIT {
            std::thread::sleep(POLL);
        }
        if grant() == Grant::Granted {
            println!("  {} ✓", name(p));
        } else if needs_restart(p) {
            restart = true;
            println!("  If you turned it on, macOS applies it the next time {me} starts.");
        } else {
            println!("  Still off. You can turn it on later in System Settings → Privacy & Security.");
        }
    }
    if restart {
        println!("\nRun `{command}` again to confirm.");
    } else {
        println!("\nAll set.");
    }
    Ok(())
}
