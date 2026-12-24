//! Plays a made-up conversation through the panel, to look at it: no
//! microphone, no models. `cargo run --example panel [seconds per scene]`
#![allow(clippy::unwrap_used, clippy::print_stdout, clippy::expect_used)]

use std::sync::Arc;
use std::time::Duration;

use stoop::doing::{Mark, Watch};
use stoop::level::Levels;
use stoop::ui::session::Event;
use stoop::ui::{Wires, ring, show};
use tokio::sync::mpsc::unbounded_channel;
use stoop_app::talk::{ConfirmKind, Speaker, TalkEvent as E};
use stoop_core::agent::Outcome;
use stoop_platform::Rect;

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt().with_env_filter("stoop=info").with_writer(std::io::stdout).init();
    let scene = std::env::args().nth(1).and_then(|s| s.parse().ok()).map_or(Duration::from_secs(3), Duration::from_secs_f64);
    let below = backdrop();
    let (tx, events) = unbounded_channel();
    let (commands, mut asked) = unbounded_channel();
    let (does, doing) = unbounded_channel();
    let (point, pointed) = unbounded_channel();
    let levels = Arc::new(Levels::default());
    let voices = levels.clone();
    std::thread::spawn(move || {
        // Something like syllables.
        let mut i = 0u32;
        loop {
            i += 1;
            let t = f64::from(i) / 60.0;
            let v = ((t * 9.0).sin() * (t * 2.3).sin()).abs().powf(0.7) as f32;
            voices.set(v, v * 0.9);
            std::thread::sleep(Duration::from_millis(16));
        }
    });
    std::thread::spawn(move || {
        while let Some(c) = asked.blocking_recv() {
            println!("asked for {c:?}");
        }
    });
    std::thread::spawn(move || {
        let tell = |e| {
            tx.send(e).unwrap();
            ring();
        };
        let talk = |e| tell(Event::Talk(e));
        let wait = |n: f64| std::thread::sleep(scene.mul_f64(n));
        let mark = |s: &str| println!("scene {s}");
        mark("off");
        wait(1.0);
        tell(Event::Asleep(true));
        mark("asleep");
        wait(1.0);
        tell(Event::Awake);
        mark("starting");
        wait(1.0);
        talk(E::Ready);
        mark("listening");
        wait(1.0);
        mark("hearing");
        talk(E::UserTurnStarted { turn: 1 });
        for text in ["What's", "What's on my", "What's on my calendar", "What's on my calendar tomorrow, and"] {
            wait(0.3);
            talk(E::UserPartial { turn: 1, text: text.into() });
        }
        wait(0.7);
        let asked = "What's on my calendar tomorrow, and when should I leave for the airport?";
        talk(E::UserPartial { turn: 1, text: asked.into() });
        talk(E::UserTurnEnded { turn: 1 });
        talk(E::UserTranscript { turn: 1, text: asked.into() });
        talk(E::TaskStarted { task: 1, instruction: asked.into() });
        mark("thinking");
        wait(1.0);
        mark("working");
        for d in ["Opening Calendar", "Looking at the screen", "Reading flysfo.com"] {
            does.send(d.into()).unwrap();
            wait(0.5);
        }
        let reply = [
            "You have two meetings tomorrow: design review at nine, and lunch with Dana at noon.",
            "Your flight leaves at 5:40 in the afternoon.",
            "Leave by three, since traffic is heavy then.",
        ];
        for r in reply {
            talk(E::TaskProgress { task: 1, text: r.into(), spoken: true });
        }
        mark("speaking");
        for r in reply {
            talk(E::AssistantSpeaking { text: r.into(), source: Speaker::Task });
            wait(1.0);
        }
        talk(E::AssistantFinished { source: Speaker::Task });
        talk(E::TaskFinished { task: 1, outcome: Outcome::Replied(String::new()) });
        mark("answered");
        wait(1.0);
        for (x, y, w, h, label) in [(90.0, 60.0, 120.0, 28.0, "First here"), (640.0, 16.0, 70.0, 22.0, "Then Share, at the edge")] {
            point.send(Mark { at: Rect { x: below.x + x, y: below.y + y, w, h }, label: label.into() }).unwrap();
        }
        ring();
        mark("pointing");
        wait(1.0);
        talk(E::TaskStarted { task: 2, instruction: "Tell Dana I'll be ten minutes late.".into() });
        talk(E::ConfirmationRequested { task: 2, summary: "send “I'll be ten minutes late” to Dana".into(), kind: ConfirmKind::Countdown { seconds: 3 } });
        mark("asking");
        wait(1.0);
        talk(E::ConfirmationResolved { task: 2, approved: true });
        talk(E::ConfirmationRequested { task: 2, summary: "pay the electricity bill, $84.20".into(), kind: ConfirmKind::Presence });
        mark("touchid");
        wait(1.0);
        tell(Event::Failed("No model server is answering on port 8000.".into()));
        mark("failed");
        wait(1.0);
        std::process::exit(0);
    });
    show(Wires { events, commands, doing, pointed, watch: Arc::new(Watch::default()), levels }, None, stoop_core::safety::Checks::Full, false)
}

/// Something with colour and detail behind the glass, instead of whatever the
/// screen shows. Where it is, from the top left.
fn backdrop() -> Rect {
    use objc2::{MainThreadMarker, MainThreadOnly};
    use objc2_app_kit::{NSApplication, NSBackingStoreType, NSColor, NSScreen, NSTextField, NSWindow, NSWindowStyleMask};
    use objc2_foundation::{NSPoint, NSRect, NSSize, NSString};
    let mtm = MainThreadMarker::new().unwrap();
    let _app = NSApplication::sharedApplication(mtm);
    let v = NSScreen::mainScreen(mtm).unwrap().visibleFrame();
    let size = NSSize::new(720.0, 420.0);
    let at = NSPoint::new(v.origin.x + (v.size.width - size.width) / 2.0, v.origin.y);
    // SAFETY: the designated initialiser; the window is kept for good below.
    #[allow(unsafe_code)]
    let w = unsafe {
        NSWindow::initWithContentRect_styleMask_backing_defer(
            NSWindow::alloc(mtm), NSRect::new(at, size), NSWindowStyleMask::Borderless, NSBackingStoreType::Buffered, false)
    };
    w.setLevel(3);
    let root = w.contentView().unwrap();
    // A dusk sky, in bands too thin to see.
    const BANDS: i32 = 210;
    for i in 0..BANDS {
        let l = NSTextField::labelWithString(&NSString::from_str(""), mtm);
        l.setDrawsBackground(true);
        let up = f64::from(i) / f64::from(BANDS);
        let hue = (1.06 - 0.46 * up).rem_euclid(1.0);
        l.setBackgroundColor(Some(&NSColor::colorWithHue_saturation_brightness_alpha(hue, 0.55 + 0.2 * up, 0.95 - 0.6 * up, 1.0)));
        l.setFrame(NSRect::new(NSPoint::new(0.0, up * size.height), NSSize::new(size.width, 3.0)));
        root.addSubview(&l);
    }
    w.orderFrontRegardless();
    let below = Rect { x: at.x, y: NSScreen::screens(mtm).objectAtIndex(0).frame().size.height - at.y - size.height, w: size.width, h: size.height };
    println!("backdrop {} {} {} {}", below.x, below.y, below.w, below.h);
    std::mem::forget(w);
    below
}
