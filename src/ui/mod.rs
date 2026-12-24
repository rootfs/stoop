//! Stoop as a Mac app: a small panel of glass that shows, as it happens, what
//! it hears, says and does.
//!
//! Everything AppKit runs on the main thread; the conversation runs on its
//! own threads and is only told and asked through channels.
#![allow(unsafe_code)]

mod marks;
mod notice;
mod orb;
mod panel;
pub mod session;
pub mod state;

use std::cell::{Cell, OnceCell, RefCell};
use std::ptr::NonNull;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use block2::RcBlock;
use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use global_hotkey::{GlobalHotKeyEvent, GlobalHotKeyManager, HotKeyState};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSApplicationDelegate, NSControlStateValueOff, NSControlStateValueOn, NSEventModifierFlags, NSImage, NSMenu, NSMenuItem, NSSound, NSStatusBar, NSStatusItem,
    NSVariableStatusItemLength, NSWorkspace,
};
use objc2_foundation::{NSBundle, NSData, NSRunLoop, NSRunLoopCommonModes, NSSize, NSString, NSTimer, NSURL, ns_string};
use stoop_app::talk::TalkEvent;
use stoop_core::safety::Checks;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

use crate::config::{self, Config};
use crate::doing::{Mark, Watch};
use crate::level::Levels;
use marks::Marks;
use panel::{Ask, Panel};
use session::{Command, Event};
use state::{Phase, State};

/// The longest a quit waits for the conversation to end.
const QUIT: Duration = Duration::from_secs(5);

/// Everything the main thread keeps.
struct App {
    panel: Panel,
    state: RefCell<State>,
    events: RefCell<UnboundedReceiver<Event>>,
    doing: RefCell<UnboundedReceiver<String>>,
    pointed: RefCell<UnboundedReceiver<Mark>>,
    marks: Marks,
    commands: UnboundedSender<Command>,
    levels: Arc<Levels>,
    watch: Arc<Watch>,
    last: Cell<Instant>,
    /// Silence after which the microphone is closed; `None` never.
    sleep_after: Option<Duration>,
    quitting: Cell<Option<Instant>>,
    /// The user said they are done.
    resting: Cell<bool>,
    /// It has been told to sleep, and has not yet.
    dropping: Cell<bool>,
    menu: OnceCell<Retained<NSMenu>>,
    _status: OnceCell<Retained<NSStatusItem>>,
    _keys: Option<GlobalHotKeyManager>,
}

thread_local! {
    /// The app, for what comes to the main thread from elsewhere.
    static APP: OnceCell<Rc<App>> = const { OnceCell::new() };
}

/// Set while no frame is due: nothing is on the screen, and no timer runs.
static IDLE: AtomicBool = AtomicBool::new(false);

/// Something happened. If the app is idle, it takes a look.
pub fn ring() {
    if IDLE.swap(false, Ordering::AcqRel) {
        dispatch2::DispatchQueue::main().exec_async(|| {
            APP.with(|a| {
                if let Some(app) = a.get() {
                    app.last.set(Instant::now());
                    animate(app.clone());
                }
            });
        });
    }
}

/// Runs `f` with the app, on the main thread.
fn on_main(f: impl FnOnce(&App) + Send + 'static) {
    dispatch2::DispatchQueue::main().exec_async(move || {
        APP.with(|a| {
            if let Some(app) = a.get() {
                f(app);
            }
        });
    });
}

impl App {
    fn send(&self, c: Command) {
        let _ = self.commands.send(c);
    }

    fn ask(&self, a: Ask) {
        let now = Instant::now();
        match a {
            Ask::Toggle => {
                let phase = self.state.borrow().phase();
                if matches!(phase, Phase::Off | Phase::Asleep | Phase::Failed) {
                    self.send(Command::Wake);
                } else {
                    self.send(Command::Sleep);
                }
            }
            Ask::Stop => {
                let mut s = self.state.borrow_mut();
                let heard: Vec<_> = s.said.iter().filter(|x| x.spoken).map(|x| x.text.as_str()).collect();
                self.send(Command::Stop(heard.join(" ")));
                s.stop(now);
            }
            Ask::Menu => {
                if let Some(m) = self.menu.get() {
                    self.panel.pop_up(m);
                }
            }
        }
    }

    fn wake(&self) {
        if matches!(self.state.borrow().phase(), Phase::Off | Phase::Asleep | Phase::Failed) {
            self.send(Command::Wake);
        }
    }

    /// One frame. Gives how long the next one can wait.
    fn frame(&self) -> Option<f64> {
        let now = Instant::now();
        let dt = now.duration_since(self.last.replace(now)).as_secs_f64().min(0.25);
        {
            let mut s = self.state.borrow_mut();
            while let Ok(e) = self.events.borrow_mut().try_recv() {
                match e {
                    // After a stop it is awake already, and what was said
                    // stays in view.
                    Event::Awake if matches!(s.phase(), Phase::Off | Phase::Asleep | Phase::Failed) => s.wake(now),
                    Event::Awake => {}
                    Event::Asleep(callable) => s.sleep(callable, now),
                    Event::Failed(why) => s.fail(why, now),
                    Event::Talk(e) => {
                        // The microphone is open: now is the time to speak.
                        if matches!(e, TalkEvent::Ready | TalkEvent::Woken) && s.phase() != Phase::Listening {
                            chime();
                        }
                        s.take(e, now);
                    }
                    Event::Done => self.quitting.set(Some(now)),
                }
            }
            while let Ok(d) = self.doing.borrow_mut().try_recv() {
                s.does(d, now);
            }
        }
        self.state.borrow_mut().is_beside(self.watch.at_work(), now);
        let drowsy = self.state.borrow_mut().drowsy(self.sleep_after, now);
        let phase = self.state.borrow().phase();
        // "Goodbye" is said to the end first.
        self.resting.set(self.resting.get() | self.watch.take_rest());
        let done = self.resting.get() && phase == Phase::Listening;
        if done || drowsy && !self.dropping.replace(true) {
            tracing::info!(said_goodbye = done, "going to sleep");
            self.resting.set(false);
            self.send(Command::Sleep);
        }
        if phase != Phase::Listening {
            self.dropping.set(false);
        }
        let s = self.state.borrow();
        let level = match s.phase() {
            Phase::Hearing => self.levels.mic(),
            Phase::Speaking => self.levels.voice(),
            // It stirs a little with the room, to show that it hears it.
            Phase::Listening => self.levels.mic() * 0.35,
            _ => 0.0,
        };
        let acting = self.watch.acting();
        let new = std::iter::from_fn(|| self.pointed.borrow_mut().try_recv().ok()).collect();
        let marked = self.marks.frame(new, acting, s.phase() == Phase::Speaking, s.user_talks(), now);
        let next = self.panel.draw(&s, f64::from(level), acting, now, dt);
        // Marks have to be taken away in time, whatever the panel does.
        if marked { Some(next.unwrap_or(0.1).min(0.1)) } else { next }
    }
}

/// It heard its name.
fn chime() {
    if let Some(s) = NSSound::soundNamed(ns_string!("Tink")) {
        s.setVolume(0.35);
        s.play();
    }
}

/// Draws a frame, and arranges for the next, if one is due.
fn animate(app: Rc<App>) {
    let Some(mtm) = MainThreadMarker::new() else { return };
    if app.quitting.get().is_some_and(|by| Instant::now() >= by) {
        NSApplication::sharedApplication(mtm).terminate(None);
        return;
    }
    let wait = match app.frame() {
        Some(w) => w,
        // To see a quit through.
        None if app.quitting.get().is_some() => 0.1,
        None => {
            IDLE.store(true, Ordering::Release);
            // Whatever came in just now found it busy.
            if app.events.borrow().is_empty() && app.pointed.borrow().is_empty() || !IDLE.swap(false, Ordering::AcqRel) {
                return;
            }
            0.0
        }
    };
    let block = RcBlock::new(move |_: NonNull<NSTimer>| animate(app.clone()));
    // SAFETY: the block runs on this thread, whose run loop the timer joins,
    // so what it holds never leaves it.
    unsafe {
        let t = NSTimer::timerWithTimeInterval_repeats_block(wait, false, &block);
        NSRunLoop::mainRunLoop().addTimer_forMode(&t, NSRunLoopCommonModes);
    }
}

struct MenuVars {
    app: Rc<App>,
}

define_class!(
    // SAFETY: NSObject has no requirements on subclasses; no Drop.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "StoopMenu"]
    #[ivars = MenuVars]
    struct Menu;

    unsafe impl NSObjectProtocol for Menu {}
    unsafe impl NSApplicationDelegate for Menu {}

    impl Menu {
        #[unsafe(method(toggle:))]
        fn toggle(&self, _s: Option<&AnyObject>) {
            self.ivars().app.ask(Ask::Toggle);
        }
        #[unsafe(method(anew:))]
        fn anew(&self, _s: Option<&AnyObject>) {
            let app = &self.ivars().app;
            app.state.borrow_mut().sleep(false, Instant::now());
            app.send(Command::Anew);
        }
        #[unsafe(method(settings:))]
        fn settings(&self, _s: Option<&AnyObject>) {
            match config::file_to_edit() {
                Ok(p) => {
                    let url = NSURL::fileURLWithPath(&NSString::from_str(&p.to_string_lossy()));
                    NSWorkspace::sharedWorkspace().openURL(&url);
                }
                Err(e) => tracing::warn!(error = %e, "no settings to open"),
            }
        }
        #[unsafe(method(risks:))]
        fn risks(&self, _s: Option<&AnyObject>) {
            let inside = NSBundle::mainBundle().resourceURL().and_then(|r| r.URLByAppendingPathComponent(ns_string!("Legal")));
            let there = inside.filter(|u| u.checkResourceIsReachableAndReturnError().is_ok());
            if let Some(url) = there.or_else(|| NSURL::URLWithString(ns_string!("https://github.com/rootfs/stoop/blob/main/DISCLAIMER.md"))) {
                NSWorkspace::sharedWorkspace().openURL(&url);
            }
        }
        #[unsafe(method(safety:))]
        fn safety(&self, sender: Option<&NSMenuItem>) {
            let Some(item) = sender else { return };
            let Some((level, _)) = usize::try_from(item.tag()).ok().and_then(|i| LEVELS.get(i)) else { return };
            self.ivars().app.send(Command::Safety(*level));
            // SAFETY: the menu the item is in, on the main thread.
            if let Some(all) = unsafe { item.menu() } {
                mark(&all, *level);
            }
            if let Err(e) = config::keep("safety", name(*level)) {
                tracing::warn!(error = %e, "the choice holds until Stoop quits");
            }
        }
        #[unsafe(method(quit:))]
        fn quit(&self, _s: Option<&AnyObject>) {
            let app = &self.ivars().app;
            app.quitting.set(Some(Instant::now() + QUIT));
            app.send(Command::Quit);
            ring();
        }
        #[unsafe(method(learn:))]
        fn learn(&self, _s: Option<&AnyObject>) {
            if let Err(e) = teach_the_phrase() {
                tracing::warn!(error = %format!("{e:#}"), "could not set up the wake phrase");
            }
        }
        /// It was opened again, which is how a shortcut wakes it.
        #[unsafe(method(applicationShouldHandleReopen:hasVisibleWindows:))]
        fn reopened(&self, _app: &NSApplication, _visible: bool) -> bool {
            self.ivars().app.wake();
            false
        }
    }
);

/// Hands the user what they need for macOS to listen for the phrase: a
/// shortcut that opens this app, and the page of System Settings where it is
/// given its phrase, in their own voice.
fn teach_the_phrase() -> Result<()> {
    let path = config::folder()?.join("Wake Stoop.shortcut");
    let open = |what: &str| std::process::Command::new("/usr/bin/open").arg(what).status().map(|_| ());
    if !path.exists() {
        let raw = std::env::temp_dir().join("wake-stoop.shortcut");
        std::fs::write(&raw, include_bytes!("../../macos/wake.shortcut.plist"))?;
        let signed = std::process::Command::new("/usr/bin/shortcuts").args(["sign", "--mode", "anyone", "--input"]).arg(&raw).arg("--output").arg(&path).status()?;
        let _ = std::fs::remove_file(&raw);
        anyhow::ensure!(signed.success(), "the shortcut could not be signed");
    }
    open(&path.to_string_lossy())?;
    open("x-apple.systempreferences:com.apple.Accessibility-Settings.extension?VocalShortcuts")?;
    Ok(())
}

/// How much is checked, and what the menu calls it.
const LEVELS: [(Checks, &str); 3] =
    [(Checks::Full, "Full – every risky action is reviewed"), (Checks::Quick, "Quick – rules only"), (Checks::Off, "Off – nothing asks")];

fn name(c: Checks) -> &'static str {
    match c {
        Checks::Full => "full",
        Checks::Quick => "quick",
        Checks::Off => "off",
    }
}

fn mark(menu: &NSMenu, now: Checks) {
    for (i, (level, _)) in LEVELS.iter().enumerate() {
        if let Some(item) = menu.itemWithTag(isize::try_from(i).unwrap_or_default()) {
            item.setState(if *level == now { NSControlStateValueOn } else { NSControlStateValueOff });
        }
    }
}

fn menu(mtm: MainThreadMarker, app: &Rc<App>, safety: Checks) -> (Retained<NSMenu>, Retained<Menu>) {
    let target = Menu::alloc(mtm).set_ivars(MenuVars { app: app.clone() });
    // SAFETY: NSObject's initialiser.
    let target: Retained<Menu> = unsafe { msg_send![super(target), init] };
    let menu = NSMenu::new(mtm);
    let add = |title: &str, action, key: &str| {
        // SAFETY: `target` implements each of these actions.
        unsafe {
            let i = NSMenuItem::initWithTitle_action_keyEquivalent(
                NSMenuItem::alloc(mtm),
                &NSString::from_str(title),
                Some(action),
                &NSString::from_str(key),
            );
            i.setTarget(Some(&target));
            menu.addItem(&i);
            i
        }
    };
    add("Listen", sel!(toggle:), " ").setKeyEquivalentModifierMask(NSEventModifierFlags::Option);
    add("New Conversation", sel!(anew:), "");
    menu.addItem(&NSMenuItem::separatorItem(mtm));
    let levels = NSMenu::new(mtm);
    for (i, (_, title)) in LEVELS.iter().enumerate() {
        // SAFETY: `target` implements safety:.
        unsafe {
            let item = NSMenuItem::initWithTitle_action_keyEquivalent(NSMenuItem::alloc(mtm), &NSString::from_str(title), Some(sel!(safety:)), ns_string!(""));
            item.setTarget(Some(&target));
            item.setTag(isize::try_from(i).unwrap_or_default());
            levels.addItem(&item);
        }
    }
    mark(&levels, safety);
    let holder = NSMenuItem::new(mtm);
    holder.setTitle(ns_string!("Safety Checks"));
    holder.setSubmenu(Some(&levels));
    menu.addItem(&holder);
    add("Set Up “Hey Stoop”…", sel!(learn:), "");
    add("Settings…", sel!(settings:), "");
    add("Risks and Licenses…", sel!(risks:), "");
    add("Quit Stoop", sel!(quit:), "");
    (menu, target)
}

/// The falcon, in the menu bar's own colour.
fn menu_bar_icon() -> Option<Retained<NSImage>> {
    let i = NSImage::initWithData(NSImage::alloc(), &NSData::with_bytes(include_bytes!("../../macos/menubar.png")))?;
    i.setSize(NSSize::new(18.0, 18.0));
    i.setTemplate(true);
    i.setAccessibilityDescription(Some(ns_string!("Stoop")));
    Some(i)
}

/// Where the panel's events come from and its commands go.
#[derive(Debug)]
pub struct Wires {
    pub events: UnboundedReceiver<Event>,
    pub commands: UnboundedSender<Command>,
    pub doing: UnboundedReceiver<String>,
    pub pointed: UnboundedReceiver<Mark>,
    pub watch: Arc<Watch>,
    pub levels: Arc<Levels>,
}

/// Shows the panel until the app quits. On the main thread.
pub fn show(w: Wires, sleep_after: Option<Duration>, safety: Checks, hot_key: bool) -> Result<()> {
    let mtm = MainThreadMarker::new().context("the panel needs the main thread")?;
    let ns = NSApplication::sharedApplication(mtm);
    ns.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    let keys = if hot_key {
        let m = GlobalHotKeyManager::new()?;
        // Another app may have it; the menu and the orb still work.
        if let Err(e) = m.register(HotKey::new(Some(Modifiers::ALT), Code::Space)) {
            tracing::warn!(error = %e, "Option-Space is taken");
        }
        GlobalHotKeyEvent::set_event_handler(Some(|k: GlobalHotKeyEvent| {
            if k.state == HotKeyState::Pressed {
                on_main(|app| app.ask(Ask::Toggle));
            }
        }));
        Some(m)
    } else {
        None
    };
    let later: Rc<OnceCell<std::rc::Weak<App>>> = Rc::default();
    let to = later.clone();
    let on_ask = move |a| {
        if let Some(app) = to.get().and_then(std::rc::Weak::upgrade) {
            app.ask(a);
        }
    };
    let now = Instant::now();
    let app = Rc::new(App {
        panel: Panel::new(mtm, Rc::new(on_ask)),
        state: RefCell::new(State::new(now)),
        events: RefCell::new(w.events),
        doing: RefCell::new(w.doing),
        pointed: RefCell::new(w.pointed),
        marks: Marks::new(),
        commands: w.commands,
        levels: w.levels,
        watch: w.watch,
        last: Cell::new(now),
        sleep_after,
        quitting: Cell::new(None),
        resting: Cell::new(false),
        dropping: Cell::new(false),
        menu: OnceCell::new(),
        _status: OnceCell::new(),
        _keys: keys,
    });
    let _ = later.set(Rc::downgrade(&app));
    let (menu, target) = menu(mtm, &app, safety);
    ns.setDelegate(Some(ProtocolObject::from_ref(&*target)));
    let status = NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
    if let Some(b) = status.button(mtm) {
        b.setImage(menu_bar_icon().as_deref());
    }
    status.setMenu(Some(&menu));
    let _ = app.menu.set(menu);
    let _ = app._status.set(status);
    tracing::info!(window = app.panel.number(), "panel");
    APP.with(|a| {
        let _ = a.set(app.clone());
    });
    animate(app.clone());
    ns.run();
    Ok(())
}

/// The app: the panel with a conversation behind it.
pub fn run(config: Config) -> Result<()> {
    if !notice::accepted(MainThreadMarker::new().context("the app has to start on the main thread")?)? {
        return Ok(());
    }
    let (event_tx, events) = unbounded_channel();
    let (commands, command_rx) = unbounded_channel();
    let (doing_tx, doing) = unbounded_channel();
    let (mark, pointed) = unbounded_channel();
    let watch = Watch::telling(move |d| {
        let _ = doing_tx.send(d);
    });
    let watch = Arc::new(watch.marking(move |m| {
        let _ = mark.send(m);
        ring();
    }));
    let levels = Arc::new(Levels::default());
    let sleep_after = Some(config.sleep_after).filter(|s| *s > 0).map(Duration::from_secs);
    let runtime = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let _in = runtime.enter();
    let safety = config.safety;
    session::start(config, watch.clone(), levels.clone(), event_tx, command_rx);
    let _ = commands.send(Command::Prepare);
    show(Wires { events, commands, doing, pointed, watch, levels }, sleep_after, safety, true)
}
