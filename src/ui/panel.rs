//! The floating panel: an orb of glass that opens into a capsule while there
//! is something to say. It never takes the keyboard from the app in front,
//! and lets clicks through wherever there is no glass.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, NSObjectProtocol};
use objc2::{DefinedClass, MainThreadMarker, MainThreadOnly, define_class, msg_send, sel};
use objc2_app_kit::{
    NSBackingStoreType, NSButton, NSColor, NSEvent, NSFont, NSFontWeightMedium, NSFontWeightRegular, NSForegroundColorAttributeName,
    NSGlassEffectView, NSImage, NSImageSymbolConfiguration, NSImageView, NSLineBreakMode, NSMenu, NSPanel, NSScreen, NSTextField,
    NSView, NSVisualEffectBlendingMode, NSVisualEffectMaterial, NSVisualEffectState, NSVisualEffectView, NSWindowCollectionBehavior,
    NSWindowStyleMask, NSWorkspace, NSFontAttributeName, NSStatusWindowLevel,
};
use objc2_core_foundation::{CGFloat, CGPoint, CGRect, CGSize};
use objc2_core_graphics::CGPath;
use objc2_foundation::{NSAttributedStringKey, NSMutableAttributedString, NSRange, NSRect, NSString, ns_string};
use objc2_quartz_core::{CAGradientLayer, CAShapeLayer, CATransaction, kCAGradientLayerConic, kCALineCapRound};

use super::orb::{self, Orb, colours, rgba};
use super::state::{Phase, State};

/// The window, which stays as it is; only the glass in it moves.
const WINDOW: CGSize = CGSize { width: 480.0, height: 300.0 };
/// The orb alone.
const REST: CGFloat = 54.0;
const MIN_WIDTH: CGFloat = 210.0;
const MAX_WIDTH: CGFloat = 420.0;
/// Room below the glass, for its shadow.
const MARGIN: CGFloat = 26.0;
const PAD: CGFloat = 15.0;
const TEXT_X: CGFloat = 60.0;
const BUTTON: CGFloat = 26.0;
const MAX_LINES: isize = 6;

/// What the panel asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ask {
    /// Listen, or stop listening.
    Toggle,
    /// Stop what is being said or done.
    Stop,
    Menu,
}

pub type OnAsk = Rc<dyn Fn(Ask)>;

define_class!(
    // SAFETY: NSPanel has no requirements on subclasses; no Drop.
    #[unsafe(super(NSPanel))]
    #[thread_kind = MainThreadOnly]
    #[name = "StoopPanel"]
    pub(super) struct Window;

    impl Window {
        #[unsafe(method(canBecomeKeyWindow))]
        fn can_become_key(&self) -> bool {
            false
        }
        #[unsafe(method(canBecomeMainWindow))]
        fn can_become_main(&self) -> bool {
            false
        }
    }
);

struct Clicks {
    on: OnAsk,
}

define_class!(
    // SAFETY: NSView has no requirements on subclasses; no Drop.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "StoopContent"]
    #[ivars = Clicks]
    struct Content;

    unsafe impl NSObjectProtocol for Content {}

    impl Content {
        #[unsafe(method(acceptsFirstMouse:))]
        fn accepts_first_mouse(&self, _e: Option<&NSEvent>) -> bool {
            true
        }
        /// A drag moves the panel; a click on it wakes it or puts it to sleep.
        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, e: &NSEvent) {
            let Some(w) = self.window() else { return };
            let before = w.frame().origin;
            w.performWindowDragWithEvent(e);
            let after = w.frame().origin;
            let on_orb = self.convertPoint_fromView(e.locationInWindow(), None).x < TEXT_X;
            if (after.x - before.x).abs() + (after.y - before.y).abs() < 2.0 && on_orb {
                (self.ivars().on)(Ask::Toggle);
            }
        }
        #[unsafe(method(rightMouseDown:))]
        fn right_mouse_down(&self, _e: &NSEvent) {
            (self.ivars().on)(Ask::Menu);
        }
        #[unsafe(method(stop:))]
        fn stop(&self, _sender: Option<&AnyObject>) {
            (self.ivars().on)(Ask::Stop);
        }
    }
);

impl Content {
    fn new(mtm: MainThreadMarker, on: OnAsk) -> Retained<Self> {
        let this = Self::alloc(mtm).set_ivars(Clicks { on });
        // SAFETY: NSView's designated initialiser.
        unsafe { msg_send![super(this), initWithFrame: NSRect::ZERO] }
    }
}

/// The system's own glass where it has it, blur before macOS 26.
enum Glass {
    Liquid(Retained<NSGlassEffectView>),
    Blur(Retained<NSVisualEffectView>),
}

impl Glass {
    fn new(mtm: MainThreadMarker, content: &NSView) -> Self {
        if AnyClass::get(c"NSGlassEffectView").is_some() {
            let g = NSGlassEffectView::new(mtm);
            g.setContentView(Some(content));
            return Self::Liquid(g);
        }
        let b = NSVisualEffectView::new(mtm);
        b.setMaterial(NSVisualEffectMaterial::HUDWindow);
        b.setBlendingMode(NSVisualEffectBlendingMode::BehindWindow);
        b.setState(NSVisualEffectState::Active);
        b.setWantsLayer(true);
        b.addSubview(content);
        Self::Blur(b)
    }
    fn view(&self) -> &NSView {
        match self {
            Self::Liquid(g) => g,
            Self::Blur(b) => b,
        }
    }
    fn set_corner(&self, r: CGFloat) {
        match self {
            Self::Liquid(g) => g.setCornerRadius(r),
            Self::Blur(b) => {
                if let Some(l) = b.layer() {
                    l.setCornerRadius(r);
                    l.setMasksToBounds(true);
                }
            }
        }
    }
}

/// A value that moves to where it should be like a weight on a spring,
/// without swinging past by much.
#[derive(Debug, Clone, Copy)]
struct Spring {
    at: f64,
    speed: f64,
}

impl Spring {
    fn step(&mut self, to: f64, dt: f64, still: bool) {
        if still {
            (self.at, self.speed) = (to, 0.0);
            return;
        }
        // In small steps, so that a late frame cannot make it fly off.
        let n = (dt / 0.004).ceil().max(1.0);
        for _ in 0..n as usize {
            let h = dt / n;
            self.speed += (320.0 * (to - self.at) - 31.0 * self.speed) * h;
            self.at += self.speed * h;
        }
    }
    fn settled(&self, to: f64) -> bool {
        (self.at - to).abs() < 0.3 && self.speed.abs() < 2.0
    }
}

/// What was last drawn, so that text is set only when it changes.
#[derive(Default, PartialEq, Clone)]
struct Shown {
    heard: String,
    said: Vec<(String, bool)>,
    doing: String,
    phase: Option<Phase>,
    open: bool,
}

pub struct Panel {
    window: Retained<Window>,
    glass: Glass,
    content: Retained<Content>,
    orb: RefCell<Orb>,
    badge: Retained<NSImageView>,
    heard: Retained<NSTextField>,
    said: Retained<NSTextField>,
    doing: Retained<NSTextField>,
    stop: Retained<NSButton>,
    aurora: Retained<CAGradientLayer>,
    rim: Retained<CAShapeLayer>,
    ring: Retained<CAShapeLayer>,
    shown: RefCell<Shown>,
    size: Cell<(Spring, Spring)>,
    target: Cell<(f64, f64)>,
    open: Cell<f64>,
    round: Cell<f64>,
}

fn label(mtm: MainThreadMarker, size: CGFloat, strong: bool, lines: isize) -> Retained<NSTextField> {
    let l = NSTextField::wrappingLabelWithString(ns_string!(""), mtm);
    // SAFETY: constants of AppKit.
    let weight = unsafe { if strong { NSFontWeightMedium } else { NSFontWeightRegular } };
    l.setFont(Some(&NSFont::systemFontOfSize_weight(size, weight)));
    l.setSelectable(false);
    l.setMaximumNumberOfLines(lines);
    if lines == 1 {
        l.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    }
    l
}

fn symbol(name: &str, about: &str, size: CGFloat) -> Option<Retained<NSImage>> {
    let i = NSImage::imageWithSystemSymbolName_accessibilityDescription(&NSString::from_str(name), Some(&NSString::from_str(about)))?;
    // SAFETY: a constant of AppKit.
    let c = NSImageSymbolConfiguration::configurationWithPointSize_weight(size, unsafe { objc2_app_kit::NSFontWeightSemibold });
    i.imageWithSymbolConfiguration(&c)
}

/// How wide and high `l` is, with at most `width`.
fn fit(l: &NSTextField, width: CGFloat) -> CGSize {
    if l.isHidden() {
        return CGSize { width: 0.0, height: 0.0 };
    }
    let s = l.sizeThatFits(CGSize { width, height: 1e4 });
    CGSize { width: s.width.min(width).ceil(), height: s.height.ceil() }
}

/// A clear window above the others, which clicks go through and which never
/// takes the keyboard.
pub(super) fn floating(mtm: MainThreadMarker, rect: CGRect) -> Retained<Window> {
    let style = NSWindowStyleMask::Borderless | NSWindowStyleMask::NonactivatingPanel;
    // SAFETY: NSPanel's designated initialiser; ownership stays with us
    // since it is told not to release itself when closed.
    let window: Retained<Window> = unsafe {
        let w = Window::alloc(mtm).set_ivars(());
        let w: Retained<Window> =
            msg_send![super(w), initWithContentRect: rect, styleMask: style, backing: NSBackingStoreType::Buffered, defer: false];
        w.setReleasedWhenClosed(false);
        w
    };
    window.setOpaque(false);
    window.setBackgroundColor(Some(&NSColor::clearColor()));
    window.setHasShadow(false);
    window.setLevel(NSStatusWindowLevel);
    window.setHidesOnDeactivate(false);
    window.setIgnoresMouseEvents(true);
    window.setCollectionBehavior(
        NSWindowCollectionBehavior::CanJoinAllSpaces
            | NSWindowCollectionBehavior::FullScreenAuxiliary
            | NSWindowCollectionBehavior::Stationary
            | NSWindowCollectionBehavior::IgnoresCycle,
    );
    window
}

impl Panel {
    pub fn new(mtm: MainThreadMarker, on: OnAsk) -> Self {
        let rect = CGRect { origin: CGPoint::ZERO, size: WINDOW };
        let window = floating(mtm, rect);
        window.setTitle(ns_string!("Stoop"));
        let scale = NSScreen::mainScreen(mtm).map_or(2.0, |s| s.backingScaleFactor());

        let content = Content::new(mtm, on);
        content.setWantsLayer(true);
        let glass = Glass::new(mtm, &content);
        let root = NSView::new(mtm);
        root.setFrame(rect);
        root.setWantsLayer(true);
        root.addSubview(glass.view());
        window.setContentView(Some(&root));

        let orb = Orb::new(scale);
        let aurora = CAGradientLayer::new();
        // SAFETY: a constant string of Core Animation.
        aurora.setType(unsafe { kCAGradientLayerConic });
        aurora.setStartPoint(CGPoint { x: 0.5, y: 0.5 });
        aurora.setEndPoint(CGPoint { x: 0.5, y: 1.0 });
        let glow: Vec<_> = [(0.3, 0.9, 1.0), (0.35, 0.5, 1.0), (0.7, 0.4, 1.0), (1.0, 0.4, 0.7), (1.0, 0.65, 0.35), (0.3, 0.9, 1.0)]
            .into_iter()
            .map(|c| (c, 1.0))
            .collect();
        // SAFETY: an array of CGColors, as documented.
        unsafe { aurora.setColors(Some(&colours(&glow))) };
        aurora.setOpacity(0.0);
        let rim = CAShapeLayer::new();
        rim.setFillColor(None);
        rim.setStrokeColor(Some(&rgba((0.0, 0.0, 0.0), 1.0)));
        rim.setLineWidth(2.5);
        // SAFETY: the mask is a layer of its own.
        unsafe { aurora.setMask(Some(&rim)) };
        if let Some(l) = content.layer() {
            l.addSublayer(&aurora);
            l.addSublayer(&orb.layer);
        }

        let badge = NSImageView::new(mtm);
        badge.setContentTintColor(Some(&NSColor::whiteColor()));
        let heard = label(mtm, 12.0, false, 2);
        heard.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let said = label(mtm, 14.5, true, MAX_LINES);
        let doing = label(mtm, 12.0, false, 1);
        doing.setTextColor(Some(&NSColor::secondaryLabelColor()));
        let stop = NSButton::new(mtm);
        stop.setBordered(false);
        stop.setImage(symbol("stop.fill", "Stop", 10.0).as_deref());
        stop.setTitle(ns_string!(""));
        stop.setToolTip(Some(ns_string!("Stop")));
        // SAFETY: `content` implements stop: and outlives the button in it.
        unsafe {
            stop.setTarget(Some(&content));
            stop.setAction(Some(sel!(stop:)));
        }
        stop.setWantsLayer(true);
        if let Some(l) = stop.layer() {
            l.setCornerRadius(BUTTON / 2.0);
            l.setBackgroundColor(Some(&rgba((0.5, 0.5, 0.55), 0.42)));
        }
        let ring = CAShapeLayer::new();
        ring.setFillColor(None);
        ring.setStrokeColor(Some(&rgba((1.0, 0.74, 0.20), 1.0)));
        ring.setLineWidth(2.5);
        // SAFETY: a constant string of Core Animation.
        ring.setLineCap(unsafe { kCALineCapRound });
        ring.setOpacity(0.0);
        for v in [&*heard as &NSView, &said, &doing, &stop, &badge] {
            content.addSubview(v);
        }
        if let Some(l) = content.layer() {
            l.addSublayer(&ring);
        }
        let at = Spring { at: REST, speed: 0.0 };
        let p = Self {
            window,
            glass,
            content,
            orb: RefCell::new(orb),
            badge,
            heard,
            said,
            doing,
            stop,
            aurora,
            rim,
            ring,
            shown: RefCell::default(),
            size: Cell::new((at, at)),
            target: Cell::new((REST, REST)),
            open: Cell::new(0.0),
            round: Cell::new(0.0),
        };
        p.place(mtm);
        p
    }

    /// Where the user left it, or low in the middle of the screen.
    fn place(&self, mtm: MainThreadMarker) {
        let name = ns_string!("StoopPanel2");
        let kept = self.window.setFrameUsingName(name);
        let on_screen = NSScreen::screens(mtm).iter().any(|s| {
            let (f, v) = (self.window.frame(), s.visibleFrame());
            let (x, y) = (f.origin.x + f.size.width / 2.0, f.origin.y + MARGIN + REST / 2.0);
            x > v.origin.x && x < v.origin.x + v.size.width && y > v.origin.y && y < v.origin.y + v.size.height
        });
        if !(kept && on_screen)
            && let Some(s) = NSScreen::mainScreen(mtm)
        {
            let v = s.visibleFrame();
            self.window.setFrameOrigin(CGPoint { x: v.origin.x + (v.size.width - WINDOW.width) / 2.0, y: v.origin.y });
        }
        self.window.setFrameAutosaveName(name);
    }

    /// Takes it off the screen once it has faded; `true` when it is gone.
    fn leave(&self, dt: f64, still: bool) -> bool {
        let a = if still { 0.0 } else { self.window.alphaValue() - dt / 0.18 };
        self.window.setAlphaValue(a.max(0.0));
        if a > 0.0 {
            return false;
        }
        if self.window.isVisible() {
            self.window.orderOut(None);
            let at = Spring { at: REST, speed: 0.0 };
            self.size.set((at, at));
            self.target.set((REST, REST));
            self.open.set(0.0);
        }
        true
    }

    fn come(&self) {
        self.window.setAlphaValue(1.0);
        if !self.window.isVisible() {
            self.window.orderFrontRegardless();
        }
    }

    pub fn pop_up(&self, menu: &NSMenu) {
        menu.popUpMenuPositioningItem_atLocation_inView(None, CGPoint { x: 0.0, y: self.content.frame().size.height + 6.0 }, Some(&self.content));
    }

    /// The window's number, for a picture of it.
    pub fn number(&self) -> isize {
        self.window.windowNumber()
    }

    /// Draws `s` as of `now`. Gives how long the next frame can wait; `None`
    /// when there is nothing on the screen and nothing to do.
    pub fn draw(&self, s: &State, level: f64, acting: bool, now: Instant, dt: f64) -> Option<f64> {
        let still = NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion();
        let phase = s.phase();
        if matches!(phase, Phase::Off | Phase::Asleep) {
            return if self.leave(dt, still) { None } else { Some(1.0 / 60.0) };
        }
        self.come();
        let shown = Shown {
            heard: s.heard.clone(),
            said: s.in_view().iter().map(|x| (x.text.trim().to_owned(), x.spoken)).collect(),
            doing: line(s),
            phase: Some(phase),
            open: true,
        };
        if *self.shown.borrow() != shown {
            self.set_text(s, &shown);
            self.shown.replace(shown.clone());
        }
        let (mut w, mut h) = self.size.get();
        let to = self.target.get();
        w.step(to.0, dt, still);
        h.step(to.1, dt, still);
        self.size.set((w, h));
        let moving = !(w.settled(to.0) && h.settled(to.1));
        let fade = f64::from(u8::from(shown.open));
        self.open.set(if still { fade } else { self.open.get() + (fade - self.open.get()) * (1.0 - (-14.0 * dt).exp()) });
        self.lay_out(w.at.max(REST), h.at.max(REST));

        self.orb.borrow_mut().step(phase, level, dt, still);
        let loud = self.orb.borrow().level();
        self.round.set((self.round.get() + dt * (0.12 + 0.5 * loud)).rem_euclid(1.0));
        CATransaction::begin();
        CATransaction::setDisableActions(true);
        let glow = match phase {
            Phase::Hearing | Phase::Speaking => 0.35 + 0.65 * loud,
            Phase::Thinking => 0.55,
            Phase::Working => 0.4,
            _ => 0.0,
        };
        let was = f64::from(self.aurora.opacity());
        self.aurora.setOpacity((was + (glow - was) * (1.0 - (-8.0 * dt).exp())) as f32);
        if !still {
            let a = self.round.get() * std::f64::consts::TAU;
            self.aurora.setEndPoint(CGPoint { x: 0.5 + a.sin() / 2.0, y: 0.5 + a.cos() / 2.0 });
        }
        let left = s.asking.as_ref().and_then(|a| a.until).map(|(at, all)| at.saturating_duration_since(now).as_secs_f64() / all.as_secs_f64().max(0.01));
        self.ring.setOpacity(if left.is_some() { 1.0 } else { 0.0 });
        self.ring.setStrokeEnd(left.unwrap_or(0.0));
        CATransaction::commit();

        // Clicks go through the empty part of the window, and through the
        // glass too while the assistant itself is clicking.
        self.window.setIgnoresMouseEvents(acting || !self.under_pointer());
        Some(match phase {
            _ if moving => 1.0 / 60.0,
            Phase::Failed => 1.0 / 12.0,
            Phase::Listening => 1.0 / 30.0,
            _ => 1.0 / 60.0,
        })
    }

    fn under_pointer(&self) -> bool {
        let p = NSEvent::mouseLocation();
        let (w, g) = (self.window.frame().origin, self.glass.view().frame());
        let (x, y) = (p.x - w.x - g.origin.x, p.y - w.y - g.origin.y);
        x >= 0.0 && y >= 0.0 && x <= g.size.width && y <= g.size.height
    }

    fn set_text(&self, s: &State, shown: &Shown) {
        let phase = s.phase();
        // While the user talks their words are the news; after that they are
        // what the answer is about.
        let (heard, main) = match phase {
            Phase::Hearing => (String::new(), vec![(if s.heard.is_empty() { "…".into() } else { s.heard.clone() }, true)]),
            Phase::Asking => (String::new(), s.asking.as_ref().map(|a| (sentence(&a.what), true)).into_iter().collect()),
            Phase::Failed => (String::new(), s.problem.iter().map(|p| (p.clone(), true)).collect()),
            Phase::Starting => (String::new(), vec![("Getting ready…".into(), false)]),
            // It says that it is there.
            Phase::Listening if s.heard.is_empty() && shown.said.is_empty() => (String::new(), vec![("Listening…".into(), false)]),
            _ => (s.heard.clone(), shown.said.clone()),
        };
        self.heard.setHidden(heard.is_empty());
        // A reminder of the question, once there is an answer to read.
        let short = !main.is_empty();
        self.heard.setMaximumNumberOfLines(if short { 1 } else { 2 });
        self.heard.setLineBreakMode(if short { NSLineBreakMode::ByTruncatingTail } else { NSLineBreakMode::ByWordWrapping });
        self.heard.setStringValue(&NSString::from_str(&heard));
        self.said.setHidden(main.is_empty());
        self.said.setAttributedStringValue(&lit(&main));
        self.doing.setHidden(shown.doing.is_empty());
        self.doing.setStringValue(&NSString::from_str(&shown.doing));
        self.stop.setHidden(!s.can_stop());
        let badge = match phase {
            Phase::Off => Some(("mic.slash.fill", "Not listening")),
            Phase::Asleep => Some(("moon.fill", "Asleep")),
            Phase::Failed => Some(("exclamationmark", "Problem")),
            Phase::Asking if s.asking.as_ref().is_some_and(|a| a.until.is_none()) => Some(("touchid", "Waiting for Touch ID")),
            Phase::Asking => Some(("hand.raised.fill", "Waiting for you")),
            _ => None,
        };
        self.badge.setHidden(badge.is_none());
        self.badge.setImage(badge.and_then(|(n, a)| symbol(n, a, 13.0)).as_deref());
        let spoken: String = main.iter().map(|m| m.0.as_str()).collect::<Vec<_>>().join(" ");
        let about = [name(phase), &heard, &spoken, &shown.doing].into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join(". ");
        // SAFETY: a plain string.
        unsafe { msg_send![&*self.content, setAccessibilityLabel: &*NSString::from_str(&about)] }

        if !shown.open {
            self.target.set((REST, REST));
            return;
        }
        let side = if s.can_stop() { BUTTON + 2.0 * 14.0 } else { 20.0 };
        let room = MAX_WIDTH - TEXT_X - side;
        let sizes = [fit(&self.heard, room), fit(&self.said, room), fit(&self.doing, room)];
        let text = sizes.iter().map(|s| s.width).fold(0.0, f64::max);
        let rows = sizes.iter().filter(|s| s.height > 0.0).count();
        let high = sizes.iter().map(|s| s.height).sum::<f64>() + 3.0 * rows.saturating_sub(1) as f64;
        // Growing with every word but not shrinking with it, as long as the
        // same thing is going on.
        let mut width = (TEXT_X + text + side).clamp(MIN_WIDTH, MAX_WIDTH);
        if self.shown.borrow().open && self.shown.borrow().phase == Some(phase) {
            width = width.max(self.target.get().0);
        }
        self.target.set((width, (high + 2.0 * PAD).max(REST)));
    }

    fn lay_out(&self, w: f64, h: f64) {
        let glass = self.glass.view();
        let frame = CGRect { origin: CGPoint { x: (WINDOW.width - w) / 2.0, y: MARGIN }, size: CGSize { width: w, height: h } };
        glass.setFrame(frame);
        let corner = (h / 2.0).min(REST / 2.0);
        self.glass.set_corner(corner);
        self.content.setFrame(CGRect { origin: CGPoint::ZERO, size: frame.size });

        CATransaction::begin();
        CATransaction::setDisableActions(true);
        let bounds = CGRect { origin: CGPoint::ZERO, size: frame.size };
        self.aurora.setFrame(bounds);
        self.rim.setFrame(bounds);
        // SAFETY: no transform is given.
        let rounded = |r: CGRect, c: f64| unsafe { CGPath::with_rounded_rect(r, c, c, std::ptr::null()) };
        let inner = CGRect { origin: CGPoint { x: 1.0, y: 1.0 }, size: CGSize { width: w - 2.0, height: h - 2.0 } };
        self.rim.setPath(Some(&rounded(inner, (corner - 1.0).min(inner.size.height / 2.0).max(0.0))));
        let middle = CGPoint { x: REST / 2.0, y: h / 2.0 };
        self.orb.borrow().layer.setPosition(middle);
        let button = CGRect { origin: CGPoint { x: w - BUTTON - 14.0, y: (h - BUTTON) / 2.0 }, size: CGSize { width: BUTTON, height: BUTTON } };
        self.ring.setFrame(button);
        self.ring.setPath(Some(&rounded(CGRect { origin: CGPoint { x: -2.0, y: -2.0 }, size: CGSize { width: BUTTON + 4.0, height: BUTTON + 4.0 } }, BUTTON / 2.0 + 2.0)));
        CATransaction::commit();

        let o = orb::SIZE;
        self.badge.setFrame(CGRect { origin: CGPoint { x: middle.x - o / 2.0, y: middle.y - o / 2.0 }, size: CGSize { width: o, height: o } });
        self.stop.setFrame(button);
        let shown = self.open.get();
        self.stop.setAlphaValue(shown);
        // Laid out for the size it is going to, so that lines do not break
        // anew at every frame on the way.
        let side = if self.stop.isHidden() { 20.0 } else { BUTTON + 28.0 };
        let room = self.target.get().0.max(MIN_WIDTH) - TEXT_X - side;
        let rows = [&self.heard, &self.said, &self.doing];
        let high: Vec<f64> = rows.iter().map(|l| fit(l, room).height).collect();
        let all = high.iter().sum::<f64>() + 3.0 * high.iter().filter(|h| **h > 0.0).count().saturating_sub(1) as f64;
        let mut y = (h + all) / 2.0;
        for (l, high) in rows.iter().zip(high) {
            if high > 0.0 {
                y -= high;
                l.setFrame(CGRect { origin: CGPoint { x: TEXT_X, y }, size: CGSize { width: room, height: high } });
                y -= 3.0;
            }
            l.setAlphaValue(shown);
        }
    }
}

fn name(p: Phase) -> &'static str {
    match p {
        Phase::Off => "Not listening",
        Phase::Asleep => "Asleep",
        Phase::Starting => "Getting ready",
        Phase::Listening => "Listening",
        Phase::Hearing => "Hearing you",
        Phase::Thinking => "Thinking",
        Phase::Speaking => "Speaking",
        Phase::Working => "Working",
        Phase::Asking => "Asking for your approval",
        Phase::Failed => "Problem",
    }
}

/// The small line at the bottom.
fn line(s: &State) -> String {
    match s.phase() {
        Phase::Asking if s.asking.as_ref().is_some_and(|a| a.until.is_none()) => "Confirm with Touch ID".into(),
        Phase::Asking => "Say stop, or press the button".into(),
        Phase::Failed => "Click the orb to try again".into(),
        Phase::Hearing | Phase::Starting => String::new(),
        Phase::Listening if !s.hint.is_empty() => s.hint.into(),
        Phase::Listening if !s.beside.is_empty() => s.beside.clone(),
        Phase::Thinking if s.doing.is_empty() && s.said.is_empty() => "Thinking…".into(),
        _ => s.doing.clone(),
    }
}

fn sentence(s: &str) -> String {
    let mut c = s.chars();
    c.next().map(|f| f.to_uppercase().collect::<String>() + c.as_str()).unwrap_or_default()
}

/// The reply, with what has been spoken lit.
fn lit(parts: &[(String, bool)]) -> Retained<NSMutableAttributedString> {
    let out = NSMutableAttributedString::new();
    // SAFETY: constants of AppKit.
    let (colour, font, medium) = unsafe { (NSForegroundColorAttributeName, NSFontAttributeName, NSFontWeightMedium) };
    let face = NSFont::systemFontOfSize_weight(14.5, medium);
    for (i, (text, spoken)) in parts.iter().enumerate() {
        let from = out.length();
        let text = if i == 0 { text.clone() } else { format!(" {text}") };
        out.mutableString().appendString(&NSString::from_str(&text));
        let range = NSRange::new(from, out.length() - from);
        let c = if *spoken { NSColor::labelColor() } else { NSColor::labelColor().colorWithAlphaComponent(0.42) };
        let set = |k: &NSAttributedStringKey, v: &AnyObject| {
            // SAFETY: the attribute takes a value of this type.
            unsafe { out.addAttribute_value_range(k, v, range) }
        };
        set(colour, &c);
        set(font, &face);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_spring_arrives_and_stays_even_with_late_frames() {
        for dt in [1.0 / 60.0, 0.25] {
            let mut s = Spring { at: 54.0, speed: 0.0 };
            let mut most: f64 = 0.0;
            for _ in 0..(2.0 / dt) as usize {
                s.step(400.0, dt, false);
                most = most.max(s.at);
            }
            assert!(s.settled(400.0), "{s:?}");
            assert!(most < 420.0, "it does not overshoot by much: {most}");
        }
    }
}
