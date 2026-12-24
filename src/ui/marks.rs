//! Marks on the screen: a ring around the thing that is spoken of, with a
//! word or two beside it. They let clicks through, and are left out of the
//! pictures Stoop takes, like all windows of its own.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;
use std::rc::Rc;
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::MainThreadMarker;
use objc2::rc::Retained;
use objc2::runtime::AnyObject;
use objc2_app_kit::{
    NSColor, NSEvent, NSEventMask, NSFont, NSFontWeightSemibold, NSLineBreakMode, NSPopUpMenuWindowLevel, NSScreen, NSTextField, NSView, NSWorkspace,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_core_graphics::CGPath;
use objc2_foundation::{NSNumber, NSString, ns_string};
use objc2_quartz_core::{CABasicAnimation, CAMediaTiming, CAShapeLayer};
use stoop_platform::Rect;

use super::orb::rgba;
use super::panel::{Window, floating};
use crate::doing::Mark;

/// How long marks stay after they were made, or after it last spoke.
const STAY: Duration = Duration::from_secs(8);
/// What happens this soon after a mark was made led to it, and does not take
/// it away: a page still coming to rest, an app still coming to the front.
const GRACE: Duration = Duration::from_millis(500);
/// Most at a time, as in "first this, then that".
const MOST: usize = 5;

const COLOUR: (f64, f64, f64) = (1.0, 0.38, 0.12);
const ROOM: f64 = 5.0;
const LEAST: f64 = 26.0;
const GAP: f64 = 8.0;
const EDGE: f64 = 4.0;
/// Around it all, for the shadow.
const MARGIN: f64 = 10.0;
const LABEL_WIDTH: f64 = 280.0;
const LABEL_PAD: (f64, f64) = (10.0, 4.0);

/// Where the parts of a mark go. `window` is on the screen, from its top left
/// corner; the others are in the window, from its.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Placed {
    window: Rect,
    ring: Rect,
    label: Option<Rect>,
}

/// Around `at`, with the label below it, or above where there is no room, and
/// nothing beyond the edge of `display`.
fn place(at: Rect, label: Option<(f64, f64)>, display: Rect) -> Placed {
    let c = at.center();
    let (w, h) = ((at.w + 2.0 * ROOM).max(LEAST), (at.h + 2.0 * ROOM).max(LEAST));
    let ring = Rect { x: c.x - w / 2.0, y: c.y - h / 2.0, w, h };
    let within = Rect { x: display.x + 2.0, y: display.y + 2.0, w: display.w - 4.0, h: display.h - 4.0 };
    let ring = ring.intersection(&within).unwrap_or(ring);
    let label = label.map(|(w, h)| {
        let most = (display.x + display.w - EDGE - w).max(display.x + EDGE);
        let x = (ring.x + ring.w / 2.0 - w / 2.0).clamp(display.x + EDGE, most);
        let (below, above) = (ring.y + ring.h + GAP, ring.y - GAP - h);
        let y = if below + h <= display.y + display.h - EDGE {
            below
        } else if above >= display.y + EDGE {
            above
        } else {
            // Something as high as the screen is named inside its ring.
            ring.y + ring.h - GAP - h
        };
        Rect { x, y, w, h }
    });
    let l = label.unwrap_or(ring);
    let (x0, y0) = (ring.x.min(l.x) - MARGIN, ring.y.min(l.y) - MARGIN);
    let (x1, y1) = ((ring.x + ring.w).max(l.x + l.w) + MARGIN, (ring.y + ring.h).max(l.y + l.h) + MARGIN);
    let inside = |r: Rect| Rect { x: r.x - x0, y: r.y - y0, ..r };
    Placed { window: Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }, ring: inside(ring), label: label.map(inside) }
}

/// The same place counted from the bottom of something `high`, as AppKit does.
fn flipped(r: Rect, high: f64) -> CGRect {
    CGRect { origin: CGPoint { x: r.x, y: high - r.y - r.h }, size: CGSize { width: r.w, height: r.h } }
}

/// Takes marks away in time.
#[derive(Debug, Clone, Copy)]
struct Life {
    made: Instant,
    until: Instant,
}

impl Life {
    fn new(now: Instant) -> Self {
        Self { made: now, until: now + STAY }
    }
    /// `over`: the user went on, by a click, a scroll, another app or a word.
    fn goes_on(&mut self, now: Instant, speaking: bool, over: bool) -> bool {
        if speaking {
            self.until = now + STAY;
        }
        now < self.until && !(over && now.duration_since(self.made) > GRACE)
    }
}

pub struct Marks {
    shown: RefCell<Vec<Retained<Window>>>,
    life: Cell<Option<Life>>,
    /// The app in front that the marks belong to.
    front: Cell<i32>,
    /// The user clicked or scrolled.
    moved: Rc<Cell<bool>>,
    listening: RefCell<Option<Retained<AnyObject>>>,
    acting: Cell<bool>,
}

impl Marks {
    pub fn new() -> Self {
        Self { shown: RefCell::default(), life: Cell::new(None), front: Cell::new(0), moved: Rc::default(), listening: RefCell::default(), acting: Cell::new(false) }
    }

    /// Shows `new` ones and takes old ones away. `true` while there are any.
    pub fn frame(&self, new: Vec<Mark>, acting: bool, speaking: bool, talked_over: bool, now: Instant) -> bool {
        // It has gone on to do something, which changes the screen.
        let began = acting && !self.acting.replace(acting);
        self.acting.set(acting);
        if let Some(mut l) = self.life.get() {
            let front = front();
            if now.duration_since(l.made) <= GRACE {
                self.front.set(front);
            }
            let over = self.moved.take() || began || talked_over || front != self.front.get();
            if l.goes_on(now, speaking, over) {
                self.life.set(Some(l));
            } else {
                self.clear();
            }
        }
        if let Some(mtm) = MainThreadMarker::new() {
            for m in new {
                self.add(&m, mtm, now);
            }
        }
        self.life.get().is_some()
    }

    fn clear(&self) {
        for w in self.shown.take() {
            w.orderOut(None);
        }
        self.life.set(None);
        if let Some(l) = self.listening.take() {
            // SAFETY: what adding it returned, removed once.
            unsafe { NSEvent::removeMonitor(&l) };
        }
    }

    fn add(&self, m: &Mark, mtm: MainThreadMarker, now: Instant) {
        let Some(w) = draw(m, mtm) else { return };
        w.orderFrontRegardless();
        let mut shown = self.shown.borrow_mut();
        shown.push(w);
        if shown.len() > MOST {
            shown.remove(0).orderOut(None);
        }
        self.life.set(Some(Life::new(now)));
        self.front.set(front());
        self.moved.set(false);
        if self.listening.borrow().is_none() {
            let moved = self.moved.clone();
            let heard = RcBlock::new(move |_: NonNull<NSEvent>| moved.set(true));
            let what = NSEventMask::LeftMouseDown | NSEventMask::RightMouseDown | NSEventMask::ScrollWheel;
            self.listening.replace(NSEvent::addGlobalMonitorForEventsMatchingMask_handler(what, &heard));
        }
    }
}

fn front() -> i32 {
    NSWorkspace::sharedWorkspace().frontmostApplication().map_or(0, |a| a.processIdentifier())
}

fn draw(m: &Mark, mtm: MainThreadMarker) -> Option<Retained<Window>> {
    let screens = NSScreen::screens(mtm);
    // The first is the one whose corner everything is counted from.
    let high = screens.iter().next()?.frame().size.height;
    let displays = screens.iter().map(|s| {
        let f = s.frame();
        Rect { x: f.origin.x, y: high - f.origin.y - f.size.height, w: f.size.width, h: f.size.height }
    });
    let display = displays.into_iter().find(|d| d.contains(m.at.center()))?;

    let text = NSTextField::labelWithString(&NSString::from_str(m.label.trim()), mtm);
    // SAFETY: a constant of AppKit.
    text.setFont(Some(&NSFont::systemFontOfSize_weight(13.0, unsafe { NSFontWeightSemibold })));
    text.setTextColor(Some(&NSColor::whiteColor()));
    text.setLineBreakMode(NSLineBreakMode::ByTruncatingTail);
    let size = text.sizeThatFits(CGSize { width: LABEL_WIDTH, height: 40.0 });
    let size = CGSize { width: size.width.min(LABEL_WIDTH).ceil(), height: size.height.ceil() };
    let label = (!m.label.trim().is_empty()).then_some((size.width + 2.0 * LABEL_PAD.0, size.height + 2.0 * LABEL_PAD.1));
    let p = place(m.at, label, display);

    let window = floating(mtm, flipped(p.window, high));
    // Above menus too: what is asked for is often in one.
    window.setLevel(NSPopUpMenuWindowLevel + 1);
    window.setTitle(ns_string!("Stoop mark"));
    let root = NSView::new(mtm);
    root.setFrame(CGRect { origin: CGPoint::ZERO, size: CGSize { width: p.window.w, height: p.window.h } });
    root.setWantsLayer(true);
    let ring = flipped(p.ring, p.window.h);
    let corner = (ring.size.width.min(ring.size.height) / 2.0).min(9.0);
    // SAFETY: no transform is given.
    let path = unsafe { CGPath::with_rounded_rect(ring, corner, corner, std::ptr::null()) };
    let layer = root.layer()?;
    // White under the colour, so that it shows on anything.
    for (colour, wide) in [((1.0, 1.0, 1.0), 6.0), (COLOUR, 3.0)] {
        let l = CAShapeLayer::new();
        l.setFillColor(None);
        l.setStrokeColor(Some(&rgba(colour, 1.0)));
        l.setLineWidth(wide);
        l.setPath(Some(&path));
        if wide > 3.0 {
            l.setShadowOpacity(0.45);
            l.setShadowRadius(4.0);
            l.setShadowOffset(CGSize { width: 0.0, height: -1.0 });
        }
        if !NSWorkspace::sharedWorkspace().accessibilityDisplayShouldReduceMotion() {
            let a = CABasicAnimation::animationWithKeyPath(Some(ns_string!("opacity")));
            // SAFETY: the opacity takes a number.
            unsafe {
                a.setFromValue(Some(&NSNumber::new_f64(1.0)));
                a.setToValue(Some(&NSNumber::new_f64(0.25)));
            }
            a.setDuration(0.4);
            a.setAutoreverses(true);
            a.setRepeatCount(3.0);
            l.addAnimation_forKey(&a, None);
        }
        layer.addSublayer(&l);
    }
    if let Some(at) = p.label {
        let at = flipped(at, p.window.h);
        let pill = NSView::new(mtm);
        pill.setFrame(at);
        pill.setWantsLayer(true);
        if let Some(l) = pill.layer() {
            l.setCornerRadius(at.size.height / 2.0);
            l.setBackgroundColor(Some(&rgba((0.80, 0.24, 0.04), 1.0)));
        }
        text.setFrame(CGRect { origin: CGPoint { x: LABEL_PAD.0, y: LABEL_PAD.1 }, size });
        pill.addSubview(&text);
        root.addSubview(&pill);
    }
    window.setContentView(Some(&root));
    Some(window)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: Rect = Rect { x: 0.0, y: 0.0, w: 1440.0, h: 900.0 };
    /// To the left of the main one, and higher.
    const SECOND: Rect = Rect { x: -1920.0, y: -300.0, w: 1920.0, h: 1080.0 };

    fn on_screen(p: Placed, r: Rect) -> Rect {
        Rect { x: p.window.x + r.x, y: p.window.y + r.y, ..r }
    }
    fn within(r: Rect, d: Rect) -> bool {
        r.x >= d.x && r.y >= d.y && r.x + r.w <= d.x + d.w && r.y + r.h <= d.y + d.h
    }

    #[test]
    fn the_ring_goes_round_the_thing_and_the_label_stays_on_its_display() {
        for (d, at) in [
            (SCREEN, Rect { x: 700.0, y: 400.0, w: 80.0, h: 22.0 }),
            (SCREEN, Rect { x: 0.0, y: 0.0, w: 30.0, h: 22.0 }),
            (SCREEN, Rect { x: 1400.0, y: 870.0, w: 40.0, h: 30.0 }),
            (SCREEN, Rect { x: 0.0, y: 0.0, w: 1440.0, h: 900.0 }),
            (SECOND, Rect { x: -1900.0, y: -290.0, w: 60.0, h: 20.0 }),
            (SECOND, Rect { x: -50.0, y: 760.0, w: 40.0, h: 15.0 }),
        ] {
            let p = place(at, Some((160.0, 24.0)), d);
            let (ring, label) = (on_screen(p, p.ring), on_screen(p, p.label.unwrap()));
            assert!(within(ring, d) && within(label, d), "{at:?}: {ring:?} {label:?}");
            assert!(ring.contains(at.center()), "{at:?}: {ring:?}");
            if at.h < 800.0 {
                assert_eq!(ring.intersection(&label), None, "{at:?}: the label hides it");
            }
        }
    }

    #[test]
    fn a_tiny_thing_gets_a_ring_that_can_be_seen_and_no_label_is_no_pill() {
        let p = place(Rect { x: 300.0, y: 300.0, w: 0.0, h: 0.0 }, None, SCREEN);
        assert!(p.ring.w >= LEAST && p.ring.h >= LEAST && p.label.is_none());
        assert_eq!(on_screen(p, p.ring).center(), stoop_platform::Point { x: 300.0, y: 300.0 });
    }

    #[test]
    fn a_mark_stays_while_it_is_spoken_of_and_goes_when_the_user_goes_on() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut l = Life::new(start);
        assert!(l.goes_on(at(300), false, true), "what led to it does not take it away");
        assert!(l.goes_on(at(7_000), true, false));
        assert!(l.goes_on(at(14_000), false, false), "counted from its last word");
        assert!(!l.goes_on(at(15_100), false, false));
        assert!(!Life::new(start).goes_on(at(900), true, true), "a click ends it even while it speaks");
    }
}
