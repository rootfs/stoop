//! Input synthesis through CGEvent.
//!
//! Every synthesized event carries a per-process random marker in
//! `kCGEventSourceUserData`, so the kill-switch tap can tell our events from
//! the user's. Keys and buttons we press are tracked so `release_all` can
//! let go of them, and an abort generation stops in-flight sequences.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use objc2_core_foundation::{CFRetained, CGPoint};
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventFlags, CGEventSource, CGEventSourceStateID, CGEventTapLocation,
    CGEventType, CGMouseButton, CGPreflightPostEventAccess, CGScrollEventUnit,
};
use stoop_platform::{
    InputSynth, KeyOp, MouseButton, Permission, PlatformError, Point, PointerOp, Result,
};

use crate::ffi;
use crate::geometry::{display_at, drag_path, is_finite_point, scroll_steps};
use crate::keymap::{Modifier, TypeStep, parse_chord, text_steps};
use crate::screen::list_displays;
use stoop_platform::util::{lock, run_blocking};

/// Longest text accepted by a single `KeyOp::Text`.
pub(crate) const MAX_TEXT_CHARS: usize = 10_000;
const KEY_GAP: Duration = Duration::from_millis(4);
const CLICK_GAP: Duration = Duration::from_millis(30);
const DRAG_STEPS: usize = 20;
const DRAG_GAP: Duration = Duration::from_millis(8);
const SCROLL_MAX_STEP: f64 = 100.0;
const SCROLL_GAP: Duration = Duration::from_millis(10);

/// The user-data value stamped on every event this process synthesizes.
pub(crate) fn marker() -> i64 {
    static MARKER: OnceLock<i64> = OnceLock::new();
    *MARKER.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        // Never zero: zero is what unmarked events carry.
        (h.finish() as i64) | 1
    })
}

/// The current pointer location in global points.
pub(crate) fn pointer_location() -> Option<Point> {
    let e = CGEvent::new(None)?;
    let p = CGEvent::location(Some(&e));
    let p = Point { x: p.x, y: p.y };
    is_finite_point(p).then_some(p)
}

#[derive(Debug, Default)]
struct Held {
    keys: Vec<u16>,
    buttons: Vec<MouseButton>,
}

#[derive(Debug, Default)]
struct Shared {
    held: Mutex<Held>,
    generation: AtomicU64,
}

#[derive(Debug, Default)]
pub struct MacInput {
    shared: Arc<Shared>,
}

/// One synthesized sequence. Stops early once `release_all` bumps the
/// generation.
struct Poster {
    source: CFRetained<CGEventSource>,
    shared: Arc<Shared>,
    generation: u64,
}

impl Poster {
    fn new(shared: Arc<Shared>) -> Result<Self> {
        if !CGPreflightPostEventAccess() {
            return Err(PlatformError::PermissionMissing(Permission::Accessibility));
        }
        let source = CGEventSource::new(CGEventSourceStateID::Private)
            .ok_or_else(|| PlatformError::Os("cannot create an event source".into()))?;
        CGEventSource::set_user_data(Some(&source), marker());
        let generation = shared.generation.load(Ordering::SeqCst);
        Ok(Self {
            source,
            shared,
            generation,
        })
    }

    fn check(&self) -> Result<()> {
        if self.shared.generation.load(Ordering::SeqCst) == self.generation {
            Ok(())
        } else {
            Err(PlatformError::Refused("input was cancelled".into()))
        }
    }

    fn post(&self, event: Option<CFRetained<CGEvent>>) -> Result<()> {
        self.check()?;
        let e = event.ok_or_else(|| PlatformError::Os("cannot create an input event".into()))?;
        stamp(&e);
        CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&e));
        Ok(())
    }

    fn mouse(&self, kind: CGEventType, at: Point, button: MouseButton, clicks: i64) -> Result<()> {
        let e = CGEvent::new_mouse_event(
            Some(&self.source),
            kind,
            CGPoint { x: at.x, y: at.y },
            cg_button(button),
        );
        if let Some(e) = &e {
            if clicks > 0 {
                CGEvent::set_integer_value_field(
                    Some(e),
                    CGEventField::MouseEventClickState,
                    clicks,
                );
            }
            CGEvent::set_integer_value_field(
                Some(e),
                CGEventField::MouseEventButtonNumber,
                button_number(button),
            );
        }
        self.post(e)
    }

    fn button(&self, at: Point, button: MouseButton, down: bool, clicks: i64) -> Result<()> {
        let kind = match (button, down) {
            (MouseButton::Left, true) => CGEventType::LeftMouseDown,
            (MouseButton::Left, false) => CGEventType::LeftMouseUp,
            (MouseButton::Right, true) => CGEventType::RightMouseDown,
            (MouseButton::Right, false) => CGEventType::RightMouseUp,
            (MouseButton::Middle, true) => CGEventType::OtherMouseDown,
            (MouseButton::Middle, false) => CGEventType::OtherMouseUp,
        };
        self.mouse(kind, at, button, clicks)?;
        let mut held = lock(&self.shared.held);
        held.buttons.retain(|b| *b != button);
        if down {
            held.buttons.push(button);
        }
        Ok(())
    }

    fn key(&self, code: u16, down: bool, flags: u64) -> Result<()> {
        let e = CGEvent::new_keyboard_event(Some(&self.source), code, down);
        if let Some(e) = &e {
            CGEvent::set_flags(Some(e), CGEventFlags(flags));
        }
        self.post(e)?;
        let mut held = lock(&self.shared.held);
        held.keys.retain(|k| *k != code);
        if down {
            held.keys.push(code);
        }
        Ok(())
    }

    /// Most apps take the text. One that shows another machine, such as the
    /// iPhone simulator, passes on the key, and would make each an "a".
    fn unicode(&self, units: &[u16], code: u16) -> Result<()> {
        for down in [true, false] {
            let e = CGEvent::new_keyboard_event(Some(&self.source), code, down);
            if let Some(e) = &e {
                ffi::set_unicode_string(e, units);
                CGEvent::set_flags(Some(e), CGEventFlags(0));
            }
            self.post(e)?;
        }
        Ok(())
    }
}

fn stamp(e: &CGEvent) {
    CGEvent::set_integer_value_field(Some(e), CGEventField::EventSourceUserData, marker());
}

fn cg_button(b: MouseButton) -> CGMouseButton {
    match b {
        MouseButton::Left => CGMouseButton::Left,
        MouseButton::Right => CGMouseButton::Right,
        MouseButton::Middle => CGMouseButton::Center,
    }
}

fn button_number(b: MouseButton) -> i64 {
    match b {
        MouseButton::Left => 0,
        MouseButton::Right => 1,
        MouseButton::Middle => 2,
    }
}

/// Rejects non-finite points and points that are on no display.
fn validate_point(p: Point) -> Result<Point> {
    if !is_finite_point(p) {
        return Err(PlatformError::Refused(
            "pointer coordinates must be finite".into(),
        ));
    }
    if display_at(&list_displays(), p).is_none() {
        return Err(PlatformError::Refused(format!(
            "point ({:.0}, {:.0}) is not on any display",
            p.x, p.y
        )));
    }
    Ok(p)
}

fn pointer_blocking(shared: Arc<Shared>, op: PointerOp) -> Result<()> {
    let p = Poster::new(shared)?;
    match op {
        PointerOp::Move(to) => {
            let to = validate_point(to)?;
            p.mouse(CGEventType::MouseMoved, to, MouseButton::Left, 0)
        }
        PointerOp::Click { at, button, count } => {
            let at = validate_point(at)?;
            p.mouse(CGEventType::MouseMoved, at, MouseButton::Left, 0)?;
            for click in 1..=i64::from(count.clamp(1, 3)) {
                p.button(at, button, true, click)?;
                p.button(at, button, false, click)?;
                std::thread::sleep(KEY_GAP);
            }
            Ok(())
        }
        PointerOp::Drag { from, to } => {
            let (from, to) = (validate_point(from)?, validate_point(to)?);
            p.mouse(CGEventType::MouseMoved, from, MouseButton::Left, 0)?;
            p.button(from, MouseButton::Left, true, 1)?;
            std::thread::sleep(CLICK_GAP);
            let result = drag_path(from, to, DRAG_STEPS)
                .into_iter()
                .try_for_each(|pt| {
                    std::thread::sleep(DRAG_GAP);
                    p.mouse(CGEventType::LeftMouseDragged, pt, MouseButton::Left, 0)
                });
            // Always try to let go, even when the drag was interrupted.
            std::thread::sleep(CLICK_GAP);
            let released = release_button(&p, to, MouseButton::Left);
            result.and(released)
        }
        PointerOp::Scroll { at, dx, dy } => {
            let at = validate_point(at)?;
            if !(dx.is_finite() && dy.is_finite()) {
                return Err(PlatformError::Refused(
                    "scroll distance must be finite".into(),
                ));
            }
            p.mouse(CGEventType::MouseMoved, at, MouseButton::Left, 0)?;
            for (sx, sy) in scroll_steps(dx, dy, SCROLL_MAX_STEP) {
                // Positive dy scrolls toward the end of the content (down);
                // CoreGraphics uses the opposite sign.
                let e = CGEvent::new_scroll_wheel_event2(
                    Some(&p.source),
                    CGScrollEventUnit::Pixel,
                    2,
                    -sy,
                    -sx,
                    0,
                );
                p.post(e)?;
                std::thread::sleep(SCROLL_GAP);
            }
            Ok(())
        }
    }
}

/// Posts a button-up that bypasses the abort check, so a cancelled drag
/// never leaves the button held.
fn release_button(p: &Poster, at: Point, button: MouseButton) -> Result<()> {
    let kind = match button {
        MouseButton::Left => CGEventType::LeftMouseUp,
        MouseButton::Right => CGEventType::RightMouseUp,
        MouseButton::Middle => CGEventType::OtherMouseUp,
    };
    let e = CGEvent::new_mouse_event(
        Some(&p.source),
        kind,
        CGPoint { x: at.x, y: at.y },
        cg_button(button),
    )
    .ok_or_else(|| PlatformError::Os("cannot create an input event".into()))?;
    stamp(&e);
    CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&e));
    lock(&p.shared.held).buttons.retain(|b| *b != button);
    Ok(())
}

/// Refuses typing into password fields or while another app holds secure
/// input.
fn ensure_not_secure() -> Result<()> {
    if ffi::secure_input_enabled() {
        return Err(PlatformError::Refused(
            "secure input is active (a password field has focus)".into(),
        ));
    }
    if crate::ax::focused_is_secure() == Some(true) {
        return Err(PlatformError::Refused(
            "the focused field is a password field".into(),
        ));
    }
    Ok(())
}

fn keys_blocking(shared: Arc<Shared>, op: KeyOp) -> Result<()> {
    ensure_not_secure()?;
    let p = Poster::new(shared)?;
    match op {
        KeyOp::Text(text) => {
            if text.chars().count() > MAX_TEXT_CHARS {
                return Err(PlatformError::Refused(format!(
                    "text longer than {MAX_TEXT_CHARS} characters"
                )));
            }
            for step in text_steps(&text) {
                match step {
                    TypeStep::Key(code) => {
                        p.key(code, true, 0)?;
                        p.key(code, false, 0)?;
                    }
                    TypeStep::Unicode(units, code) => p.unicode(&units, code)?,
                }
                std::thread::sleep(KEY_GAP);
            }
            Ok(())
        }
        KeyOp::Chord(parts) => {
            let chord = parse_chord(&parts).map_err(PlatformError::Refused)?;
            let mut flags = 0;
            let mut pressed: Vec<Modifier> = Vec::new();
            let mut result = Ok(());
            for m in &chord.modifiers {
                flags |= m.flag();
                result = p.key(m.key_code(), true, flags);
                if result.is_err() {
                    break;
                }
                pressed.push(*m);
            }
            if result.is_ok() {
                let all = chord.flags();
                result = p.key(chord.key, true, all).and_then(|()| {
                    std::thread::sleep(KEY_GAP);
                    p.key(chord.key, false, all)
                });
            }
            // Release modifiers in reverse order even after an error.
            for m in pressed.iter().rev() {
                flags &= !m.flag();
                let up = CGEvent::new_keyboard_event(Some(&p.source), m.key_code(), false);
                if let Some(e) = &up {
                    CGEvent::set_flags(Some(e), CGEventFlags(flags));
                    stamp(e);
                    CGEvent::post(CGEventTapLocation::HIDEventTap, Some(e));
                }
                lock(&p.shared.held).keys.retain(|k| *k != m.key_code());
            }
            result
        }
    }
}

#[async_trait]
impl InputSynth for MacInput {
    async fn pointer(&self, op: PointerOp) -> Result<()> {
        let shared = Arc::clone(&self.shared);
        run_blocking("input", move || pointer_blocking(shared, op)).await
    }

    async fn keys(&self, op: KeyOp) -> Result<()> {
        let shared = Arc::clone(&self.shared);
        run_blocking("input", move || keys_blocking(shared, op)).await
    }

    fn pointer_position(&self) -> Result<Point> {
        pointer_location().ok_or_else(|| PlatformError::Os("pointer location unavailable".into()))
    }

    fn release_all(&self) {
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        let held = std::mem::take(&mut *lock(&self.shared.held));
        let Some(source) = CGEventSource::new(CGEventSourceStateID::Private) else {
            return;
        };
        CGEventSource::set_user_data(Some(&source), marker());
        let at = pointer_location().unwrap_or(Point { x: 0.0, y: 0.0 });
        for button in held.buttons {
            let kind = match button {
                MouseButton::Left => CGEventType::LeftMouseUp,
                MouseButton::Right => CGEventType::RightMouseUp,
                MouseButton::Middle => CGEventType::OtherMouseUp,
            };
            if let Some(e) = CGEvent::new_mouse_event(
                Some(&source),
                kind,
                CGPoint { x: at.x, y: at.y },
                cg_button(button),
            ) {
                stamp(&e);
                CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&e));
            }
        }
        for code in held.keys.into_iter().rev() {
            if let Some(e) = CGEvent::new_keyboard_event(Some(&source), code, false) {
                CGEvent::set_flags(Some(&e), CGEventFlags(0));
                stamp(&e);
                CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&e));
            }
        }
        // Clear any modifier state the system may still attribute to us.
        if let Some(e) = CGEvent::new(Some(&source)) {
            CGEvent::set_type(Some(&e), CGEventType::FlagsChanged);
            CGEvent::set_flags(Some(&e), CGEventFlags(0));
            stamp(&e);
            CGEvent::post(CGEventTapLocation::HIDEventTap, Some(&e));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marker_is_stable_and_nonzero() {
        assert_ne!(marker(), 0);
        assert_eq!(marker(), marker());
    }

    #[test]
    fn rejects_bad_points() {
        assert!(
            validate_point(Point {
                x: f64::NAN,
                y: 0.0
            })
            .is_err()
        );
        assert!(
            validate_point(Point {
                x: -1.0e7,
                y: -1.0e7
            })
            .is_err()
        );
    }

    #[test]
    fn maps_buttons() {
        assert_eq!(cg_button(MouseButton::Middle), CGMouseButton::Center);
        assert_eq!(button_number(MouseButton::Right), 1);
    }
}
