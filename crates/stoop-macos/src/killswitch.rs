//! Kill switch and takeover detection through a listen-only CGEventTap.
//!
//! The tap runs on its own thread with its own CFRunLoop, so the kill
//! switch works even when the async runtime is blocked. Events carrying our
//! synthesized-input marker are ignored; everything else is the user.
//!
//! Kill gesture: Escape pressed twice within [`DOUBLE_PRESS_WINDOW`]
//! (auto-repeat does not count). While secure input is active macOS hides
//! key events from taps, so the gesture cannot be seen then.
#![allow(unsafe_code)]

use std::cell::RefCell;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr::NonNull;
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::channel::mpsc as fmpsc;
use futures::stream::{BoxStream, StreamExt};
use objc2_core_foundation::{CFMachPort, CFRetained, CFRunLoop, kCFRunLoopCommonModes};
use objc2_core_graphics::{
    CGEvent, CGEventField, CGEventTapLocation, CGEventTapOptions, CGEventTapPlacement,
    CGEventTapProxy, CGEventType, CGPreflightListenEventAccess,
};
use stoop_platform::{KillSwitchTap, Permission, PlatformError, Result, UserInputActivity};

use crate::keymap::KEY_ESCAPE;
use stoop_platform::util::lock;

pub(crate) const DOUBLE_PRESS_WINDOW: Duration = Duration::from_millis(500);
const POINTER_THROTTLE: Duration = Duration::from_millis(100);
const KEYBOARD_THROTTLE: Duration = Duration::from_millis(50);
const SUBSCRIBER_BUFFER: usize = 64;
const START_TIMEOUT: Duration = Duration::from_secs(5);

type KillFn = Arc<dyn Fn() + Send + Sync>;

/// Recognises the double-Escape gesture from a stream of key-downs.
#[derive(Debug, Default)]
pub(crate) struct EscapeDetector {
    last: Option<Instant>,
}

impl EscapeDetector {
    /// Feeds one physical key-down; returns true when the gesture completes.
    pub(crate) fn key_down(&mut self, key: u16, autorepeat: bool, now: Instant) -> bool {
        if key != KEY_ESCAPE {
            self.last = None;
            return false;
        }
        if autorepeat {
            return false;
        }
        match self.last.take() {
            Some(prev) if now.saturating_duration_since(prev) <= DOUBLE_PRESS_WINDOW => true,
            _ => {
                self.last = Some(now);
                false
            }
        }
    }
}

#[derive(Default)]
struct TapState {
    kill: Mutex<Vec<KillFn>>,
    subscribers: Mutex<Vec<fmpsc::Sender<UserInputActivity>>>,
    escape: Mutex<EscapeDetector>,
    last_pointer: Mutex<Option<Instant>>,
    last_key: Mutex<Option<Instant>>,
}

impl TapState {
    fn fire(&self) {
        let callbacks: Vec<KillFn> = lock(&self.kill).clone();
        for cb in callbacks {
            // A panicking callback must not take the tap thread down.
            let _ = catch_unwind(AssertUnwindSafe(|| cb()));
        }
    }

    fn publish(&self, activity: UserInputActivity, now: Instant) {
        let (last, throttle) = match activity {
            UserInputActivity::Pointer => (&self.last_pointer, POINTER_THROTTLE),
            UserInputActivity::Keyboard => (&self.last_key, KEYBOARD_THROTTLE),
        };
        {
            let mut last = lock(last);
            if last.is_some_and(|t| now.saturating_duration_since(t) < throttle) {
                return;
            }
            *last = Some(now);
        }
        lock(&self.subscribers).retain_mut(|tx| match tx.try_send(activity) {
            Ok(()) => true,
            Err(e) => !e.is_disconnected(),
        });
    }

    fn handle(&self, ty: CGEventType, event: &CGEvent) {
        let user_data =
            CGEvent::integer_value_field(Some(event), CGEventField::EventSourceUserData);
        if user_data == crate::input::marker() {
            return;
        }
        let now = Instant::now();
        match ty {
            CGEventType::KeyDown => {
                let key =
                    CGEvent::integer_value_field(Some(event), CGEventField::KeyboardEventKeycode);
                let repeat = CGEvent::integer_value_field(
                    Some(event),
                    CGEventField::KeyboardEventAutorepeat,
                ) != 0;
                let fired = lock(&self.escape).key_down(key as u16, repeat, now);
                if fired {
                    self.fire();
                }
                self.publish(UserInputActivity::Keyboard, now);
            }
            CGEventType::FlagsChanged => self.publish(UserInputActivity::Keyboard, now),
            _ => self.publish(UserInputActivity::Pointer, now),
        }
    }
}

thread_local! {
    /// The tap's mach port, owned by the tap thread, for re-enabling.
    static TAP_PORT: RefCell<Option<CFRetained<CFMachPort>>> = const { RefCell::new(None) };
}

unsafe extern "C-unwind" fn tap_callback(
    _proxy: CGEventTapProxy,
    ty: CGEventType,
    event: NonNull<CGEvent>,
    user_info: *mut c_void,
) -> *mut CGEvent {
    if ty == CGEventType::TapDisabledByTimeout || ty == CGEventType::TapDisabledByUserInput {
        TAP_PORT.with_borrow(|port| {
            if let Some(port) = port {
                CGEvent::tap_enable(port, true);
            }
        });
        return event.as_ptr();
    }
    // SAFETY: `user_info` is the `Arc<TapState>` pointer the tap thread
    // registered; that thread keeps the Arc alive for as long as the tap
    // exists, and this callback only runs on that thread.
    let state = unsafe { &*(user_info as *const TapState) };
    // SAFETY: CoreGraphics passes a valid event for the duration of the call.
    let ev = unsafe { event.as_ref() };
    let _ = catch_unwind(AssertUnwindSafe(|| state.handle(ty, ev)));
    // Listen-only taps must hand the event back unchanged.
    event.as_ptr()
}

fn event_mask() -> u64 {
    [
        CGEventType::KeyDown,
        CGEventType::FlagsChanged,
        CGEventType::LeftMouseDown,
        CGEventType::RightMouseDown,
        CGEventType::OtherMouseDown,
        CGEventType::MouseMoved,
        CGEventType::LeftMouseDragged,
        CGEventType::RightMouseDragged,
        CGEventType::OtherMouseDragged,
        CGEventType::ScrollWheel,
    ]
    .iter()
    .fold(0u64, |m, t| m | (1u64 << t.0))
}

fn run_tap(state: Arc<TapState>, ready: mpsc::SyncSender<Result<()>>) {
    let user_info = Arc::as_ptr(&state) as *mut c_void;
    // SAFETY: `tap_callback` matches the required signature and only treats
    // `user_info` as a `&TapState`; `state` outlives the tap because this
    // function owns it until after the run loop exits and the port is gone.
    let port = unsafe {
        CGEvent::tap_create(
            CGEventTapLocation::SessionEventTap,
            CGEventTapPlacement::HeadInsertEventTap,
            CGEventTapOptions::ListenOnly,
            event_mask(),
            Some(tap_callback),
            user_info,
        )
    };
    let Some(port) = port else {
        let _ = ready.send(Err(PlatformError::PermissionMissing(
            Permission::InputMonitoring,
        )));
        return;
    };
    let source = CFMachPort::new_run_loop_source(None, Some(&port), 0);
    let run_loop = CFRunLoop::current();
    let (Some(source), Some(run_loop)) = (source, run_loop) else {
        let _ = ready.send(Err(PlatformError::Os("cannot attach the event tap".into())));
        return;
    };
    // SAFETY: Immutable framework constant.
    let common = unsafe { kCFRunLoopCommonModes };
    run_loop.add_source(Some(&source), common);
    CGEvent::tap_enable(&port, true);
    TAP_PORT.with_borrow_mut(|p| *p = Some(port));
    let _ = ready.send(Ok(()));
    CFRunLoop::run();
    TAP_PORT.with_borrow_mut(|p| *p = None);
    drop(source);
    drop(state);
}

#[derive(Default)]
pub struct MacKillSwitch {
    state: Arc<TapState>,
    started: Mutex<bool>,
}

impl std::fmt::Debug for MacKillSwitch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MacKillSwitch")
            .field("started", &*lock(&self.started))
            .finish()
    }
}

impl MacKillSwitch {
    /// Starts the tap thread once.
    fn ensure_started(&self) -> Result<()> {
        let mut started = lock(&self.started);
        if *started {
            return Ok(());
        }
        if !CGPreflightListenEventAccess() {
            return Err(PlatformError::PermissionMissing(
                Permission::InputMonitoring,
            ));
        }
        let (tx, rx) = mpsc::sync_channel(1);
        let state = Arc::clone(&self.state);
        std::thread::Builder::new()
            .name("stoop-killswitch".into())
            .spawn(move || run_tap(state, tx))
            .map_err(|e| PlatformError::Os(format!("cannot spawn the event tap thread: {e}")))?;
        stoop_platform::util::recv_until(&rx, START_TIMEOUT, "event tap startup")??;
        *started = true;
        Ok(())
    }
}

impl KillSwitchTap for MacKillSwitch {
    fn install(&self, on_kill: Box<dyn Fn() + Send + Sync>) -> Result<()> {
        self.ensure_started()?;
        lock(&self.state.kill).push(Arc::from(on_kill));
        Ok(())
    }

    /// Physical user activity. The stream ends immediately when the tap
    /// cannot run (Input Monitoring not granted).
    fn user_input(&self) -> Result<BoxStream<'static, UserInputActivity>> {
        self.ensure_started()?;
        let (tx, rx) = fmpsc::channel(SUBSCRIBER_BUFFER);
        lock(&self.state.subscribers).push(tx);
        Ok(rx.boxed())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_escape_fires_once() {
        let mut d = EscapeDetector::default();
        let t0 = Instant::now();
        assert!(!d.key_down(KEY_ESCAPE, false, t0));
        assert!(d.key_down(KEY_ESCAPE, false, t0 + Duration::from_millis(200)));
        // A third press starts a new gesture.
        assert!(!d.key_down(KEY_ESCAPE, false, t0 + Duration::from_millis(300)));
    }

    #[test]
    fn slow_repeat_or_interleaved_keys_do_not_fire() {
        let mut d = EscapeDetector::default();
        let t0 = Instant::now();
        assert!(!d.key_down(KEY_ESCAPE, false, t0));
        assert!(!d.key_down(KEY_ESCAPE, false, t0 + Duration::from_millis(900)));
        assert!(!d.key_down(0x00, false, t0 + Duration::from_millis(950)));
        assert!(!d.key_down(KEY_ESCAPE, false, t0 + Duration::from_millis(1000)));
        assert!(!d.key_down(KEY_ESCAPE, true, t0 + Duration::from_millis(1100)));
    }

    #[test]
    fn publish_throttles_and_drops_closed_subscribers() {
        let state = TapState::default();
        let (tx, mut rx) = fmpsc::channel(8);
        let (closed_tx, closed_rx) = fmpsc::channel(8);
        drop(closed_rx);
        lock(&state.subscribers).extend([tx, closed_tx]);
        let t0 = Instant::now();
        state.publish(UserInputActivity::Pointer, t0);
        state.publish(UserInputActivity::Pointer, t0 + Duration::from_millis(10));
        assert_eq!(lock(&state.subscribers).len(), 1);
        assert_eq!(rx.try_recv().ok(), Some(UserInputActivity::Pointer));
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn mask_covers_key_and_pointer_events() {
        let m = event_mask();
        assert_ne!(m & (1 << CGEventType::KeyDown.0), 0);
        assert_ne!(m & (1 << CGEventType::ScrollWheel.0), 0);
        assert_eq!(m & (1 << CGEventType::KeyUp.0), 0);
    }
}
