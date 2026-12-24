//! macOS implementation of the `stoop-platform` traits.
//!
//! | Trait | Backend |
//! |---|---|
//! | [`ScreenCapture`](stoop_platform::ScreenCapture) | ScreenCaptureKit single-frame capture, PNG in memory |
//! | [`AccessibilityTree`](stoop_platform::AccessibilityTree) | `AXUIElement` on a dedicated worker thread |
//! | [`InputSynth`](stoop_platform::InputSynth) | `CGEvent`, marked as synthesized |
//! | [`Apps`](stoop_platform::Apps) | `NSWorkspace` |
//! | [`Permissions`](stoop_platform::Permissions) | TCC preflight checks and System Settings panes |
//! | [`KillSwitchTap`](stoop_platform::KillSwitchTap) | listen-only `CGEventTap` (double Escape) |
//! | [`UserPresence`](stoop_platform::UserPresence) | LocalAuthentication (Touch ID / password) |
//! | [`AppActions`](stoop_platform::AppActions) | `/usr/bin/shortcuts` |
//! | [`DuplexAudio`](stoop_platform::DuplexAudio) | Voice Processing I/O (echo-cancelled), cpal fallback |
//!
//! Screen pixels and audio are held in memory only and never written to
//! disk. Secure text fields are never read, and typing is refused while one
//! has focus.
#![cfg(target_os = "macos")]

mod apps;
mod ax;
mod ffi;
mod geometry;
mod input;
mod keymap;
mod killswitch;
mod permissions;
mod reading;
mod roles;
mod screen;
mod shortcuts;
mod voice;
mod webtree;

use std::sync::Arc;

use stoop_platform::{
    AccessibilityTree, AppActions, Apps, Capabilities, DuplexAudio, InputScope, InputSynth,
    KillSwitchTap, Permissions, Platform, ScreenCapture, UserPresence,
};

pub use apps::MacApps;
pub use ax::MacAccessibility;
pub use input::MacInput;
pub use killswitch::MacKillSwitch;
pub use permissions::{uses_protection_override, MacPermissions};
/// Touch ID or the account password.
pub type MacPresence = stoop_apple::ApplePresence;
pub use screen::MacScreen;
pub use shortcuts::MacShortcuts;
/// Echo-cancelled duplex audio (Voice Processing I/O, cpal fallback).
pub use voice::MacAudio;

/// The macOS platform. Cheap to clone pieces out of; create one per process.
#[derive(Debug)]
pub struct MacPlatform {
    audio: Arc<MacAudio>,
    screen: Arc<MacScreen>,
    accessibility: Arc<MacAccessibility>,
    input: Arc<MacInput>,
    apps: Arc<MacApps>,
    permissions: Arc<MacPermissions>,
    kill_switch: Arc<MacKillSwitch>,
    presence: Arc<MacPresence>,
    app_actions: Arc<MacShortcuts>,
}

impl MacPlatform {
    pub fn new() -> Self {
        Self {
            audio: Arc::new(MacAudio::new(stoop_apple::microphone::grant)),
            screen: Arc::default(),
            accessibility: Arc::default(),
            input: Arc::default(),
            apps: Arc::default(),
            permissions: Arc::default(),
            kill_switch: Arc::default(),
            presence: Arc::default(),
            app_actions: Arc::default(),
        }
    }
}

impl Default for MacPlatform {
    fn default() -> Self {
        Self::new()
    }
}

impl Platform for MacPlatform {
    fn name(&self) -> &'static str {
        "macos"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            accessibility_tree: true,
            hardware_aec: self.audio.echo_cancellation(),
            window_capture: true,
            input_injection: InputScope::All,
            global_hotkeys: true,
            user_presence: stoop_apple::presence_kind(),
            app_actions: std::path::Path::new("/usr/bin/shortcuts").exists(),
        }
    }

    fn audio(&self) -> Option<Arc<dyn DuplexAudio>> {
        Some(self.audio.clone())
    }

    fn screen(&self) -> Option<Arc<dyn ScreenCapture>> {
        Some(self.screen.clone())
    }

    fn accessibility(&self) -> Option<Arc<dyn AccessibilityTree>> {
        Some(self.accessibility.clone())
    }

    fn input(&self) -> Option<Arc<dyn InputSynth>> {
        Some(self.input.clone())
    }

    fn apps(&self) -> Arc<dyn Apps> {
        self.apps.clone()
    }

    fn permissions(&self) -> Arc<dyn Permissions> {
        self.permissions.clone()
    }

    fn kill_switch(&self) -> Option<Arc<dyn KillSwitchTap>> {
        Some(self.kill_switch.clone())
    }

    fn presence(&self) -> Arc<dyn UserPresence> {
        self.presence.clone()
    }

    fn app_actions(&self) -> Option<Arc<dyn AppActions>> {
        Some(self.app_actions.clone())
    }

    fn no_screen(&self) -> Option<stoop_platform::NoScreen> {
        use stoop_platform::NoScreen;
        // A closed lid with another display attached leaves a screen to use.
        if screen::list_displays().is_empty() {
            return Some(if ffi::lid_closed() { NoScreen::LidClosed } else { NoScreen::Asleep });
        }
        if ffi::session_locked() {
            return Some(NoScreen::Locked);
        }
        ffi::display_asleep().then_some(NoScreen::Asleep)
    }

    fn wake_display(&self) {
        ffi::declare_user_active();
    }

    fn secure_input_active(&self) -> bool {
        ffi::secure_input_enabled()
    }
}
