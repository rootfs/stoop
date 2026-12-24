//! The computer without its screen, mouse and keyboard, for a job that goes on
//! beside the one that has them.

use std::sync::Arc;

use async_trait::async_trait;
use stoop_platform::{
    AccessibilityTree, AppActions, Approval, Apps, Capabilities, DuplexAudio, InputSynth, KillSwitchTap, NoScreen, Permissions, Platform,
    ScreenCapture, UserPresence,
};

pub(super) struct OffScreen(pub(super) Arc<dyn Platform>);

impl Platform for OffScreen {
    fn name(&self) -> &'static str {
        self.0.name()
    }
    fn capabilities(&self) -> Capabilities {
        self.0.capabilities()
    }
    fn audio(&self) -> Option<Arc<dyn DuplexAudio>> {
        None
    }
    fn screen(&self) -> Option<Arc<dyn ScreenCapture>> {
        None
    }
    fn accessibility(&self) -> Option<Arc<dyn AccessibilityTree>> {
        None
    }
    fn input(&self) -> Option<Arc<dyn InputSynth>> {
        None
    }
    fn apps(&self) -> Arc<dyn Apps> {
        self.0.apps()
    }
    fn permissions(&self) -> Arc<dyn Permissions> {
        self.0.permissions()
    }
    // It does not touch the mouse, so the user using theirs is no reason to
    // stop.
    fn kill_switch(&self) -> Option<Arc<dyn KillSwitchTap>> {
        None
    }
    fn presence(&self) -> Arc<dyn UserPresence> {
        Arc::new(Nobody)
    }
    fn app_actions(&self) -> Option<Arc<dyn AppActions>> {
        self.0.app_actions()
    }
    fn secure_input_active(&self) -> bool {
        self.0.secure_input_active()
    }
    fn no_screen(&self) -> Option<NoScreen> {
        Some(NoScreen::Taken)
    }
}

/// The user is asked by the one who talks with them, and by nobody else.
struct Nobody;

#[async_trait]
impl UserPresence for Nobody {
    async fn confirm(&self, _: &str) -> stoop_platform::Result<Approval> {
        Ok(Approval::Unavailable)
    }
}
