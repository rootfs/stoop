//! Web content in Chromium-based apps (Chrome, Edge, Brave, Arc and every
//! Electron app) is left out of the accessibility tree until an assistive
//! client asks for it: until then a page is an empty web area, and the agent
//! could read it only from pixels.
//!
//! The request is the app-level `AXManualAccessibility` attribute, and for
//! apps that do not know it (Chrome itself), `AXEnhancedUserInterface`. Only
//! Chromium apps are asked: native apps take the second attribute as a
//! screen reader arriving and change how they behave for the rest of their
//! life. Chromium builds the tree some time after the request, may answer
//! that it refused while doing so, and starts that wait over whenever it is
//! asked again, so a request is made once, waited on for a bounded time, and
//! repeated only after a long pause.

use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

use objc2_application_services::{AXError, AXUIElement};
use objc2_core_foundation::CFRetained;

use crate::ffi;

/// How long the first look at a Chromium app waits for its page tree.
const FIRST_WAIT: Duration = Duration::from_secs(3);
const POLL: Duration = Duration::from_millis(100);
/// After this long with no page tree, the request is made again.
const ASK_AGAIN_AFTER: Duration = Duration::from_secs(30);
/// Nodes looked at to find a web area; menus are skipped.
const PROBE_VISITS: usize = 400;
const PROBE_DEPTH: usize = 12;

/// Whether an app bundle embeds Chromium: its frameworks carry Chromium's
/// resource pack. True of Chrome and its derivatives and of Electron apps.
pub(crate) fn embeds_chromium(bundle: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(bundle.join("Contents/Frameworks")) else {
        return false;
    };
    entries.flatten().any(|e| {
        let fw = e.path();
        fw.extension().is_some_and(|x| x == "framework")
            && (fw.join("Resources/chrome_100_percent.pak").exists()
                || fw.join("Versions/Current/Resources/chrome_100_percent.pak").exists())
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    /// Not a Chromium app: nothing to ask for.
    NotNeeded,
    Ready,
    Pending { asked_at: Instant },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Step {
    Skip,
    /// First look at this process: ask, and wait for the tree.
    AskAndWait,
    /// Asked before and not seen yet: look without waiting, asking again
    /// only if the last request is old.
    Check { ask_again: bool },
}

fn next_step(state: Option<State>, now: Instant) -> Step {
    match state {
        None => Step::AskAndWait,
        Some(State::NotNeeded | State::Ready) => Step::Skip,
        Some(State::Pending { asked_at }) => Step::Check {
            ask_again: now.saturating_duration_since(asked_at) >= ASK_AGAIN_AFTER,
        },
    }
}

/// Per process (pid and launch time, since pids are reused) state of the
/// request.
#[derive(Debug, Default)]
pub(crate) struct WebTrees {
    states: HashMap<(i32, u64), State>,
}

impl WebTrees {
    /// Makes sure the frontmost app's web content is in its tree when it
    /// can be, before a snapshot walks it.
    pub(crate) fn prepare(&mut self, app: &AXUIElement, pid: i32) {
        let Some((bundle, launched)) = crate::apps::bundle_and_launch(pid) else {
            return;
        };
        let key = (pid, launched);
        let now = Instant::now();
        let state = match next_step(self.states.get(&key).copied(), now) {
            Step::Skip => return,
            Step::AskAndWait if !embeds_chromium(&bundle) => State::NotNeeded,
            Step::AskAndWait => {
                ask(app);
                if wait_for_content(app, FIRST_WAIT) { State::Ready } else { State::Pending { asked_at: now } }
            }
            Step::Check { ask_again } => {
                if has_web_content(app) {
                    State::Ready
                } else if ask_again {
                    ask(app);
                    State::Pending { asked_at: now }
                } else {
                    return;
                }
            }
        };
        self.states.insert(key, state);
    }
}

fn ask(app: &AXUIElement) {
    if ffi::ax_set_bool(app, "AXManualAccessibility", true).is_ok() {
        return;
    }
    // Chrome turns its tree on even when it answers that it would not.
    let _ = ffi::ax_set_bool(app, "AXEnhancedUserInterface", true);
}

fn wait_for_content(app: &AXUIElement, limit: Duration) -> bool {
    let until = Instant::now() + limit;
    loop {
        if has_web_content(app) {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(POLL);
    }
}

/// Whether a web area in the app's windows has anything in it.
fn has_web_content(app: &AXUIElement) -> bool {
    let mut visits = PROBE_VISITS;
    let mut level: Vec<CFRetained<AXUIElement>> = children(app);
    for _ in 0..PROBE_DEPTH {
        let mut next = Vec::new();
        for el in level {
            if visits == 0 {
                return false;
            }
            visits -= 1;
            let role = ffi::ax_attr(&el, "AXRole").ok().flatten().as_deref().and_then(ffi::as_string);
            match role.as_deref() {
                Some("AXMenuBar") => {}
                Some("AXWebArea") => {
                    if !children(&el).is_empty() {
                        return true;
                    }
                }
                _ => next.extend(children(&el)),
            }
        }
        if next.is_empty() {
            return false;
        }
        level = next;
    }
    false
}

fn children(el: &AXUIElement) -> Vec<CFRetained<AXUIElement>> {
    match ffi::ax_attr(el, "AXChildren") {
        Ok(Some(v)) => ffi::ax_children(&v),
        Ok(None) | Err(AXError::NoValue | AXError::AttributeUnsupported) => Vec::new(),
        Err(_) => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_is_asked_once_then_checked_and_asked_again_only_after_a_pause() {
        let now = Instant::now();
        assert_eq!(next_step(None, now), Step::AskAndWait);
        assert_eq!(next_step(Some(State::Ready), now), Step::Skip);
        assert_eq!(next_step(Some(State::NotNeeded), now), Step::Skip);
        let pending = State::Pending { asked_at: now };
        assert_eq!(next_step(Some(pending), now + Duration::from_secs(5)), Step::Check { ask_again: false });
        assert_eq!(next_step(Some(pending), now + ASK_AGAIN_AFTER), Step::Check { ask_again: true });
    }

    #[test]
    fn chromium_is_recognised_by_its_resource_pack_in_any_framework() {
        let root = std::env::temp_dir().join(format!("stoop-webtree-{}", std::process::id()));
        let electron = root.join("Chat.app/Contents/Frameworks/Electron Framework.framework/Versions/Current/Resources");
        let native = root.join("Slides.app/Contents/Frameworks/Slides Kit.framework/Resources");
        for d in [&electron, &native] {
            assert!(std::fs::create_dir_all(d).is_ok());
        }
        assert!(std::fs::write(electron.join("chrome_100_percent.pak"), b"").is_ok());
        assert!(std::fs::write(native.join("Assets.car"), b"").is_ok());
        assert!(embeds_chromium(&root.join("Chat.app")));
        assert!(!embeds_chromium(&root.join("Slides.app")));
        assert!(!embeds_chromium(&root.join("Missing.app")));
        let _ = std::fs::remove_dir_all(&root);
    }
}
