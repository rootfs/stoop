//! TCC permission checks, prompts and the identity macOS attributes them to.
#![allow(unsafe_code)]

use objc2_app_kit::{NSRunningApplication, NSWorkspace};
use objc2_core_graphics::{
    CGPreflightScreenCaptureAccess, CGRequestListenEventAccess, CGRequestScreenCaptureAccess,
};
use objc2_foundation::{NSBundle, NSOperatingSystemVersion, NSProcessInfo, NSString, NSURL};
use stoop_platform::{Grant, Permission, Permissions, PlatformError, Result};

use crate::ffi::{self, HidAccess};

const ANCESTOR_WALK_MAX: usize = 16;

#[derive(Debug, Default)]
pub struct MacPermissions;

/// Current authorization for `p`, without prompting.
pub(crate) fn grant(p: Permission) -> Grant {
    match p {
        Permission::Accessibility => {
            if ffi::ax_trusted() {
                Grant::Granted
            } else {
                Grant::Denied
            }
        }
        Permission::ScreenRecording => {
            if CGPreflightScreenCaptureAccess() {
                Grant::Granted
            } else {
                Grant::Denied
            }
        }
        Permission::Microphone => stoop_apple::microphone::grant(),
        Permission::InputMonitoring => match ffi::hid_access(true) {
            HidAccess::Granted => Grant::Granted,
            HidAccess::Denied => Grant::Denied,
            HidAccess::Unknown => Grant::NotDetermined,
        },
    }
}

/// From macOS 27.3, apps that control other apps are allowed under System &
/// App Protection Override; the Accessibility list is kept for assistive
/// tools (screen readers, voice control) with an Apple designation.
pub fn uses_protection_override() -> bool {
    let v = NSOperatingSystemVersion { majorVersion: 27, minorVersion: 3, patchVersion: 0 };
    NSProcessInfo::processInfo().isOperatingSystemAtLeastVersion(v)
}

/// The System Settings privacy pane for `p`.
pub(crate) fn settings_url(p: Permission) -> &'static str {
    match p {
        Permission::Accessibility if uses_protection_override() => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_AccessibilityApps"
        }
        Permission::Accessibility => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
        }
        Permission::ScreenRecording => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
        }
        Permission::Microphone => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
        }
        Permission::InputMonitoring => {
            "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
        }
    }
}

fn open_settings(p: Permission) -> Result<()> {
    let url = NSURL::URLWithString(&NSString::from_str(settings_url(p)))
        .ok_or_else(|| PlatformError::Os("invalid settings URL".into()))?;
    if NSWorkspace::sharedWorkspace().openURL(&url) {
        Ok(())
    } else {
        Err(PlatformError::Os("could not open System Settings".into()))
    }
}

impl Permissions for MacPermissions {
    fn status(&self) -> Vec<(Permission, Grant)> {
        [
            Permission::Microphone,
            Permission::ScreenRecording,
            Permission::Accessibility,
            Permission::InputMonitoring,
        ]
        .into_iter()
        .map(|p| (p, grant(p)))
        .collect()
    }

    /// Shows the system prompt where one exists and is still possible;
    /// otherwise opens the matching System Settings pane.
    fn request(&self, p: Permission) -> Result<()> {
        let before = grant(p);
        if before == Grant::Granted {
            return Ok(());
        }
        match p {
            Permission::Accessibility => {
                // The prompt only appears the first time; the pane always works.
                if ffi::ax_trusted_with_prompt() {
                    return Ok(());
                }
                open_settings(p)
            }
            Permission::ScreenRecording => {
                if CGRequestScreenCaptureAccess() {
                    return Ok(());
                }
                open_settings(p)
            }
            Permission::Microphone => {
                if before == Grant::NotDetermined {
                    stoop_apple::microphone::request();
                    Ok(())
                } else {
                    open_settings(p)
                }
            }
            Permission::InputMonitoring => {
                if before == Grant::NotDetermined && CGRequestListenEventAccess() {
                    return Ok(());
                }
                open_settings(p)
            }
        }
    }

    /// The app permissions are granted to: our bundle id, or for a bare
    /// executable the enclosing app (e.g. a terminal) that macOS holds
    /// responsible, or else the executable path.
    fn identity(&self) -> String {
        if let Some(id) = NSBundle::mainBundle().bundleIdentifier() {
            return id.to_string();
        }
        let exe = std::env::current_exe()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "unknown executable".into());
        let mut pid = std::process::id() as i32;
        for _ in 0..ANCESTOR_WALK_MAX {
            let Some(parent) = ffi::parent_pid(pid) else {
                break;
            };
            if parent <= 1 {
                break;
            }
            if let Some(bundle) =
                NSRunningApplication::runningApplicationWithProcessIdentifier(parent)
                    .and_then(|a| a.bundleIdentifier())
            {
                return format!("{bundle} (via {exe})");
            }
            pid = parent;
        }
        exe
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_urls_are_privacy_panes() {
        for p in [
            Permission::Microphone,
            Permission::ScreenRecording,
            Permission::Accessibility,
            Permission::InputMonitoring,
        ] {
            assert!(settings_url(p).starts_with("x-apple.systempreferences:"));
            assert!(settings_url(p).contains("?Privacy_"));
        }
    }

    #[test]
    fn status_covers_every_permission_and_identity_is_nonempty() {
        let perms = MacPermissions;
        assert_eq!(perms.status().len(), 4);
        assert!(!perms.identity().is_empty());
    }
}
