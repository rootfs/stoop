//! Apple-platform pieces of the macOS plugin.
//!
//! | Piece | Backend |
//! |---|---|
//! | [`ApplePresence`] | LocalAuthentication (Face ID, Touch ID, passcode or password) |
//! | [`microphone`] | AVFoundation capture authorization |
#![cfg(target_vendor = "apple")]
#![allow(unsafe_code)]

pub mod microphone;
pub mod presence;

pub use presence::{ApplePresence, presence_kind};

/// Error code of an `NSError*` handed to a completion block.
pub(crate) fn nserror_code(err: *mut objc2_foundation::NSError) -> Option<isize> {
    // SAFETY: Framework completion handlers pass either null or a valid
    // NSError that lives for the duration of the callback.
    unsafe { err.as_ref() }.map(|e| e.code())
}
