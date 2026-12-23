//! Apple-platform pieces of the macOS plugin.
//!
//! | Piece | Backend |
//! |---|---|
//! | [`ApplePresence`] | LocalAuthentication (Face ID, Touch ID, passcode or password) |
//! | [`microphone`] | AVFoundation capture authorization |
//! | [`speech`] | AVFAudio and Speech: the voice and the dictation of macOS |
#![cfg(target_vendor = "apple")]
#![allow(unsafe_code)]

pub mod microphone;
pub mod presence;
pub mod speech;

pub use presence::{ApplePresence, presence_kind};

/// Runs the main loop, which some frameworks tell their results through, until
/// `over`. For the main thread of a program that has no windows.
pub fn main_loop(over: impl Fn() -> bool) {
    use objc2_core_foundation::{CFRunLoop, CFRunLoopRunResult, kCFRunLoopDefaultMode};
    while !over() {
        // SAFETY: The mode is an immutable framework constant.
        let mode = unsafe { kCFRunLoopDefaultMode };
        // With nothing to wait for, it comes back at once.
        if CFRunLoop::run_in_mode(mode, 0.1, false) == CFRunLoopRunResult::Finished {
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }
}

/// Error code of an `NSError*` handed to a completion block.
pub(crate) fn nserror_code(err: *mut objc2_foundation::NSError) -> Option<isize> {
    // SAFETY: Framework completion handlers pass either null or a valid
    // NSError that lives for the duration of the callback.
    unsafe { err.as_ref() }.map(|e| e.code())
}
