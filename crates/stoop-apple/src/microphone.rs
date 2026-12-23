//! Microphone authorization through AVFoundation (the same call on macOS and
//! iOS).

use block2::RcBlock;
use objc2::runtime::Bool;
use objc2_av_foundation::{AVAuthorizationStatus, AVCaptureDevice, AVMediaTypeAudio};
use stoop_platform::Grant;

/// The current grant, without prompting.
pub fn grant() -> Grant {
    // SAFETY: `AVMediaTypeAudio` is an immutable framework constant.
    let Some(audio) = (unsafe { AVMediaTypeAudio }) else {
        return Grant::NotDetermined;
    };
    // SAFETY: `audio` is one of the two media types the API accepts.
    map_status(unsafe { AVCaptureDevice::authorizationStatusForMediaType(audio) })
}

fn map_status(status: AVAuthorizationStatus) -> Grant {
    match status {
        AVAuthorizationStatus::Authorized => Grant::Granted,
        AVAuthorizationStatus::NotDetermined => Grant::NotDetermined,
        _ => Grant::Denied,
    }
}

/// Shows the system prompt. The OS shows it once; after that only Settings
/// can change the answer.
pub fn request() {
    // SAFETY: `AVMediaTypeAudio` is an immutable framework constant.
    let Some(audio) = (unsafe { AVMediaTypeAudio }) else {
        return;
    };
    let block = RcBlock::new(|_granted: Bool| {});
    // SAFETY: `audio` is a valid media type and `block` is retained by
    // AVFoundation until it has been called.
    unsafe { AVCaptureDevice::requestAccessForMediaType_completionHandler(audio, &block) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn restricted_and_denied_are_denials() {
        assert_eq!(map_status(AVAuthorizationStatus::Authorized), Grant::Granted);
        assert_eq!(map_status(AVAuthorizationStatus::NotDetermined), Grant::NotDetermined);
        assert_eq!(map_status(AVAuthorizationStatus::Denied), Grant::Denied);
        assert_eq!(map_status(AVAuthorizationStatus::Restricted), Grant::Denied);
    }
}
