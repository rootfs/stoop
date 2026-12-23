//! User-presence confirmation through LocalAuthentication: Touch ID or the
//! account password on a Mac, Face ID / Touch ID or the passcode on iOS.

use std::sync::Mutex;

use async_trait::async_trait;
use block2::RcBlock;
use futures::channel::oneshot;
use objc2::runtime::Bool;
use objc2_foundation::{NSError, NSString};
use objc2_local_authentication::{LAContext, LAPolicy};
use stoop_platform::{Approval, PlatformError, Presence, Result, UserPresence};

use stoop_platform::util::{clean_text, lock};

use crate::nserror_code;

const REASON_MAX: usize = 200;

#[derive(Debug, Default)]
pub struct ApplePresence;

fn can_evaluate(policy: LAPolicy) -> bool {
    // SAFETY: A fresh context; `canEvaluatePolicy:error:` has no other
    // preconditions.
    unsafe { LAContext::new().canEvaluatePolicy_error(policy).is_ok() }
}

/// The strongest presence check this machine supports right now.
pub fn presence_kind() -> Presence {
    if can_evaluate(LAPolicy::DeviceOwnerAuthenticationWithBiometrics) {
        Presence::Biometric
    } else if can_evaluate(LAPolicy::DeviceOwnerAuthentication) {
        Presence::Password
    } else {
        Presence::None
    }
}

/// Maps an `LAError` code. Unknown failures count as a denial (fail closed).
fn map_la_error(code: isize) -> Approval {
    match code {
        // passcodeNotSet, biometryNotAvailable, biometryNotEnrolled,
        // biometryLockout, invalidContext, notInteractive
        -5 | -6 | -7 | -8 | -10 | -1004 => Approval::Unavailable,
        // authenticationFailed, userCancel, userFallback, systemCancel,
        // appCancel and anything unrecognised
        _ => Approval::Denied,
    }
}

type Reply = std::result::Result<(), Option<isize>>;

/// Starts the evaluation. Kept synchronous so no non-`Send` Objective-C
/// object lives across an await point.
fn start(reason: &str) -> Result<Option<oneshot::Receiver<Reply>>> {
    let reason = clean_text(reason, REASON_MAX);
    if reason.is_empty() {
        return Err(PlatformError::Refused(
            "a reason is required to ask for approval".into(),
        ));
    }
    // SAFETY: Creating a context has no preconditions.
    let ctx = unsafe { LAContext::new() };
    let policy = LAPolicy::DeviceOwnerAuthentication;
    // SAFETY: Valid context and policy.
    if unsafe { ctx.canEvaluatePolicy_error(policy) }.is_err() {
        return Ok(None);
    }
    let (tx, rx) = oneshot::channel::<Reply>();
    let tx = Mutex::new(Some(tx));
    let keep_alive = ctx.clone();
    let reply = RcBlock::new(move |ok: Bool, err: *mut NSError| {
        // The context must outlive the evaluation; the block owns a reference.
        let _ = &keep_alive;
        let result = if ok.as_bool() {
            Ok(())
        } else {
            Err(nserror_code(err))
        };
        if let Some(tx) = lock(&tx).take() {
            let _ = tx.send(result);
        }
    });
    // SAFETY: `reason` is non-empty (an empty reason raises an exception),
    // and LocalAuthentication retains `reply` until it has been called.
    unsafe {
        ctx.evaluatePolicy_localizedReason_reply(policy, &NSString::from_str(&reason), &reply);
    }
    Ok(Some(rx))
}

#[async_trait]
impl UserPresence for ApplePresence {
    async fn confirm(&self, reason: &str) -> Result<Approval> {
        let Some(rx) = start(reason)? else {
            return Ok(Approval::Unavailable);
        };
        Ok(match rx.await {
            Ok(Ok(())) => Approval::Approved,
            Ok(Err(Some(code))) => map_la_error(code),
            Ok(Err(None)) | Err(_) => Approval::Denied,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn la_errors_fail_closed() {
        assert_eq!(map_la_error(-2), Approval::Denied);
        assert_eq!(map_la_error(-1), Approval::Denied);
        assert_eq!(map_la_error(-12345), Approval::Denied);
        assert_eq!(map_la_error(-5), Approval::Unavailable);
        assert_eq!(map_la_error(-1004), Approval::Unavailable);
    }

    #[test]
    fn empty_reason_is_refused_without_prompting() {
        let r = futures::executor::block_on(ApplePresence.confirm(" \n "));
        assert!(matches!(r, Err(PlatformError::Refused(_))));
    }
}
