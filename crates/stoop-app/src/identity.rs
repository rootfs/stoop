//! Makes Stoop.app, not the terminal that started it, the app macOS asks
//! for privacy permissions and records them against.
//!
//! macOS charges a process's permissions to its "responsible" app: for a
//! program started from Terminal, that is Terminal. Run from inside
//! Stoop.app, the executable starts a copy of itself that disclaims that
//! inheritance (as Chromium, LLDB and iTerm2 do), so the prompts name Stoop
//! and the grants follow Stoop's signature. The copy shares the terminal, its
//! input and output and its Ctrl-C.
#![allow(unsafe_code)]

use std::ffi::{CString, OsString};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};

use anyhow::{bail, Context, Result};

const RELAUNCHED: &str = "STOOP_RESPONSIBLE";

unsafe extern "C" {
    // libquarantine (part of libSystem) since macOS 10.14.
    fn responsibility_spawnattrs_setdisclaim(attrs: *mut libc::posix_spawnattr_t, disclaim: libc::c_int) -> libc::c_int;
    fn responsibility_get_pid_responsible_for_pid(pid: libc::pid_t) -> libc::pid_t;
}

static CHILD: AtomicI32 = AtomicI32::new(0);

extern "C" fn forward(sig: libc::c_int) {
    let pid = CHILD.load(Ordering::Relaxed);
    if pid > 0 {
        // SAFETY: kill is async-signal-safe.
        unsafe { libc::kill(pid, sig) };
    }
}

/// Whether `exe` is an app bundle's main executable (`X.app/Contents/MacOS/x`).
fn in_app_bundle(exe: &Path) -> bool {
    let Some(macos) = exe.parent() else { return false };
    let Some(contents) = macos.parent() else { return false };
    macos.file_name().is_some_and(|n| n == "MacOS")
        && contents.file_name().is_some_and(|n| n == "Contents")
        && contents.parent().and_then(Path::extension).is_some_and(|e| e == "app")
}

/// Whether this process is already responsible for itself.
pub fn is_own_responsible() -> bool {
    // SAFETY: plain syscalls on our own pid.
    unsafe {
        let me = libc::getpid();
        responsibility_get_pid_responsible_for_pid(me) == me
    }
}

/// When running from inside Stoop.app on behalf of another app, runs a copy
/// that is responsible for itself and returns its exit code. Otherwise
/// returns `None` and the caller carries on.
pub fn relaunch_as_own_app() -> Result<Option<i32>> {
    let exe = std::env::current_exe()?.canonicalize()?;
    if !in_app_bundle(&exe) || std::env::var_os(RELAUNCHED).is_some() || is_own_responsible() {
        return Ok(None);
    }
    spawn_disclaimed(&exe).map(Some)
}

fn cstring(s: impl AsRef<std::ffi::OsStr>) -> Result<CString> {
    CString::new(s.as_ref().as_bytes()).context("argument contains a NUL byte")
}

fn spawn_disclaimed(exe: &Path) -> Result<i32> {
    let path = cstring(exe)?;
    let mut args = vec![path.clone()];
    for a in std::env::args_os().skip(1) {
        args.push(cstring(a)?);
    }
    let mut env = Vec::new();
    for (k, v) in std::env::vars_os() {
        let mut kv = OsString::from(&k);
        kv.push("=");
        kv.push(v);
        env.push(cstring(kv)?);
    }
    env.push(cstring(format!("{RELAUNCHED}=1"))?);
    let mut argv: Vec<*mut libc::c_char> = args.iter().map(|a| a.as_ptr().cast_mut()).collect();
    argv.push(std::ptr::null_mut());
    let mut envp: Vec<*mut libc::c_char> = env.iter().map(|e| e.as_ptr().cast_mut()).collect();
    envp.push(std::ptr::null_mut());

    // SAFETY: every pointer handed to posix_spawn outlives the call; the
    // attribute object is initialised before use and destroyed after.
    unsafe {
        let mut attr: libc::posix_spawnattr_t = std::ptr::null_mut();
        if libc::posix_spawnattr_init(&mut attr) != 0 {
            bail!("posix_spawnattr_init failed");
        }
        let mut defaults: libc::sigset_t = 0;
        libc::sigemptyset(&mut defaults);
        for sig in [libc::SIGINT, libc::SIGQUIT, libc::SIGTERM, libc::SIGHUP] {
            libc::sigaddset(&mut defaults, sig);
        }
        let mut rc = libc::posix_spawnattr_setsigdefault(&mut attr, &defaults);
        if rc == 0 {
            rc = libc::posix_spawnattr_setflags(&mut attr, libc::POSIX_SPAWN_SETSIGDEF as libc::c_short);
        }
        if rc == 0 {
            rc = responsibility_spawnattrs_setdisclaim(&mut attr, 1);
        }
        let mut pid: libc::pid_t = 0;
        if rc == 0 {
            rc = libc::posix_spawn(&mut pid, path.as_ptr(), std::ptr::null(), &attr, argv.as_ptr(), envp.as_ptr());
        }
        libc::posix_spawnattr_destroy(&mut attr);
        if rc != 0 {
            bail!("could not start as its own app: {}", std::io::Error::from_raw_os_error(rc));
        }
        CHILD.store(pid, Ordering::Relaxed);
        // The terminal delivers Ctrl-C and Ctrl-\ to the child directly;
        // signals aimed only at us are passed on.
        libc::signal(libc::SIGINT, libc::SIG_IGN);
        libc::signal(libc::SIGQUIT, libc::SIG_IGN);
        let handler = forward as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGHUP, handler);

        let mut status = 0;
        loop {
            if libc::waitpid(pid, &mut status, 0) == pid {
                break;
            }
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() != Some(libc::EINTR) {
                bail!("waiting for the app: {err}");
            }
        }
        Ok(if libc::WIFEXITED(status) {
            libc::WEXITSTATUS(status)
        } else if libc::WIFSIGNALED(status) {
            128 + libc::WTERMSIG(status)
        } else {
            1
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_bundle_executables_only() {
        assert!(in_app_bundle(Path::new("/Applications/Stoop.app/Contents/MacOS/stoop")));
        assert!(!in_app_bundle(Path::new("/usr/local/bin/stoop")));
        assert!(!in_app_bundle(Path::new("/x/Stoop/Contents/MacOS/stoop")));
        assert!(!in_app_bundle(Path::new("/x/Stoop.app/Contents/Resources/stoop")));
    }
}
