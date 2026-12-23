//! Small runtime-agnostic helpers shared by the platform plugins.

use std::time::{Duration, Instant};

use futures::channel::oneshot;
use crate::{PlatformError, Result};

/// Runs blocking OS work on a fresh named thread and awaits its result
/// without depending on a particular async runtime.
pub async fn run_blocking<T, F>(name: &str, f: F) -> Result<T>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T> + Send + 'static,
{
    let (tx, rx) = oneshot::channel();
    std::thread::Builder::new()
        .name(format!("stoop-{name}"))
        .spawn(move || {
            let _ = tx.send(f());
        })
        .map_err(|e| PlatformError::Os(format!("cannot spawn {name} thread: {e}")))?;
    rx.await
        .map_err(|_| PlatformError::Os(format!("{name} worker stopped unexpectedly")))?
}

/// Waits on a std channel with a deadline, mapping timeout/disconnect to
/// platform errors.
pub fn recv_until<T>(
    rx: &std::sync::mpsc::Receiver<T>,
    timeout: Duration,
    what: &str,
) -> Result<T> {
    rx.recv_timeout(timeout).map_err(|e| match e {
        std::sync::mpsc::RecvTimeoutError::Timeout => {
            PlatformError::Os(format!("{what} timed out after {timeout:?}"))
        }
        std::sync::mpsc::RecvTimeoutError::Disconnected => {
            PlatformError::Os(format!("{what} completed without a result"))
        }
    })
}

/// A simple deadline.
#[derive(Debug, Clone, Copy)]
pub struct Deadline(Instant);

impl Deadline {
    pub fn after(d: Duration) -> Self {
        Self(Instant::now() + d)
    }
    pub fn passed(&self) -> bool {
        Instant::now() >= self.0
    }
}

/// Locks a mutex, recovering the data if a previous holder panicked. All
/// state guarded this way stays consistent across a panic (plain
/// collections and counters).
pub fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Collapses whitespace runs, drops control characters and truncates to
/// `max` characters (appending `…` when cut).
pub fn clean_text(s: &str, max: usize) -> String {
    let mut out = String::with_capacity(s.len().min(max * 4));
    let mut count = 0;
    let mut pending_space = false;
    for c in s.chars() {
        if c.is_whitespace() || c.is_control() {
            pending_space = !out.is_empty();
            continue;
        }
        if pending_space {
            if count + 1 >= max {
                out.push('…');
                return out;
            }
            out.push(' ');
            count += 1;
            pending_space = false;
        }
        if count >= max {
            out.push('…');
            return out;
        }
        out.push(c);
        count += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleans_text() {
        assert_eq!(clean_text("  hello \n\t world  ", 100), "hello world");
        assert_eq!(clean_text("abcdef", 3), "abc…");
        assert_eq!(clean_text("ab cd", 3), "ab…");
        assert_eq!(clean_text("a\u{0}b", 10), "a b");
        assert_eq!(clean_text("", 10), "");
    }
}
