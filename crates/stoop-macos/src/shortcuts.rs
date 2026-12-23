//! App actions backed by the Shortcuts app, through `/usr/bin/shortcuts`.
//!
//! The binary is invoked directly (never through a shell) and only with
//! identifiers that the Shortcuts app itself listed, so a caller cannot
//! smuggle options or arbitrary arguments into the command line.

use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

use async_trait::async_trait;
use stoop_platform::{AppAction, AppActions, PlatformError, Result};

use crate::roles::clean_text;
use stoop_platform::util::{Deadline, run_blocking};

const SHORTCUTS: &str = "/usr/bin/shortcuts";
const LIST_TIMEOUT: Duration = Duration::from_secs(20);
const RUN_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_OUTPUT: usize = 1 << 20;
const MAX_INPUT: usize = 1 << 20;
const MAX_STDERR: usize = 8 << 10;

#[derive(Debug, Default)]
pub struct MacShortcuts;

/// Parses one line of `shortcuts list --show-identifiers`:
/// `Name (XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX)`.
pub(crate) fn parse_list_line(line: &str) -> Option<AppAction> {
    let line = line.trim_end();
    let body = line.strip_suffix(')')?;
    let open = body.rfind(" (")?;
    let (name, id) = (&body[..open], &body[open + 2..]);
    if !is_uuid(id) || name.trim().is_empty() {
        return None;
    }
    Some(AppAction {
        id: id.to_string(),
        name: name.to_string(),
        description: format!("Shortcuts: {}", clean_text(name, 200)),
        input_schema: None,
        app: None,
    })
}

fn is_uuid(s: &str) -> bool {
    let groups: Vec<&str> = s.split('-').collect();
    groups.len() == 5
        && groups
            .iter()
            .zip([8, 4, 4, 4, 12])
            .all(|(g, n)| g.len() == n && g.chars().all(|c| c.is_ascii_hexdigit()))
}

struct Output {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    success: bool,
}

/// Runs `/usr/bin/shortcuts` with `args`, feeding `input` on stdin, with a
/// hard timeout and capped output.
fn run_cli(args: &[&str], input: Option<Vec<u8>>, timeout: Duration) -> Result<Output> {
    let mut child = Command::new(SHORTCUTS)
        .args(args)
        .stdin(if input.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .spawn()
        .map_err(|e| PlatformError::Os(format!("cannot start shortcuts: {e}")))?;

    let writer = match (input, child.stdin.take()) {
        (Some(data), Some(mut stdin)) => Some(std::thread::spawn(move || {
            let _ = stdin.write_all(&data);
        })),
        _ => None,
    };
    let stdout = child.stdout.take().map(|s| reader(s, MAX_OUTPUT));
    let stderr = child.stderr.take().map(|s| reader(s, MAX_STDERR));

    let status = wait_with_timeout(&mut child, timeout)?;
    if let Some(w) = writer {
        let _ = w.join();
    }
    let collect = |h: Option<std::thread::JoinHandle<(Vec<u8>, bool)>>| {
        h.and_then(|h| h.join().ok()).unwrap_or_default()
    };
    let (stdout, overflow) = collect(stdout);
    let (stderr, _) = collect(stderr);
    if overflow {
        return Err(PlatformError::Refused(format!(
            "shortcut output exceeds {MAX_OUTPUT} bytes"
        )));
    }
    Ok(Output {
        stdout,
        stderr,
        success: status,
    })
}

/// Reads up to `cap` bytes, then drains the rest so the child never blocks.
fn reader<R: Read + Send + 'static>(
    mut r: R,
    cap: usize,
) -> std::thread::JoinHandle<(Vec<u8>, bool)> {
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let _ = (&mut r).take(cap as u64).read_to_end(&mut buf);
        let overflow = std::io::copy(&mut r, &mut std::io::sink()).unwrap_or(0) > 0;
        (buf, overflow)
    })
}

fn wait_with_timeout(child: &mut Child, timeout: Duration) -> Result<bool> {
    let deadline = Deadline::after(timeout);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Ok(status.success()),
            Ok(None) if deadline.passed() => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(PlatformError::Os("shortcut timed out".into()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(25)),
            Err(e) => return Err(PlatformError::Os(format!("waiting for shortcuts: {e}"))),
        }
    }
}

fn list_blocking() -> Result<Vec<AppAction>> {
    let out = run_cli(&["list", "--show-identifiers"], None, LIST_TIMEOUT)?;
    if !out.success {
        return Err(failure("listing shortcuts", &out.stderr));
    }
    Ok(String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(parse_list_line)
        .collect())
}

fn failure(what: &str, stderr: &[u8]) -> PlatformError {
    let msg = clean_text(&String::from_utf8_lossy(stderr), 300);
    if msg.is_empty() {
        PlatformError::Os(format!("{what} failed"))
    } else {
        PlatformError::Os(format!("{what} failed: {msg}"))
    }
}

fn run_blocking_shortcut(id: String, input: Option<String>) -> Result<String> {
    if input.as_ref().is_some_and(|i| i.len() > MAX_INPUT) {
        return Err(PlatformError::Refused(format!(
            "input exceeds {MAX_INPUT} bytes"
        )));
    }
    // Resolve against the user's own list: accepts an identifier or an
    // exact name, and always runs by identifier.
    let actions = list_blocking()?;
    let action = actions
        .iter()
        .find(|a| a.id.eq_ignore_ascii_case(&id))
        .or_else(|| actions.iter().find(|a| a.name == id))
        .ok_or_else(|| PlatformError::Refused(format!("no shortcut {:?}", clean_text(&id, 80))))?;
    let mut args = vec![
        "run",
        action.id.as_str(),
        "--output-type",
        "public.plain-text",
    ];
    if input.is_some() {
        args.extend(["--input-path", "/dev/stdin"]);
    }
    let out = run_cli(&args, input.map(String::into_bytes), RUN_TIMEOUT)?;
    if !out.success {
        return Err(failure("the shortcut", &out.stderr));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim_end().to_string())
}

#[async_trait]
impl AppActions for MacShortcuts {
    async fn list(&self) -> Result<Vec<AppAction>> {
        run_blocking("shortcuts", list_blocking).await
    }

    async fn run(&self, id: &str, input: Option<String>) -> Result<String> {
        let id = id.to_string();
        run_blocking("shortcuts", move || run_blocking_shortcut(id, input)).await
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parses_list_lines() {
        let a = parse_list_line("Make (GIF) (6DF8E9E5-9150-49B4-9A45-8EE3CF94CCCD)").unwrap();
        assert_eq!(a.name, "Make (GIF)");
        assert_eq!(a.id, "6DF8E9E5-9150-49B4-9A45-8EE3CF94CCCD");
        assert!(parse_list_line("Plain name").is_none());
        assert!(parse_list_line("Bad (not-a-uuid)").is_none());
        assert!(parse_list_line(" (6DF8E9E5-9150-49B4-9A45-8EE3CF94CCCD)").is_none());
    }

    #[test]
    fn rejects_unknown_shortcut_without_running_anything() {
        let r = run_blocking_shortcut("--help".into(), None);
        assert!(matches!(r, Err(PlatformError::Refused(_))), "{r:?}");
    }

    #[test]
    fn reader_caps_output() {
        let (buf, overflow) = reader(std::io::Cursor::new(vec![1u8; 100]), 10)
            .join()
            .unwrap();
        assert_eq!(buf.len(), 10);
        assert!(overflow);
    }
}
