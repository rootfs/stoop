//! The search path a terminal has. macOS starts an app with only the system's
//! own folders in it, where neither the Copilot CLI nor what MCP servers run
//! on is found.

use std::ffi::{OsStr, OsString};
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::Result;

/// Set once it is done, so that it is never done twice.
const DONE: &str = "STOOP_PATH_ADOPTED";
const SHELL_WAIT: Duration = Duration::from_secs(3);

/// Starts this program anew with the user's own search path, if `command` is
/// not on the one it has. Every program it starts then has it too.
pub fn adopt(command: &Path) -> Result<()> {
    let now = std::env::var_os("PATH").unwrap_or_default();
    if on(&now, command) || std::env::var_os(DONE).is_some() {
        return Ok(());
    }
    let shell = std::env::var_os("SHELL").unwrap_or_else(|| "/bin/zsh".into());
    let path = joined(&now, &from_shell(&shell).unwrap_or_default(), dirs::home_dir().as_deref());
    Err(Command::new(std::env::current_exe()?).args(std::env::args_os().skip(1)).env("PATH", path).env(DONE, "1").exec().into())
}

fn on(path: &OsStr, command: &Path) -> bool {
    command.components().count() > 1 || std::env::split_paths(path).any(|d| d.join(command).is_file())
}

/// What the user's shell makes of it, in the files it reads when it starts.
fn from_shell(shell: &OsStr) -> Option<OsString> {
    let mut child = Command::new(shell)
        .args(["-ilc", "printf '\\n%s' \"$PATH\""])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .process_group(0)
        .spawn()
        .ok()?;
    let start = Instant::now();
    while child.try_wait().ok()?.is_none() {
        if start.elapsed() > SHELL_WAIT {
            let _ = child.kill();
            let _ = child.wait();
            return None;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let out = String::from_utf8(child.wait_with_output().ok()?.stdout).ok()?;
    // Whatever else those files print comes before it.
    out.lines().last().filter(|l| l.contains('/')).map(Into::into)
}

/// The shell's folders, then those it had, then the usual ones.
fn joined(now: &OsStr, shell: &OsStr, home: Option<&Path>) -> OsString {
    let usual = ["/opt/homebrew/bin", "/usr/local/bin"].map(PathBuf::from);
    let mut all: Vec<PathBuf> = Vec::new();
    for d in std::env::split_paths(shell).chain(std::env::split_paths(now)).chain(usual).chain(home.map(|h| h.join(".local/bin"))) {
        if d.is_absolute() && !all.contains(&d) {
            all.push(d);
        }
    }
    std::env::join_paths(all).unwrap_or_else(|_| now.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shells_folders_come_first_and_none_twice() {
        let path = joined("/usr/bin:/bin".as_ref(), "/opt/tools:/usr/bin:relative".as_ref(), Some(Path::new("/Users/ada")));
        assert_eq!(path, "/opt/tools:/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin:/Users/ada/.local/bin");
    }

    #[test]
    fn a_command_is_found_by_name_only_where_it_is() {
        assert!(on("/nowhere:/bin".as_ref(), Path::new("sh")));
        assert!(!on("/nowhere".as_ref(), Path::new("sh")));
        assert!(on("".as_ref(), Path::new("/opt/copilot")), "its place is given");
    }

    #[test]
    fn a_shell_that_says_nothing_useful_is_ignored() {
        assert!(from_shell("/bin/sh".as_ref()).is_some_and(|p| on(&p, Path::new("ls"))));
        assert!(from_shell("/usr/bin/true".as_ref()).is_none());
        assert!(from_shell("/no/such/shell".as_ref()).is_none());
    }
}
