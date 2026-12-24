//! What people have to know, and agree to, before Stoop does anything.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

const TEXT: &str = include_str!("../DISCLAIMER.md");

/// The notice, without its Markdown.
pub fn text() -> String {
    let plain = TEXT.replace("**", "").replace("](LICENSE)", "").replace('[', "");
    let mut out = String::new();
    let mut open = false;
    for l in plain.lines().skip(1) {
        let heading = l.starts_with('#');
        if l.is_empty() || heading || l.starts_with("- ") {
            if open {
                out.push('\n');
            }
            open = false;
        }
        if l.is_empty() {
            out.push('\n');
            continue;
        }
        if open {
            out.push(' ');
        }
        out.push_str(&l.trim_start_matches(['#', ' ']).replacen("- ", if l.starts_with("- ") { "•  " } else { "- " }, 1));
        open = true;
    }
    out.trim().to_owned()
}

fn file() -> Result<PathBuf> {
    Ok(crate::config::folder()?.join("agreed"))
}

/// Another wording has to be agreed to again.
fn agreed_in(file: &Path) -> bool {
    std::fs::read_to_string(file).is_ok_and(|s| s == text())
}

pub fn agreed() -> bool {
    file().is_ok_and(|f| agreed_in(&f))
}

pub fn agree() -> Result<()> {
    let f = file()?;
    std::fs::write(&f, text()).with_context(|| format!("writing {}", f.display()))
}

/// Asks in the terminal, unless they agreed before.
pub fn ask_in_terminal() -> Result<()> {
    if agreed() {
        return Ok(());
    }
    if !std::io::stdin().is_terminal() {
        bail!("Read and accept the notice first: open Stoop, or run this in a terminal.");
    }
    eprint!("{}\n\nType \"yes\" if you understand and accept this: ", text());
    std::io::stderr().flush()?;
    let mut answer = String::new();
    std::io::stdin().lock().read_line(&mut answer)?;
    if !answer.trim().eq_ignore_ascii_case("yes") {
        bail!("Not accepted, so nothing was done.");
    }
    agree()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_notice_reads_well_without_markdown() {
        let t = text();
        assert!(!t.contains(['#', '*', '[', ']']), "{t}");
        assert!(t.starts_with("Stoop is a personal research project."));
        assert!(t.contains("\n\nWhat can go wrong\n\n"));
        assert!(t.contains("\n•  mishear you, or act on"));
        assert!(t.contains("The Apache License 2.0, sections 7 and 8, applies."));
    }

    #[test]
    fn only_this_wording_counts_as_agreed() {
        let f = std::env::temp_dir().join(format!("stoop-agreed-{}", std::process::id()));
        assert!(!agreed_in(&f));
        std::fs::write(&f, "of an older notice").unwrap();
        assert!(!agreed_in(&f));
        std::fs::write(&f, text()).unwrap();
        assert!(agreed_in(&f));
        std::fs::remove_file(f).unwrap();
    }
}
