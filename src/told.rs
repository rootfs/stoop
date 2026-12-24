//! What of a screen the brain has not been told yet.
//!
//! After an action most of a screen is as it was. Told only what is
//! different, with ids that stay, it sees at once what came of the action, and
//! names things by their ids in several steps at a time. A look always gives
//! the whole.

use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// The most a difference may be of the whole, in percent. Past it the whole is
/// easier to read.
const MOST: usize = 60;

/// The screen as the brain knows it.
#[derive(Debug, Default)]
pub struct Told {
    lines: Vec<String>,
    /// Characters of the differences told since the whole.
    since: usize,
}

/// A line without its place on the screen, which changes when anything above
/// it does. Clicking by id needs none.
fn says(line: &str) -> &str {
    match line.rfind(" @ ") {
        Some(i) if line[i + 3..].chars().all(|c| c.is_ascii_digit() || matches!(c, ',' | '-')) => &line[..i],
        _ => line,
    }
}

/// The id a line begins with, if it is about an element.
fn id(line: &str) -> Option<&str> {
    let w = line.split(' ').next()?;
    (w.len() > 1 && w.starts_with('e') && w[1..].bytes().all(|b| b.is_ascii_digit())).then_some(w)
}

impl Told {
    /// Forgets it: what was told may not have reached the brain, or it is
    /// another one.
    pub fn forget(&mut self) {
        *self = Self::default();
    }

    /// The outline as it is to be told now.
    pub fn tell(&mut self, outline: &str) -> String {
        let lines: Vec<String> = outline.lines().map(str::to_owned).collect();
        let changed = self.difference(&lines);
        let whole = format!("The screen now:\n{}\n", outline.trim_end());
        let same_app = !self.lines.is_empty() && self.lines.first() == lines.first();
        let short = changed.filter(|c| same_app && c.len() * 100 <= whole.len() * MOST && self.since + c.len() <= whole.len());
        self.lines = lines;
        match short {
            Some(c) => {
                self.since += c.len();
                c
            }
            None => {
                self.since = 0;
                whole
            }
        }
    }

    fn difference(&self, now: &[String]) -> Option<String> {
        if self.lines.is_empty() {
            return None;
        }
        let mut had: HashMap<&str, usize> = HashMap::new();
        for l in &self.lines {
            *had.entry(says(l)).or_default() += 1;
        }
        let mut out = String::new();
        let mut after: Option<&str> = None;
        let mut goes_on = false;
        for l in now {
            let known = had.get_mut(says(l)).filter(|n| **n > 0);
            if let Some(n) = known {
                *n -= 1;
                goes_on = false;
            } else {
                if !goes_on && let Some(a) = after {
                    let _ = writeln!(out, "after {a}:");
                }
                let _ = writeln!(out, "{l}");
                goes_on = true;
            }
            after = id(l).or(after);
        }
        let there: HashSet<&str> = now.iter().filter_map(|l| id(l)).collect();
        let left = self.lines.iter().filter(|l| had.get_mut(says(l)).is_some_and(|n| *n > 0 && { *n -= 1; true }));
        let (mut ids, mut others) = (Vec::new(), Vec::new());
        for l in left {
            match id(l) {
                // It is told above, as it is now.
                Some(i) if there.contains(i) => {}
                Some(i) => ids.push(i),
                None => others.push(l.as_str()),
            }
        }
        if !ids.is_empty() {
            let _ = writeln!(out, "gone: {}", ids.join(" "));
        }
        for o in others {
            let _ = writeln!(out, "no longer: {o}");
        }
        Some(if out.is_empty() {
            "The screen is exactly as you were last told; the ids still hold.\n".to_owned()
        } else {
            format!("The screen now is as you were last told, and the ids still hold, but for this:\n{out}")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "App: Notes (com.apple.Notes)\nWindow: List\nElements (id role \"label\" = value @ x,y,w,h):\n";

    fn list(items: &[(u32, &str)], y: u32) -> String {
        let lines = items.iter().map(|(i, t)| format!("e{i} button \"{t}\" @ 10,{},100,20\n", y + i * 20));
        format!("{HEAD}{}", lines.collect::<String>())
    }

    #[test]
    fn a_screen_is_told_once_and_then_by_what_is_new() {
        let names: Vec<(u32, String)> = (1..=40).map(|i| (i, format!("Item number {i}"))).collect();
        let mut items: Vec<(u32, &str)> = names.iter().map(|(i, t)| (*i, t.as_str())).collect();
        let mut t = Told::default();
        assert!(t.tell(&list(&items, 0)).starts_with("The screen now:\nApp: Notes"));
        // All of it moved, which is no news.
        assert_eq!(t.tell(&list(&items, 7)), "The screen is exactly as you were last told; the ids still hold.\n");
        items[4].1 = "Item five, done";
        items.remove(9);
        items.insert(20, (90, "Undo"));
        items.insert(21, (91, "Redo"));
        let told = t.tell(&list(&items, 7));
        let news: Vec<&str> = told.lines().skip(1).map(says).collect();
        assert_eq!(news, ["after e4:", "e5 button \"Item five, done\"", "after e21:", "e90 button \"Undo\"", "e91 button \"Redo\"", "gone: e10"], "{told}");
        assert!(told.contains("e90 button \"Undo\" @ 10,"), "what is new is told with its place");
    }

    #[test]
    fn it_is_told_whole_where_that_is_easier_or_safer() {
        let (a, b) = (list(&[(1, "One"), (2, "Two")], 0), list(&[(3, "Three"), (4, "Four")], 0));
        let mut t = Told::default();
        t.tell(&a);
        assert!(t.tell(&b).starts_with("The screen now:"), "nearly all is new");
        t.forget();
        assert!(t.tell(&b).starts_with("The screen now:"), "nobody was told");
        assert!(t.tell(&b.replace("Notes", "Mail")).starts_with("The screen now:"), "another app");
        // Many small differences are no longer easy to put together.
        let names: Vec<String> = (0..60).map(|i| format!("Item number {i}")).collect();
        let mut wholes = 0;
        for round in 0..60u32 {
            let items: Vec<(u32, &str)> = names.iter().enumerate().map(|(i, n)| if i as u32 == round { (1000 + round, "Changed") } else { (i as u32 + 1, n.as_str()) }).collect();
            wholes += u32::from(t.tell(&list(&items, 0)).starts_with("The screen now:"));
        }
        assert!((2..15).contains(&wholes), "{wholes}");
    }

    #[test]
    fn two_that_read_alike_are_two() {
        let mut t = Told::default();
        let pad: String = (10..60).map(|i| format!("e{i} text \"A line of text, number {i}\"\n")).collect();
        t.tell(&format!("{HEAD}{pad}Waiting for an answer\nWaiting for an answer\n"));
        let one = t.tell(&format!("{HEAD}{pad}Waiting for an answer\n"));
        assert!(one.ends_with("no longer: Waiting for an answer\n"), "{one}");
    }
}
