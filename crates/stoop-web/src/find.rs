//! The parts of a long page that are about something.

use std::collections::{BTreeSet, HashSet};

/// How much is returned, in characters.
const ROOM: usize = 4000;
/// Of one paragraph.
const MAX_LINE: usize = 1200;

fn words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// Lines of `text` with the words of `find`, each under its heading and with
/// the line after it, in the page's order. Rare words count for more, and a
/// word also matches its longer forms, though not as well as itself.
pub(crate) fn passages(text: &str, find: &str) -> String {
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let split: Vec<Vec<String>> = lines.iter().map(|l| words(l)).collect();
    let mut wanted: Vec<String> = words(find);
    let mut once = HashSet::new();
    wanted.retain(|w| once.insert(w.clone()));
    let exactly = |line: &[String], w: &str| line.iter().any(|l| l == w);
    let loosely = |line: &[String], w: &str| line.iter().any(|l| l.starts_with(w) || (w.len() > 4 && w.strip_suffix('s') == Some(l)));
    let mut score = vec![0.0_f64; lines.len()];
    for w in &wanted {
        for matches in [&exactly as &dyn Fn(&[String], &str) -> bool, &loosely] {
            let with: Vec<usize> = (0..lines.len()).filter(|&i| matches(&split[i], w)).collect();
            for &i in &with {
                score[i] += (1.0 + lines.len() as f64 / with.len() as f64).ln();
            }
        }
    }
    let total = text.chars().count();
    let mut best: Vec<usize> = (0..lines.len()).filter(|&i| score[i] > 0.0).collect();
    if best.is_empty() {
        let heads: Vec<&str> = lines.iter().filter(|l| l.starts_with('#')).take(40).copied().collect();
        return format!(
            "{}\nNothing on this page has the words \"{find}\". Try other words, or leave find out to read all {total} characters. \
Its headings:\n{}",
            lines.first().unwrap_or(&""),
            heads.join("\n")
        );
    }
    best.sort_by(|a, b| score[*b].total_cmp(&score[*a]).then(a.cmp(b)));
    let clip = |i: usize| match lines[i].char_indices().nth(MAX_LINE) {
        Some((end, _)) => format!("{}…", &lines[i][..end]),
        None => lines[i].to_owned(),
    };
    let mut shown: BTreeSet<usize> = BTreeSet::from([0]);
    let mut room = ROOM;
    for i in best {
        let heading = (0..=i).rev().find(|&j| lines[j].starts_with('#'));
        let group: Vec<usize> =
            heading.into_iter().chain([i, i + 1]).filter(|j| *j < lines.len() && !shown.contains(j)).collect();
        let size: usize = group.iter().map(|&j| clip(j).chars().count()).sum();
        if size > room {
            break;
        }
        room -= size;
        shown.extend(group);
    }
    let mut out = String::new();
    let mut last = None;
    for &i in &shown {
        if last.is_some_and(|l| l + 1 < i) {
            out.push_str("…\n");
        }
        out.push_str(&clip(i));
        out.push('\n');
        last = Some(i);
    }
    format!("{out}(The parts of the page with \"{find}\", out of {total} characters. Leave find out to read it all.)")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page() -> String {
        let filler = |n: usize| (0..n).map(|i| format!("Paragraph {i} about the painters who worked there.\n")).collect::<String>();
        format!(
            "Tower - Encyclopedia\n\n# Tower\n| Height\n| Architectural | 300 m\n| Tip | 330 m\n{}\n## Paint\nIt is painted.\n{}",
            filler(300),
            filler(300)
        )
    }

    #[test]
    fn a_fact_is_found_with_its_heading_and_without_the_rest() {
        let r = passages(&page(), "heights");
        assert!(r.starts_with("Tower - Encyclopedia\n") && r.contains("# Tower\n| Height\n| Architectural | 300 m"), "{r}");
        assert!(!r.contains("Paragraph") && r.chars().count() < 300, "{r}");
        let r = passages(&page(), "the paint of the tower");
        assert!(r.contains("## Paint\nIt is painted."), "rare words first: {r}");
        assert!(r.chars().count() < ROOM + 300);
    }

    #[test]
    fn what_is_not_there_is_said_with_where_else_to_look() {
        let r = passages(&page(), "elevator");
        assert!(r.contains("Nothing on this page has the words \"elevator\"") && r.contains("## Paint"), "{r}");
        assert!(passages("", "x").contains("Nothing on this page"));
        let long = format!("Title\n{}", "é wide ".repeat(2000));
        assert!(passages(&long, "wide").contains('…'));
    }
}
