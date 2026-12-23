//! Finding a thing on the screen by what is written on it.
//!
//! An element's id is good for one screen only, so whoever acts by ids has to
//! look after every step. A name still means the same on the next screen, and
//! a whole run of steps can be written down at once.

use stoop_platform::{AppWindow, Element, ElementId, takes_text};

/// Things of one name told when it could be any of them.
const TOLD: usize = 6;

/// Whether `s` is an id from an outline, such as `e12`.
pub fn is_id(s: &str) -> bool {
    s.strip_prefix(['e', 'E']).is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unfound {
    /// It may still come.
    Nothing,
    /// It is more than one thing. How to tell them apart.
    Several(String),
}

/// `Save` or, to be more exact, `button "Save"`.
fn parts(name: &str) -> (Option<&str>, String) {
    let name = name.trim();
    let (role, label) = match name.strip_suffix('"').and_then(|n| n.split_once(" \"")) {
        Some((role, label)) if role.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') => (Some(role), label),
        _ => (None, name.trim_matches('"')),
    };
    (role, plain(label))
}

fn plain(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ").trim_end_matches(['…', '.', ':']).to_lowercase()
}

/// The one element called `name`. The whole label counts before its beginning,
/// that before some of its words, and what can be used before mere text.
pub fn element(on: &[Element], name: &str, to_type_in: bool) -> Result<ElementId, Unfound> {
    let (role, want) = parts(name);
    if want.is_empty() {
        return Err(Unfound::Nothing);
    }
    let of_role: Vec<(&Element, String)> = on
        .iter()
        .filter(|e| e.enabled && role.is_none_or(|r| e.role == r) && (!to_type_in || takes_text(&e.role)))
        .map(|e| (e, plain(&e.label)))
        .collect();
    let fits: [fn(&str, &str) -> bool; 3] = [|l, w| l == w, |l, w| l.starts_with(w), |l, w| l.contains(w)];
    for fit in fits {
        let all: Vec<&Element> = of_role.iter().filter(|(_, l)| fit(l, &want)).map(|(e, _)| *e).collect();
        let usable: Vec<&Element> = all.iter().copied().filter(|e| !matches!(e.role.as_str(), "text" | "heading" | "group" | "image")).collect();
        let from = if usable.is_empty() { all } else { usable };
        match from.as_slice() {
            [] => {}
            [one] => return Ok(one.id),
            // A control within its own cell or link, all of one name.
            [first, rest @ ..] if rest.iter().all(|e| e.frame.contains(first.frame.center()) || first.frame.contains(e.frame.center())) => {
                return Ok(from.iter().min_by(|a, b| (a.frame.w * a.frame.h).total_cmp(&(b.frame.w * b.frame.h))).map_or(first.id, |e| e.id));
            }
            several => {
                let told: Vec<String> =
                    several.iter().take(TOLD).map(|e| format!("{} {} \"{}\" @ {:.0},{:.0}", e.id, e.role, e.label, e.frame.x, e.frame.y)).collect();
                return Err(Unfound::Several(told.join("; ")));
            }
        }
    }
    Err(Unfound::Nothing)
}

/// The place in `listed` of the one window called `name`, by its app or title.
pub fn window(listed: &[&AppWindow], name: &str) -> Option<usize> {
    let want = plain(name.trim_matches('"'));
    let title = |w: &AppWindow| plain(w.title.as_deref().unwrap_or_default());
    let fits: [&dyn Fn(&AppWindow) -> bool; 3] =
        [&|w| title(w) == want, &|w| plain(&w.app.name) == want, &|w| format!("{} {}", plain(&w.app.name), title(w)).contains(&want)];
    if want.is_empty() {
        return None;
    }
    fits.iter().find_map(|fit| {
        let mut all = listed.iter().enumerate().filter(|(_, w)| fit(w));
        let first = all.next()?;
        // Any window of an app will do for the app.
        (all.next().is_none() || plain(&first.1.app.name) == want).then_some(first.0)
    })
}

#[cfg(test)]
mod tests {
    use stoop_platform::Rect;

    use super::*;

    fn el(id: u32, role: &str, label: &str, x: f64) -> Element {
        Element {
            id: ElementId(id),
            role: role.into(),
            native_role: String::new(),
            label: label.into(),
            value: None,
            frame: Rect { x, y: 0.0, w: 50.0, h: 20.0 },
            enabled: true,
            focused: false,
            secure: false,
            actions: vec![],
        }
    }

    #[test]
    fn a_thing_is_found_by_what_is_written_on_it() {
        let on = [el(1, "text", "Save", 0.0), el(2, "button", "Save", 100.0), el(3, "button", "Save As…", 200.0), el(4, "search_field", "Search mail", 300.0), el(5, "button", "Search", 400.0)];
        let id = |name, typing| element(&on, name, typing).map(|e| e.0);
        assert_eq!(id("Save", false), Ok(2), "the button, not the word beside it");
        assert_eq!(id("save as", false), Ok(3));
        assert_eq!(id("text \"Save\"", false), Ok(1));
        assert_eq!(id("Search", false), Ok(5));
        assert_eq!(id("Search", true), Ok(4), "to type in");
        assert_eq!(id("Delete", false), Err(Unfound::Nothing));
        assert_eq!(id("", false), Err(Unfound::Nothing));
    }

    #[test]
    fn a_name_that_several_things_have_is_not_guessed_at() {
        let on = [el(1, "button", "Delete", 0.0), el(2, "button", "Delete", 300.0)];
        assert!(matches!(element(&on, "Delete", false), Err(Unfound::Several(s)) if s.contains("e1 button") && s.contains("e2 button")));
        let mut cell = el(3, "cell", "Inbox", 600.0);
        cell.frame.w = 200.0;
        assert_eq!(element(&[cell, el(4, "link", "Inbox", 610.0)], "Inbox", false), Ok(ElementId(4)), "one within the other");
        let mut off = el(5, "button", "Send", 0.0);
        off.enabled = false;
        assert_eq!(element(&[off], "Send", false), Err(Unfound::Nothing), "it may still be enabled");
    }

    #[test]
    fn ids_are_told_from_names() {
        assert!(is_id("e12") && !is_id("e") && !is_id("edit") && !is_id("e12x") && !is_id("Save"));
    }
}
