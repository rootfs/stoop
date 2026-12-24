//! One observation of the screen: the screenshot, the accessibility outline
//! and the focus context, plus the mapping from model targets to screen
//! points.

use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash as _, Hasher as _};

use stoop_platform::{Dialog, AppInfo, AppWindow, Element, ElementTree, FocusContext, Frame, Point, Rect};

use super::tools::Target;
use crate::safety::Origin;

/// Longest label or value shown to the model per element.
const MAX_TEXT: usize = 120;
/// Longest passage shown per element that holds reading matter.
const MAX_PASSAGE: usize = 1000;
/// Characters of long passages per screen; past it they are cut to
/// `MAX_TEXT`, so a wall of text cannot make every step slow.
const PASSAGE_ROOM: usize = 6000;
/// New lines quoted to say what an action did, and how much of each.
const MAX_CHANGES: usize = 12;
const MAX_CHANGE: usize = 300;
/// Characters of them all.
const CHANGES_ROOM: usize = 700;
/// The same where a page was turned: all of it is what it was turned for, and
/// going through a long text needs no look at each page.
const PAGE_CHANGES: usize = 120;
const PAGE_ROOM: usize = 4000;
/// Most windows listed; the rest are far back and rarely wanted.
pub const MAX_WINDOWS: usize = 12;
const MAX_DIALOG: usize = 400;
/// How wide a mark at a mere point of the picture is.
const SPOT: f64 = 36.0;

#[derive(Debug, Clone, Default)]
pub struct Observation {
    pub frame: Option<Frame>,
    pub tree: Option<ElementTree>,
    pub focus: FocusContext,
    /// Apps' windows on screen, front to back, listed as w1, w2, ….
    pub windows: Vec<AppWindow>,
    /// Windows, by their number, whose titles are not told.
    pub untold: Vec<u64>,
    /// Messages that wait for an answer, in any app.
    pub dialogs: Vec<Dialog>,
    /// Panels over the windows, of the system or of apps in the background.
    /// The outline says nothing of what is in them.
    pub over: Vec<AppWindow>,
    /// Processes with such a panel whose controls are not named.
    pub unnamed: Vec<i32>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ResolveError {
    #[error("element {0} is not on the current screen; use an id from the latest outline")]
    UnknownElement(String),
    #[error("point ({0:.0}, {1:.0}) is outside the screenshot")]
    OutOfBounds(f64, f64),
    #[error("no screenshot to resolve pixel coordinates against")]
    NoFrame,
}

/// A window of this size, in points, has more to it than so many words.
const SMALL_WINDOW: f64 = 60_000.0;
const SAYS_LITTLE: usize = 4;

fn clip(s: &str) -> String {
    clip_to(s, MAX_TEXT)
}

pub(super) fn clip_to(s: &str, max: usize) -> String {
    let s = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if s.chars().count() <= max { s } else { format!("{}…", s.chars().take(max).collect::<String>()) }
}

/// Words on the screen that are read rather than operated.
fn is_prose(role: &str) -> bool {
    matches!(role, "text" | "heading")
}

/// Clips prose and documents generously while `room` lasts. A document keeps
/// its line breaks, written `\\n`: a list is not a sentence.
fn clip_passage(role: &str, s: &str, room: &mut usize) -> String {
    if !is_prose(role) && role != "text_area" {
        return clip(s);
    }
    let max = MAX_PASSAGE.min(*room).max(MAX_TEXT);
    let out = if role == "text_area" {
        let lines: Vec<String> = s.trim().lines().map(|l| clip_to(l, max)).collect();
        clip_to(&lines.join("\\n"), max)
    } else {
        clip_to(s, max)
    };
    let n = out.chars().count();
    if n > MAX_TEXT {
        *room = room.saturating_sub(n);
    }
    out
}

/// The words of a screen the task has moved on from. Its elements can no
/// longer be acted on, but a task that reads in one place and writes in
/// another still needs what it read.
#[derive(Debug, Clone)]
pub struct SeenScreen {
    place: String,
    /// The panels over the windows, by their numbers.
    over: Vec<u64>,
    lines: Vec<String>,
    /// What the controls were set to, each with its name.
    values: Vec<String>,
    /// A digest of the screenshot.
    picture: u64,
}

impl SeenScreen {
    /// Whether two screens say the same, whatever their pictures show.
    pub fn reads_like(&self, other: &Self) -> bool {
        self.place == other.place && self.lines == other.lines && self.values == other.values && self.over == other.over
    }

    pub fn looks_like(&self, other: &Self) -> bool {
        self.reads_like(other) && self.picture == other.picture
    }

    /// Whether something is over the windows here that was not in `before`.
    pub fn came_over(&self, before: &Self) -> bool {
        self.over.iter().any(|id| !before.over.contains(id))
    }

    /// What an action did, by the screens before (`self`) and after it. None
    /// if only the picture changed, which the model can see.
    pub fn change_to(&self, after: &Self) -> Option<String> {
        self.change(after, MAX_CHANGES, CHANGES_ROOM)
    }

    /// The same where the action was to turn a page.
    pub fn page_to(&self, after: &Self) -> Option<String> {
        self.change(after, PAGE_CHANGES, PAGE_ROOM)
    }

    fn change(&self, after: &Self, most: usize, mut room: usize) -> Option<String> {
        if self.looks_like(after) {
            return Some("Nothing on the screen changed.".into());
        }
        if self.place != after.place {
            return Some(format!("Now in front: {}.", after.place));
        }
        let before: HashSet<&String> = self.lines.iter().chain(&self.values).collect();
        let new: Vec<String> = after
            .lines
            .iter()
            .chain(&after.values)
            .filter(|l| !before.contains(l))
            .take(most)
            .map_while(|l| {
                let l = clip_to(l, MAX_CHANGE.min(room));
                room = room.saturating_sub(l.chars().count());
                (l.chars().count() > 1).then(|| format!("\"{l}\""))
            })
            .collect();
        (!new.is_empty()).then(|| format!("Now on the screen: {}.", new.join(", ")))
    }
}

impl SeenScreen {
    /// What to keep of this screen once it is gone: the lines not in `kept`,
    /// which the model still has from earlier screens. None if it said
    /// nothing else.
    pub fn left_behind(&self, kept: &HashSet<&str>) -> Option<String> {
        let mut shown = HashSet::new();
        let new: Vec<&str> =
            self.lines.iter().map(String::as_str).filter(|l| !kept.contains(l) && shown.insert(*l)).collect();
        (!new.is_empty()).then(|| format!("[earlier screen, no longer in front: {}. Its text:]\n{}", self.place, new.join("\n")))
    }
}

impl Observation {
    /// The app in front, whose outline this is.
    pub fn app(&self) -> Option<&AppInfo> {
        self.tree.as_ref().map(|t| &t.app).or(self.focus.app.as_ref())
    }

    /// The frontmost windows, as w1, w2, …: numbered by the system's window
    /// number, so a window keeps its name while others come forward.
    pub fn listed(&self) -> Vec<&AppWindow> {
        let (near, far) = self.windows.split_at(self.windows.len().min(MAX_WINDOWS));
        let mut listed: Vec<&AppWindow> = near.iter().collect();
        // Every app has one there, or what it shows could not be got at.
        for w in far {
            if !listed.iter().any(|l| l.app.pid == w.app.pid) {
                listed.push(w);
            }
        }
        listed.sort_by_key(|w| w.id);
        listed
    }

    /// The window listed as `w{n}`.
    pub fn window(&self, n: u32) -> Option<&AppWindow> {
        let i = usize::try_from(n).ok()?.checked_sub(1)?;
        self.listed().get(i).copied()
    }

    /// The listed windows' titles, which pages and documents choose.
    pub fn window_titles(&self) -> Vec<String> {
        self.listed().into_iter().filter(|w| !self.untold.contains(&w.id)).filter_map(|w| w.title.clone()).collect()
    }

    /// The dialog of `app` with this button, if one is open.
    pub fn dialog(&self, app: &str, button: &str) -> Option<&Dialog> {
        self.dialogs.iter().find(|d| (d.app.name.eq_ignore_ascii_case(app) || d.app.id == app) && d.buttons.iter().any(|b| b == button))
    }

    pub fn app_id(&self) -> String {
        self.tree
            .as_ref()
            .map(|t| t.app.id.clone())
            .or_else(|| self.focus.app.as_ref().map(|a| a.id.clone()))
            .unwrap_or_default()
    }

    pub fn document_url(&self) -> Option<&str> {
        self.tree.as_ref().and_then(|t| t.document_url.as_deref()).or(self.focus.document_url.as_deref())
    }

    /// The origin of everything this screen shows.
    pub fn origin(&self) -> Origin {
        let app = self.app_id();
        if app.is_empty() { Origin::Unknown } else { Origin::of_surface(&app, self.document_url()) }
    }

    pub fn element(&self, t: Target) -> Option<&Element> {
        match t {
            Target::Element(id) => self.tree.as_ref().and_then(|tr| tr.get(id)),
            Target::Pixel { .. } => None,
        }
    }

    /// Target → global point.
    pub fn resolve(&self, t: Target) -> Result<Point, ResolveError> {
        match t {
            Target::Element(id) => self.element(t).map(|e| e.frame.center()).ok_or(ResolveError::UnknownElement(id.to_string())),
            Target::Pixel { x, y } => {
                let f = self.frame.as_ref().ok_or(ResolveError::NoFrame)?;
                if x < 0.0 || y < 0.0 || x >= f64::from(f.width) || y >= f64::from(f.height) {
                    return Err(ResolveError::OutOfBounds(x, y));
                }
                Ok(f.to_global(x, y))
            }
        }
    }

    /// Target → the part of the screen it takes up.
    pub fn outline_of(&self, t: Target) -> Result<Rect, ResolveError> {
        match self.element(t) {
            Some(e) => Ok(e.frame),
            // A place in the picture has no size of its own.
            None => self.resolve(t).map(|p| Rect { x: p.x - SPOT / 2.0, y: p.y - SPOT / 2.0, w: SPOT, h: SPOT }),
        }
    }

    /// The document typing would go into: the target's, or without one the
    /// focused element's. None for a one-line field.
    pub fn writes_into(&self, target: Option<Target>) -> Option<&Element> {
        let e = match target {
            Some(t) => self.element(t),
            None => self.tree.as_ref()?.elements.iter().find(|e| e.focused),
        };
        e.filter(|e| e.role == "text_area" && !e.secure)
    }

    /// Tells the front window from others of its app.
    pub fn front_window(&self) -> String {
        let pid = self.app().map(|a| a.pid);
        match self.windows.iter().find(|w| Some(w.app.pid) == pid) {
            Some(w) => format!("{pid:?} {}", w.id),
            None => format!("{pid:?} {:?}", self.tree.as_ref().and_then(|t| t.window_title.as_ref())),
        }
    }

    /// The element under a global point, smallest first.
    pub fn element_at(&self, p: Point) -> Option<&Element> {
        self.tree.as_ref()?.elements.iter().filter(|e| e.frame.contains(p)).min_by(|a, b| a.frame.area().total_cmp(&b.frame.area()))
    }

    /// Text the screen shows, for provenance and injection screening.
    /// Secure fields contribute nothing.
    pub fn screen_text(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(t) = &self.tree {
            out.extend(t.window_title.clone());
            for e in t.elements.iter().filter(|e| !e.secure) {
                if !e.label.trim().is_empty() {
                    out.push(e.label.clone());
                }
                if let Some(v) = e.value.as_ref().filter(|v| !v.trim().is_empty()) {
                    out.push(v.clone());
                }
            }
        }
        if !self.focus.focused_secure {
            out.extend(self.focus.selected_text.clone().filter(|s| !s.trim().is_empty()));
        }
        out
    }

    /// The on-screen elements worth the model's time. Accessibility trees
    /// repeat a control's label as text inside it, and split sentences at
    /// every link into scraps of punctuation.
    fn shown<'a>(&self, tree: &'a ElementTree) -> Vec<&'a Element> {
        let bounds = self.frame.as_ref().map(Frame::bounds);
        let on_screen: Vec<&Element> =
            tree.elements.iter().filter(|e| bounds.is_none_or(|b| b.intersection(&e.frame).is_some())).collect();
        let mut texts: Vec<&Element> = Vec::new();
        on_screen
            .iter()
            .filter(|e| {
                if e.role != "text" || e.focused || e.value.is_some() {
                    return true;
                }
                let label = e.label.trim();
                let mid = Point { x: e.frame.x + e.frame.w / 2.0, y: e.frame.y + e.frame.h / 2.0 };
                let redundant = !label.chars().any(char::is_alphanumeric)
                    || texts.iter().any(|t| t.label == e.label && t.frame == e.frame)
                    || on_screen.iter().any(|o| o.role != "text" && o.label.contains(label) && o.frame.contains(mid));
                if !redundant {
                    texts.push(e);
                }
                !redundant
            })
            .copied()
            .collect()
    }

    /// What this screen says, to remember once it is gone. Secure fields
    /// contribute nothing.
    pub fn seen(&self) -> SeenScreen {
        let title = self.tree.as_ref().and_then(|t| t.window_title.as_ref()).or(self.focus.window_title.as_ref());
        let place = [self.app().map(|a| a.name.clone()), title.map(|t| format!("\"{}\"", clip(t))), self.document_url().map(clip)];
        let mut room = PASSAGE_ROOM;
        let mut lines: Vec<String> = self.dialogs.iter().map(|d| format!("{}: {}", d.app.name, d.text)).collect();
        for e in self.tree.iter().flat_map(|t| self.shown(t)).filter(|e| !e.secure) {
            let words = match (&e.value, is_prose(&e.role)) {
                (Some(v), true) => format!("{}: {v}", e.label),
                (None, true) => e.label.clone(),
                (Some(v), false) if e.role == "text_area" => v.clone(),
                _ => continue,
            };
            if !words.trim().is_empty() {
                lines.push(clip_passage(&e.role, &words, &mut room));
            }
        }
        let values = self.tree.iter().flat_map(|t| &t.elements).filter(|e| !e.secure && !is_prose(&e.role)).filter_map(|e| Some(format!("{}: {}", e.label, e.value.as_ref()?))).collect();
        let mut picture = DefaultHasher::new();
        self.frame.as_ref().map(|f| &f.encoded).hash(&mut picture);
        let mut over: Vec<u64> = self.over.iter().map(|w| w.id).collect();
        over.sort_unstable();
        SeenScreen { place: place.into_iter().flatten().collect::<Vec<_>>().join(", "), over, lines, values, picture: picture.finish() }
    }

    /// Whether the window in front keeps to itself what is in it, as those of
    /// apps do that draw their own controls. Only a picture shows it then.
    pub fn tells_little(&self) -> bool {
        let (Some(app), Some(tree)) = (self.app(), &self.tree) else { return false };
        let Some(w) = self.windows.iter().find(|w| w.app.pid == app.pid) else { return false };
        // A page says more once it is there.
        if w.frame.w * w.frame.h < SMALL_WINDOW || self.document_url().is_some_and(|u| u.starts_with("http")) {
            return false;
        }
        let title = tree.window_title.as_deref().or(w.title.as_deref()).unwrap_or_default();
        let says = |e: &Element| {
            let words = |t: &str| !t.trim().is_empty() && t.trim() != title.trim();
            words(&e.label) || e.value.as_deref().is_some_and(words)
        };
        tree.elements.iter().filter(|e| w.frame.contains(e.frame.center()) && says(e)).count() < SAYS_LITTLE
    }

    /// The compact outline sent to the model. Frames are in screenshot pixels.
    pub fn outline(&self) -> String {
        let mut s = String::new();
        let app = self.app();
        if let Some(a) = app {
            let _ = writeln!(s, "App: {} ({})", a.name, a.id);
        }
        if !self.windows.is_empty() {
            s.push_str("Windows (screen actions go to the app in front; switch to see or work in another):\n");
            // Windows come front to back, so the front app's first is the
            // one in front.
            let in_front = app.and_then(|a| self.windows.iter().find(|w| w.app.pid == a.pid));
            for (i, w) in self.listed().into_iter().enumerate() {
                let _ = write!(s, "w{} {}", i + 1, w.app.name);
                if let Some(t) = w.title.as_ref().filter(|_| !self.untold.contains(&w.id)) {
                    let _ = write!(s, " \"{}\"", clip(t));
                }
                if in_front.is_some_and(|f| std::ptr::eq(f, w)) {
                    s.push_str(" [in front]");
                }
                s.push('\n');
            }
        }
        for d in &self.dialogs {
            let _ = write!(s, "Waiting for an answer, in {}: \"{}\"", d.app.name, clip_to(&d.text, MAX_DIALOG));
            for b in &d.buttons {
                let _ = write!(s, " [{}]", clip(b));
            }
            s.push('\n');
        }
        let mut over: Vec<&str> = self.over.iter().map(|w| w.app.name.as_str()).collect();
        over.dedup();
        if !over.is_empty() {
            let _ = writeln!(s, "Over the windows, and not among the elements below: a panel of {}", over.join(", of "));
        }
        if let Some(w) = self.tree.as_ref().and_then(|t| t.window_title.as_ref()).or(self.focus.window_title.as_ref()) {
            let _ = writeln!(s, "Window: {}", clip(w));
        }
        if let Some(u) = self.document_url() {
            let _ = writeln!(s, "Page: {}", clip(u));
        }
        if let Some(sel) = self.focus.selected_text.as_ref().filter(|t| !t.trim().is_empty() && !self.focus.focused_secure) {
            let _ = writeln!(s, "Selected text: \"{}\"", clip(sel));
        }
        if let Some(f) = &self.frame {
            let _ = writeln!(s, "Screenshot: {}x{} pixels", f.width, f.height);
        }
        let Some(tree) = &self.tree else {
            s.push_str(if self.frame.is_some() {
                "No accessibility outline; use pixel coordinates.\n"
            } else {
                "The app in front is not shown to you. Switch to a listed window, or open the app you need.\n"
            });
            return s;
        };
        s.push_str("Elements (id role \"label\" = value @ x,y,w,h; text is listed without its place):\n");
        let mut room = PASSAGE_ROOM;
        for e in self.shown(tree) {
            let _ = write!(s, "{} {}", e.id, e.role);
            if !e.label.trim().is_empty() {
                let _ = write!(s, " \"{}\"", clip_passage(&e.role, &e.label, &mut room));
            }
            if e.secure {
                s.push_str(" [password field]");
            } else if let Some(v) = e.value.as_ref().filter(|v| !v.trim().is_empty()) {
                let _ = write!(s, " = \"{}\"", clip_passage(&e.role, v, &mut room));
            }
            if !e.enabled {
                s.push_str(" [disabled]");
            }
            if e.focused {
                s.push_str(" [focused]");
            }
            if let Some(f) = self.frame.as_ref().filter(|_| !is_prose(&e.role)) {
                let (x, y) = f.to_pixel(Point { x: e.frame.x, y: e.frame.y });
                let _ = write!(s, " @ {:.0},{:.0},{:.0},{:.0}", x, y, e.frame.w * f.scale, e.frame.h * f.scale);
            }
            s.push('\n');
        }
        if tree.truncated {
            s.push_str("(outline truncated; use pixel coordinates for anything not listed)\n");
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use stoop_platform::{AppInfo, AppWindow, ElementAction, ElementId, Rect};

    use super::*;

    fn el(id: u32, role: &str, label: &str, frame: Rect, secure: bool, value: Option<&str>) -> Element {
        Element {
            id: ElementId(id),
            role: role.into(),
            native_role: String::new(),
            label: label.into(),
            value: value.map(Into::into),
            frame,
            enabled: true,
            focused: false,
            secure,
            actions: vec![ElementAction::Press],
        }
    }

    #[test]
    fn a_window_that_keeps_to_itself_what_is_in_it_is_told_apart() {
        let app = AppInfo { name: "Paint".into(), id: "test.paint".into(), pid: 7 };
        let frame = Rect { x: 0.0, y: 0.0, w: 600.0, h: 400.0 };
        let at = |y: f64| Rect { x: 10.0, y, w: 50.0, h: 10.0 };
        let with = |url: Option<&str>, frame: Rect, labels: &[&str]| Observation {
            tree: Some(ElementTree {
                app: app.clone(),
                window_title: Some("Picture 1".into()),
                document_url: url.map(Into::into),
                elements: labels.iter().zip(1u32..).map(|(l, i)| el(i, "button", l, at(f64::from(i) * 12.0), false, None)).collect(),
                truncated: false,
            }),
            windows: vec![AppWindow { id: 1, app: app.clone(), title: Some("Picture 1".into()), frame }],
            ..Default::default()
        };
        assert!(with(None, frame, &["", "", "", "Picture 1"]).tells_little());
        assert!(!with(None, frame, &["Open", "Save", "Print", "Close"]).tells_little());
        assert!(!with(None, Rect { w: 300.0, h: 120.0, ..frame }, &["OK"]).tells_little(), "a small one has no more to say");
        assert!(!with(Some("https://a.example/"), frame, &[]).tells_little(), "a page that is loading");
    }

    fn obs() -> Observation {
        Observation {
            frame: Some(Frame {
                encoded: Arc::from(Vec::new()),
                mime: "image/png",
                width: 1000,
                height: 500,
                origin: Point { x: 100.0, y: 0.0 },
                scale: 2.0,
            }),
            tree: Some(ElementTree {
                app: AppInfo { name: "Safari".into(), id: "com.apple.Safari".into(), pid: 1 },
                window_title: Some("Bank".into()),
                document_url: Some("https://www.bank.example/login".into()),
                elements: vec![
                    el(1, "button", "Sign in", Rect { x: 110.0, y: 10.0, w: 40.0, h: 20.0 }, false, None),
                    el(2, "text_field", "Password", Rect { x: 110.0, y: 40.0, w: 100.0, h: 20.0 }, true, None),
                    el(3, "text_field", "User", Rect { x: 110.0, y: 70.0, w: 100.0, h: 20.0 }, false, Some("alice")),
                    el(4, "button", "Offscreen", Rect { x: 9000.0, y: 0.0, w: 10.0, h: 10.0 }, false, None),
                ],
                truncated: false,
            }),
            focus: FocusContext::default(),
            windows: Vec::new(),
            untold: Vec::new(),
            dialogs: Vec::new(),
            over: vec![],
            unnamed: vec![],
        }
    }

    #[test]
    fn outline_uses_screenshot_pixels_and_hides_offscreen_and_secure_values() {
        let o = obs().outline();
        assert!(o.contains("e1 button \"Sign in\" @ 20,20,80,40"), "{o}");
        assert!(o.contains("e2 text_field \"Password\" [password field]"));
        assert!(o.contains("e3 text_field \"User\" = \"alice\""));
        assert!(!o.contains("Offscreen"));
        assert!(o.contains("Page: https://www.bank.example/login"));
    }

    #[test]
    fn text_a_control_already_shows_and_scraps_of_punctuation_are_left_out() {
        let r = |x: f64, w: f64| Rect { x, y: 10.0, w, h: 20.0 };
        let mut o = obs();
        if let Some(t) = &mut o.tree {
            t.elements = vec![
                el(1, "link", "View history", r(110.0, 80.0), false, None),
                el(2, "text", "View history", r(115.0, 70.0), false, None),
                el(3, "text", "|", r(200.0, 4.0), false, None),
                el(4, "text", "Honey bees dance", r(220.0, 90.0), false, None),
                el(5, "text", "Honey bees dance", r(220.0, 90.0), false, None),
                el(6, "text", "View history", r(330.0, 70.0), false, None),
            ];
        }
        let out = o.outline();
        for (id, kept) in [("e1 ", true), ("e2 ", false), ("e3 ", false), ("e4 ", true), ("e5 ", false), ("e6 ", true)] {
            assert_eq!(out.contains(id), kept, "{id}: {out}");
        }
        assert!(out.contains("e4 text \"Honey bees dance\"\n"), "text needs no place: {out}");
        assert!(out.contains("e1 link \"View history\" @ "), "{out}");
    }

    #[test]
    fn named_text_shows_what_it_says_and_is_remembered_with_it() {
        let mut o = obs();
        if let Some(t) = &mut o.tree {
            t.elements = vec![el(1, "text", "Result", Rect { x: 110.0, y: 10.0, w: 80.0, h: 20.0 }, false, Some("11.61"))];
        }
        assert!(o.outline().contains("e1 text \"Result\" = \"11.61\""), "{}", o.outline());
        assert!(o.seen().left_behind(&HashSet::new()).is_some_and(|t| t.ends_with("Result: 11.61")));
    }

    #[test]
    fn what_an_action_did_is_told_by_what_the_screen_says_now() {
        let screen = |value: &str, picture: u8, title: &str| {
            let mut o = obs();
            if let Some(f) = &mut o.frame {
                f.encoded = Arc::from(vec![picture]);
            }
            if let Some(t) = &mut o.tree {
                t.window_title = Some(title.into());
                t.elements = vec![
                    el(1, "text", "Result", Rect { x: 110.0, y: 10.0, w: 80.0, h: 20.0 }, false, Some(value)),
                    el(2, "text", "Tape", Rect { x: 110.0, y: 40.0, w: 80.0, h: 20.0 }, false, None),
                ];
            }
            o.seen()
        };
        let a = screen("0", 1, "Calc");
        assert_eq!(a.change_to(&screen("64.5", 2, "Calc")).as_deref(), Some("Now on the screen: \"Result: 64.5\"."));
        assert_eq!(a.change_to(&screen("0", 1, "Calc")).as_deref(), Some("Nothing on the screen changed."));
        assert_eq!(a.change_to(&screen("0", 2, "Calc")), None);
        assert!(a.change_to(&screen("9", 2, "Notes")).is_some_and(|c| c.starts_with("Now in front: ") && c.contains("Notes")));
    }

    #[test]
    fn a_document_keeps_its_lines_and_a_label_does_not() {
        let mut o = obs();
        if let Some(t) = &mut o.tree {
            let place = Rect { x: 110.0, y: 10.0, w: 80.0, h: 20.0 };
            t.elements = vec![el(1, "text_area", "", place, false, Some("List\n\n  tent \nmap\n")), el(2, "button", "Save\nas", place, false, None)];
        }
        let out = o.outline();
        assert!(out.contains(r#"e1 text_area = "List\n\ntent\nmap""#), "{out}");
        assert!(out.contains(r#"e2 button "Save as""#), "{out}");
    }

    #[test]
    fn a_letter_is_shown_whole_but_a_wall_of_text_is_bounded() {
        let letter = "word ".repeat(150);
        let mut o = obs();
        if let Some(t) = &mut o.tree {
            let place = |i: u32| Rect { x: 110.0, y: f64::from(i), w: 50.0, h: 5.0 };
            t.elements = (0..100).map(|i| el(i, "text", &format!("{i} {letter}"), place(i), false, None)).collect();
        }
        let out = o.outline();
        assert!(out.lines().any(|l| l.starts_with("e0 text") && l.contains(letter.trim())), "{out}");
        assert!(out.chars().count() < PASSAGE_ROOM + 100 * (MAX_TEXT + 40), "{}", out.chars().count());
    }

    #[test]
    fn a_screen_leaves_behind_only_what_is_not_known_from_earlier_ones() {
        let mail = SeenScreen { place: "Mail".into(), over: vec![], lines: vec!["Inbox".into(), "Dinner is at 7".into(), "Dinner is at 7".into()], values: vec![], picture: 0 };
        let left = mail.left_behind(&HashSet::from(["Inbox"])).unwrap_or_default();
        assert!(left.contains("Mail") && left.ends_with(":]\nDinner is at 7"), "{left}");
        assert_eq!(mail.left_behind(&HashSet::from(["Inbox", "Dinner is at 7"])), None);
    }

    #[test]
    fn only_the_front_window_of_the_front_app_is_marked_in_front() {
        let safari = AppInfo { name: "Safari".into(), id: "com.apple.Safari".into(), pid: 1 };
        let w = |title: &str| AppWindow { id: 0, app: safari.clone(), title: Some(title.into()), frame: Rect { x: 0.0, y: 0.0, w: 10.0, h: 10.0 } };
        let o = Observation { windows: vec![w("Bank"), w("News")], ..obs() }.outline();
        assert!(o.contains("w1 Safari \"Bank\" [in front]"), "{o}");
        assert!(o.contains("w2 Safari \"News\"\n"), "{o}");
    }

    #[test]
    fn a_window_keeps_its_name_when_another_comes_forward() {
        let safari = AppInfo { name: "Safari".into(), id: "com.apple.Safari".into(), pid: 1 };
        let keynote = AppInfo { name: "Keynote".into(), id: "com.apple.iWork.Keynote".into(), pid: 2 };
        let w = |id, app: &AppInfo, title: &str| AppWindow {
            id,
            app: app.clone(),
            title: Some(title.into()),
            frame: Rect { x: 0.0, y: 0.0, w: 10.0, h: 10.0 },
        };
        let (page, deck) = (w(9, &safari, "Bank"), w(3, &keynote, "Deck"));
        let safari_first = Observation { windows: vec![page.clone(), deck.clone()], ..obs() };
        let keynote_first = Observation { windows: vec![deck, page], ..obs() };
        for o in [&safari_first, &keynote_first] {
            assert_eq!(o.window(1).map(|w| w.app.pid), Some(2));
            assert_eq!(o.window(2).map(|w| w.app.pid), Some(1));
        }
        let o = safari_first.outline();
        assert!(o.contains("w1 Keynote \"Deck\"\nw2 Safari \"Bank\" [in front]"), "{o}");
    }

    #[test]
    fn targets_resolve_to_global_points() {
        let o = obs();
        assert_eq!(o.resolve(Target::Element(ElementId(1))), Ok(Point { x: 130.0, y: 20.0 }));
        assert_eq!(o.resolve(Target::Pixel { x: 20.0, y: 20.0 }), Ok(Point { x: 110.0, y: 10.0 }));
        assert!(o.resolve(Target::Pixel { x: 1000.0, y: 0.0 }).is_err());
        assert!(o.resolve(Target::Element(ElementId(99))).is_err());
        assert_eq!(o.element_at(Point { x: 120.0, y: 45.0 }).map(|e| e.id), Some(ElementId(2)));
        assert_eq!(o.origin(), Origin::Web("bank.example".into()));
    }
}
