//! A second look at what an action lands on, where the outline of the app does
//! not say. The agent chose the place on a picture, which it may have misread
//! or which may be old, so what is there is found out without it.

use std::sync::Arc;
use std::time::Duration;

use stoop_platform::{AppInfo, AppWindow, Element, FocusContext, LeaveOut, Point, Rect, takes_text};

use super::hands::NOTIFICATIONS;
use super::{Agent, Observation, Target, Tool, is_browser};
use crate::model::ToolCall;
use crate::safety::{Checks, Picture, Sight, StepContext, TargetInfo};

/// How much around the place is looked at, in points.
const AROUND: (f64, f64) = (480.0, 320.0);
/// Longer than this nobody waits for a click. Without the picture it is held.
const LOOK: Duration = Duration::from_millis(2500);
/// What is larger than this, in square points, is not one control.
const ONE_CONTROL: f64 = 60_000.0;

/// Whether the role is of something that only holds other things.
fn holds_others(role: &str) -> bool {
    matches!(
        role,
        "" | "other" | "group" | "window" | "sheet" | "drawer" | "popover" | "web_area" | "scroll_area" | "tab_group" | "toolbar" | "menu" | "menu_bar" | "list" | "table"
            | "outline" | "row" | "column" | "splitter"
    )
}

/// Whether the name of something says what is at a point in it.
fn names_the_place(role: &str, label: &str, frame: Option<Rect>) -> bool {
    let reading = matches!(role, "text" | "heading");
    !label.trim().is_empty() && !holds_others(role) && (reading || frame.is_some_and(|f| f.area() <= ONE_CONTROL))
}

/// Whether the outline says what is hit, aiming at `e` by its id or, `placed`,
/// at a point in it.
fn says_what(e: &Element, placed: bool) -> bool {
    let value_tells = matches!(e.role.as_str(), "text" | "heading" | "cell" | "link" | "popup_button" | "menu_button");
    let name = if e.label.trim().is_empty() && value_tells { e.value.as_deref().unwrap_or_default() } else { &e.label };
    takes_text(&e.role) || if placed { names_the_place(&e.role, name, Some(e.frame)) } else { !name.trim().is_empty() }
}

/// Where an action lands that does something there.
fn lands_on(tool: &Tool) -> Vec<Target> {
    match tool {
        Tool::Click { target, .. } => vec![*target],
        Tool::TypeText { target, .. } => target.iter().copied().collect(),
        Tool::Drag { from, to } => vec![*from, *to],
        _ => Vec::new(),
    }
}

/// What was found at a point, if it was looked at.
pub(super) fn found(sights: &[Sight], at: Point) -> Option<&Sight> {
    sights.iter().find(|s| s.at == at)
}

impl Agent {
    /// Looks at the places `call` lands on that the outline does not describe,
    /// and puts what is there into `ctx`. `shown` says whether an app may be
    /// seen; nothing is looked at while `hidden`.
    pub(super) async fn look_there(&self, call: &ToolCall, obs: &Observation, ctx: &mut StepContext, hidden: bool, shown: &(dyn Fn(&AppInfo) -> bool + Sync)) {
        ctx.sights.clear();
        if self.gate.checks() == Checks::Off {
            return;
        }
        let Ok(tool) = super::tools::parse(call) else { return };
        for target in lands_on(&tool) {
            let Ok(at) = obs.resolve(target) else { continue };
            let placed = matches!(target, Target::Pixel { .. });
            // One's own window, which is not clicked at all, is an error here.
            let Ok(over) = self.over_at(target, obs).await else { continue };
            let other = match &over {
                None if placed => self.platform.apps().app_at(at).ok().flatten().filter(|a| obs.app().is_some_and(|f| f.pid != a.pid)),
                _ => None,
            };
            let mut told = None;
            let seen = match (&over, &other) {
                // A rule goes by what kind of field it is.
                (Some(u), _) if u.secure || names_the_place(&u.role, &u.label, u.frame) => continue,
                (Some(u), _) => Some(u.app.clone()).filter(|a| !obs.unnamed.contains(&a.pid)).map(|a| self.only(&obs.over, &a, at)),
                // Something is dropped there. Which page a browser shows in the
                // back is not known.
                (None, Some(app)) => Some(app.clone()).filter(|a| !is_browser(&a.id)).map(|a| self.only(&obs.windows, &a, at)),
                (None, None) => {
                    if obs.element(target).or_else(|| obs.element_at(at)).is_some_and(|e| says_what(e, placed)) {
                        continue;
                    }
                    told = self.told_at(at, obs, placed).await;
                    obs.app().cloned().map(|a| self.front(obs, a))
                }
            };
            let seen = seen.filter(|(app, _)| told.is_none() && !hidden && app.id != NOTIFICATIONS && shown(app));
            let picture = match seen {
                Some((_, leave_out)) => tokio::time::timeout(LOOK, self.picture_of(at, obs, leave_out)).await.ok().flatten(),
                None => None,
            };
            if let Some(p) = &picture {
                let words: Vec<String> = p.lines.iter().map(|(t, _)| t.clone()).collect();
                let (score, error) = self.screen_injection(&[&words]).await;
                ctx.injection_score = ctx.injection_score.into_iter().chain(score).reduce(f32::max);
                ctx.injection_error = ctx.injection_error.take().or(error);
            }
            tracing::debug!(told = told.is_some(), seen = picture.is_some(), "looked at what the outline leaves out");
            ctx.sights.push(Sight { at, elsewhere: other.map(|a| a.name), told, picture });
        }
    }

    /// Asked about one place, an app may name what its outline had no room for.
    async fn told_at(&self, at: Point, obs: &Observation, placed: bool) -> Option<TargetInfo> {
        let u = self.platform.accessibility().filter(|_| placed)?.under(at).await.ok()??;
        let named = names_the_place(&u.role, &u.label, u.frame);
        (obs.app().is_some_and(|f| f.pid == u.app.pid) && (u.secure || named)).then_some(TargetInfo { role: u.role, label: u.label, secure: u.secure })
    }

    /// To leave out all but the windows of `app` at a place, among `windows`:
    /// what else it has open was not looked at.
    fn only(&self, windows: &[AppWindow], app: &AppInfo, at: Point) -> (AppInfo, LeaveOut) {
        let there: Vec<u64> = windows.iter().filter(|w| w.app.pid == app.pid && w.frame.contains(at)).map(|w| w.id).take(1).collect();
        (app.clone(), Arc::new(move |w: &AppWindow| !there.contains(&w.id)))
    }

    /// To leave out all but the app in front, and of a browser the windows
    /// behind, which may show a page that is kept private. Menus stay.
    fn front(&self, obs: &Observation, app: AppInfo) -> (AppInfo, LeaveOut) {
        let own = obs.windows.iter().filter(|w| w.app.pid == app.pid && is_browser(&w.app.id));
        let behind: Vec<u64> = own.skip(1).map(|w| w.id).collect();
        let pid = app.pid;
        (app, Arc::new(move |w: &AppWindow| w.app.pid != pid || behind.contains(&w.id)))
    }

    /// The part of the screen around `at` and the words in it. None unless both
    /// could be had: without the words nobody knows what is personal in it.
    async fn picture_of(&self, at: Point, obs: &Observation, leave_out: LeaveOut) -> Option<Picture> {
        let screen = self.platform.screen()?;
        let part = Rect { x: at.x - AROUND.0 / 2.0, y: at.y - AROUND.1 / 2.0, w: AROUND.0, h: AROUND.1 };
        let frame = screen.capture_part(part, leave_out).await.ok()?;
        // The picture is newer than what is known of the screen.
        if !self.still_there(obs).await {
            return None;
        }
        let lines = screen.read_text(&frame).await.ok()?;
        let bounds = frame.bounds();
        let elements = obs.tree.iter().flat_map(|t| &t.elements).filter(|e| bounds.intersection(&e.frame).is_some()).cloned().collect();
        Some(Picture { frame, lines, elements })
    }

    /// Whether the app in front, and in a browser the page, is the one that
    /// was looked at: another one may be private.
    async fn still_there(&self, obs: &Observation) -> bool {
        let Some(app) = obs.app() else { return false };
        if self.platform.apps().frontmost().ok().is_none_or(|f| f.pid != app.pid) {
            return false;
        }
        if !is_browser(&app.id) {
            return true;
        }
        let Some(ax) = self.platform.accessibility() else { return false };
        let page = |f: &FocusContext| f.document_url.clone().or_else(|| f.window_title.clone());
        ax.focus_context().await.is_ok_and(|now| page(&now).is_some() && page(&now) == page(&obs.focus))
    }
}

#[cfg(test)]
mod tests {
    use stoop_platform::ElementId;

    use super::*;

    fn element(role: &str, label: &str, value: Option<&str>, w: f64) -> Element {
        Element {
            id: ElementId(1),
            role: role.into(),
            native_role: String::new(),
            label: label.into(),
            value: value.map(str::to_owned),
            frame: Rect { x: 0.0, y: 0.0, w, h: 40.0 },
            enabled: true,
            focused: false,
            secure: false,
            actions: vec![],
        }
    }

    #[test]
    fn a_name_on_what_holds_many_things_says_nothing_of_a_place_in_it() {
        for (e, by_id, placed) in [
            (element("button", "Delete", None, 80.0), true, true),
            (element("button", " ", None, 80.0), false, false),
            (element("checkbox", "", Some("1"), 20.0), false, false),
            (element("cell", "", Some("12.40"), 80.0), true, true),
            (element("text_area", "", None, 9000.0), true, true),
            (element("text", "A long paragraph", None, 9000.0), true, true),
            (element("group", "Tools", None, 80.0), true, false),
            (element("image", "Drawing", None, 9000.0), true, false),
        ] {
            assert_eq!((says_what(&e, false), says_what(&e, true)), (by_id, placed), "{} {:?}", e.role, e.label);
        }
    }
}
