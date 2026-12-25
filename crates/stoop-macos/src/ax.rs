//! Accessibility tree access through `AXUIElement`.
//!
//! AX elements are not `Send`, so a single worker thread owns them. It keeps
//! the elements of the most recent snapshot so `perform` can address them by
//! id; ids from older snapshots are reported as stale.
//!
//! Privacy: the value of secure text fields is never requested, selected
//! text is not read from secure fields or while secure input is active, and
//! URLs are stripped of credentials.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::mpsc;
use std::time::Duration;

use async_trait::async_trait;
use futures::channel::oneshot;
use objc2_application_services::{AXError, AXUIElement};
use objc2_core_foundation::{CFArray, CFRetained, CFString, CFType};
use stoop_platform::{
    AccessibilityTree, AppInfo, Dialog, Element, ElementAction, ElementId, ElementTree, FocusContext, Keyboard, Permission,
    PlatformError, Point, Rect, Result, TreeScope, Under, takes_text,
};

use crate::ffi;
use crate::roles::{
    ax_actions_for, clean_text, focusable, is_reportable, is_secure, map_action, neutral_role,
    reads_value, sanitize_url,
};
use stoop_platform::util::{Deadline, lock};

/// Per-request IPC timeout for a target app, in seconds.
const MESSAGING_TIMEOUT: f32 = 1.0;
const SNAPSHOT_TIME_BUDGET: Duration = Duration::from_secs(3);
const DEFAULT_MAX_ELEMENTS: usize = 300;
const MAX_ELEMENTS_CAP: usize = 2_000;
const MAX_DEPTH: usize = 32;
const IDS_MAX: usize = 20_000;
const LABEL_MAX: usize = 200;
/// How long an app may take to show a text change it accepted.
const REPLACE_POLLS: usize = 20;
const REPLACE_POLL: Duration = Duration::from_millis(25);
/// Longest passage read from text, a heading or a field's contents.
const VALUE_MAX: usize = 2_000;
const SELECTION_MAX: usize = 4_000;
const TITLE_MAX: usize = 300;
const HOLDER_MAX: usize = 60;
const DIALOG_MAX: usize = 600;
const DIALOG_APP_TIMEOUT: f32 = 0.25;
const DIALOGS_TIME_BUDGET: Duration = Duration::from_millis(1200);
const PARENT_WALK_MAX: usize = 64;
const CONTROL_WALK_MAX: usize = 4;

/// Attributes fetched in one round trip per element. `AXValue` is fetched
/// separately so it is never requested for secure fields.
const ELEMENT_ATTRS: [&str; 10] = [
    "AXRole",
    "AXSubrole",
    "AXTitle",
    "AXDescription",
    "AXPlaceholderValue",
    "AXPosition",
    "AXSize",
    "AXEnabled",
    "AXFocused",
    "AXChildren",
];

enum Job {
    Snapshot(TreeScope, oneshot::Sender<Result<ElementTree>>),
    Perform(ElementId, ElementAction, oneshot::Sender<Result<()>>),
    Replace(ElementId, String, String, oneshot::Sender<Result<()>>),
    Focus(oneshot::Sender<Result<FocusContext>>),
    Dialogs(oneshot::Sender<Result<Vec<Dialog>>>),
    Answer(Dialog, String, oneshot::Sender<Result<()>>),
    Keyboard(Option<ElementId>, oneshot::Sender<Result<Option<Keyboard>>>),
    Under(Point, oneshot::Sender<Result<Option<Under>>>),
}

#[derive(Debug, Default)]
pub struct MacAccessibility {
    worker: Mutex<Option<mpsc::Sender<Job>>>,
}

impl MacAccessibility {
    async fn submit<T>(&self, make: impl FnOnce(oneshot::Sender<Result<T>>) -> Job) -> Result<T> {
        let (tx, rx) = oneshot::channel();
        let job = make(tx);
        {
            let mut worker = lock(&self.worker);
            let sender = match worker.as_ref() {
                Some(s) => s.clone(),
                None => {
                    let s = spawn_worker()?;
                    *worker = Some(s.clone());
                    s
                }
            };
            if let Err(mpsc::SendError(job)) = sender.send(job) {
                // The worker died (it never should); start a fresh one.
                let s = spawn_worker()?;
                *worker = Some(s.clone());
                s.send(job)
                    .map_err(|_| PlatformError::Os("accessibility worker unavailable".into()))?;
            }
        }
        rx.await
            .map_err(|_| PlatformError::Os("accessibility worker stopped".into()))?
    }
}

fn spawn_worker() -> Result<mpsc::Sender<Job>> {
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("stoop-ax".into())
        .spawn(move || Worker::default().run(rx))
        .map_err(|e| PlatformError::Os(format!("cannot spawn accessibility thread: {e}")))?;
    Ok(tx)
}

#[async_trait]
impl AccessibilityTree for MacAccessibility {
    async fn snapshot(&self, scope: TreeScope) -> Result<ElementTree> {
        self.submit(|tx| Job::Snapshot(scope, tx)).await
    }

    async fn perform(&self, element: ElementId, action: ElementAction) -> Result<()> {
        self.submit(|tx| Job::Perform(element, action, tx)).await
    }

    async fn replace_text(&self, element: ElementId, find: &str, replace: &str) -> Result<()> {
        let (find, replace) = (find.to_owned(), replace.to_owned());
        self.submit(|tx| Job::Replace(element, find, replace, tx)).await
    }

    async fn focus_context(&self) -> Result<FocusContext> {
        self.submit(Job::Focus).await
    }

    async fn dialogs(&self) -> Result<Vec<Dialog>> {
        self.submit(Job::Dialogs).await
    }

    async fn answer(&self, dialog: &Dialog, button: &str) -> Result<()> {
        let (dialog, button) = (dialog.clone(), button.to_owned());
        self.submit(|tx| Job::Answer(dialog, button, tx)).await
    }

    async fn keyboard(&self, element: Option<ElementId>) -> Result<Option<Keyboard>> {
        self.submit(|tx| Job::Keyboard(element, tx)).await
    }

    async fn under(&self, at: Point) -> Result<Option<Under>> {
        self.submit(|tx| Job::Under(at, tx)).await
    }
}

#[derive(Default)]
struct Worker {
    next_id: u32,
    /// Elements of the latest snapshot, with the pid of their app.
    elements: HashMap<u32, CFRetained<AXUIElement>>,
    /// The ids given to elements so far. One keeps its id for as long as it
    /// is there, so that a screen can be told by what is new on it.
    ids: HashMap<CFRetained<AXUIElement>, u32>,
    pid: i32,
    /// Chromium apps asked to put their web content in the tree.
    web_trees: crate::webtree::WebTrees,
}

impl Worker {
    fn run(mut self, rx: mpsc::Receiver<Job>) {
        while let Ok(job) = rx.recv() {
            match job {
                Job::Snapshot(scope, tx) => {
                    let _ = tx.send(self.snapshot(&scope));
                }
                Job::Perform(id, action, tx) => {
                    let _ = tx.send(self.perform(id, &action));
                }
                Job::Replace(id, find, replace, tx) => {
                    let _ = tx.send(self.replace_text(id, &find, &replace));
                }
                Job::Focus(tx) => {
                    let _ = tx.send(focus_context());
                }
                Job::Dialogs(tx) => {
                    let _ = tx.send(dialogs());
                }
                Job::Answer(dialog, button, tx) => {
                    let _ = tx.send(answer(&dialog, &button));
                }
                Job::Keyboard(id, tx) => {
                    let _ = tx.send(self.keyboard(id));
                }
                Job::Under(at, tx) => {
                    let _ = tx.send(under(at));
                }
            }
        }
    }

    fn alloc_id(&mut self) -> u32 {
        self.next_id = self.next_id.checked_add(1).unwrap_or(1);
        self.next_id
    }

    fn id_of(&mut self, el: &CFRetained<AXUIElement>) -> u32 {
        // In a tree that names an element twice, each place has its own.
        if let Some(id) = self.ids.get(el).copied().filter(|id| !self.elements.contains_key(id)) {
            return id;
        }
        let id = self.alloc_id();
        self.ids.insert(el.clone(), id);
        id
    }

    fn snapshot(&mut self, scope: &TreeScope) -> Result<ElementTree> {
        ensure_trusted()?;
        self.elements.clear();
        if self.ids.len() > IDS_MAX {
            self.ids.clear();
        }
        let (app, window_bounds) = crate::apps::frontmost()?;
        self.pid = app.pid;
        let app_el = ffi::ax_application(app.pid);
        ffi::ax_set_timeout(&app_el, MESSAGING_TIMEOUT);
        self.web_trees.prepare(&app_el, app.pid);

        let Some(window) = focused_window(&app_el)? else {
            return Ok(ElementTree {
                app,
                window_title: None,
                document_url: None,
                elements: Vec::new(),
                truncated: false,
            });
        };
        let window_title = string_attr(&window, "AXTitle").map(|t| clean_text(&t, TITLE_MAX));
        let window_frame = element_frame(&window).or(window_bounds);
        let window_doc = string_attr(&window, "AXDocument").and_then(|d| sanitize_url(&d));

        let limits = Limits::new(scope.max_elements);
        let deadline = Deadline::after(SNAPSHOT_TIME_BUDGET);
        let names = attr_names(&ELEMENT_ATTRS);
        let mut elements = Vec::new();
        let mut web_url: Option<String> = None;
        let mut visited = 0usize;
        let mut truncated = false;
        let mut queue: VecDeque<(CFRetained<AXUIElement>, usize)> = VecDeque::new();
        queue.push_back((window, 0));

        while let Some((el, depth)) = queue.pop_front() {
            if elements.len() >= limits.max_elements
                || visited >= limits.max_visits
                || deadline.passed()
            {
                truncated = true;
                break;
            }
            visited += 1;
            let attrs = match ffi::ax_attrs(&el, &names) {
                Ok(a) => a,
                Err(AXError::APIDisabled) => {
                    return Err(PlatformError::PermissionMissing(Permission::Accessibility));
                }
                Err(_) => continue,
            };
            let [
                role,
                subrole,
                title,
                desc,
                placeholder,
                pos,
                size,
                enabled,
                focused,
                children,
            ] = <[Option<CFRetained<CFType>>; 10]>::try_from(attrs)
                .unwrap_or_else(|_| Default::default());
            let s = |v: &Option<CFRetained<CFType>>| v.as_deref().and_then(ffi::as_string);
            let role = s(&role).unwrap_or_default();
            let subrole = s(&subrole);
            let frame = match (
                pos.as_deref().and_then(ffi::as_point),
                size.as_deref().and_then(ffi::as_size),
            ) {
                (Some(p), Some(sz)) => Some(Rect {
                    x: p.x,
                    y: p.y,
                    w: sz.width,
                    h: sz.height,
                }),
                _ => None,
            };
            // Prune subtrees that lie entirely outside the window.
            let visible = match (frame, window_frame) {
                (Some(f), Some(w)) if f.area() > 0.0 => f.intersection(&w).is_some(),
                _ => true,
            };
            if !visible {
                continue;
            }
            if depth < MAX_DEPTH {
                if let Some(c) = children.as_deref() {
                    for child in ffi::ax_children(c) {
                        queue.push_back((child, depth + 1));
                    }
                }
            } else if children.is_some() {
                truncated = true;
            }

            let neutral = neutral_role(&role, subrole.as_deref());
            let secure = is_secure(&role, subrole.as_deref());
            if neutral == "web_area" && web_url.is_none() {
                web_url = string_attr(&el, "AXURL").and_then(|u| sanitize_url(&u));
            }
            if depth == 0 {
                continue; // The window itself is described by the tree header.
            }
            let Some(frame) = frame.filter(|f| f.area() > 0.0) else {
                continue;
            };
            if let Some(region) = &scope.region
                && frame.intersection(region).is_none()
            {
                continue;
            }
            let value = if !secure && reads_value(neutral) {
                ffi::ax_attr(&el, "AXValue")
                    .ok()
                    .flatten()
                    .as_deref()
                    .and_then(ffi::as_display_value)
                    .map(|v| clean_text(&v, VALUE_MAX))
            } else {
                None
            };
            let fallback = (neutral == "text" || neutral == "heading")
                .then(|| value.clone())
                .flatten();
            let prose = fallback.is_some();
            // Text can be named and still say something of its own, like a
            // calculator's display; without a name its label already is it.
            let says = fallback.clone();
            let label = pick_label(
                [s(&title), s(&desc), s(&placeholder), fallback]
                    .into_iter()
                    .flatten(),
                if prose { VALUE_MAX } else { LABEL_MAX },
            );
            let mut actions: Vec<ElementAction> = Vec::new();
            for name in ffi::ax_action_names(&el) {
                if let Some(a) = map_action(&name)
                    && !actions.contains(&a)
                {
                    actions.push(a);
                }
            }
            if focusable(neutral) {
                actions.push(ElementAction::Focus);
            }
            if !is_reportable(neutral, !label.is_empty(), !actions.is_empty()) {
                continue;
            }
            let id = self.id_of(&el);
            elements.push(Element {
                id: ElementId(id),
                role: neutral.to_string(),
                native_role: match &subrole {
                    Some(sr) if !sr.is_empty() => format!("{role}/{sr}"),
                    _ => role.clone(),
                },
                value: if secure {
                    None
                } else if neutral == "text" || neutral == "heading" {
                    says.filter(|v| *v != label)
                } else {
                    value
                },
                label,
                frame,
                enabled: enabled.as_deref().and_then(ffi::as_bool).unwrap_or(true),
                focused: focused.as_deref().and_then(ffi::as_bool).unwrap_or(false),
                secure,
                actions,
            });
            self.elements.insert(id, el);
        }
        if !queue.is_empty() {
            truncated = true;
        }
        Ok(ElementTree {
            app,
            window_title,
            document_url: web_url.or(window_doc),
            elements,
            truncated,
        })
    }

    /// An element of the latest snapshot, if its app is still in front and
    /// it still exists.
    fn live(&self, id: ElementId) -> Result<&AXUIElement> {
        ensure_trusted()?;
        let el = self
            .elements
            .get(&id.0)
            .ok_or(PlatformError::StaleElement(id))?;
        let front = crate::apps::frontmost()?.0;
        if front.pid != self.pid {
            return Err(PlatformError::Refused(
                "the app this element belongs to is no longer frontmost".into(),
            ));
        }
        ffi::ax_set_timeout(el, MESSAGING_TIMEOUT);
        // Liveness check; a destroyed element answers InvalidUIElement.
        ffi::ax_attr(el, "AXRole").map_err(|e| ax_error(e, id))?;
        Ok(el)
    }

    /// Selects `find` and replaces the selection, which is what typing over
    /// it does: the app keeps its formatting and its undo.
    fn replace_text(&self, id: ElementId, find: &str, replace: &str) -> Result<()> {
        let el = self.live(id)?;
        let text = || ffi::ax_attr(el, "AXValue").ok().flatten().and_then(|v| ffi::as_string(&v));
        let before = text().ok_or_else(|| PlatformError::Refused("this element holds no text that can be read".into()))?;
        let (location, length) = only_place(&before, find)?;
        let after = before.replacen(find, replace, 1);
        ffi::ax_set_range(el, "AXSelectedTextRange", location, length).map_err(|e| ax_error(e, id))?;
        ffi::ax_set_string(el, "AXSelectedText", replace).map_err(|e| ax_error(e, id))?;
        for _ in 0..REPLACE_POLLS {
            if text().as_ref() == Some(&after) {
                return Ok(());
            }
            std::thread::sleep(REPLACE_POLL);
        }
        // Some apps accept the change and drop it.
        Err(PlatformError::Refused("the app did not take the change; select the words and type over them instead".into()))
    }

    fn perform(&mut self, id: ElementId, action: &ElementAction) -> Result<()> {
        let el = self.live(id)?;
        if *action == ElementAction::Focus {
            return ffi::ax_set_bool(el, "AXFocused", true).map_err(|e| ax_error(e, id));
        }
        let supported = ffi::ax_action_names(el);
        let name = ax_actions_for(action)
            .iter()
            .find(|a| supported.iter().any(|s| s == *a))
            .ok_or_else(|| {
                PlatformError::Refused(format!("element {id} does not support {action:?}"))
            })?;
        ffi::ax_perform(el, name).map_err(|e| ax_error(e, id))
    }

    fn keyboard(&self, id: Option<ElementId>) -> Result<Option<Keyboard>> {
        let el = id.map(|id| self.live(id)).transpose()?;
        let (app, _) = crate::apps::frontmost()?;
        let app_el = ffi::ax_application(app.pid);
        ffi::ax_set_timeout(&app_el, MESSAGING_TIMEOUT);
        let Some(holder) = focused_element(&app_el) else { return Ok(None) };
        let native = string_attr(&holder, "AXRole").unwrap_or_default();
        // An app that only names its window does not say where the keys go.
        if matches!(native.as_str(), "" | "AXWindow" | "AXApplication") {
            return Ok(None);
        }
        let role = neutral_role(&native, string_attr(&holder, "AXSubrole").as_deref());
        let label = ["AXTitle", "AXDescription", "AXPlaceholderValue"]
            .iter()
            .find_map(|a| string_attr(&holder, a).filter(|t| !t.trim().is_empty()))
            .map(|t| clean_text(&t, HOLDER_MAX))
            .unwrap_or_default();
        let here = el.is_some_and(|el| within(&holder, el) || takes_text(role) && within(el, &holder));
        let covered = el.is_some_and(|el| {
            let top = element_frame(el).and_then(|f| ffi::ax_element_at(&app_el, f.x + f.w / 2.0, f.y + f.h / 2.0));
            top.is_some_and(|top| !within(&top, el) && !within(el, &top))
        });
        Ok(Some(Keyboard { here, holder: ffi::ax_hash(&holder), takes_text: takes_text(role), what: format!("{role} \"{label}\""), covered }))
    }
}

/// What is drawn at a point, in whichever app. What stands there may be a
/// part of a control, such as the picture on a button.
fn under(at: Point) -> Result<Option<Under>> {
    ensure_trusted()?;
    let system = ffi::ax_system_wide();
    ffi::ax_set_timeout(&system, MESSAGING_TIMEOUT);
    let Some(el) = ffi::ax_element_at(&system, at.x, at.y) else { return Ok(None) };
    let Some(pid) = ffi::ax_pid(&el) else { return Ok(None) };
    if pid == std::process::id() as i32 {
        return Err(PlatformError::Refused("Stoop's own window is there, which only the user works".into()));
    }
    let Some(app) = crate::apps::running_app(pid) else { return Ok(None) };
    let mut part = Some(el.clone());
    for _ in 0..CONTROL_WALK_MAX {
        let Some(e) = part else { break };
        let native = string_attr(&e, "AXRole").unwrap_or_default();
        let subrole = string_attr(&e, "AXSubrole");
        if matches!(native.as_str(), "" | "AXWindow" | "AXApplication") {
            break;
        }
        if is_secure(&native, subrole.as_deref()) || ffi::ax_action_names(&e).iter().any(|a| a == "AXPress") {
            return Ok(Some(named(&e, app, &native, subrole.as_deref())));
        }
        part = ffi::ax_attr(&e, "AXParent").ok().flatten().and_then(ffi::ax_element);
    }
    let native = string_attr(&el, "AXRole").unwrap_or_default();
    Ok(Some(named(&el, app, &native, string_attr(&el, "AXSubrole").as_deref())))
}

fn named(el: &AXUIElement, app: AppInfo, native: &str, subrole: Option<&str>) -> Under {
    let label = ["AXTitle", "AXDescription", "AXHelp", "AXPlaceholderValue"]
        .iter()
        .find_map(|a| string_attr(el, a).filter(|t| !t.trim().is_empty()))
        .map(|t| clean_text(&t, LABEL_MAX))
        .unwrap_or_default();
    Under { app, role: neutral_role(native, subrole).to_owned(), label, secure: is_secure(native, subrole), frame: element_frame(el) }
}

/// The open dialogs of every app on the screen.
fn dialogs() -> Result<Vec<Dialog>> {
    ensure_trusted()?;
    let deadline = Deadline::after(DIALOGS_TIME_BUDGET);
    let mut found = Vec::new();
    for app in crate::apps::apps_with_dialogs() {
        if deadline.passed() {
            break;
        }
        for d in dialogs_of(app.pid) {
            let (text, buttons) = reads(&d, &deadline);
            if !text.is_empty() {
                found.push(Dialog { app: app.clone(), text, buttons: buttons.into_iter().map(|(t, _)| t).collect() });
            }
        }
    }
    Ok(found)
}

fn dialogs_of(pid: i32) -> Vec<CFRetained<AXUIElement>> {
    let el = ffi::ax_application(pid);
    // One that hangs is not to hold up the rest.
    ffi::ax_set_timeout(&el, DIALOG_APP_TIMEOUT);
    let windows = ffi::ax_attr(&el, "AXWindows").ok().flatten().map(|v| ffi::ax_children(&v)).unwrap_or_default();
    let mut found = Vec::new();
    for w in windows {
        let modal = || ffi::ax_attr(&w, "AXModal").ok().flatten().and_then(|v| ffi::as_bool(&v)) == Some(true);
        let sheets = children(&w).into_iter().filter(|c| string_attr(c, "AXRole").as_deref() == Some("AXSheet"));
        found.extend(sheets);
        if matches!(string_attr(&w, "AXSubrole").as_deref(), Some("AXDialog" | "AXSystemDialog")) || modal() {
            found.push(w);
        }
    }
    found
}

/// Presses a button of a dialog that still says what it said.
fn answer(dialog: &Dialog, button: &str) -> Result<()> {
    ensure_trusted()?;
    let deadline = Deadline::after(DIALOGS_TIME_BUDGET);
    for d in dialogs_of(dialog.app.pid) {
        let (text, buttons) = reads(&d, &deadline);
        if text == dialog.text
            && let Some((_, b)) = buttons.iter().find(|(t, _)| t == button)
        {
            return ffi::ax_perform(b, "AXPress").map_err(|e| PlatformError::Os(format!("the button could not be pressed: {e:?}")));
        }
    }
    Err(PlatformError::Refused("that message is not there any more".into()))
}

fn children(el: &AXUIElement) -> Vec<CFRetained<AXUIElement>> {
    ffi::ax_attr(el, "AXChildren").ok().flatten().map(|v| ffi::ax_children(&v)).unwrap_or_default()
}

/// The words of a dialog, and what its buttons say.
fn reads(dialog: &AXUIElement, deadline: &Deadline) -> (String, Vec<(String, CFRetained<AXUIElement>)>) {
    const PARTS: usize = 80;
    let (mut words, mut buttons) = (Vec::new(), Vec::new());
    let mut queue: VecDeque<_> = children(dialog).into();
    let mut seen = 0;
    while let Some(el) = queue.pop_front().filter(|_| seen < PARTS && !deadline.passed()) {
        seen += 1;
        match string_attr(&el, "AXRole").as_deref() {
            Some("AXStaticText") => words.extend(string_attr(&el, "AXValue").filter(|t| !t.trim().is_empty())),
            Some("AXButton") => {
                if let Some(t) = string_attr(&el, "AXTitle").filter(|t| !t.trim().is_empty()) {
                    buttons.push((t, el));
                }
            }
            _ => queue.extend(children(&el)),
        }
    }
    (clean_text(&words.join(" "), DIALOG_MAX), buttons)
}

/// Whether `el` is `outer` or not far inside it.
fn within(el: &AXUIElement, outer: &AXUIElement) -> bool {
    const LEVELS: usize = 4;
    if *el == *outer {
        return true;
    }
    let mut at = element_attr(el, "AXParent");
    for _ in 0..LEVELS {
        let Some(e) = at else { return false };
        if *e == *outer {
            return true;
        }
        at = element_attr(&e, "AXParent");
    }
    false
}

/// Where `find` is in `text`, in UTF-16 units, if it is there exactly once.
fn only_place(text: &str, find: &str) -> Result<(usize, usize)> {
    if find.is_empty() {
        return Err(PlatformError::Refused("nothing to look for".into()));
    }
    let units = |s: &str| s.encode_utf16().count();
    match text.matches(find).count() {
        0 => Err(PlatformError::Refused(format!("\"{find}\" is not in this text exactly as written"))),
        1 => Ok((text.find(find).map_or(0, |at| units(&text[..at])), units(find))),
        n => Err(PlatformError::Refused(format!("\"{find}\" is there {n} times; include the words around the one you mean"))),
    }
}

/// Element and visit budgets for one snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Limits {
    max_elements: usize,
    max_visits: usize,
}

impl Limits {
    fn new(requested: usize) -> Self {
        let max_elements = if requested == 0 {
            DEFAULT_MAX_ELEMENTS
        } else {
            requested.min(MAX_ELEMENTS_CAP)
        };
        Self {
            max_elements,
            max_visits: (max_elements * 10).clamp(500, 20_000),
        }
    }
}

/// The first non-empty candidate, cleaned.
fn pick_label(candidates: impl IntoIterator<Item = String>, max: usize) -> String {
    candidates
        .into_iter()
        .map(|c| clean_text(&c, max))
        .find(|c| !c.is_empty())
        .unwrap_or_default()
}

fn ensure_trusted() -> Result<()> {
    if ffi::ax_trusted() {
        Ok(())
    } else {
        Err(PlatformError::PermissionMissing(Permission::Accessibility))
    }
}

fn ax_error(e: AXError, id: ElementId) -> PlatformError {
    match e {
        AXError::InvalidUIElement => PlatformError::StaleElement(id),
        AXError::APIDisabled => PlatformError::PermissionMissing(Permission::Accessibility),
        AXError::CannotComplete => PlatformError::Os("the app did not respond".into()),
        AXError::ActionUnsupported | AXError::AttributeUnsupported => {
            PlatformError::Refused(format!("element {id} does not support this action"))
        }
        other => PlatformError::Os(format!("accessibility error {}", other.0)),
    }
}

fn attr_names(names: &[&str]) -> CFRetained<CFArray<CFString>> {
    let strings: Vec<CFRetained<CFString>> = names.iter().map(|n| CFString::from_str(n)).collect();
    CFArray::from_retained_objects(&strings)
}

fn string_attr(el: &AXUIElement, name: &str) -> Option<String> {
    ffi::ax_attr(el, name)
        .ok()
        .flatten()
        .as_deref()
        .and_then(ffi::as_string)
}

fn element_attr(el: &AXUIElement, name: &str) -> Option<CFRetained<AXUIElement>> {
    ffi::ax_attr(el, name)
        .ok()
        .flatten()
        .and_then(ffi::ax_element)
}

fn element_frame(el: &AXUIElement) -> Option<Rect> {
    let p = ffi::ax_attr(el, "AXPosition").ok().flatten()?;
    let s = ffi::ax_attr(el, "AXSize").ok().flatten()?;
    let (p, s) = (ffi::as_point(&p)?, ffi::as_size(&s)?);
    Some(Rect {
        x: p.x,
        y: p.y,
        w: s.width,
        h: s.height,
    })
}

fn focused_window(app: &AXUIElement) -> Result<Option<CFRetained<AXUIElement>>> {
    match ffi::ax_attr(app, "AXFocusedWindow") {
        Err(AXError::APIDisabled) => {
            return Err(PlatformError::PermissionMissing(Permission::Accessibility));
        }
        Ok(Some(v)) => {
            if let Some(w) = ffi::ax_element(v) {
                return Ok(Some(w));
            }
        }
        _ => {}
    }
    if let Some(w) = element_attr(app, "AXMainWindow") {
        return Ok(Some(w));
    }
    Ok(ffi::ax_attr(app, "AXWindows")
        .ok()
        .flatten()
        .and_then(|v| ffi::ax_children(&v).into_iter().next()))
}

/// Walks up from `el` to the nearest web area and returns its URL.
fn enclosing_web_url(el: &AXUIElement) -> Option<String> {
    let mut current = ffi::ax_attr(el, "AXParent")
        .ok()
        .flatten()
        .and_then(ffi::ax_element);
    if string_attr(el, "AXRole").as_deref() == Some("AXWebArea") {
        return string_attr(el, "AXURL").and_then(|u| sanitize_url(&u));
    }
    for _ in 0..PARENT_WALK_MAX {
        let node = current?;
        match string_attr(&node, "AXRole").as_deref() {
            Some("AXWebArea") => return string_attr(&node, "AXURL").and_then(|u| sanitize_url(&u)),
            Some("AXWindow") | Some("AXApplication") => return None,
            _ => {}
        }
        current = element_attr(&node, "AXParent");
    }
    None
}

fn focused_element(app: &AXUIElement) -> Option<CFRetained<AXUIElement>> {
    element_attr(app, "AXFocusedUIElement")
}

fn focus_context() -> Result<FocusContext> {
    ensure_trusted()?;
    let (app, _) = crate::apps::frontmost()?;
    let app_el = ffi::ax_application(app.pid);
    ffi::ax_set_timeout(&app_el, MESSAGING_TIMEOUT);
    let window = focused_window(&app_el)?;
    let window_title = window
        .as_deref()
        .and_then(|w| string_attr(w, "AXTitle"))
        .map(|t| clean_text(&t, TITLE_MAX));
    let window_doc = window
        .as_deref()
        .and_then(|w| string_attr(w, "AXDocument"))
        .and_then(|d| sanitize_url(&d));

    let focused = focused_element(&app_el);
    let mut ctx = FocusContext {
        app: Some(app),
        window_title,
        document_url: window_doc,
        selected_text: None,
        focused_role: None,
        focused_secure: ffi::secure_input_enabled(),
    };
    if let Some(el) = focused.as_deref() {
        let role = string_attr(el, "AXRole").unwrap_or_default();
        let subrole = string_attr(el, "AXSubrole");
        ctx.focused_role = Some(neutral_role(&role, subrole.as_deref()).to_string());
        ctx.focused_secure |= is_secure(&role, subrole.as_deref());
        if !ctx.focused_secure {
            ctx.selected_text = string_attr(el, "AXSelectedText")
                .map(|t| clean_text(&t, SELECTION_MAX))
                .filter(|t| !t.is_empty());
        }
        if let Some(url) = enclosing_web_url(el) {
            ctx.document_url = Some(url);
        }
    }
    Ok(ctx)
}

/// Whether the focused UI element is a secure text field. `None` when it
/// cannot be determined (no Accessibility permission, no focus).
pub(crate) fn focused_is_secure() -> Option<bool> {
    if !ffi::ax_trusted() {
        return None;
    }
    let system = ffi::ax_system_wide();
    ffi::ax_set_timeout(&system, MESSAGING_TIMEOUT);
    let el = focused_element(&system)?;
    let role = string_attr(&el, "AXRole").unwrap_or_default();
    let subrole = string_attr(&el, "AXSubrole");
    Some(is_secure(&role, subrole.as_deref()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_default_and_cap() {
        assert_eq!(Limits::new(0).max_elements, DEFAULT_MAX_ELEMENTS);
        assert_eq!(Limits::new(10).max_elements, 10);
        assert_eq!(Limits::new(1_000_000).max_elements, MAX_ELEMENTS_CAP);
        assert!(Limits::new(1).max_visits >= 500);
    }

    #[test]
    fn label_prefers_first_non_blank() {
        let l = pick_label([
            "  ".to_string(),
            "Save\n document".to_string(),
            "x".to_string(),
        ], LABEL_MAX);
        assert_eq!(l, "Save document");
        assert_eq!(pick_label(Vec::<String>::new(), LABEL_MAX), "");
    }

    #[test]
    fn words_to_replace_must_be_there_exactly_once_and_are_counted_in_utf16() {
        assert_eq!(only_place("🐝 dance, bees", "dance").ok(), Some((3, 5)));
        assert_eq!(only_place("naïve 🐝🐝", "🐝🐝").ok(), Some((6, 4)));
        for (text, find, why) in [("a b", "c", "not in this text"), ("b a b", "b", "there 2 times"), ("a", "", "nothing")] {
            assert!(matches!(only_place(text, find), Err(PlatformError::Refused(m)) if m.contains(why)), "{text}/{find}");
        }
    }

    #[test]
    fn maps_ax_errors() {
        let id = ElementId(7);
        assert!(
            matches!(ax_error(AXError::InvalidUIElement, id), PlatformError::StaleElement(i) if i == id)
        );
        assert!(matches!(
            ax_error(AXError::APIDisabled, id),
            PlatformError::PermissionMissing(Permission::Accessibility)
        ));
    }

    #[test]
    fn untrusted_snapshot_reports_missing_permission() {
        if ffi::ax_trusted() {
            return;
        }
        let ax = MacAccessibility::default();
        let r = futures::executor::block_on(ax.snapshot(TreeScope::default()));
        assert!(matches!(
            r,
            Err(PlatformError::PermissionMissing(Permission::Accessibility))
        ));
        assert_eq!(focused_is_secure(), None);
    }
}
