//! A session limited to some apps: the assistant sees, lists, raises and
//! works in their windows only, and runs only the app actions that work on
//! them. The demo uses it so that the assistant never reaches the user's own
//! windows, such as another profile of the same browser.

use std::sync::Arc;

use anyhow::Context;
use async_trait::async_trait;
use stoop_platform::{
    AccessibilityTree, AppAction, AppActions, AppInfo, AppWindow, Apps, Capabilities, CaptureTarget, Dialog, Display, DuplexAudio, ElementAction,
    ElementId, ElementTree, FocusContext, Frame, InputSynth, InstalledApp, Keyboard, KillSwitchTap, LeaveOut, Permissions, Platform, PlatformError,
    Point, Rect, Result, ScreenCapture, TreeScope, Under, UserPresence,
};

/// The apps a session may use: running processes, and apps by id (bundle
/// id on macOS) whatever their process.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    pub pids: Vec<i32>,
    pub app_ids: Vec<String>,
    /// App actions the session may use whatever app is in front, by id
    /// prefix: tools that work on no app, such as reading a web page.
    pub general_actions: Vec<String>,
    /// Apps the session may also open. Leave empty where another instance of
    /// an app could be the one that opens.
    pub openable: Vec<InstalledApp>,
}

impl Scope {
    pub fn allows(&self, a: &AppInfo) -> bool {
        self.pids.contains(&a.pid) || self.app_ids.iter().any(|id| id == &a.id)
    }
}

/// `inner`, with its apps limited to `scope`.
pub fn scoped(inner: Arc<dyn Platform>, scope: Scope) -> Arc<dyn Platform> {
    let apps = Arc::new(ScopedApps { inner: inner.apps(), scope });
    let actions = inner.app_actions().map(|inner| Arc::new(ScopedActions { inner, apps: apps.clone() }) as Arc<dyn AppActions>);
    Arc::new(ScopedPlatform { inner, apps, actions })
}

/// The platform limited to the named apps, or as it is without any.
pub fn limited(platform: Arc<dyn Platform>, names: &[String]) -> anyhow::Result<Arc<dyn Platform>> {
    if names.is_empty() {
        return Ok(platform);
    }
    let apps = platform.apps();
    let openable = names
        .iter()
        .map(|n| apps.installed(n).with_context(|| format!("no app named {n:?} is installed")))
        .collect::<anyhow::Result<Vec<_>>>()?;
    let app_ids = openable.iter().map(|a| a.id.clone()).collect();
    Ok(scoped(platform, Scope { pids: Vec::new(), app_ids, general_actions: crate::stack::general_actions()?, openable }))
}

struct ScopedPlatform {
    inner: Arc<dyn Platform>,
    apps: Arc<ScopedApps>,
    actions: Option<Arc<dyn AppActions>>,
}

impl Platform for ScopedPlatform {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }
    fn audio(&self) -> Option<Arc<dyn DuplexAudio>> {
        self.inner.audio()
    }
    fn screen(&self) -> Option<Arc<dyn ScreenCapture>> {
        let inner = self.inner.screen()?;
        Some(Arc::new(ScopedScreen { inner, apps: self.apps.clone() }))
    }
    fn accessibility(&self) -> Option<Arc<dyn AccessibilityTree>> {
        let inner = self.inner.accessibility()?;
        Some(Arc::new(ScopedTree { inner, apps: self.apps.clone() }))
    }
    fn input(&self) -> Option<Arc<dyn InputSynth>> {
        self.inner.input()
    }
    fn apps(&self) -> Arc<dyn Apps> {
        self.apps.clone()
    }
    fn permissions(&self) -> Arc<dyn Permissions> {
        self.inner.permissions()
    }
    fn kill_switch(&self) -> Option<Arc<dyn KillSwitchTap>> {
        self.inner.kill_switch()
    }
    fn presence(&self) -> Arc<dyn UserPresence> {
        self.inner.presence()
    }
    fn app_actions(&self) -> Option<Arc<dyn AppActions>> {
        self.actions.clone()
    }
    fn no_screen(&self) -> Option<stoop_platform::NoScreen> {
        self.inner.no_screen()
    }
    fn wake_display(&self) {
        self.inner.wake_display();
    }
    fn secure_input_active(&self) -> bool {
        self.inner.secure_input_active()
    }
}

/// Pictures of the session's windows only, and none while another app is in
/// front.
struct ScopedScreen {
    inner: Arc<dyn ScreenCapture>,
    apps: Arc<ScopedApps>,
}

#[async_trait]
impl ScreenCapture for ScopedScreen {
    async fn displays(&self) -> Result<Vec<Display>> {
        self.inner.displays().await
    }
    async fn capture(&self, target: CaptureTarget, max_side: u32) -> Result<Frame> {
        if !self.apps.scope.allows(&self.apps.frontmost()?) {
            return Err(self.apps.outside());
        }
        let pids: Vec<i32> = self.apps.windows()?.into_iter().map(|w| w.app.pid).collect();
        self.inner.capture_apps(target, max_side, &pids).await
    }
    async fn capture_apps(&self, target: CaptureTarget, max_side: u32, pids: &[i32]) -> Result<Frame> {
        if !self.apps.scope.allows(&self.apps.frontmost()?) {
            return Err(self.apps.outside());
        }
        let mut own: Vec<i32> = self.apps.windows()?.into_iter().map(|w| w.app.pid).collect();
        own.retain(|p| pids.contains(p));
        self.inner.capture_apps(target, max_side, &own).await
    }
    async fn capture_except(&self, target: CaptureTarget, max_side: u32, leave_out: LeaveOut) -> Result<Frame> {
        if !self.apps.scope.allows(&self.apps.frontmost()?) {
            return Err(self.apps.outside());
        }
        let scope = self.apps.scope.clone();
        self.inner.capture_except(target, max_side, Arc::new(move |w| !scope.allows(&w.app) || leave_out(w))).await
    }
    async fn capture_part(&self, part: Rect, leave_out: LeaveOut) -> Result<Frame> {
        if !self.apps.scope.allows(&self.apps.frontmost()?) {
            return Err(self.apps.outside());
        }
        let scope = self.apps.scope.clone();
        self.inner.capture_part(part, Arc::new(move |w| !scope.allows(&w.app) || leave_out(w))).await
    }
    async fn read_text(&self, frame: &Frame) -> Result<Vec<(String, Rect)>> {
        self.inner.read_text(frame).await
    }
    fn prepare_reading(&self) {
        self.inner.prepare_reading();
    }
}

/// The front window's elements and focus, if it is one of the session's.
struct ScopedTree {
    inner: Arc<dyn AccessibilityTree>,
    apps: Arc<ScopedApps>,
}

#[async_trait]
impl AccessibilityTree for ScopedTree {
    async fn snapshot(&self, scope: TreeScope) -> Result<ElementTree> {
        let tree = self.inner.snapshot(scope).await?;
        if self.apps.scope.allows(&tree.app) { Ok(tree) } else { Err(self.apps.outside()) }
    }
    async fn perform(&self, element: ElementId, action: ElementAction) -> Result<()> {
        self.inner.perform(element, action).await
    }
    async fn replace_text(&self, element: ElementId, find: &str, replace: &str) -> Result<()> {
        self.inner.replace_text(element, find, replace).await
    }
    async fn dialogs(&self) -> Result<Vec<Dialog>> {
        let mut all = self.inner.dialogs().await?;
        all.retain(|d| self.apps.scope.allows(&d.app));
        Ok(all)
    }
    async fn answer(&self, dialog: &Dialog, button: &str) -> Result<()> {
        if self.apps.scope.allows(&dialog.app) { self.inner.answer(dialog, button).await } else { Err(self.apps.outside()) }
    }
    async fn keyboard(&self, element: Option<ElementId>) -> Result<Option<Keyboard>> {
        self.inner.keyboard(element).await
    }
    async fn under(&self, at: Point) -> Result<Option<Under>> {
        match self.inner.under(at).await? {
            Some(u) if !self.apps.scope.allows(&u.app) => Err(self.apps.outside()),
            u => Ok(u),
        }
    }
    async fn focus_context(&self) -> Result<FocusContext> {
        let c = self.inner.focus_context().await?;
        Ok(match &c.app {
            Some(a) if self.apps.scope.allows(a) => c,
            // Only which app it is, and whether a password is being typed.
            _ => FocusContext { app: c.app, focused_secure: c.focused_secure, ..FocusContext::default() },
        })
    }
}

struct ScopedApps {
    inner: Arc<dyn Apps>,
    scope: Scope,
}

impl ScopedApps {
    fn outside(&self) -> PlatformError {
        let own: Vec<&str> = self.scope.openable.iter().map(|a| a.name.as_str()).collect();
        PlatformError::Refused(if own.is_empty() {
            "that app is outside this session; use the listed windows".into()
        } else {
            format!("that app is outside this session, which is limited to {}: use its windows, or open it", own.join(", "))
        })
    }
}

#[async_trait]
impl Apps for ScopedApps {
    fn frontmost(&self) -> Result<AppInfo> {
        self.inner.frontmost()
    }
    fn app_at(&self, p: Point) -> Result<Option<AppInfo>> {
        self.inner.app_at(p)
    }
    fn overlays(&self) -> Result<Vec<AppWindow>> {
        let mut all = self.inner.overlays()?;
        all.retain(|w| self.scope.allows(&w.app));
        Ok(all)
    }
    fn windows(&self) -> Result<Vec<AppWindow>> {
        Ok(self.inner.windows()?.into_iter().filter(|w| self.scope.allows(&w.app)).collect())
    }
    fn activate(&self, pid: i32) -> Result<()> {
        if self.windows()?.iter().any(|w| w.app.pid == pid) { self.inner.activate(pid) } else { Err(self.outside()) }
    }
    fn raise(&self, w: &AppWindow) -> Result<()> {
        if self.scope.allows(&w.app) { self.inner.raise(w) } else { Err(self.outside()) }
    }
    fn installed(&self, name_or_id: &str) -> Option<InstalledApp> {
        self.inner.installed(name_or_id)
    }
    /// Only the apps named as openable: an address, or a second instance of
    /// an app, can land outside the session.
    async fn open(&self, target: &str) -> Result<()> {
        let wanted = |a: &&InstalledApp| a.name.eq_ignore_ascii_case(target.trim()) || a.id.eq_ignore_ascii_case(target.trim());
        match self.scope.openable.iter().find(wanted) {
            Some(a) => self.inner.open(&a.id).await,
            None => Err(self.outside()),
        }
    }
    async fn open_in(&self, _url: &str, _browser: &AppInfo) -> Result<()> {
        Err(PlatformError::Refused(
            "this session keeps to its own browser window; click its address bar, type the address and press Enter".into(),
        ))
    }
}

/// App actions that work on one of the session's apps, and the general ones
/// the session names. Other actions that name no app (a Shortcut can do
/// anything) are outside it.
struct ScopedActions {
    inner: Arc<dyn AppActions>,
    apps: Arc<ScopedApps>,
}

impl ScopedActions {
    /// The ids of the session's apps that are running now.
    fn app_ids(&self) -> Vec<String> {
        let mut ids = self.apps.scope.app_ids.clone();
        ids.extend(self.apps.windows().unwrap_or_default().into_iter().map(|w| w.app.id));
        ids
    }

    fn allows(&self, a: &AppAction, ids: &[String]) -> bool {
        match &a.app {
            Some(app) => ids.contains(app),
            None => self.apps.scope.general_actions.iter().any(|p| a.id.starts_with(p.as_str())),
        }
    }
}

#[async_trait]
impl AppActions for ScopedActions {
    async fn list(&self) -> Result<Vec<AppAction>> {
        let ids = self.app_ids();
        Ok(self.inner.list().await?.into_iter().filter(|a| self.allows(a, &ids)).collect())
    }
    async fn run(&self, id: &str, input: Option<String>) -> Result<String> {
        if !self.list().await?.iter().any(|a| a.id == id) {
            return Err(self.apps.outside());
        }
        self.inner.run(id, input).await
    }
    fn read_only(&self, id: &str) -> bool {
        self.inner.read_only(id)
    }
    fn hold(&self, id: &str) -> bool {
        self.inner.hold(id)
    }
    fn stays_local(&self, id: &str) -> bool {
        self.inner.stays_local(id)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    struct Desk;
    #[async_trait]
    impl Apps for Desk {
        fn frontmost(&self) -> Result<AppInfo> {
            Ok(app("com.google.Chrome", 1))
        }
        fn windows(&self) -> Result<Vec<AppWindow>> {
            Ok([("com.google.Chrome", 1), ("com.google.Chrome", 2), ("com.apple.iWork.Keynote", 3), ("com.tinyspeck.slackmacgap", 4)]
                .into_iter()
                .map(|(id, pid)| AppWindow { id: 0, app: app(id, pid), title: None, frame: stoop_platform::Rect { x: 0.0, y: 0.0, w: 10.0, h: 10.0 } })
                .collect())
        }
        fn activate(&self, _: i32) -> Result<()> {
            Ok(())
        }
        async fn open(&self, _: &str) -> Result<()> {
            Ok(())
        }
    }

    fn app(id: &str, pid: i32) -> AppInfo {
        AppInfo { name: id.into(), id: id.into(), pid }
    }

    #[tokio::test]
    async fn only_the_sessions_apps_are_listed_or_reached() {
        let apps = ScopedApps { inner: Arc::new(Desk), scope: Scope { pids: vec![2], app_ids: vec!["com.apple.iWork.Keynote".into()], general_actions: vec![], openable: vec![InstalledApp { name: "Keynote".into(), id: "com.apple.iWork.Keynote".into() }] } };
        let listed: Vec<i32> = apps.windows().unwrap_or_default().iter().map(|w| w.app.pid).collect();
        assert_eq!(listed, vec![2, 3], "the other profile of the same browser is not the session's");
        assert!(apps.activate(2).is_ok() && apps.activate(3).is_ok());
        assert!(apps.activate(1).is_err() && apps.activate(4).is_err());
        assert!(apps.raise(&AppWindow { id: 0, app: app("com.google.Chrome", 1), title: None, frame: stoop_platform::Rect { x: 0.0, y: 0.0, w: 10.0, h: 10.0 } }).is_err());
        assert!(apps.open("https://example.com").await.is_err());
        assert!(apps.open("keynote").await.is_ok() && apps.open("com.apple.iWork.Keynote").await.is_ok());
        assert!(matches!(apps.open("Slack").await, Err(PlatformError::Refused(m)) if m.contains("limited to Keynote")));
        assert!(apps.open_in("https://example.com", &app("com.google.Chrome", 2)).await.is_err(), "it could land in the other profile");
    }

    /// Something private in the front app, whichever that is.
    struct Eyes(i32, Mutex<Vec<i32>>);
    #[async_trait]
    impl AccessibilityTree for Eyes {
        async fn snapshot(&self, _: TreeScope) -> Result<ElementTree> {
            let app = app("com.google.Chrome", self.0);
            Ok(ElementTree { app, window_title: Some("Bank".into()), document_url: None, elements: vec![], truncated: false })
        }
        async fn perform(&self, _: ElementId, _: ElementAction) -> Result<()> {
            Ok(())
        }
        async fn focus_context(&self) -> Result<FocusContext> {
            Ok(FocusContext { app: Some(app("com.google.Chrome", self.0)), window_title: Some("Bank".into()), selected_text: Some("4111".into()), ..Default::default() })
        }
    }
    #[async_trait]
    impl ScreenCapture for Eyes {
        async fn displays(&self) -> Result<Vec<Display>> {
            Ok(vec![])
        }
        async fn capture(&self, _: CaptureTarget, _: u32) -> Result<Frame> {
            Err(PlatformError::Os("the whole screen was captured".into()))
        }
        async fn capture_apps(&self, _: CaptureTarget, _: u32, pids: &[i32]) -> Result<Frame> {
            self.1.lock().map_err(|e| PlatformError::Os(e.to_string()))?.extend(pids);
            Err(PlatformError::Os("captured".into()))
        }
    }

    #[tokio::test]
    async fn other_apps_are_not_seen_while_they_are_in_front() {
        // Desk's front app is always process 1.
        let see = |scope_pid: i32| {
            let scope = Scope { pids: vec![scope_pid], ..Scope::default() };
            let apps = Arc::new(ScopedApps { inner: Arc::new(Desk), scope });
            let eyes = Arc::new(Eyes(1, Mutex::default()));
            (ScopedTree { inner: eyes.clone(), apps: apps.clone() }, ScopedScreen { inner: eyes.clone(), apps }, eyes)
        };
        let (tree, screen, eyes) = see(2);
        assert!(tree.snapshot(TreeScope::default()).await.is_err());
        let c = tree.focus_context().await.unwrap_or_default();
        assert!(c.app.is_some() && c.window_title.is_none() && c.selected_text.is_none(), "{c:?}");
        assert!(matches!(screen.capture(CaptureTarget::FrontmostDisplay, 100).await, Err(PlatformError::Refused(_))));
        assert!(eyes.1.lock().is_ok_and(|p| p.is_empty()));
        let (tree, screen, eyes) = see(1);
        assert!(tree.snapshot(TreeScope::default()).await.is_ok());
        let _ = screen.capture(CaptureTarget::FrontmostDisplay, 100).await;
        assert_eq!(eyes.1.lock().map(|p| p.clone()).unwrap_or_default(), [1], "only the session's windows are in the picture");
    }

    struct Tools;
    #[async_trait]
    impl AppActions for Tools {
        async fn list(&self) -> Result<Vec<AppAction>> {
            Ok([
                ("mcp.browser.navigate", Some("com.google.Chrome")),
                ("mcp.mail.send", Some("com.apple.mail")),
                ("call-mom", None),
                ("mcp.web.fetch", None),
                ("mcp.files.delete", None),
            ]
                .into_iter()
                .map(|(id, app)| AppAction {
                    id: id.into(),
                    name: id.into(),
                    description: String::new(),
                    input_schema: None,
                    app: app.map(Into::into),
                })
                .collect())
        }
        async fn run(&self, id: &str, _: Option<String>) -> Result<String> {
            Ok(id.into())
        }
    }

    #[tokio::test]
    async fn only_actions_on_the_sessions_apps_are_offered_or_run() {
        let scope = Scope { pids: vec![2], app_ids: vec![], general_actions: vec!["mcp.web.".into()], openable: vec![] };
        let apps = Arc::new(ScopedApps { inner: Arc::new(Desk), scope });
        let actions = ScopedActions { inner: Arc::new(Tools), apps };
        let ids: Vec<String> = actions.list().await.unwrap_or_default().into_iter().map(|a| a.id).collect();
        assert_eq!(ids, vec!["mcp.browser.navigate", "mcp.web.fetch"], "a Shortcut names no app, so no session has it");
        assert!(actions.run("mcp.web.fetch", None).await.is_ok(), "a general tool the session names");
        assert!(actions.run("mcp.files.delete", None).await.is_err(), "a general tool it does not");
        assert!(actions.run("mcp.browser.navigate", None).await.is_ok());
        assert!(actions.run("call-mom", None).await.is_err());
        assert!(actions.run("mcp.mail.send", None).await.is_err());
    }
}
