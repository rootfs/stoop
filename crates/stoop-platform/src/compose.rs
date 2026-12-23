//! Adds app actions (for example MCP servers' tools) to an existing
//! platform without touching its plugin.

use std::sync::Arc;

use async_trait::async_trait;
use crate::{
    AccessibilityTree, AppAction, AppActions, Apps, Capabilities, DuplexAudio, InputSynth, KillSwitchTap, Permissions,
    Platform, Result, ScreenCapture, UserPresence,
};

/// App actions from several providers. Actions whose id starts with a
/// provider's prefix go to that provider; everything else goes to the
/// fallback (for example Shortcuts, whose ids are the user's own).
pub struct CompositeAppActions {
    routed: Vec<(&'static str, Arc<dyn AppActions>)>,
    fallback: Option<Arc<dyn AppActions>>,
}

impl std::fmt::Debug for CompositeAppActions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompositeAppActions")
            .field("routed", &self.routed.iter().map(|(p, _)| *p).collect::<Vec<_>>())
            .field("fallback", &self.fallback.is_some())
            .finish()
    }
}

impl CompositeAppActions {
    pub fn new(routed: Vec<(&'static str, Arc<dyn AppActions>)>, fallback: Option<Arc<dyn AppActions>>) -> Self {
        Self { routed, fallback }
    }
}

#[async_trait]
impl AppActions for CompositeAppActions {
    /// Routed providers are listed first, so the agent's listing (which is
    /// cut off after a few dozen entries) always shows them. A provider that
    /// fails to list is skipped rather than hiding the others.
    async fn list(&self) -> Result<Vec<AppAction>> {
        let mut out = Vec::new();
        let mut last_err = None;
        let mut any_ok = false;
        for p in self.routed.iter().map(|(_, p)| p).chain(self.fallback.iter()) {
            match p.list().await {
                Ok(l) => {
                    any_ok = true;
                    out.extend(l);
                }
                Err(e) => last_err = Some(e),
            }
        }
        match last_err {
            Some(e) if !any_ok => Err(e),
            _ => Ok(out),
        }
    }

    fn read_only(&self, id: &str) -> bool {
        match self.routed.iter().find(|(prefix, _)| id.starts_with(prefix)) {
            Some((_, p)) => p.read_only(id),
            None => self.fallback.as_ref().is_some_and(|f| f.read_only(id)),
        }
    }

    fn hold(&self, id: &str) -> bool {
        match self.routed.iter().find(|(prefix, _)| id.starts_with(prefix)) {
            Some((_, p)) => p.hold(id),
            None => self.fallback.as_ref().is_none_or(|f| f.hold(id)),
        }
    }

    fn stays_local(&self, id: &str) -> bool {
        match self.routed.iter().find(|(prefix, _)| id.starts_with(prefix)) {
            Some((_, p)) => p.stays_local(id),
            None => self.fallback.as_ref().is_some_and(|f| f.stays_local(id)),
        }
    }

    async fn run(&self, id: &str, input: Option<String>) -> Result<String> {
        if let Some((_, p)) = self.routed.iter().find(|(prefix, _)| id.starts_with(prefix)) {
            return p.run(id, input).await;
        }
        match &self.fallback {
            Some(f) => f.run(id, input).await,
            None => Err(crate::PlatformError::Refused(format!("no app action {id:?}"))),
        }
    }
}

/// A platform with its app actions replaced; everything else is delegated.
pub struct WithAppActions {
    inner: Arc<dyn Platform>,
    actions: Arc<dyn AppActions>,
}

impl std::fmt::Debug for WithAppActions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WithAppActions").field("inner", &self.inner.name()).finish_non_exhaustive()
    }
}

impl WithAppActions {
    pub fn new(inner: Arc<dyn Platform>, actions: Arc<dyn AppActions>) -> Self {
        Self { inner, actions }
    }
}

/// The platform with the `routed` providers (for example MCP servers, by
/// id prefix) ahead of its own app actions (Shortcuts on macOS).
pub fn with_app_actions(inner: Arc<dyn Platform>, routed: Vec<(&'static str, Arc<dyn AppActions>)>) -> Arc<dyn Platform> {
    let fallback = inner.app_actions();
    let actions = CompositeAppActions::new(routed, fallback);
    Arc::new(WithAppActions::new(inner, Arc::new(actions)))
}

impl Platform for WithAppActions {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities { app_actions: true, ..self.inner.capabilities() }
    }
    fn audio(&self) -> Option<Arc<dyn DuplexAudio>> {
        self.inner.audio()
    }
    fn screen(&self) -> Option<Arc<dyn ScreenCapture>> {
        self.inner.screen()
    }
    fn accessibility(&self) -> Option<Arc<dyn AccessibilityTree>> {
        self.inner.accessibility()
    }
    fn input(&self) -> Option<Arc<dyn InputSynth>> {
        self.inner.input()
    }
    fn apps(&self) -> Arc<dyn Apps> {
        self.inner.apps()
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
        Some(self.actions.clone())
    }
    fn no_screen(&self) -> Option<crate::NoScreen> {
        self.inner.no_screen()
    }
    fn wake_display(&self) {
        self.inner.wake_display();
    }
    fn secure_input_active(&self) -> bool {
        self.inner.secure_input_active()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Mutex;

    use crate::PlatformError;

    use super::*;

    struct Fake {
        ids: Vec<&'static str>,
        fail_list: bool,
        ran: Mutex<Vec<String>>,
    }

    impl Fake {
        fn new(ids: Vec<&'static str>, fail_list: bool) -> Arc<Self> {
            Arc::new(Self { ids, fail_list, ran: Mutex::default() })
        }
    }

    #[async_trait]
    impl AppActions for Fake {
        async fn list(&self) -> Result<Vec<AppAction>> {
            if self.fail_list {
                return Err(PlatformError::Os("down".into()));
            }
            Ok(self.ids.iter().map(|i| AppAction { id: (*i).into(), name: (*i).into(), description: String::new(), input_schema: None, app: None }).collect())
        }
        async fn run(&self, id: &str, _input: Option<String>) -> Result<String> {
            self.ran.lock().unwrap().push(id.into());
            Ok(id.into())
        }
    }

    #[test]
    fn routes_by_prefix_lists_routed_first_and_survives_a_failing_provider() {
        let k = Fake::new(vec!["mcp.docs.read"], false);
        let s = Fake::new(vec!["UUID-1"], false);
        let c = CompositeAppActions::new(vec![("mcp.", k.clone())], Some(s.clone()));
        let ids: Vec<String> = futures::executor::block_on(c.list()).unwrap().into_iter().map(|a| a.id).collect();
        assert_eq!(ids, ["mcp.docs.read", "UUID-1"]);
        futures::executor::block_on(c.run("mcp.docs.write", None)).unwrap();
        futures::executor::block_on(c.run("UUID-1", None)).unwrap();
        assert_eq!(*k.ran.lock().unwrap(), ["mcp.docs.write"]);
        assert_eq!(*s.ran.lock().unwrap(), ["UUID-1"]);

        let broken = CompositeAppActions::new(vec![("mcp.", k)], Some(Fake::new(vec![], true)));
        assert_eq!(futures::executor::block_on(broken.list()).unwrap().len(), 1);
        let none = CompositeAppActions::new(vec![], Some(Fake::new(vec![], true)));
        assert!(futures::executor::block_on(none.list()).is_err());
        assert!(futures::executor::block_on(CompositeAppActions::new(vec![], None).run("x", None)).is_err());
    }
}
