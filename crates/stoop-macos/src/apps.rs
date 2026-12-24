//! Applications via NSWorkspace / NSRunningApplication and the window server.

use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Duration;

use async_trait::async_trait;
use block2::RcBlock;
use objc2::rc::Retained;
use objc2_app_kit::{
    NSApplicationActivationPolicy, NSRunningApplication, NSWorkspace, NSWorkspaceOpenConfiguration,
};
use objc2_application_services::AXUIElement;
use objc2_core_foundation::{CFDictionary, CFString, CFType};
use objc2_core_graphics::{CGWindowListCopyWindowInfo, CGWindowListOption, kCGNullWindowID};
use objc2_foundation::{NSArray, NSBundle, NSError, NSString, NSURL};
use stoop_platform::{AppInfo, AppWindow, Apps, InstalledApp, PlatformError, Point, Rect, Result};

use crate::ffi;
use stoop_platform::util::{recv_until, run_blocking};

/// URL schemes `open` will hand to the system. Anything else (notably
/// `file:` and app-specific schemes that can trigger actions) is refused.
const ALLOWED_URL_SCHEMES: &[&str] = &["http", "https", "mailto"];

const APP_DIRS: &[&str] = &[
    "/Applications",
    "/Applications/Utilities",
    "/System/Applications",
    "/System/Applications/Utilities",
    "/System/Library/CoreServices",
];

#[derive(Debug, Default)]
pub struct MacApps;

/// The frontmost application and the bounds of its frontmost window.
pub(crate) fn frontmost() -> Result<(AppInfo, Option<Rect>)> {
    if let Some((pid, bounds)) = frontmost_window_owner()
        && let Some(app) = NSRunningApplication::runningApplicationWithProcessIdentifier(pid)
    {
        return Ok((app_info(&app), bounds));
    }
    // No regular window on screen (e.g. an app with only a menu bar).
    NSWorkspace::sharedWorkspace()
        .frontmostApplication()
        .map(|app| (app_info(&app), None))
        .ok_or_else(|| PlatformError::Os("no frontmost application".into()))
}

pub(crate) fn running_app(pid: i32) -> Option<AppInfo> {
    NSRunningApplication::runningApplicationWithProcessIdentifier(pid).map(|app| app_info(&app))
}

pub(crate) fn app_info(app: &NSRunningApplication) -> AppInfo {
    let pid = app.processIdentifier();
    let id = app
        .bundleIdentifier()
        .map(|s| s.to_string())
        .or_else(|| {
            app.executableURL()
                .and_then(|u| u.path())
                .map(|p| p.to_string())
        })
        .unwrap_or_else(|| format!("pid:{pid}"));
    let name = app
        .localizedName()
        .map(|s| s.to_string())
        .unwrap_or_else(|| id.clone());
    AppInfo { name, id, pid }
}

/// A running app's bundle and launch time, which tells one process apart
/// from a later one given the same pid.
pub(crate) fn bundle_and_launch(pid: i32) -> Option<(PathBuf, u64)> {
    let app = NSRunningApplication::runningApplicationWithProcessIdentifier(pid)?;
    let bundle = app.bundleURL()?.path()?.to_string();
    let launched = app.launchDate().map_or(0, |d| d.timeIntervalSince1970().to_bits());
    Some((PathBuf::from(bundle), launched))
}

/// The app the keys go to, and its topmost window if it has one on screen.
/// Reading pids and bounds does not require Screen Recording permission.
fn frontmost_window_owner() -> Option<(i32, Option<Rect>)> {
    let own = std::process::id() as i32;
    let active = ffi::active_pid().filter(|p| *p != own);
    in_front(&on_screen_windows(), active)
}

/// An app that has just started may have no window yet and be in front all the
/// same. When it is not known which app is active, it is the one on top, save
/// for messages, which are over every app.
fn in_front(windows: &[ScreenWindow], active: Option<i32>) -> Option<(i32, Option<Rect>)> {
    match active {
        Some(pid) => Some((pid, windows.iter().find(|w| w.pid == pid).map(|w| w.bounds))),
        None => windows.iter().find(|w| !w.modal).map(|w| (w.pid, Some(w.bounds))),
    }
}

/// The topmost normal-layer window on screen, owned by another process,
/// whose bounds satisfy `at`.
fn window_owner(at: impl Fn(&Rect) -> bool) -> Option<(i32, Rect)> {
    on_screen_windows().into_iter().find(|w| at(&w.bounds)).map(|w| (w.pid, w.bounds))
}

/// `kCGModalPanelWindowLevel`.
const MODAL_LEVEL: f64 = 8.0;

#[derive(Debug)]
struct ScreenWindow {
    id: u64,
    pid: i32,
    bounds: Rect,
    /// Needs Screen Recording permission; without it, none.
    title: Option<String>,
    /// It is over everything until it is answered.
    modal: bool,
}

/// Normal windows on screen owned by other processes, front to back, and
/// messages that wait for an answer, which have a level of their own.
/// A window that lies inside a larger one of the same app (a title-bar
/// control, a popover) is part of that window, not one to switch to.
/// The apps that may have a dialog on the screen: those with a window over
/// all others, or one without a title, as dialogs have none.
pub(crate) fn apps_with_dialogs() -> Vec<AppInfo> {
    let mut pids: Vec<i32> = Vec::new();
    for w in all_screen_windows().into_iter().filter(|w| w.modal || w.title.is_none()) {
        if !pids.contains(&w.pid) {
            pids.push(w.pid);
        }
    }
    pids.into_iter().filter_map(|p| Some(app_info(&*NSRunningApplication::runningApplicationWithProcessIdentifier(p)?))).collect()
}

fn on_screen_windows() -> Vec<ScreenWindow> {
    whole_windows(all_screen_windows())
}

fn whole_windows(all: Vec<ScreenWindow>) -> Vec<ScreenWindow> {
    let parts: Vec<bool> = all
        .iter()
        .map(|w| !w.modal && all.iter().any(|o| o.pid == w.pid && o.id != w.id && part_of(w.bounds, o.bounds)))
        .collect();
    all.into_iter().zip(parts).filter(|(_, part)| !part).map(|(w, _)| w).collect()
}

/// Whether `inner` lies within `outer` and is smaller.
fn part_of(inner: Rect, outer: Rect) -> bool {
    inner.x >= outer.x
        && inner.y >= outer.y
        && inner.x + inner.w <= outer.x + outer.w
        && inner.y + inner.h <= outer.y + outer.h
        && inner.w * inner.h < outer.w * outer.h
}

fn all_screen_windows() -> Vec<ScreenWindow> {
    windows_at(|level| level == 0.0 || level == MODAL_LEVEL)
}

/// Whether what is at this level is over the windows. Below 0 are the desktop
/// and its widgets; the Dock and the menu bar are always there.
fn is_over(level: f64) -> bool {
    const DOCK: f64 = 20.0;
    const MENU_BAR: f64 = 24.0;
    const MENU_BAR_ITEMS: f64 = 25.0;
    level > 0.0 && ![MODAL_LEVEL, DOCK, MENU_BAR, MENU_BAR_ITEMS].contains(&level)
}

fn windows_at(wanted: impl Fn(f64) -> bool) -> Vec<ScreenWindow> {
    let opts = CGWindowListOption::OptionOnScreenOnly | CGWindowListOption::ExcludeDesktopElements;
    let Some(list) = CGWindowListCopyWindowInfo(opts, kCGNullWindowID) else {
        return Vec::new();
    };
    let own_pid = std::process::id() as i32;
    let mut out = Vec::new();
    for item in ffi::array_items(list) {
        let Ok(dict) = item.downcast::<CFDictionary>() else {
            continue;
        };
        let get = |key: &CFString| ffi::dict_get(&dict, key);
        let [k_layer, k_pid, k_alpha, k_bounds, k_name, k_number] = ffi::window_info_keys();
        let layer = get(k_layer).and_then(|v| ffi::as_f64(&v));
        let pid = get(k_pid).and_then(|v| ffi::as_f64(&v)).map(|p| p as i32);
        let alpha = get(k_alpha).and_then(|v| ffi::as_f64(&v)).unwrap_or(1.0);
        let (Some(layer), Some(pid)) = (layer, pid) else {
            continue;
        };
        if !wanted(layer) || pid == own_pid || alpha <= 0.0 {
            continue;
        }
        let Some(bounds) = get(k_bounds).and_then(|v| bounds_rect(&v)) else {
            continue;
        };
        if bounds.w < 2.0 || bounds.h < 2.0 {
            continue;
        }
        let title = get(k_name).and_then(|v| ffi::as_string(&v)).filter(|t| !t.trim().is_empty());
        let id = get(k_number).and_then(|v| ffi::as_f64(&v)).map_or(0, |n| n as u64);
        out.push(ScreenWindow { id, pid, bounds, title, modal: layer == MODAL_LEVEL });
    }
    out
}

fn of_app(w: ScreenWindow) -> Option<AppWindow> {
    let app = NSRunningApplication::runningApplicationWithProcessIdentifier(w.pid)?;
    Some(AppWindow { id: w.id, app: app_info(&app), title: w.title, frame: w.bounds })
}

fn bounds_rect(v: &CFType) -> Option<Rect> {
    let dict = v.downcast_ref::<CFDictionary>()?;
    let num = |k: &'static str| {
        ffi::dict_get(dict, &CFString::from_static_str(k)).and_then(|v| ffi::as_f64(&v))
    };
    Some(Rect {
        x: num("X")?,
        y: num("Y")?,
        w: num("Width")?,
        h: num("Height")?,
    })
}

impl MacApps {
    /// Regular (Dock-visible) running applications.
    pub fn running(&self) -> Vec<AppInfo> {
        NSWorkspace::sharedWorkspace()
            .runningApplications()
            .iter()
            .filter(|a| a.activationPolicy() == NSApplicationActivationPolicy::Regular)
            .filter(|a| !a.isTerminated())
            .map(|a| app_info(&a))
            .collect()
    }

    /// Launches (or activates, if running) the app with `bundle_id`.
    pub async fn launch_bundle_id(&self, bundle_id: &str) -> Result<()> {
        let bundle_id = validate_bundle_id(bundle_id)?.to_string();
        run_blocking("apps", move || {
            let ws = NSWorkspace::sharedWorkspace();
            let url = ws
                .URLForApplicationWithBundleIdentifier(&NSString::from_str(&bundle_id))
                .ok_or_else(|| PlatformError::Refused(format!("no app with id {bundle_id}")))?;
            open_app_url(&url)
        })
        .await
    }

    /// Brings an already running app to the front.
    pub fn activate(&self, bundle_id: &str) -> Result<()> {
        let bundle_id = validate_bundle_id(bundle_id)?;
        let apps = NSRunningApplication::runningApplicationsWithBundleIdentifier(
            &NSString::from_str(bundle_id),
        );
        let app = apps
            .iter()
            .find(|a| !a.isTerminated())
            .ok_or_else(|| PlatformError::Refused(format!("{bundle_id} is not running")))?;
        #[allow(deprecated)]
        let ok = app.activateWithOptions(objc2_app_kit::NSApplicationActivationOptions::empty());
        if ok {
            Ok(())
        } else {
            Err(PlatformError::Os(format!("could not activate {bundle_id}")))
        }
    }

    /// Brings one running process to the front: with two instances of an app
    /// (two Chrome profiles), the bundle id alone may pick the other one.
    pub fn activate_pid(&self, pid: i32) -> Result<()> {
        let app = NSRunningApplication::runningApplicationWithProcessIdentifier(pid)
            .filter(|a| !a.isTerminated())
            .ok_or_else(|| PlatformError::Refused(format!("process {pid} is not running")))?;
        #[allow(deprecated)]
        let asked = app.activateWithOptions(objc2_app_kit::NSApplicationActivationOptions::empty());
        // The system may turn that down when the app in front has not given
        // way; accessibility can put an app in front all the same.
        let el = ffi::ax_application(pid);
        ffi::ax_set_timeout(&el, 1.0);
        let put = ffi::ax_set_bool(&el, "AXFrontmost", true).is_ok();
        if asked || put { Ok(()) } else { Err(PlatformError::Os(format!("could not activate process {pid}"))) }
    }
}

#[async_trait]
impl Apps for MacApps {
    fn frontmost(&self) -> Result<AppInfo> {
        frontmost().map(|(app, _)| app)
    }

    fn app_at(&self, p: Point) -> Result<Option<AppInfo>> {
        Ok(window_owner(|b| b.contains(p))
            .and_then(|(pid, _)| NSRunningApplication::runningApplicationWithProcessIdentifier(pid))
            .map(|app| app_info(&app)))
    }

    fn windows(&self) -> Result<Vec<AppWindow>> {
        Ok(on_screen_windows().into_iter().filter_map(of_app).collect())
    }

    fn overlays(&self) -> Result<Vec<AppWindow>> {
        Ok(windows_at(is_over).into_iter().filter_map(of_app).collect())
    }

    fn activate(&self, pid: i32) -> Result<()> {
        self.activate_pid(pid)
    }

    fn raise(&self, w: &AppWindow) -> Result<()> {
        self.activate_pid(w.app.pid)?;
        // Activating brings the app's last-used window forward; the one asked
        // for is raised by accessibility, matched by title and place.
        let app = ffi::ax_application(w.app.pid);
        ffi::ax_set_timeout(&app, 1.0);
        let windows = ffi::ax_attr(&app, "AXWindows").ok().flatten().map(|v| ffi::ax_children(&v)).unwrap_or_default();
        let frame = |el: &AXUIElement| {
            let pos = ffi::ax_attr(el, "AXPosition").ok().flatten().and_then(|v| ffi::as_point(&v))?;
            let size = ffi::ax_attr(el, "AXSize").ok().flatten().and_then(|v| ffi::as_size(&v))?;
            Some(Rect { x: pos.x, y: pos.y, w: size.width, h: size.height })
        };
        let title = |el: &AXUIElement| ffi::ax_attr(el, "AXTitle").ok().flatten().and_then(|v| ffi::as_string(&v));
        let same_place = |r: Rect| {
            (r.x - w.frame.x).abs() < 2.0 && (r.y - w.frame.y).abs() < 2.0 && (r.w - w.frame.w).abs() < 2.0 && (r.h - w.frame.h).abs() < 2.0
        };
        let hit = windows
            .iter()
            // Windows of one size often lie exactly on top of each other.
            .find(|el| frame(el).is_some_and(same_place) && w.title.is_some() && title(el) == w.title)
            .or_else(|| windows.iter().find(|el| w.title.is_some() && title(el) == w.title))
            .or_else(|| windows.iter().find(|el| frame(el).is_some_and(same_place)));
        // The app is in front either way; a window that refuses to rise
        // leaves its most recent window on top.
        if let Some(el) = hit {
            let _ = ffi::ax_perform(el, "AXRaise");
            let _ = ffi::ax_set_bool(el, "AXMain", true);
        }
        Ok(())
    }

    async fn open(&self, target: &str) -> Result<()> {
        let target = target.trim().to_string();
        match classify_target(&target)? {
            OpenTarget::Url => run_blocking("apps", move || open_url(&target)).await,
            OpenTarget::BundleId => self.launch_bundle_id(&target).await,
            OpenTarget::AppName => {
                run_blocking("apps", move || {
                    let path = find_app_by_name(&target, &app_dirs()).ok_or_else(|| {
                        PlatformError::Refused(format!("no application named {target:?}"))
                    })?;
                    let url = NSURL::fileURLWithPath(&NSString::from_str(&path.to_string_lossy()));
                    open_app_url(&url)
                })
                .await
            }
        }
    }

    fn installed(&self, name_or_id: &str) -> Option<InstalledApp> {
        let path = match validate_bundle_id(name_or_id) {
            Ok(id) => NSWorkspace::sharedWorkspace()
                .URLForApplicationWithBundleIdentifier(&NSString::from_str(id))
                .and_then(|u| u.path())
                .map(|p| PathBuf::from(p.to_string())),
            Err(_) => find_app_by_name(name_or_id.trim(), &app_dirs()),
        }?;
        let id = NSBundle::bundleWithPath(&NSString::from_str(&path.to_string_lossy()))?.bundleIdentifier()?.to_string();
        Some(InstalledApp { name: path.file_stem()?.to_string_lossy().into_owned(), id })
    }

    async fn open_in(&self, url: &str, browser: &AppInfo) -> Result<()> {
        let (url, pid) = (url.trim().to_string(), browser.pid);
        if classify_target(&url)? != OpenTarget::Url {
            return Err(PlatformError::Refused("not a web address".into()));
        }
        run_blocking("apps", move || match bundle_and_launch(pid) {
            Some((bundle, _)) => open_url_with(&url, &bundle),
            None => open_url(&url),
        })
        .await
    }
}

fn open_url(target: &str) -> Result<()> {
    let url = NSURL::URLWithString(&NSString::from_str(target))
        .ok_or_else(|| PlatformError::Refused("malformed URL".into()))?;
    if NSWorkspace::sharedWorkspace().openURL(&url) {
        Ok(())
    } else {
        Err(PlatformError::Os(
            "the system could not open the URL".into(),
        ))
    }
}

fn open_app_url(url: &NSURL) -> Result<()> {
    launch("launching the application", |config, done| {
        NSWorkspace::sharedWorkspace().openApplicationAtURL_configuration_completionHandler(url, config, Some(done));
    })
}

/// Opens a web address with the application at `bundle`.
fn open_url_with(target: &str, bundle: &Path) -> Result<()> {
    let url = NSURL::URLWithString(&NSString::from_str(target))
        .ok_or_else(|| PlatformError::Refused("malformed URL".into()))?;
    let app = NSURL::fileURLWithPath(&NSString::from_str(&bundle.to_string_lossy()));
    launch("opening the page", |config, done| {
        NSWorkspace::sharedWorkspace().openURLs_withApplicationAtURL_configuration_completionHandler(
            &NSArray::from_retained_slice(&[url]),
            &app,
            config,
            Some(done),
        );
    })
}

type Launched = block2::DynBlock<dyn Fn(*mut NSRunningApplication, *mut NSError)>;

/// Starts an activating launch and waits for the system to report on it.
fn launch(what: &'static str, start: impl FnOnce(&NSWorkspaceOpenConfiguration, &Launched)) -> Result<()> {
    let (tx, rx) = mpsc::sync_channel::<Option<String>>(1);
    let block = RcBlock::new(move |_app: *mut NSRunningApplication, err: *mut NSError| {
        let msg = ffi::nserror_message(err);
        let _ = tx.try_send(msg);
    });
    let config: Retained<NSWorkspaceOpenConfiguration> =
        NSWorkspaceOpenConfiguration::configuration();
    config.setActivates(true);
    start(&config, &block);
    match recv_until(&rx, Duration::from_secs(30), what)? {
        None => Ok(()),
        Some(msg) => Err(PlatformError::Os(msg)),
    }
}

#[derive(Debug, PartialEq, Eq)]
enum OpenTarget {
    Url,
    BundleId,
    AppName,
}

fn classify_target(target: &str) -> Result<OpenTarget> {
    if target.is_empty() || target.len() > 2048 || target.chars().any(char::is_control) {
        return Err(PlatformError::Refused("invalid open target".into()));
    }
    if let Some((scheme, _)) = target.split_once(':')
        && !scheme.is_empty()
        && scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c))
    {
        let scheme = scheme.to_ascii_lowercase();
        if ALLOWED_URL_SCHEMES.contains(&scheme.as_str()) {
            return Ok(OpenTarget::Url);
        }
        return Err(PlatformError::Refused(format!(
            "URL scheme {scheme:?} is not allowed"
        )));
    }
    if validate_bundle_id(target).is_ok() && target.contains('.') && !target.contains(' ') {
        return Ok(OpenTarget::BundleId);
    }
    if target.contains('/') || target.contains("..") || target.starts_with('.') {
        return Err(PlatformError::Refused(
            "application names cannot be paths".into(),
        ));
    }
    Ok(OpenTarget::AppName)
}

fn validate_bundle_id(id: &str) -> Result<&str> {
    let ok = !id.is_empty()
        && id.len() <= 255
        && id.split('.').all(|p| !p.is_empty())
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-')
        && id.contains('.');
    if ok {
        Ok(id)
    } else {
        Err(PlatformError::Refused(format!("invalid bundle id {id:?}")))
    }
}

fn app_dirs() -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = APP_DIRS.iter().map(PathBuf::from).collect();
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(Path::new(&home).join("Applications"));
    }
    dirs
}

/// Finds `<name>.app` (case-insensitive) directly inside one of `dirs`.
fn find_app_by_name(name: &str, dirs: &[PathBuf]) -> Option<PathBuf> {
    let wanted = format!("{}.app", name.trim_end_matches(".app")).to_lowercase();
    dirs.iter().find_map(|dir| {
        std::fs::read_dir(dir).ok()?.flatten().find_map(|entry| {
            let file_name = entry.file_name();
            let matches = file_name.to_string_lossy().to_lowercase() == wanted;
            (matches && entry.path().is_dir()).then(|| entry.path())
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_inside_a_larger_one_of_its_app_is_part_of_it() {
        let w = |id, pid, x, y, w, h| ScreenWindow { id, pid, bounds: Rect { x, y, w, h }, title: None, modal: false };
        let ids = |ws: Vec<ScreenWindow>| ws.into_iter().map(|w| w.id).collect::<Vec<_>>();
        let doc = w(1, 7, 0.0, 33.0, 1512.0, 949.0);
        let controls = w(2, 7, 12.0, 37.0, 66.0, 20.0);
        let other_app = w(3, 8, 12.0, 37.0, 66.0, 20.0);
        let same_size = w(4, 7, 0.0, 33.0, 1512.0, 949.0);
        let message = ScreenWindow { modal: true, ..w(5, 7, 200.0, 200.0, 100.0, 50.0) };
        let both = [ScreenWindow { modal: true, ..w(5, 7, 200.0, 200.0, 100.0, 50.0) }, w(3, 8, 0.0, 0.0, 500.0, 500.0)];
        let front = |active| in_front(&both, active).map(|(pid, at)| (pid, at.is_some()));
        assert_eq!(front(Some(8)), Some((8, true)), "the keys go there");
        assert_eq!(front(Some(7)), Some((7, true)));
        assert_eq!(front(Some(9)), Some((9, false)), "it has no window yet");
        assert_eq!(front(None), Some((8, true)));
        assert_eq!(ids(whole_windows(vec![message, controls, doc, other_app, same_size])), vec![5, 1, 3, 4], "a message is not part of what it covers");
    }

    #[test]
    fn an_installed_app_is_known_by_name_and_by_id() {
        let textedit = Some(InstalledApp { name: "TextEdit".into(), id: "com.apple.TextEdit".into() });
        assert_eq!(MacApps.installed("textedit"), textedit);
        assert_eq!(MacApps.installed("com.apple.TextEdit"), textedit);
        assert_eq!(MacApps.installed("No Such App"), None);
    }

    #[test]
    fn classifies_open_targets() {
        assert_eq!(
            classify_target("https://example.com/x").ok(),
            Some(OpenTarget::Url)
        );
        assert_eq!(classify_target("MAILTO:a@b.c").ok(), Some(OpenTarget::Url));
        assert_eq!(
            classify_target("com.apple.Safari").ok(),
            Some(OpenTarget::BundleId)
        );
        assert_eq!(classify_target("Safari").ok(), Some(OpenTarget::AppName));
        assert_eq!(
            classify_target("Visual Studio Code").ok(),
            Some(OpenTarget::AppName)
        );
        assert!(classify_target("file:///Applications/Calculator.app").is_err());
        assert!(classify_target("x-apple.systempreferences:foo").is_err());
        assert!(classify_target("../../bin/sh").is_err());
        assert!(classify_target("/usr/bin/true").is_err());
        assert!(classify_target("").is_err());
        assert!(classify_target("Safari\n").is_err());
    }

    #[test]
    fn finds_system_apps_by_name() {
        let dirs = app_dirs();
        let found = find_app_by_name("calculator", &dirs);
        assert!(found.is_some_and(|p| p.ends_with("Calculator.app")));
        assert!(find_app_by_name("definitely-not-an-app-name", &dirs).is_none());
    }
}
