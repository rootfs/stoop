//! Platform abstraction. Every OS-specific capability the assistant uses is a
//! trait here; each operating system provides one plugin crate that implements
//! them. The core never touches OS APIs directly.
//!
//! Coordinates are global logical points everywhere. A captured [`Frame`]
//! carries its own origin and scale, so pixel/point conversion happens in one
//! place ([`Frame::to_global`]).

use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use serde::{Deserialize, Serialize};

pub mod compose;
pub mod util;

pub type Result<T, E = PlatformError> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum PlatformError {
    #[error("permission not granted: {0:?}")]
    PermissionMissing(Permission),
    #[error("not supported on this platform: {0}")]
    Unsupported(&'static str),
    #[error("element {0} no longer exists")]
    StaleElement(ElementId),
    #[error("refused: {0}")]
    Refused(String),
    #[error("operating system error: {0}")]
    Os(String),
}

// ---------------------------------------------------------------- geometry

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn center(&self) -> Point {
        Point { x: self.x + self.w / 2.0, y: self.y + self.h / 2.0 }
    }
    pub fn contains(&self, p: Point) -> bool {
        p.x >= self.x && p.y >= self.y && p.x < self.x + self.w && p.y < self.y + self.h
    }
    pub fn area(&self) -> f64 {
        self.w.max(0.0) * self.h.max(0.0)
    }
    pub fn intersection(&self, o: &Rect) -> Option<Rect> {
        let x0 = self.x.max(o.x);
        let y0 = self.y.max(o.y);
        let x1 = (self.x + self.w).min(o.x + o.w);
        let y1 = (self.y + self.h).min(o.y + o.h);
        (x1 > x0 && y1 > y0).then_some(Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
    }
}

// ---------------------------------------------------------------- capabilities

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum InputScope {
    All,
    /// Input cannot reach windows of higher integrity (Windows UIPI).
    SameIntegrityLevel,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Presence {
    Biometric,
    Password,
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Capabilities {
    pub accessibility_tree: bool,
    pub hardware_aec: bool,
    pub window_capture: bool,
    pub input_injection: InputScope,
    pub global_hotkeys: bool,
    pub user_presence: Presence,
    pub app_actions: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Permission {
    Microphone,
    ScreenRecording,
    Accessibility,
    /// Listening to global input events (takeover detection, kill switch).
    InputMonitoring,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Grant {
    Granted,
    Denied,
    NotDetermined,
}

/// The entry point a platform plugin exposes. Optional parts are absent where
/// the OS does not allow them (a phone cannot see or drive other apps); the
/// agent offers only the tools the platform can carry out.
pub trait Platform: Send + Sync {
    fn name(&self) -> &'static str;
    fn capabilities(&self) -> Capabilities;
    fn audio(&self) -> Option<Arc<dyn DuplexAudio>>;
    fn screen(&self) -> Option<Arc<dyn ScreenCapture>>;
    fn accessibility(&self) -> Option<Arc<dyn AccessibilityTree>>;
    fn input(&self) -> Option<Arc<dyn InputSynth>>;
    fn apps(&self) -> Arc<dyn Apps>;
    fn permissions(&self) -> Arc<dyn Permissions>;
    fn kill_switch(&self) -> Option<Arc<dyn KillSwitchTap>>;
    fn presence(&self) -> Arc<dyn UserPresence>;
    fn app_actions(&self) -> Option<Arc<dyn AppActions>>;
    /// True while the OS has secure input enabled (a password prompt is
    /// focused). Observation is suspended while this holds.
    fn secure_input_active(&self) -> bool;
    /// Why the screen can be neither seen nor used now, if so. Tools that
    /// need no screen still work.
    fn no_screen(&self) -> Option<NoScreen> {
        None
    }
    /// Lights a display that is only asleep.
    fn wake_display(&self) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoScreen {
    LidClosed,
    Locked,
    Asleep,
    /// There is one, and it is not for whoever asks.
    Taken,
}

impl NoScreen {
    pub fn why(self) -> &'static str {
        match self {
            Self::LidClosed => "the lid is closed",
            Self::Locked => "the screen is locked",
            Self::Asleep => "the display is asleep",
            Self::Taken => "it is for the one who talks with the user",
        }
    }
}

// ---------------------------------------------------------------- audio

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
}

/// Mono f32 samples at [`AudioFrame::sample_rate`].
#[derive(Debug, Clone)]
pub struct AudioFrame {
    pub sample_rate: u32,
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioDevice {
    pub id: String,
    pub name: String,
    pub input: bool,
    pub output: bool,
    pub transport: Transport,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Transport {
    BuiltIn,
    Display,
    Usb,
    Bluetooth,
    Virtual,
    Other,
}

#[derive(Debug, Clone)]
pub enum DeviceChange {
    Added(AudioDevice),
    Removed(String),
    DefaultChanged,
}

#[async_trait]
pub trait DuplexAudio: Send + Sync {
    fn devices(&self) -> Result<Vec<AudioDevice>>;
    /// Echo-cancelled microphone frames, mono, 10-20 ms each.
    async fn open_capture(&self) -> Result<BoxStream<'static, AudioFrame>>;
    /// Playback sink that reports the played-out position, so an interruption
    /// knows exactly what the user heard.
    async fn open_playback(&self, format: AudioFormat) -> Result<Box<dyn PlaybackSink>>;
    fn device_changes(&self) -> BoxStream<'static, DeviceChange>;
}

pub trait PlaybackSink: Send {
    fn push(&mut self, pcm: &[f32]) -> Result<()>;
    /// Barge-in: drop queued audio immediately.
    fn flush_now(&mut self);
    fn played_samples(&self) -> u64;
    fn queued_samples(&self) -> u64;
}

// ---------------------------------------------------------------- screen

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Display {
    pub id: u32,
    pub frame: Rect,
    pub scale: f64,
    pub main: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureTarget {
    Display(u32),
    /// The display under the pointer.
    PointerDisplay,
    /// The display that holds the frontmost window.
    FrontmostDisplay,
}

/// A captured image held only in memory. Frames are never written to disk.
#[derive(Clone)]
pub struct Frame {
    /// Encoded image (PNG or JPEG) ready to send to a vision model.
    pub encoded: Arc<[u8]>,
    pub mime: &'static str,
    pub width: u32,
    pub height: u32,
    /// Global logical point of the image's top-left pixel.
    pub origin: Point,
    /// Image pixels per logical point.
    pub scale: f64,
}

impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("mime", &self.mime)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("origin", &self.origin)
            .field("scale", &self.scale)
            .field("bytes", &self.encoded.len())
            .finish()
    }
}

impl Frame {
    /// Image pixel → global logical point.
    pub fn to_global(&self, px: f64, py: f64) -> Point {
        Point { x: self.origin.x + px / self.scale, y: self.origin.y + py / self.scale }
    }
    /// Global logical point → image pixel.
    pub fn to_pixel(&self, p: Point) -> (f64, f64) {
        ((p.x - self.origin.x) * self.scale, (p.y - self.origin.y) * self.scale)
    }
    pub fn bounds(&self) -> Rect {
        Rect {
            x: self.origin.x,
            y: self.origin.y,
            w: f64::from(self.width) / self.scale,
            h: f64::from(self.height) / self.scale,
        }
    }
}

#[async_trait]
pub trait ScreenCapture: Send + Sync {
    async fn displays(&self) -> Result<Vec<Display>>;
    /// Captures `target`, downscaled so its longer side is at most `max_side`.
    async fn capture(&self, target: CaptureTarget, max_side: u32) -> Result<Frame>;
    /// Like `capture`, with only these processes' windows in the picture.
    async fn capture_apps(&self, _target: CaptureTarget, _max_side: u32, _pids: &[i32]) -> Result<Frame> {
        Err(PlatformError::Unsupported("capturing only some apps"))
    }
    /// Like `capture`, without the windows `leave_out` picks. It is asked
    /// about every window there is as the picture is taken.
    async fn capture_except(&self, _target: CaptureTarget, _max_side: u32, _leave_out: LeaveOut) -> Result<Frame> {
        Err(PlatformError::Unsupported("capturing all but some windows"))
    }
    /// A part of one display as sharp as it is shown, without the windows
    /// `leave_out` picks.
    async fn capture_part(&self, _part: Rect, _leave_out: LeaveOut) -> Result<Frame> {
        Err(PlatformError::Unsupported("capturing a part of the screen"))
    }
    /// The lines written in a picture, and where they are on the screen.
    async fn read_text(&self, _frame: &Frame) -> Result<Vec<(String, Rect)>> {
        Err(PlatformError::Unsupported("reading pictures"))
    }
    /// Gets ready to read pictures, in the background: the first one ever may
    /// take a minute.
    fn prepare_reading(&self) {}
}

/// Picks windows that are not to be in a picture.
pub type LeaveOut = Arc<dyn Fn(&AppWindow) -> bool + Send + Sync>;

// ---------------------------------------------------------------- accessibility

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ElementId(pub u32);

impl fmt::Display for ElementId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "e{}", self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AppInfo {
    pub name: String,
    /// Bundle id (macOS) or AppUserModelID / executable path (Windows).
    pub id: String,
    pub pid: i32,
}

/// One app window on screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AppWindow {
    /// The system's number for the window, fixed while it is open; 0 if
    /// unknown.
    #[serde(default)]
    pub id: u64,
    pub app: AppInfo,
    pub title: Option<String>,
    /// Global logical points.
    pub frame: Rect,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Element {
    pub id: ElementId,
    /// Platform-neutral role, e.g. "button", "text_field", "link", "menu_item".
    pub role: String,
    /// The platform's own role string, kept for policy and diagnostics.
    pub native_role: String,
    pub label: String,
    /// Current value. Always `None` for secure fields.
    pub value: Option<String>,
    pub frame: Rect,
    pub enabled: bool,
    pub focused: bool,
    /// Password or other secure text entry. Never read, never typed into.
    pub secure: bool,
    pub actions: Vec<ElementAction>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ElementAction {
    Press,
    Focus,
    ShowMenu,
    Increment,
    Decrement,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ElementTree {
    pub app: AppInfo,
    pub window_title: Option<String>,
    /// URL of the focused web document, when the app is a browser.
    pub document_url: Option<String>,
    pub elements: Vec<Element>,
    /// True when the tree was cut off at the element budget.
    pub truncated: bool,
}

impl ElementTree {
    pub fn get(&self, id: ElementId) -> Option<&Element> {
        self.elements.iter().find(|e| e.id == id)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TreeScope {
    /// Maximum number of elements to return.
    pub max_elements: usize,
    /// Restrict to elements intersecting this region (global points).
    pub region: Option<Rect>,
}

/// What "this" and "here" refer to: the focused app and its selection.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FocusContext {
    pub app: Option<AppInfo>,
    pub window_title: Option<String>,
    pub document_url: Option<String>,
    pub selected_text: Option<String>,
    pub focused_role: Option<String>,
    pub focused_secure: bool,
}

/// Whether an element with this role is one to type in.
pub fn takes_text(role: &str) -> bool {
    matches!(role, "text_field" | "text_area" | "search_field" | "combo_box")
}

/// Something an app has put up that waits for an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dialog {
    pub app: AppInfo,
    pub text: String,
    pub buttons: Vec<String>,
}

/// The element that has the keyboard.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Keyboard {
    /// It is the element asked about, or a part of it.
    pub here: bool,
    /// Tells one holder of the keyboard from another.
    pub holder: u64,
    pub takes_text: bool,
    /// Its role and label.
    pub what: String,
    /// Something else is on top of the element asked about.
    pub covered: bool,
}

/// What is drawn at a point of the screen, in whichever app.
#[derive(Debug, Clone, PartialEq)]
pub struct Under {
    pub app: AppInfo,
    pub role: String,
    pub label: String,
    pub secure: bool,
    /// How much of the screen it takes up, if that is told.
    pub frame: Option<Rect>,
}

#[async_trait]
pub trait AccessibilityTree: Send + Sync {
    /// The frontmost window's visible, actionable elements.
    async fn snapshot(&self, scope: TreeScope) -> Result<ElementTree>;
    async fn perform(&self, element: ElementId, action: ElementAction) -> Result<()>;
    /// Replaces `find` in the text of an element, which must have it exactly
    /// once, and leaves everything else as it is.
    async fn replace_text(&self, _element: ElementId, _find: &str, _replace: &str) -> Result<()> {
        Err(PlatformError::Unsupported("replacing text"))
    }
    async fn focus_context(&self) -> Result<FocusContext>;
    /// The dialogs open on the screen, in any app, not only the one in front.
    async fn dialogs(&self) -> Result<Vec<Dialog>> {
        Ok(Vec::new())
    }
    /// Presses a button of an open dialog, which need not be in front.
    async fn answer(&self, _dialog: &Dialog, _button: &str) -> Result<()> {
        Err(PlatformError::Unsupported("answering dialogs"))
    }
    /// Where typed keys go now, seen from `element` if one is given. `None`
    /// when this platform or the app does not tell.
    async fn keyboard(&self, _element: Option<ElementId>) -> Result<Option<Keyboard>> {
        Ok(None)
    }
    /// What a click at this point would land on. `None` if nothing tells.
    async fn under(&self, _at: Point) -> Result<Option<Under>> {
        Ok(None)
    }
}

// ---------------------------------------------------------------- input

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PointerOp {
    Move(Point),
    Click { at: Point, button: MouseButton, count: u8 },
    Drag { from: Point, to: Point },
    Scroll { at: Point, dx: f64, dy: f64 },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum KeyOp {
    /// Literal text, typed as Unicode.
    Text(String),
    /// A chord such as `["cmd", "shift", "t"]`.
    Chord(Vec<String>),
}

#[async_trait]
pub trait InputSynth: Send + Sync {
    async fn pointer(&self, op: PointerOp) -> Result<()>;
    async fn keys(&self, op: KeyOp) -> Result<()>;
    fn pointer_position(&self) -> Result<Point>;
    /// Releases every key and button this process may be holding.
    fn release_all(&self);
}

// ---------------------------------------------------------------- apps

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstalledApp {
    pub name: String,
    /// Bundle id on macOS.
    pub id: String,
}

#[async_trait]
pub trait Apps: Send + Sync {
    fn frontmost(&self) -> Result<AppInfo>;
    /// The app whose window is topmost at a global point, if known. The
    /// screen shows every app's windows, so a click lands on whichever is
    /// there, not necessarily the frontmost app.
    fn app_at(&self, _p: Point) -> Result<Option<AppInfo>> {
        Ok(None)
    }
    /// The apps' windows on screen, front to back, not counting this
    /// process's own.
    fn windows(&self) -> Result<Vec<AppWindow>> {
        Ok(Vec::new())
    }
    /// What is over the windows and belongs to none of them, topmost first:
    /// panels of the system and of apps in the background. Not the menu bar.
    fn overlays(&self) -> Result<Vec<AppWindow>> {
        Ok(Vec::new())
    }
    /// Brings one running app (by process) to the front.
    fn activate(&self, _pid: i32) -> Result<()> {
        Err(PlatformError::Unsupported("switching apps"))
    }
    /// Brings one window and its app to the front.
    fn raise(&self, w: &AppWindow) -> Result<()> {
        self.activate(w.app.pid)
    }
    /// The name and id of an installed app, by either, if there is one.
    fn installed(&self, _name_or_id: &str) -> Option<InstalledApp> {
        None
    }
    /// Opens an application by name or a URL.
    async fn open(&self, target: &str) -> Result<()>;
    /// Opens a web address in this running browser. By default the system
    /// picks the browser.
    async fn open_in(&self, url: &str, _browser: &AppInfo) -> Result<()> {
        self.open(url).await
    }
}

// ---------------------------------------------------------------- permissions

pub trait Permissions: Send + Sync {
    fn status(&self) -> Vec<(Permission, Grant)>;
    /// Shows the native prompt, or opens the exact settings page.
    fn request(&self, p: Permission) -> Result<()>;
    /// Which process the OS attributes grants to (an app bundle, or the
    /// terminal the binary was started from).
    fn identity(&self) -> String;
}

// ---------------------------------------------------------------- presence

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Approval {
    Approved,
    Denied,
    Unavailable,
}

#[async_trait]
pub trait UserPresence: Send + Sync {
    /// Asks the person at the machine to approve (Touch ID, Face ID, Windows
    /// Hello, or the account password). A voice is never enough.
    async fn confirm(&self, reason: &str) -> Result<Approval>;
}

// ---------------------------------------------------------------- kill switch

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UserInputActivity {
    Pointer,
    Keyboard,
}

pub trait KillSwitchTap: Send + Sync {
    /// Installs the tap on its own OS thread. `on_kill` runs on that thread
    /// even if the async runtime is blocked.
    fn install(&self, on_kill: Box<dyn Fn() + Send + Sync>) -> Result<()>;
    /// Physical (not synthesised) user input, for takeover detection. An
    /// error means takeover cannot be detected (for example, a missing grant).
    fn user_input(&self) -> Result<BoxStream<'static, UserInputActivity>>;
}

// ---------------------------------------------------------------- secrets

// ---------------------------------------------------------------- app actions

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppAction {
    pub id: String,
    pub name: String,
    pub description: String,
    /// JSON Schema of the action's arguments, when it has one; the model
    /// then calls it as a tool of its own.
    #[serde(default)]
    pub input_schema: Option<serde_json::Value>,
    /// The app it works on (bundle id on macOS), when it works on one. While
    /// that app is in front the assistant acts through its actions and uses
    /// the screen to check them.
    #[serde(default)]
    pub app: Option<String>,
}

#[async_trait]
pub trait AppActions: Send + Sync {
    async fn list(&self) -> Result<Vec<AppAction>>;
    async fn run(&self, id: &str, input: Option<String>) -> Result<String>;
    /// Whether running `id` is guaranteed to change nothing (a fixed,
    /// reviewed read). Only such actions skip the safety countdown.
    fn read_only(&self, _id: &str) -> bool {
        false
    }
    /// Whether `id` always waits for the safety countdown: its effect is not
    /// described (a Shortcut can do anything) or its provider declares it
    /// destructive. Otherwise the safety reviewer judges it by its description.
    fn hold(&self, _id: &str) -> bool {
        true
    }
    /// Whether what `id` is given stays on this computer: its provider is
    /// trusted and declares it reaches nothing beyond the app it works on
    /// (an edit to an open document, not a message, upload or web request).
    fn stays_local(&self, _id: &str) -> bool {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pixel_and_point_conversions_are_inverse_on_a_scaled_offset_display() {
        let f = Frame {
            encoded: Arc::from(Vec::new()),
            mime: "image/png",
            width: 1512,
            height: 982,
            origin: Point { x: -1512.0, y: 120.0 },
            scale: 1.0,
        };
        assert_eq!(f.to_global(100.0, 50.0), Point { x: -1412.0, y: 170.0 });
        let g = Frame { scale: 2.0, ..f };
        let p = g.to_global(100.0, 50.0);
        assert_eq!(p, Point { x: -1462.0, y: 145.0 });
        assert_eq!(g.to_pixel(p), (100.0, 50.0));
    }
}
