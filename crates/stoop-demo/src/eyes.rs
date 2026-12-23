//! The reviewer's eyes: screenshots of the windows the assistant works in,
//! with their on-screen text. Read-only: nothing here changes a window or a
//! document.

use std::time::Duration;

use async_trait::async_trait;

use crate::DemoError;
use crate::reviewer::Screenshot;

#[async_trait]
pub trait Eyes: Send + Sync {
    /// Screenshots of every watched window that is open, stamped `at`.
    async fn look(&self, at: Duration) -> Result<Vec<Screenshot>, DemoError>;
}

/// A window to watch, found by its app and (optionally) title.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowTarget {
    /// Name shown to the reviewer and in logs, e.g. "Chrome (source)".
    pub label: String,
    pub bundle_id: String,
    /// Case-insensitive substring the title must contain.
    pub title_contains: Option<String>,
    /// Pin to one window (e.g. the Chrome Guest window found by
    /// [`crate::privacy::ensure_chrome_guest`]), so another window of the
    /// same app is never looked at.
    pub window_id: Option<u32>,
}

impl WindowTarget {
    pub fn new(label: &str, bundle_id: &str) -> Self {
        Self { label: label.into(), bundle_id: bundle_id.into(), title_contains: None, window_id: None }
    }

    #[must_use]
    pub fn pinned(mut self, window_id: u32) -> Self {
        self.window_id = Some(window_id);
        self
    }

    pub fn chrome() -> Self {
        Self::new("Chrome", CHROME)
    }

    pub fn keynote() -> Self {
        Self::new("Keynote", KEYNOTE)
    }

    #[cfg(target_os = "macos")]
    pub(crate) fn matches(&self, w: &crate::sck::WindowInfo) -> bool {
        w.bundle_id == self.bundle_id
            && self.window_id.is_none_or(|id| id == w.id)
            && self.title_contains.as_ref().is_none_or(|t| w.title.to_lowercase().contains(&t.to_lowercase()))
    }
}

pub const CHROME: &str = "com.google.Chrome";
pub const KEYNOTE: &str = "com.apple.iWork.Keynote";

/// JPEG for the model; the longer side is at most this many pixels.
pub const MODEL_SIDE: u32 = 1280;

pub(crate) fn jpeg(width: u32, height: u32, rgba: Vec<u8>, quality: u8) -> Result<Vec<u8>, DemoError> {
    let img = image::RgbaImage::from_raw(width, height, rgba).ok_or_else(|| DemoError::Capture("bad pixel buffer".into()))?;
    let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
    let mut out = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality)
        .encode_image(&rgb)
        .map_err(|e| DemoError::Capture(format!("jpeg: {e}")))?;
    Ok(out)
}

/// One window, captured on its own: what it shows and its text.
#[cfg(target_os = "macos")]
#[derive(Debug, Clone)]
pub struct WindowSnap {
    pub window: crate::sck::WindowInfo,
    pub jpeg: Vec<u8>,
    pub lines: Vec<String>,
}

/// Finds and captures `target` (front-most match). `None` if not open.
#[cfg(target_os = "macos")]
pub fn snap(target: &WindowTarget, max_side: u32) -> Result<Option<WindowSnap>, DemoError> {
    let windows = crate::sck::list_windows()?;
    let Some(w) = windows.into_iter().find(|w| target.matches(w)) else { return Ok(None) };
    let px = crate::sck::capture_window(w.id, max_side)?;
    let jpeg = jpeg(px.width, px.height, px.data, 82)?;
    let lines = crate::ocr::recognize(&jpeg)?;
    Ok(Some(WindowSnap { window: w, jpeg, lines }))
}

/// Text of every slide of the front Keynote document, read with a
/// read-only AppleScript query (never opens Keynote, never edits).
pub async fn keynote_outline() -> Option<String> {
    const SCRIPT: &str = r#"
if application "Keynote" is not running then return ""
tell application "Keynote"
  if (count of documents) is 0 then return ""
  set out to ""
  tell front document
    repeat with s in slides
      set out to out & "Slide " & (slide number of s) & ":"
      repeat with t in text items of s
        try
          set out to out & " | " & (object text of t)
        end try
      end repeat
      set out to out & linefeed
    end repeat
  end tell
  return out
end tell"#;
    let out = tokio::time::timeout(
        Duration::from_secs(5),
        tokio::process::Command::new("/usr/bin/osascript").arg("-e").arg(SCRIPT).kill_on_drop(true).output(),
    )
    .await
    .ok()?
    .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    (out.status.success() && !text.is_empty()).then_some(text)
}

/// Watches windows through ScreenCaptureKit and Vision OCR. Must run inside
/// Stoop.app, which holds the Screen Recording grant.
#[cfg(target_os = "macos")]
#[derive(Debug, Clone)]
pub struct WindowEyes {
    pub targets: Vec<WindowTarget>,
    /// Adds the deck's slide text (read-only query) to Keynote screenshots.
    pub keynote_text: bool,
    pub max_side: u32,
}

#[cfg(target_os = "macos")]
impl WindowEyes {
    pub fn demo() -> Self {
        Self { targets: vec![WindowTarget::chrome(), WindowTarget::keynote()], keynote_text: true, max_side: MODEL_SIDE }
    }
}

#[cfg(target_os = "macos")]
#[async_trait]
impl Eyes for WindowEyes {
    async fn look(&self, at: Duration) -> Result<Vec<Screenshot>, DemoError> {
        let mut out = Vec::new();
        for t in &self.targets {
            let (target, side) = (t.clone(), self.max_side);
            let snap = tokio::task::spawn_blocking(move || snap(&target, side))
                .await
                .map_err(|e| DemoError::Capture(format!("capture task: {e}")))??;
            let Some(snap) = snap else { continue };
            let mut text = snap.lines.join("\n");
            if self.keynote_text && t.bundle_id == KEYNOTE
                && let Some(outline) = keynote_outline().await
            {
                text.push_str("\n--- slide text (Keynote) ---\n");
                text.push_str(&outline);
            }
            out.push(Screenshot {
                at,
                window: t.label.clone(),
                image: snap.jpeg.into(),
                mime: "image/jpeg".into(),
                text: Some(text),
            });
        }
        Ok(out)
    }
}
