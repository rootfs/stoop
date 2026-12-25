//! Single-frame display capture through ScreenCaptureKit. Pixels stay in
//! memory: the captured image is rendered into a buffer, PNG-encoded into a
//! `Vec`, and handed back. Nothing is written to disk.
#![allow(unsafe_code)]

use std::sync::mpsc;
use std::time::Duration;

use async_trait::async_trait;
use block2::RcBlock;
use objc2::AnyThread;
use objc2::rc::Retained;
use objc2_core_graphics::{
    CGDisplayBounds, CGDisplayCopyDisplayMode, CGDisplayMode, CGImage, CGMainDisplayID,
    CGPreflightScreenCaptureAccess,
};
use objc2_core_foundation::{CGPoint, CGRect, CGSize};
use objc2_foundation::{NSArray, NSError};
use objc2_screen_capture_kit::{
    SCContentFilter, SCRunningApplication, SCScreenshotManager, SCShareableContent,
    SCStreamConfiguration, SCWindow,
};
use stoop_platform::{
    AppInfo, AppWindow, CaptureTarget, Display, Frame, LeaveOut, Permission, PlatformError, Point, Rect, Result, ScreenCapture,
};

use crate::ffi;
use crate::geometry::{output_size, pixels_per_point, resolve_target};
use stoop_platform::util::{recv_until, run_blocking};

const CAPTURE_TIMEOUT: Duration = Duration::from_secs(10);
/// `SCStreamErrorUserDeclined`.
const SC_ERROR_USER_DECLINED: isize = -3801;

#[derive(Debug, Default)]
pub struct MacScreen;

pub(crate) fn list_displays() -> Vec<Display> {
    let main = CGMainDisplayID();
    ffi::active_display_ids()
        .into_iter()
        .map(|id| {
            let b = CGDisplayBounds(id);
            let scale = CGDisplayCopyDisplayMode(id)
                .map(|m| {
                    let points = CGDisplayMode::width(Some(&m));
                    let pixels = CGDisplayMode::pixel_width(Some(&m));
                    if points > 0 {
                        pixels as f64 / points as f64
                    } else {
                        1.0
                    }
                })
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(1.0);
            Display {
                id,
                frame: Rect {
                    x: b.origin.x,
                    y: b.origin.y,
                    w: b.size.width,
                    h: b.size.height,
                },
                scale,
                main: id == main,
            }
        })
        .collect()
}

#[async_trait]
impl ScreenCapture for MacScreen {
    async fn displays(&self) -> Result<Vec<Display>> {
        run_blocking("screen", || Ok(list_displays())).await
    }

    async fn capture(&self, target: CaptureTarget, max_side: u32) -> Result<Frame> {
        run_blocking("screen", move || capture_blocking(target, max_side, Whose::Any)).await
    }

    async fn capture_apps(&self, target: CaptureTarget, max_side: u32, pids: &[i32]) -> Result<Frame> {
        let pids = pids.to_vec();
        run_blocking("screen", move || capture_blocking(target, max_side, Whose::Only(pids))).await
    }

    async fn capture_except(&self, target: CaptureTarget, max_side: u32, leave_out: LeaveOut) -> Result<Frame> {
        run_blocking("screen", move || capture_blocking(target, max_side, Whose::Except(leave_out))).await
    }

    async fn capture_part(&self, part: Rect, leave_out: LeaveOut) -> Result<Frame> {
        run_blocking("screen", move || capture_part_blocking(part, leave_out)).await
    }

    async fn read_text(&self, frame: &Frame) -> Result<Vec<(String, Rect)>> {
        let frame = frame.clone();
        run_blocking("reading", move || crate::reading::lines(&frame)).await
    }

    fn prepare_reading(&self) {
        crate::reading::prepare();
    }
}

/// Whose windows are in a picture. This process's own never are.
enum Whose {
    Any,
    Only(Vec<i32>),
    Except(LeaveOut),
}

fn permitted() -> Result<()> {
    if CGPreflightScreenCaptureAccess() { Ok(()) } else { Err(PlatformError::PermissionMissing(Permission::ScreenRecording)) }
}

fn capture_part_blocking(part: Rect, leave_out: LeaveOut) -> Result<Frame> {
    permitted()?;
    let displays = list_displays();
    let display = displays.iter().find(|d| d.frame.contains(part.center())).ok_or_else(|| PlatformError::Refused("that is not on a display".into()))?;
    // Whole points, or the picture would be scaled a little.
    let (x, y) = (part.x.floor(), part.y.floor());
    let whole = Rect { x, y, w: (part.x + part.w).ceil() - x, h: (part.y + part.h).ceil() - y };
    let part = whole.intersection(&display.frame).ok_or_else(|| PlatformError::Refused("that is not on a display".into()))?;
    let (w, h) = output_size(part.w, part.h, display.scale, 0);
    let from = Rect { x: part.x - display.frame.x, y: part.y - display.frame.y, ..part };
    let rgba = capture_display_rgba(display.id, w, h, Whose::Except(leave_out), Some(from))?;
    Ok(Frame {
        encoded: encode_png(&rgba, w, h)?.into(),
        mime: "image/png",
        width: w,
        height: h,
        origin: Point { x: part.x, y: part.y },
        scale: pixels_per_point(w, part.w),
    })
}

fn capture_blocking(target: CaptureTarget, max_side: u32, whose: Whose) -> Result<Frame> {
    permitted()?;
    let displays = list_displays();
    let pointer = crate::input::pointer_location();
    let front_window = match target {
        CaptureTarget::FrontmostDisplay => crate::apps::frontmost().ok().and_then(|(_, r)| r),
        _ => None,
    };
    let display = resolve_target(&displays, target, pointer, front_window)
        .ok_or_else(|| PlatformError::Refused(format!("no such display: {target:?}")))?;
    let (w, h) = output_size(display.frame.w, display.frame.h, display.scale, max_side);
    let rgba = capture_display_rgba(display.id, w, h, whose, None)?;
    let encoded = encode_png(&rgba, w, h)?;
    drop(rgba);
    Ok(Frame {
        encoded: encoded.into(),
        mime: "image/png",
        width: w,
        height: h,
        origin: Point {
            x: display.frame.x,
            y: display.frame.y,
        },
        scale: pixels_per_point(w, display.frame.w),
    })
}

fn sck_error(err: *mut NSError, what: &str) -> PlatformError {
    match ffi::nserror_code(err) {
        Some(SC_ERROR_USER_DECLINED) => {
            PlatformError::PermissionMissing(Permission::ScreenRecording)
        }
        _ => PlatformError::Os(format!(
            "{what}: {}",
            ffi::nserror_message(err).unwrap_or_else(|| "unknown error".into())
        )),
    }
}

/// Captures display `display_id` at `w × h` pixels as tightly packed RGBA,
/// with the windows of `whose`: all of it, or the `part` given in its own points.
fn capture_display_rgba(display_id: u32, w: u32, h: u32, whose: Whose, part: Option<Rect>) -> Result<Vec<u8>> {
    let (tx, rx) = mpsc::sync_channel::<Result<Vec<u8>>>(1);
    let own_pid = std::process::id() as i32;

    let on_content = RcBlock::new(move |content: *mut SCShareableContent, err: *mut NSError| {
        let tx_image = tx.clone();
        let started = (|| -> Result<()> {
            // SAFETY: ScreenCaptureKit passes either null (with an error) or
            // a valid SCShareableContent for the duration of this callback.
            let content = unsafe { content.as_ref() }
                .ok_or_else(|| sck_error(err, "listing shareable content"))?;
            // SAFETY: Property getters on a valid SCShareableContent.
            let display = unsafe { content.displays() }
                .iter()
                // SAFETY: Property getter on a valid SCDisplay.
                .find(|d| unsafe { d.displayID() } == display_id)
                .ok_or_else(|| PlatformError::Os("display is not shareable".into()))?;
            let apps_of = |wanted: &dyn Fn(i32) -> bool| {
                // SAFETY: Property getters on valid SCRunningApplications.
                let apps: Vec<Retained<SCRunningApplication>> =
                    unsafe { content.applications().iter().filter(|a| wanted(a.processID())).collect() };
                NSArray::from_retained_slice(&apps)
            };
            let new = SCContentFilter::alloc();
            // SAFETY: Designated initializers called on a fresh allocation
            // with valid display/application/window arrays.
            let filter = unsafe {
                match &whose {
                    Whose::Any => {
                        let own = apps_of(&|p| p == own_pid);
                        SCContentFilter::initWithDisplay_excludingApplications_exceptingWindows(new, &display, &own, &NSArray::new())
                    }
                    Whose::Only(pids) => {
                        let these = apps_of(&|p| pids.contains(&p) && p != own_pid);
                        SCContentFilter::initWithDisplay_includingApplications_exceptingWindows(new, &display, &these, &NSArray::new())
                    }
                    Whose::Except(leave_out) => {
                        let out: Vec<Retained<SCWindow>> =
                            content.windows().iter().filter(|w| told(w).is_some_and(|w| w.app.pid == own_pid || leave_out(&w))).collect();
                        SCContentFilter::initWithDisplay_excludingWindows(new, &display, &NSArray::from_retained_slice(&out))
                    }
                }
            };
            // SAFETY: Plain property setters on a fresh configuration object;
            // dimensions are clamped to non-zero values by `output_size`.
            let config = unsafe {
                let c = SCStreamConfiguration::new();
                c.setWidth(w as usize);
                c.setHeight(h as usize);
                c.setShowsCursor(true);
                c.setCapturesAudio(false);
                if let Some(p) = part {
                    c.setSourceRect(CGRect { origin: CGPoint { x: p.x, y: p.y }, size: CGSize { width: p.w, height: p.h } });
                }
                c
            };
            let on_image = RcBlock::new(move |image: *mut CGImage, err: *mut NSError| {
                // SAFETY: ScreenCaptureKit passes either null (with an error)
                // or a CGImage valid for the duration of this callback.
                let result = match unsafe { image.as_ref() } {
                    Some(img) => ffi::render_rgba(img, w as usize, h as usize)
                        .ok_or_else(|| PlatformError::Os("could not read captured pixels".into())),
                    None => Err(sck_error(err, "capturing the display")),
                };
                let _ = tx_image.try_send(result);
            });
            // SAFETY: `filter`, `config` and `on_image` are valid; the block
            // is retained by ScreenCaptureKit until it has been called.
            unsafe {
                SCScreenshotManager::captureImageWithFilter_configuration_completionHandler(
                    &filter,
                    &config,
                    Some(&on_image),
                );
            }
            Ok(())
        })();
        if let Err(e) = started {
            let _ = tx.try_send(Err(e));
        }
    });
    // SAFETY: `on_content` is a valid block retained by ScreenCaptureKit
    // until it has been called.
    unsafe { SCShareableContent::getShareableContentWithCompletionHandler(&on_content) };
    recv_until(&rx, CAPTURE_TIMEOUT, "screen capture")?
}

/// A window as the rest of the program knows it. None for the parts of the
/// system that belong to no app, such as the wallpaper.
fn told(w: &SCWindow) -> Option<AppWindow> {
    // SAFETY: Property getters on a valid SCWindow and its owner.
    unsafe {
        let owner = w.owningApplication()?;
        let app = AppInfo { name: owner.applicationName().to_string(), id: owner.bundleIdentifier().to_string(), pid: owner.processID() };
        let f = w.frame();
        Some(AppWindow {
            id: u64::from(w.windowID()),
            app,
            title: w.title().map(|t| t.to_string()),
            frame: Rect { x: f.origin.x, y: f.origin.y, w: f.size.width, h: f.size.height },
        })
    }
}

/// Encodes opaque RGBA pixels as an RGB PNG in memory.
pub(crate) fn encode_png(rgba: &[u8], w: u32, h: u32) -> Result<Vec<u8>> {
    let expected = (w as usize) * (h as usize) * 4;
    if rgba.len() != expected {
        return Err(PlatformError::Os("pixel buffer size mismatch".into()));
    }
    let rgb: Vec<u8> = rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[1], p[2]])
        .collect();
    let mut out = Vec::with_capacity(rgb.len() / 4);
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    enc.set_compression(png::Compression::Fast);
    enc.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    let png_err = |e: png::EncodingError| PlatformError::Os(format!("PNG encoding failed: {e}"));
    let mut writer = enc.write_header().map_err(png_err)?;
    writer.write_image_data(&rgb).map_err(png_err)?;
    writer.finish().map_err(png_err)?;
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn encodes_png_in_memory() {
        let rgba: Vec<u8> = (0..4 * 3 * 2).map(|i| i as u8).collect();
        let png = encode_png(&rgba, 3, 2).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(encode_png(&rgba, 4, 2).is_err());
    }

    #[test]
    fn displays_have_a_sane_scale_and_one_is_the_main_one() {
        let displays = list_displays();
        // None is awake while the lid is closed.
        if displays.is_empty() {
            return;
        }
        assert_eq!(displays.iter().filter(|d| d.main).count(), 1);
        assert!(displays.iter().all(|d| d.scale >= 1.0 && d.frame.w > 0.0));
    }
}
