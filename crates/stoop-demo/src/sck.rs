//! ScreenCaptureKit for the demo rig: listing windows, single-window
//! screenshots, and a continuous stream of *only* chosen windows (everything
//! else on the display — desktop, menu bar, Dock, other apps — is left out
//! by the content filter, and the frame is cropped to the windows' area).
//!
//! Uses `objc2-screen-capture-kit` (already used by stoop-macos): the
//! `screencapturekit` crate's Metal bridge does not build with the selected
//! macOS 15.4 SDK.
#![allow(unsafe_code)]

use std::sync::mpsc;
use std::time::Duration;

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{AnyThread, DefinedClass, define_class, msg_send};
use objc2_core_foundation::{CFRetained, CGPoint, CGRect, CGSize};
use objc2_core_graphics::{
    CGBitmapContextCreate, CGColorSpace, CGContext, CGImage, CGImageAlphaInfo, CGImageByteOrderInfo,
    CGPreflightScreenCaptureAccess, kCGColorSpaceSRGB,
};
use objc2_core_media::{CMSampleBuffer, CMTime, CMTimeFlags};
use objc2_core_video::{
    CVPixelBufferGetBaseAddress, CVPixelBufferGetBytesPerRow, CVPixelBufferGetHeight, CVPixelBufferGetWidth,
    CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags, CVPixelBufferUnlockBaseAddress, kCVPixelFormatType_32BGRA,
};
use objc2_foundation::{NSArray, NSError, NSObject, NSObjectProtocol};
use objc2_screen_capture_kit::{
    SCContentFilter, SCDisplay, SCScreenshotManager, SCShareableContent, SCStream, SCStreamConfiguration,
    SCStreamOutput, SCStreamOutputType, SCWindow,
};
use stoop_platform::Rect;

use crate::DemoError;

const TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Debug, Clone, PartialEq)]
pub struct WindowInfo {
    pub id: u32,
    pub app: String,
    pub bundle_id: String,
    pub pid: i32,
    pub title: String,
    /// Global points, top-left origin.
    pub frame: Rect,
    pub layer: isize,
    pub on_screen: bool,
}

/// Tightly packed 8-bit pixels.
#[derive(Clone)]
pub struct Pixels {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

impl std::fmt::Debug for Pixels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pixels({}x{})", self.width, self.height)
    }
}

fn os(what: &str, err: *mut NSError) -> DemoError {
    // SAFETY: ScreenCaptureKit passes null or a valid NSError.
    let msg = unsafe { err.as_ref() }.map(|e| e.localizedDescription().to_string()).unwrap_or_else(|| "unknown error".into());
    DemoError::Capture(format!("{what}: {msg}"))
}

fn rect(r: CGRect) -> Rect {
    Rect { x: r.origin.x, y: r.origin.y, w: r.size.width, h: r.size.height }
}

fn require_permission() -> Result<(), DemoError> {
    if CGPreflightScreenCaptureAccess() {
        Ok(())
    } else {
        Err(DemoError::Capture("Screen Recording permission is not granted".into()))
    }
}

/// Runs `f` with the current shareable content on ScreenCaptureKit's
/// callback thread and returns its result.
fn with_content<T: Send + 'static>(
    f: impl Fn(&SCShareableContent) -> Result<T, DemoError> + 'static,
) -> Result<T, DemoError> {
    require_permission()?;
    let (tx, rx) = mpsc::sync_channel::<Result<T, DemoError>>(1);
    let block = RcBlock::new(move |content: *mut SCShareableContent, err: *mut NSError| {
        // SAFETY: valid for the duration of the callback, or null with an error.
        let r = match unsafe { content.as_ref() } {
            Some(c) => f(c),
            None => Err(os("listing windows", err)),
        };
        let _ = tx.try_send(r);
    });
    // SAFETY: the block is retained by ScreenCaptureKit until called.
    unsafe {
        SCShareableContent::getShareableContentExcludingDesktopWindows_onScreenWindowsOnly_completionHandler(
            true, true, &block,
        );
    }
    rx.recv_timeout(TIMEOUT).map_err(|_| DemoError::Capture("ScreenCaptureKit did not answer".into()))?
}

fn info(w: &SCWindow) -> WindowInfo {
    // SAFETY: property getters on a valid SCWindow / SCRunningApplication.
    unsafe {
        let app = w.owningApplication();
        WindowInfo {
            id: w.windowID(),
            app: app.as_ref().map(|a| a.applicationName().to_string()).unwrap_or_default(),
            bundle_id: app.as_ref().map(|a| a.bundleIdentifier().to_string()).unwrap_or_default(),
            pid: app.as_ref().map_or(0, |a| a.processID()),
            title: w.title().map(|t| t.to_string()).unwrap_or_default(),
            frame: rect(w.frame()),
            layer: w.windowLayer(),
            on_screen: w.isOnScreen(),
        }
    }
}

/// Normal-layer, on-screen windows, front to back.
pub fn list_windows() -> Result<Vec<WindowInfo>, DemoError> {
    with_content(|c| {
        // SAFETY: property getter on valid content.
        let windows = unsafe { c.windows() };
        Ok(windows.iter().map(|w| info(&w)).filter(|w| w.layer == 0 && w.frame.w > 1.0 && w.frame.h > 1.0).collect())
    })
}

fn find_window(c: &SCShareableContent, id: u32) -> Result<Retained<SCWindow>, DemoError> {
    // SAFETY: property getters on valid content and windows.
    unsafe { c.windows() }
        .iter()
        .find(|w| unsafe { w.windowID() } == id)
        .ok_or_else(|| DemoError::Capture(format!("window {id} is not shareable (closed or off screen?)")))
}

/// Renders a CGImage into RGBA pixels at `w`×`h`.
fn render_rgba(image: &CGImage, w: usize, h: usize) -> Option<Vec<u8>> {
    let bpr = w.checked_mul(4)?;
    let mut buf = vec![0u8; bpr.checked_mul(h)?];
    // SAFETY: framework constant.
    let space = CGColorSpace::with_name(Some(unsafe { kCGColorSpaceSRGB }))?;
    let info = CGImageAlphaInfo::PremultipliedLast.0 | CGImageByteOrderInfo::Order32Big.0;
    // SAFETY: `buf` holds `bpr * h` bytes and outlives `ctx`, dropped below.
    let ctx: CFRetained<CGContext> = unsafe {
        CGBitmapContextCreate(buf.as_mut_ptr().cast(), w, h, 8, bpr, Some(&space), info)
    }?;
    CGContext::draw_image(Some(&ctx), CGRect::new(CGPoint::new(0.0, 0.0), CGSize::new(w as f64, h as f64)), Some(image));
    drop(ctx);
    Some(buf)
}

/// One window on its own (desktop-independent: nothing else shows), RGBA,
/// longer side at most `max_side` pixels.
pub fn capture_window(id: u32, max_side: u32) -> Result<Pixels, DemoError> {
    let (tx, rx) = mpsc::sync_channel::<Result<Pixels, DemoError>>(1);
    with_content(move |c| {
        let window = find_window(c, id)?;
        // SAFETY: designated initializer on a fresh allocation.
        let filter = unsafe { SCContentFilter::initWithDesktopIndependentWindow(SCContentFilter::alloc(), &window) };
        // SAFETY: getters on a valid filter.
        let (scale, content) = unsafe {
            let i = SCShareableContent::infoForFilter(&filter);
            (f64::from(i.pointPixelScale()), i.contentRect())
        };
        let (w, h) = fit(content.size.width * scale, content.size.height * scale, max_side);
        // SAFETY: setters on a fresh configuration.
        let config = unsafe {
            let c = SCStreamConfiguration::new();
            c.setWidth(w as usize);
            c.setHeight(h as usize);
            c.setShowsCursor(false);
            c.setIgnoreShadowsSingleWindow(true);
            c
        };
        let tx = tx.clone();
        let done = RcBlock::new(move |image: *mut CGImage, err: *mut NSError| {
            // SAFETY: valid for the duration of the callback, or null.
            let r = match unsafe { image.as_ref() } {
                Some(img) => render_rgba(img, w as usize, h as usize)
                    .map(|data| Pixels { width: w, height: h, data })
                    .ok_or_else(|| DemoError::Capture("could not read window pixels".into())),
                None => Err(os("capturing window", err)),
            };
            let _ = tx.try_send(r);
        });
        // SAFETY: arguments valid; the block is retained until called.
        unsafe { SCScreenshotManager::captureImageWithFilter_configuration_completionHandler(&filter, &config, Some(&done)) };
        Ok(())
    })?;
    rx.recv_timeout(TIMEOUT).map_err(|_| DemoError::Capture("window capture timed out".into()))?
}

/// Even pixel size with the longer side at most `max_side`.
pub(crate) fn fit(w: f64, h: f64, max_side: u32) -> (u32, u32) {
    let s = (f64::from(max_side) / w.max(h)).min(1.0);
    let even = |v: f64| ((v * s / 2.0).round() as u32 * 2).max(2);
    (even(w), even(h))
}

/// Bounding box of `frames`.
pub fn union(frames: &[Rect]) -> Option<Rect> {
    let x0 = frames.iter().map(|r| r.x).reduce(f64::min)?;
    let y0 = frames.iter().map(|r| r.y).reduce(f64::min)?;
    let x1 = frames.iter().map(|r| r.x + r.w).reduce(f64::max)?;
    let y1 = frames.iter().map(|r| r.y + r.h).reduce(f64::max)?;
    Some(Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 })
}

/// BGRA frame from the window stream.
pub type VideoFrame = Pixels;

struct OutputIvars {
    tx: mpsc::SyncSender<VideoFrame>,
}

define_class!(
    // SAFETY: NSObject has no subclassing requirements; no Drop impl.
    #[unsafe(super(NSObject))]
    #[name = "StoopDemoWindowStreamOutput"]
    #[ivars = OutputIvars]
    struct StreamOutput;

    unsafe impl NSObjectProtocol for StreamOutput {}

    unsafe impl SCStreamOutput for StreamOutput {
        #[unsafe(method(stream:didOutputSampleBuffer:ofType:))]
        fn did_output(&self, _stream: &SCStream, sample: &CMSampleBuffer, kind: SCStreamOutputType) {
            if kind != SCStreamOutputType::Screen {
                return;
            }
            if let Some(frame) = copy_frame(sample) {
                // A full channel means the writer is behind; dropping a frame
                // only repeats the previous one in the constant-rate output.
                let _ = self.ivars().tx.try_send(frame);
            }
        }
    }
);

fn copy_frame(sample: &CMSampleBuffer) -> Option<VideoFrame> {
    // SAFETY: valid sample buffer for the duration of the callback.
    let buf = unsafe { sample.image_buffer() }?;
    let ro = CVPixelBufferLockFlags::ReadOnly;
    // SAFETY: valid pixel buffer; unlocked below on every path.
    if unsafe { CVPixelBufferLockBaseAddress(&buf, ro) } != 0 {
        return None;
    }
    let (w, h, bpr) = (CVPixelBufferGetWidth(&buf), CVPixelBufferGetHeight(&buf), CVPixelBufferGetBytesPerRow(&buf));
    let base = CVPixelBufferGetBaseAddress(&buf).cast::<u8>().cast_const();
    let mut data = Vec::new();
    if !base.is_null() && bpr >= w * 4 {
        data.reserve_exact(w * h * 4);
        for y in 0..h {
            // SAFETY: the locked buffer holds `h` rows of `bpr` bytes.
            let row = unsafe { std::slice::from_raw_parts(base.add(y * bpr), w * 4) };
            data.extend_from_slice(row);
        }
    }
    // SAFETY: matches the lock above.
    unsafe { CVPixelBufferUnlockBaseAddress(&buf, ro) };
    (!data.is_empty()).then_some(Pixels { width: w as u32, height: h as u32, data })
}

/// Geometry of a window stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StreamGeometry {
    /// Captured area, global points.
    pub region: Rect,
    pub width: u32,
    pub height: u32,
}

/// A running capture of only the chosen windows. Frames arrive on the
/// receiver returned by [`WindowStream::start`]; dropping the stream stops
/// it.
pub struct WindowStream {
    stop: Option<mpsc::Sender<Command>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub geometry: StreamGeometry,
}

impl std::fmt::Debug for WindowStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowStream").field("geometry", &self.geometry).finish()
    }
}

struct Started {
    stream: Retained<SCStream>,
    _output: Retained<StreamOutput>,
    geometry: StreamGeometry,
    display_id: u32,
}

enum Command {
    Windows(Vec<u32>, mpsc::SyncSender<Result<(), DemoError>>),
    Stop,
}

/// A filter showing only `ids` (those that still exist) on display
/// `display_id`.
fn window_filter(display_id: u32, ids: &[u32]) -> Result<Retained<SCContentFilter>, DemoError> {
    let ids = ids.to_vec();
    let (otx, orx) = mpsc::sync_channel::<Retained<SCContentFilter>>(1);
    with_content(move |c| {
        let windows: Vec<Retained<SCWindow>> = ids.iter().filter_map(|id| find_window(c, *id).ok()).collect();
        if windows.is_empty() {
            return Err(DemoError::Capture("none of the windows exist".into()));
        }
        // SAFETY: property getters on valid content and displays.
        let displays = unsafe { c.displays() };
        let display = displays
            .iter()
            .find(|d| unsafe { d.displayID() } == display_id)
            .ok_or_else(|| DemoError::Capture("the display is gone".into()))?;
        let list = NSArray::from_retained_slice(&windows);
        // SAFETY: designated initializer on a fresh allocation.
        let filter = unsafe { SCContentFilter::initWithDisplay_includingWindows(SCContentFilter::alloc(), &display, &list) };
        let _ = otx.try_send(filter);
        Ok(())
    })?;
    orx.recv_timeout(TIMEOUT).map_err(|_| DemoError::Capture("no content".into()))
}

fn update_filter(started: &Started, ids: &[u32]) -> Result<(), DemoError> {
    let filter = window_filter(started.display_id, ids)?;
    let (dtx, drx) = mpsc::sync_channel::<Result<(), DemoError>>(1);
    let done = RcBlock::new(move |err: *mut NSError| {
        let _ = dtx.try_send(if err.is_null() { Ok(()) } else { Err(os("updating capture", err)) });
    });
    // SAFETY: valid running stream and filter; block retained until called.
    unsafe { started.stream.updateContentFilter_completionHandler(&filter, Some(&done)) };
    drx.recv_timeout(TIMEOUT).map_err(|_| DemoError::Capture("capture update timed out".into()))?
}

fn start_stream(
    window_ids: &[u32],
    whole_display: bool,
    fps: u32,
    max_side: u32,
    tx: mpsc::SyncSender<VideoFrame>,
) -> Result<Started, DemoError> {
    let ids = window_ids.to_vec();
    type Built = (Retained<SCContentFilter>, StreamGeometry, (f64, f64), u32);
    let (otx, orx) = mpsc::sync_channel::<Built>(1);
    // Content objects are only touched inside the callback; the filter is
    // handed back to build the stream.
    with_content(move |c| {
        let windows: Vec<Retained<SCWindow>> = ids.iter().map(|id| find_window(c, *id)).collect::<Result<_, _>>()?;
        let frames: Vec<Rect> = windows.iter().map(|w| rect(unsafe { w.frame() })).collect();
        let region = union(&frames).ok_or_else(|| DemoError::Capture("no windows to record".into()))?;
        let centre = region.center();
        // SAFETY: property getters on valid content and displays.
        let displays = unsafe { c.displays() };
        let display: Retained<SCDisplay> = displays
            .iter()
            .find(|d| rect(unsafe { d.frame() }).contains(centre))
            .or_else(|| displays.firstObject())
            .ok_or_else(|| DemoError::Capture("no display".into()))?;
        let dframe = rect(unsafe { display.frame() });
        // Only the listed windows are composited; desktop, menu bar, Dock
        // and every other window are absent from the stream.
        let list = NSArray::from_retained_slice(&windows);
        // SAFETY: designated initializer on a fresh allocation.
        let filter = unsafe { SCContentFilter::initWithDisplay_includingWindows(SCContentFilter::alloc(), &display, &list) };
        // SAFETY: getter on a valid filter.
        let scale = f64::from(unsafe { SCShareableContent::infoForFilter(&filter).pointPixelScale() });
        let region = if whole_display { dframe } else { region };
        let clipped = region.intersection(&dframe).ok_or_else(|| DemoError::Capture("windows are off the display".into()))?;
        let (width, height) = fit(clipped.w * scale, clipped.h * scale, max_side);
        let display_id = unsafe { display.displayID() };
        let _ = otx.try_send((filter, StreamGeometry { region: clipped, width, height }, (dframe.x, dframe.y), display_id));
        Ok(())
    })?;
    let (filter, geometry, display_origin, display_id) = orx.recv_timeout(TIMEOUT).map_err(|_| DemoError::Capture("no content".into()))?;
    let dorigin = geometry.region;
    // SAFETY: setters on a fresh configuration; the source rect is relative
    // to the display origin, which `with_content` resolved.
    let config = unsafe {
        let c = SCStreamConfiguration::new();
        c.setWidth(geometry.width as usize);
        c.setHeight(geometry.height as usize);
        c.setPixelFormat(kCVPixelFormatType_32BGRA);
        c.setShowsCursor(true);
        c.setQueueDepth(6);
        c.setMinimumFrameInterval(CMTime { value: 1, timescale: fps.max(1) as i32, flags: CMTimeFlags::Valid, epoch: 0 });
        c
    };
    // SAFETY: plain setter.
    unsafe {
        config.setSourceRect(CGRect::new(
            CGPoint::new(dorigin.x - display_origin.0, dorigin.y - display_origin.1),
            CGSize::new(dorigin.w, dorigin.h),
        ));
    }
    let output = StreamOutput::alloc().set_ivars(OutputIvars { tx });
    // SAFETY: NSObject's init on an allocated subclass instance.
    let output: Retained<StreamOutput> = unsafe { msg_send![super(output), init] };
    // SAFETY: valid filter and configuration; no delegate.
    let stream = unsafe { SCStream::initWithFilter_configuration_delegate(SCStream::alloc(), &filter, &config, None) };
    let queue = dispatch2::DispatchQueue::new("stoop.demo.capture", None);
    // SAFETY: the output and queue stay alive as long as the stream (held
    // together in `Started`).
    unsafe {
        stream
            .addStreamOutput_type_sampleHandlerQueue_error(ProtocolObject::from_ref(&*output), SCStreamOutputType::Screen, Some(&queue))
            .map_err(|e| DemoError::Capture(format!("adding stream output: {}", e.localizedDescription())))?;
    }
    let (stx, srx) = mpsc::sync_channel::<Result<(), DemoError>>(1);
    let started = RcBlock::new(move |err: *mut NSError| {
        let _ = stx.try_send(if err.is_null() { Ok(()) } else { Err(os("starting capture", err)) });
    });
    // SAFETY: the block is retained until called.
    unsafe { stream.startCaptureWithCompletionHandler(Some(&started)) };
    srx.recv_timeout(TIMEOUT).map_err(|_| DemoError::Capture("capture did not start".into()))??;
    Ok(Started { stream, _output: output, geometry, display_id })
}

impl WindowStream {
    /// Starts capturing the windows `ids` (their bounding box at this
    /// moment) at up to `fps`, longer side at most `max_side` pixels.
    pub fn start(ids: &[u32], fps: u32, max_side: u32) -> Result<(Self, mpsc::Receiver<VideoFrame>), DemoError> {
        Self::start_in(ids, false, fps, max_side)
    }

    /// Like [`WindowStream::start`], but `whole_display` frames the whole
    /// display the windows are on (still showing only the chosen windows,
    /// on black), so windows can be added later with
    /// [`WindowStream::set_windows`] and stay in frame when they move.
    pub fn start_in(
        ids: &[u32],
        whole_display: bool,
        fps: u32,
        max_side: u32,
    ) -> Result<(Self, mpsc::Receiver<VideoFrame>), DemoError> {
        let (ftx, frx) = mpsc::sync_channel::<VideoFrame>(4);
        let (gtx, grx) = mpsc::sync_channel::<Result<StreamGeometry, DemoError>>(1);
        let (stop_tx, stop_rx) = mpsc::channel::<Command>();
        let ids = ids.to_vec();
        // The stream's Objective-C objects stay on this thread for their
        // whole life.
        let thread = std::thread::Builder::new()
            .name("demo-window-stream".into())
            .spawn(move || {
                let started = match start_stream(&ids, whole_display, fps, max_side, ftx) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = gtx.send(Err(e));
                        return;
                    }
                };
                let _ = gtx.send(Ok(started.geometry));
                while let Ok(Command::Windows(ids, reply)) = stop_rx.recv() {
                    let _ = reply.send(update_filter(&started, &ids));
                }
                let (dtx, drx) = mpsc::sync_channel::<()>(1);
                let done = RcBlock::new(move |_: *mut NSError| {
                    let _ = dtx.try_send(());
                });
                // SAFETY: valid running stream; block retained until called.
                unsafe { started.stream.stopCaptureWithCompletionHandler(Some(&done)) };
                let _ = drx.recv_timeout(TIMEOUT);
            })
            .map_err(|e| DemoError::Capture(format!("capture thread: {e}")))?;
        let geometry = grx.recv_timeout(TIMEOUT * 2).map_err(|_| DemoError::Capture("capture did not start".into()))??;
        Ok((Self { stop: Some(stop_tx), thread: Some(thread), geometry }, frx))
    }

    /// Replaces the set of captured windows (the framed area stays).
    pub fn set_windows(&self, ids: &[u32]) -> Result<(), DemoError> {
        let tx = self.stop.as_ref().ok_or_else(|| DemoError::Capture("capture stopped".into()))?;
        let (rtx, rrx) = mpsc::sync_channel(1);
        tx.send(Command::Windows(ids.to_vec(), rtx)).map_err(|_| DemoError::Capture("capture stopped".into()))?;
        rrx.recv_timeout(TIMEOUT * 2).map_err(|_| DemoError::Capture("capture update timed out".into()))?
    }

    pub fn stop(&mut self) {
        if let Some(s) = self.stop.take() {
            let _ = s.send(Command::Stop);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for WindowStream {
    fn drop(&mut self) {
        self.stop();
    }
}
