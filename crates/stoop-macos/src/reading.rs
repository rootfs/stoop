//! Reads what is written in a picture with Apple's Vision, on this Mac. The
//! picture stays in memory.
#![allow(unsafe_code)]

use objc2::AnyThread;
use objc2::rc::Retained;
use objc2_foundation::{NSArray, NSData, NSDictionary};
use objc2_vision::{VNImageRequestHandler, VNRecognizeTextRequest, VNRequest, VNRequestTextRecognitionLevel};
use stoop_platform::{Frame, PlatformError, Point, Rect, Result};

/// macOS fits the models that read to this Mac when a program first uses them,
/// one to find text and one for each kind of script, 15 s each, and keeps the
/// result. This picture has something for all of them.
pub(crate) fn prepare() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let picture = Frame {
            encoded: include_bytes!("first.png").as_slice().into(),
            mime: "image/png",
            width: 480,
            height: 140,
            origin: Point { x: 0.0, y: 0.0 },
            scale: 1.0,
        };
        // Without a thread for it, the first picture takes as long.
        let _ = std::thread::Builder::new().name("reading".into()).spawn(move || lines(&picture));
    });
}

/// The lines of text, top to bottom, and where they are on the screen.
pub(crate) fn lines(frame: &Frame) -> Result<Vec<(String, Rect)>> {
    let data = NSData::with_bytes(&frame.encoded);
    let handler = VNImageRequestHandler::initWithData_options(VNImageRequestHandler::alloc(), &data, &NSDictionary::new());
    let request = VNRecognizeTextRequest::new();
    request.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
    // It would make words of addresses and numbers.
    request.setUsesLanguageCorrection(false);
    request.setAutomaticallyDetectsLanguage(true);
    let base: Retained<VNRequest> = Retained::into_super(Retained::into_super(request.clone()));
    handler
        .performRequests_error(&NSArray::from_retained_slice(&[base]))
        .map_err(|e| PlatformError::Os(format!("reading the picture: {}", e.localizedDescription())))?;
    let all = frame.bounds();
    let mut lines: Vec<(String, Rect)> = request
        .results()
        .iter()
        .flatten()
        .filter_map(|seen| {
            let text = seen.topCandidates(1).firstObject()?.string().to_string();
            // SAFETY: Property getter on a valid observation.
            let b = unsafe { seen.boundingBox() };
            // Its place is in parts of the whole, from the bottom left.
            let top = 1.0 - b.origin.y - b.size.height;
            Some((text, Rect { x: all.x + b.origin.x * all.w, y: all.y + top * all.h, w: b.size.width * all.w, h: b.size.height * all.h }))
        })
        .collect();
    lines.sort_by(|(_, a), (_, b)| a.y.total_cmp(&b.y).then(a.x.total_cmp(&b.x)));
    Ok(lines)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn text_is_read_where_it_is() {
        let origin = Point { x: 100.0, y: 200.0 };
        let picture = Frame { encoded: include_bytes!("first.png").as_slice().into(), mime: "image/png", width: 480, height: 140, origin, scale: 2.0 };
        let read = lines(&picture).unwrap();
        let (text, at) = &read[0];
        assert_eq!((text.as_str(), read.len()), ("Good morning", 2));
        assert!(at.x > 110.0 && at.x < 120.0 && at.y > 200.0 && at.y + at.h < 235.0, "{at:?}");
    }
}
