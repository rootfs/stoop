//! On-device OCR with Apple's Vision framework (`VNRecognizeTextRequest`),
//! used to read what a captured window shows: source text for the reviewer
//! and the privacy scan. Images stay in memory.
#![allow(unsafe_code)]

use objc2::AnyThread;
use objc2::rc::Retained;
use objc2_foundation::{NSArray, NSData, NSDictionary};
use objc2_vision::{
    VNImageRequestHandler, VNRecognizeTextRequest, VNRequest, VNRequestTextRecognitionLevel,
};

use crate::DemoError;

/// Text lines in an encoded image (PNG or JPEG), top to bottom.
pub fn recognize(encoded: &[u8]) -> Result<Vec<String>, DemoError> {
    let data = NSData::with_bytes(encoded);
    let handler = VNImageRequestHandler::initWithData_options(VNImageRequestHandler::alloc(), &data, &NSDictionary::new());
    let request = VNRecognizeTextRequest::new();
    request.setRecognitionLevel(VNRequestTextRecognitionLevel::Accurate);
    request.setUsesLanguageCorrection(true);
    let base: Retained<VNRequest> = Retained::into_super(Retained::into_super(request.clone()));
    handler
        .performRequests_error(&NSArray::from_retained_slice(&[base]))
        .map_err(|e| DemoError::Capture(format!("text recognition: {}", e.localizedDescription())))?;
    let Some(results) = request.results() else { return Ok(Vec::new()) };
    let mut lines: Vec<(f64, f64, String)> = results
        .iter()
        .filter_map(|obs| {
            let text = obs.topCandidates(1).firstObject()?.string().to_string();
            // SAFETY: property getter on a valid observation.
            let b = unsafe { obs.boundingBox() };
            // Normalised, bottom-left origin: higher y is nearer the top.
            Some((-(b.origin.y + b.size.height), b.origin.x, text))
        })
        .collect();
    lines.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    Ok(lines.into_iter().map(|l| l.2).collect())
}
