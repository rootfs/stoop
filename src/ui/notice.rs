//! The notice, shown before the first start.

use anyhow::Result;
use objc2::MainThreadMarker;
use objc2_app_kit::{NSAlert, NSAlertFirstButtonReturn, NSApplication, NSApplicationActivationPolicy, NSColor, NSFont, NSTextView};
use objc2_foundation::{NSPoint, NSRect, NSSize, NSString, ns_string};

use crate::notice;

/// Whether they agreed, now or before. Blocks until they choose.
pub fn accepted(mtm: MainThreadMarker) -> Result<bool> {
    if notice::agreed() {
        return Ok(true);
    }
    let app = NSApplication::sharedApplication(mtm);
    app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);
    // Until then VoiceOver finds no window.
    app.finishLaunching();
    let alert = NSAlert::new(mtm);
    alert.setMessageText(ns_string!("Stoop is a research project. Use it at your own risk."));
    alert.setInformativeText(ns_string!(
        "It lets an AI model use your Mac, and it can make mistakes that cannot be undone. Please read all of this first."
    ));
    let scroll = NSTextView::scrollableTextView(mtm);
    scroll.setFrame(NSRect::new(NSPoint::ZERO, NSSize::new(460.0, 300.0)));
    if let Some(text) = scroll.documentView().and_then(|v| v.downcast::<NSTextView>().ok()) {
        text.setEditable(false);
        text.setTextColor(Some(&NSColor::textColor()));
        text.setFont(Some(&NSFont::systemFontOfSize(12.0)));
        text.setTextContainerInset(NSSize::new(6.0, 8.0));
        text.setString(&NSString::from_str(&notice::text()));
    }
    alert.setAccessoryView(Some(&scroll));
    // Return leaves; agreeing takes a click.
    alert.addButtonWithTitle(ns_string!("Quit"));
    alert.addButtonWithTitle(ns_string!("I Understand and Accept"));
    app.activate();
    if alert.runModal() == NSAlertFirstButtonReturn {
        return Ok(false);
    }
    notice::agree()?;
    Ok(true)
}
