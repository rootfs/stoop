//! Live reviewer and the rig that records Stoop's public demo.
//!
//! * [`reviewer`] — the product component: perception (assistant speech as
//!   actually heard, window screenshots) + the user's goal → typed
//!   [`reviewer::Critique`]s with evidence. No audio or demo dependencies.
//! * [`mic`], [`tap`], [`pacing`] — a virtual microphone: capture is the
//!   persona's synthesized voice, paced in real time; playback goes to the
//!   real speakers and is tapped exactly as played.
//! * [`hearing`] — turns tapped assistant playback into heard text.
//! * [`persona`] — the demo's picky creator: reviewer + a TTS voice into the
//!   virtual mic.
//! * [`captions`], [`recorder`] — window-only recording with mixed audio and
//!   an SRT caption track.
//! * [`privacy`] — pre-flight and post-flight PII checks of what is filmed.
//!
//! macOS grants Screen Recording to the *responsible* app. Everything that
//! captures windows must run inside Stoop.app (bundle id `app.stoop`, e.g.
//! from a `stoop demo` command), not in a process charged to a terminal.
//! The virtual microphone never opens a real input device, so the demo needs
//! no Microphone grant.

pub mod captions;
pub mod eyes;
pub mod hearing;
pub mod mic;
pub mod pacing;
pub mod persona;
pub mod privacy;



pub mod reviewer;
pub mod tap;

#[cfg(target_os = "macos")]
pub mod ocr;
#[cfg(target_os = "macos")]
pub mod recorder;
#[cfg(target_os = "macos")]
pub mod sck;

#[derive(Debug, thiserror::Error)]
pub enum DemoError {
    #[error("screen capture: {0}")]
    Capture(String),
    #[error("recording: {0}")]
    Record(String),
    #[error("privacy check failed: {0}")]
    Privacy(String),
    #[error("model: {0}")]
    Model(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Unsupported(&'static str),
}
