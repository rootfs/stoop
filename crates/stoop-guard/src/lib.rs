//! Tier-1 on-device safety classifiers for the action gate.
//!
//! - [`PrivacyFilter`]: OpenAI Privacy Filter token classifier (Apache-2.0)
//!   implementing [`PiiDetector`](stoop_core::safety::gate::PiiDetector).
//! - [`PatternPiiDetector`]: checksum-validated identifiers and credential
//!   formats, language independent and weight free.
//! - [`UnionPiiDetector`]: runs both; any failure fails the whole detection.
//! - [`InjectionClassifier`]: prompt-injection sequence classifier
//!   implementing [`InjectionDetector`](stoop_core::safety::gate::InjectionDetector),
//!   with sliding windows over long text and max aggregation.
//! - [`CachedInjection`]: remembers scores of text already screened.
//! - [`fetch`](fetch::fetch): downloads pinned model files with SHA-256 checks.
//!
//! Inference runs on tokio's blocking pool and never on the async runtime.
//! Every failure (missing files, bad shapes, NaN scores, oversized input) is a
//! [`GuardError`](stoop_core::safety::gate::GuardError), never an empty result.
//! The ONNX-backed types need the default `onnx` feature.

#[cfg(feature = "onnx")]
mod bioes;
mod cache;
pub mod fetch;
#[cfg(feature = "onnx")]
mod injection;
#[cfg(feature = "onnx")]
mod onnx;
mod patterns;
#[cfg(feature = "onnx")]
mod privacy_filter;
mod union;

pub use cache::CachedInjection;
pub use fetch::{FetchOptions, ModelFile, ModelSpec};
#[cfg(feature = "onnx")]
pub use injection::{InjectionClassifier, InjectionClassifierConfig};
#[cfg(feature = "onnx")]
pub use onnx::{Device, RuntimeOptions};
pub use patterns::PatternPiiDetector;
#[cfg(feature = "onnx")]
pub use privacy_filter::{PrivacyFilter, PrivacyFilterConfig};
pub use union::UnionPiiDetector;
