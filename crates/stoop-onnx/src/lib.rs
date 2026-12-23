//! The process's single ONNX Runtime environment.
//!
//! ONNX Runtime allows one environment per process. Every crate that runs
//! on-device models (the safety checks, turn-taking) builds its sessions in
//! this one, so they can share a process.

use std::sync::OnceLock;

pub use ort::environment::Environment;

/// The shared environment, created on first use. A failure to create it is
/// remembered and returned to every caller.
pub fn environment() -> Result<&'static Environment, String> {
    static ENV: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENV.get_or_init(|| ort::init().with_name("stoop").with_telemetry(false).build().map_err(|e| e.to_string()))
        .as_ref()
        .map_err(|e| format!("onnx runtime: {e}"))
}
