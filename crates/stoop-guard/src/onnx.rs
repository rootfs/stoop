//! Shared ONNX Runtime plumbing: one process-wide environment, session
//! construction, and running a blocking inference off the async runtime.

use std::path::Path;
use std::sync::{Arc, Mutex};

use ort::session::Session;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel};
use stoop_core::safety::gate::{GuardError, GuardResult};

/// How to build an inference session.
#[derive(Debug, Clone)]
pub struct RuntimeOptions {
    /// Threads used inside one operator; `0` lets ONNX Runtime decide.
    pub intra_threads: usize,
    pub device: Device,
}

/// Where a model runs. Which is faster depends on the model: on an M-series
/// Mac the privacy filter is about 6x faster accelerated, while the smaller
/// injection classifier is about 2x faster on the CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    Cpu,
    /// The platform's accelerator (CoreML on Apple platforms); nodes it
    /// cannot run stay on the CPU.
    Accelerated,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        // Half the logical cores (roughly the performance cores on Apple
        // silicon), capped so the two classifiers can run side by side.
        Self {
            intra_threads: (cores / 2).clamp(1, 8),
            device: Device::Cpu,
        }
    }
}

impl RuntimeOptions {
    #[must_use]
    pub fn on(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
}

pub(crate) fn err(context: &str, e: impl std::fmt::Display) -> GuardError {
    GuardError(format!("{context}: {e}"))
}

fn environment() -> GuardResult<&'static stoop_onnx::Environment> {
    stoop_onnx::environment().map_err(GuardError)
}

pub(crate) fn session(model: &Path, opts: &RuntimeOptions) -> GuardResult<Session> {
    let ctx = format!("load {}", model.display());
    let mut b = Session::builder(environment()?)
        .map_err(|e| err(&ctx, e))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| err(&ctx, e))?
        .with_intra_threads(opts.intra_threads)
        .map_err(|e| err(&ctx, e))?;
    b = match opts.device {
        // Without this ort picks a device itself, which on macOS always
        // registers CoreML.
        Device::Cpu => b.with_auto_device(AutoDevicePolicy::PreferCPU),
        #[cfg(feature = "coreml")]
        Device::Accelerated => b.with_execution_providers([ort::ep::CoreML::default().build()]),
        #[cfg(not(feature = "coreml"))]
        Device::Accelerated => b.with_auto_device(AutoDevicePolicy::MaxEfficiency),
    }
    .map_err(|e| err(&ctx, e))?;
    b.commit_from_file(model).map_err(|e| err(&ctx, e))
}

/// A session behind a lock: ONNX Runtime sessions run one call at a time
/// through `&mut`, and inference must happen on a blocking thread.
#[derive(Debug)]
pub(crate) struct Shared<T> {
    inner: Arc<Mutex<T>>,
}

impl<T> Clone for Shared<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T: Send + 'static> Shared<T> {
    pub(crate) fn new(value: T) -> Self {
        Self {
            inner: Arc::new(Mutex::new(value)),
        }
    }

    /// Runs `f` with exclusive access on tokio's blocking pool.
    pub(crate) async fn run<R, F>(&self, f: F) -> GuardResult<R>
    where
        R: Send + 'static,
        F: FnOnce(&mut T) -> GuardResult<R> + Send + 'static,
    {
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || {
            let mut guard = inner
                .lock()
                .map_err(|_| GuardError("classifier lock poisoned".into()))?;
            f(&mut guard)
        })
        .await
        .map_err(|e| err("inference task", e))?
    }
}

/// Reads and parses a JSON file from a model directory.
pub(crate) fn read_json(dir: &Path, name: &str) -> GuardResult<serde_json::Value> {
    let path = dir.join(name);
    let text =
        std::fs::read_to_string(&path).map_err(|e| err(&format!("read {}", path.display()), e))?;
    serde_json::from_str(&text).map_err(|e| err(&format!("parse {}", path.display()), e))
}

/// `id2label` from a Hugging Face `config.json`.
pub(crate) fn id2label(
    config: &serde_json::Value,
) -> GuardResult<std::collections::BTreeMap<usize, String>> {
    let map = config
        .get("id2label")
        .and_then(|v| v.as_object())
        .ok_or_else(|| GuardError("config.json has no id2label".into()))?;
    map.iter()
        .map(|(k, v)| {
            let id = k.parse::<usize>().map_err(|e| err("id2label key", e))?;
            let label = v
                .as_str()
                .ok_or_else(|| GuardError("id2label value is not a string".into()))?;
            Ok((id, label.to_owned()))
        })
        .collect()
}

pub(crate) fn tokenizer(dir: &Path) -> GuardResult<tokenizers::Tokenizer> {
    let path = dir.join("tokenizer.json");
    tokenizers::Tokenizer::from_file(&path).map_err(|e| err(&format!("load {}", path.display()), e))
}

/// Builds a `[rows, values.len() / rows]` int64 tensor from row-major values.
pub(crate) fn batch(rows: usize, values: Vec<i64>) -> GuardResult<ort::value::DynValue> {
    if rows == 0 || !values.len().is_multiple_of(rows) {
        return Err(GuardError("input tensor: ragged batch".into()));
    }
    let n = values.len() / rows;
    ort::value::Tensor::from_array(([rows, n], values))
        .map(|t| t.into_dyn())
        .map_err(|e| err("input tensor", e))
}
