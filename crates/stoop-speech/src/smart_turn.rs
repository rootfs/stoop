//! Smart Turn v3: model-driven end-of-turn detection (design §5.2.2).
//!
//! The model (pipecat-ai/smart-turn-v3, BSD-2-Clause) reads the last eight
//! seconds of 16 kHz audio as Whisper log-mel features and returns the
//! probability that the speaker has finished. It runs through ONNX Runtime
//! (`ort`), on the CPU by default or with CoreML / DirectML when those
//! features are enabled.

use std::path::Path;
use std::sync::Mutex;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use stoop_core::model::{ModelError, ModelResult, TurnDetector};

use crate::SpeechError;
use crate::features::{N_FRAMES, N_MELS, WhisperFeatures};

/// Execution provider for the turn model.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Accelerator {
    /// The CPU. On an otherwise idle M-series Mac this measured 42 ms per
    /// decision against 58 ms for [`Accelerator::Auto`]; under heavy CPU
    /// load the order reverses.
    #[default]
    Cpu,
    /// The runtime's choice for this machine (CoreML on Apple silicon).
    Auto,
    /// CoreML on Apple platforms (requires the `coreml` feature).
    CoreMl,
    /// DirectML on Windows (requires the `directml` feature).
    DirectMl,
}

#[derive(Debug, Clone)]
pub struct SmartTurnOptions {
    pub accelerator: Accelerator,
    /// Threads for one inference. One keeps it off the audio cores.
    pub intra_threads: usize,
}

impl Default for SmartTurnOptions {
    fn default() -> Self {
        Self {
            accelerator: Accelerator::Cpu,
            intra_threads: 1,
        }
    }
}

/// The Smart Turn v3 end-of-turn classifier.
pub struct SmartTurn {
    session: Mutex<Session>,
    features: WhisperFeatures,
    input: String,
}

impl std::fmt::Debug for SmartTurn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmartTurn")
            .field("input", &self.input)
            .finish_non_exhaustive()
    }
}

fn environment() -> Result<&'static Environment, SpeechError> {
    stoop_onnx::environment().map_err(SpeechError::Model)
}

fn ort_err(e: impl std::fmt::Display) -> SpeechError {
    SpeechError::Model(e.to_string())
}

impl SmartTurn {
    /// Loads the model from `path` (see [`crate::download::SMART_TURN_V3_2_CPU`])
    /// under the process's shared ONNX Runtime environment.
    pub fn load(path: &Path, options: &SmartTurnOptions) -> Result<Self, SpeechError> {
        Self::load_in(environment()?, path, options)
    }

    /// Loads the model under a caller-owned ONNX Runtime environment.
    pub fn load_in(
        env: &Environment,
        path: &Path,
        options: &SmartTurnOptions,
    ) -> Result<Self, SpeechError> {
        let mut builder = Session::builder(env)
            .map_err(ort_err)?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(ort_err)?
            .with_intra_threads(options.intra_threads.max(1))
            .map_err(ort_err)?
            .with_inter_threads(1)
            .map_err(ort_err)?;
        match options.accelerator {
            Accelerator::Auto => {}
            // Without this ort picks a device itself, which on macOS always
            // registers CoreML.
            Accelerator::Cpu => {
                builder = builder
                    .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)
                    .map_err(ort_err)?;
            }
            #[cfg(feature = "coreml")]
            Accelerator::CoreMl => {
                builder = builder
                    .with_execution_providers([ort::ep::CoreML::default()
                        .build()
                        .error_on_failure()])
                    .map_err(ort_err)?;
            }
            #[cfg(feature = "directml")]
            Accelerator::DirectMl => {
                builder = builder
                    .with_execution_providers([ort::ep::DirectML::default()
                        .build()
                        .error_on_failure()])
                    .map_err(ort_err)?;
            }
            #[allow(unreachable_patterns)]
            other => {
                return Err(SpeechError::Model(format!(
                    "{other:?} support is not compiled in"
                )));
            }
        }
        let session = builder.commit_from_file(path).map_err(ort_err)?;
        let input = session
            .inputs()
            .first()
            .map(|i| i.name().to_owned())
            .unwrap_or_else(|| "input_features".to_owned());
        Ok(Self {
            session: Mutex::new(session),
            features: WhisperFeatures::new(),
            input,
        })
    }

    /// End-of-turn probability for the most recent audio (16 kHz mono; only
    /// the last eight seconds are used, shorter audio is padded).
    pub fn predict(&self, audio: &[f32]) -> Result<f32, SpeechError> {
        let feats = self.features.compute(&WhisperFeatures::fit_window(audio));
        let tensor = Tensor::from_array(([1usize, N_MELS, N_FRAMES], feats)).map_err(ort_err)?;
        let mut session = self
            .session
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let outputs = session
            .run(ort::inputs![self.input.as_str() => tensor])
            .map_err(ort_err)?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>().map_err(ort_err)?;
        let p = data
            .first()
            .copied()
            .ok_or_else(|| SpeechError::Model("empty model output".into()))?;
        if !p.is_finite() {
            return Err(SpeechError::Model(format!("non-finite probability {p}")));
        }
        Ok(p.clamp(0.0, 1.0))
    }
}

impl TurnDetector for SmartTurn {
    fn end_probability(&self, window: &[f32]) -> ModelResult<f32> {
        self.predict(window)
            .map_err(|e| ModelError::Protocol(format!("smart turn: {e}")))
    }
}
