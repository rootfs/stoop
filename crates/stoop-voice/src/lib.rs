#![doc = include_str!("../README.md")]

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod engine;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod work;
mod place;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use engine::{Engine, Saying};

pub use place::split_at_heard;

/// The samples in a second of the sound that is heard.
pub const HEARING_RATE: u32 = 16_000;
/// The samples in a second of the speech that is made.
pub const SPEAKING_RATE: u32 = 24_000;
/// The nine voices of the model.
pub const VOICES: [&str; 9] = ["vivian", "serena", "ryan", "aiden", "dylan", "eric", "uncle_fu", "ono_anna", "sohee"];

/// The kernels that MLX runs on the GPU, a file it looks for beside the
/// program. Without them nothing works, and MLX does not say so gently.
pub const KERNELS: &str = "mlx.metallib";

/// Whether this program has its kernels with it. What cargo builds has them
/// some folders up, and MLX knows where it was built.
#[must_use]
pub fn has_kernels() -> bool {
    let exe = std::env::current_exe().and_then(std::fs::canonicalize);
    exe.is_ok_and(|exe| exe.ancestors().skip(1).take(6).any(|dir| dir.join(KERNELS).exists()))
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum Error {
    #[error("{KERNELS} is not beside the program")]
    NoKernels,
    #[error("the speech model failed: {0}")]
    Model(String),
    /// Its thread has ended, which only a failure of the GPU can bring about.
    #[error("the speech engine has stopped")]
    Stopped,
}

pub type Result<T> = std::result::Result<T, Error>;

/// What was heard.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Heard {
    pub text: String,
    /// In English, such as `Chinese`; `None` if there was no speech.
    pub language: Option<String>,
    /// The words of the text in order, each with the signs after it. In Chinese
    /// and Japanese, each character.
    pub words: Vec<Word>,
}

/// A word that was heard.
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    /// From 0 to 1. Below about 0.6 a name is more often wrong than right; other
    /// words seldom get there.
    pub sure: f32,
}

/// Who speaks, and how.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manner {
    /// One of [`VOICES`]; the first of them if it is none. With several and `+`
    /// between them, such as `vivian+ryan`, it is a voice between theirs.
    pub voice: String,
    /// In plain words, such as "Warm and calm, a little amused." May be empty.
    pub style: String,
    /// In English and small letters, such as `german`. Told from the text if
    /// not given, which is right for nearly all of them.
    pub language: Option<String>,
    /// The same seed says the same text the same way.
    pub seed: Option<u64>,
    /// Goes on from what was said last, if it was said to the end and in the
    /// same voice and style: the pitch, the pace and the mood stay what they
    /// were.
    pub goes_on: bool,
}

impl Default for Manner {
    fn default() -> Self {
        Self { voice: VOICES[0].into(), style: String::new(), language: None, seed: None, goes_on: false }
    }
}
