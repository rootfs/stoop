//! Downloading pinned model files into a local cache, with SHA-256 checks.
//!
//! Every file is pinned to an immutable Hugging Face commit and to its
//! SHA-256 digest and size. A file is only moved to its final name after the
//! whole download hashed to the expected digest, so a cache directory never
//! holds a partial or tampered file under a name the loaders read. Files
//! already present are re-hashed on every call, which makes [`fetch`] also the
//! integrity check to run before loading a model.

use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use futures::StreamExt;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use stoop_core::safety::gate::{GuardError, GuardResult};

const HF_ENDPOINT: &str = "https://huggingface.co";
const MAX_REDIRECTS: usize = 8;

/// One file of a model repository, pinned by digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFile {
    /// Path inside the repository, `/`-separated.
    pub path: String,
    /// Lowercase hex SHA-256 of the file contents.
    pub sha256: String,
    /// Size in bytes.
    pub size: u64,
}

impl ModelFile {
    pub fn new(path: &str, sha256: &str, size: u64) -> Self {
        Self {
            path: path.into(),
            sha256: sha256.into(),
            size,
        }
    }
}

/// A set of files from one Hugging Face model repository at a fixed commit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    /// `owner/name`.
    pub repo: String,
    /// Full 40-character commit hash; branch names are rejected.
    pub revision: String,
    pub files: Vec<ModelFile>,
}

impl ModelSpec {
    /// OpenAI Privacy Filter (Apache-2.0), 4-bit ONNX export (~0.9 GB).
    pub fn privacy_filter() -> Self {
        Self {
            repo: "openai/privacy-filter".into(),
            revision: "7ffa9a043d54d1be65afb281eddf0ffbe629385b".into(),
            files: vec![
                ModelFile::new(
                    "config.json",
                    "b2b26a4a4a000639ad30b0c264adbefe365bdb567fbd7bb27303b8c438375bd1",
                    3039,
                ),
                ModelFile::new(
                    "viterbi_calibration.json",
                    "bbc8611ef08a55ed72d64856cbbbb9a91db8dfa881f0a92e2afbad6e4bbc775a",
                    372,
                ),
                ModelFile::new(
                    "tokenizer.json",
                    "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
                    27_868_174,
                ),
                ModelFile::new(
                    "onnx/model_q4.onnx",
                    "8f7dee8b46d096f052b359375dfba5d983cc4d18c44a783bf548615c472f8dea",
                    160_219,
                ),
                ModelFile::new(
                    "onnx/model_q4.onnx_data",
                    "f30998e28c71c5374cc7e8b7de8f0f83e981592c0c2d652d2ad4928454dbb496",
                    917_120_144,
                ),
            ],
        }
    }

    /// Horizon-Labs prompt-injection-guard-small (Apache-2.0, mmBERT-small,
    /// multilingual incl. Chinese), int8 ONNX export (~0.27 GB).
    pub fn injection_guard() -> Self {
        Self {
            repo: "Horizon-Labs/prompt-injection-guard-small".into(),
            revision: "e06f9626dc214338093993e1ac7a6bc687b1a555".into(),
            files: vec![
                ModelFile::new(
                    "config.json",
                    "d6264037c9aa4b3d821c1c9a0329572033adbdb622788ecca91c3636066d9622",
                    2031,
                ),
                ModelFile::new(
                    "tokenizer.json",
                    "d7b0f29200689f4cfd05500ca27aefde6b640efed487b8d9f8f7005beeac61b1",
                    34_388_095,
                ),
                ModelFile::new(
                    "onnx/model_quantized.onnx",
                    "5e4511b71f5010358ea714c3dd829187f3c11f3dbbf7f59bf5746b74ed804ef7",
                    268_409_234,
                ),
            ],
        }
    }

    /// Directory of this spec under `cache_dir`.
    pub fn dir_in(&self, cache_dir: &Path) -> GuardResult<PathBuf> {
        self.validate()?;
        Ok(cache_dir
            .join(self.repo.replace('/', "--"))
            .join(&self.revision))
    }

    /// Whether every file is in `cache_dir` with the expected size. A quick
    /// check for "will [`fetch`] download?"; [`fetch`] still verifies digests.
    pub fn is_cached(&self, cache_dir: &Path) -> bool {
        let Ok(dir) = self.dir_in(cache_dir) else {
            return false;
        };
        self.files.iter().all(|f| {
            relative_path(&f.path)
                .ok()
                .and_then(|p| std::fs::metadata(dir.join(p)).ok())
                .is_some_and(|m| m.is_file() && m.len() == f.size)
        })
    }

    fn validate(&self) -> GuardResult<()> {
        let repo_ok = self.repo.split('/').count() == 2
            && self.repo.split('/').all(|p| {
                !p.is_empty()
                    && p != "."
                    && p != ".."
                    && p.chars()
                        .all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c))
            });
        if !repo_ok {
            return Err(GuardError(format!(
                "invalid model repository {:?}",
                self.repo
            )));
        }
        if self.revision.len() != 40 || !self.revision.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(GuardError(format!(
                "model revision must be a full commit hash, got {:?}",
                self.revision
            )));
        }
        for f in &self.files {
            relative_path(&f.path)?;
            if f.sha256.len() != 64 || !f.sha256.chars().all(|c| c.is_ascii_hexdigit()) {
                return Err(GuardError(format!("invalid sha256 for {}", f.path)));
            }
        }
        Ok(())
    }
}

/// A `/`-separated repository path that cannot escape the model directory.
fn relative_path(path: &str) -> GuardResult<PathBuf> {
    let p = PathBuf::from(path);
    let ok = !path.is_empty()
        && !path.contains('\\')
        && p.components().all(|c| matches!(c, Component::Normal(_)));
    if ok {
        Ok(p)
    } else {
        Err(GuardError(format!("unsafe model file path {path:?}")))
    }
}

/// Where and how to download.
#[derive(Debug, Clone)]
pub struct FetchOptions {
    /// Base URL of a Hugging Face compatible endpoint; must be `https`.
    pub endpoint: String,
    pub connect_timeout: Duration,
    /// Longest pause between two received chunks.
    pub read_timeout: Duration,
}

impl Default for FetchOptions {
    fn default() -> Self {
        Self {
            endpoint: HF_ENDPOINT.into(),
            connect_timeout: Duration::from_secs(30),
            read_timeout: Duration::from_secs(60),
        }
    }
}

/// Ensures every file of `spec` is present and intact under `cache_dir`,
/// downloading what is missing or corrupt, and returns the model directory.
pub async fn fetch(spec: &ModelSpec, cache_dir: &Path) -> GuardResult<PathBuf> {
    fetch_with(spec, cache_dir, &FetchOptions::default()).await
}

pub async fn fetch_with(
    spec: &ModelSpec,
    cache_dir: &Path,
    opts: &FetchOptions,
) -> GuardResult<PathBuf> {
    let dir = spec.dir_in(cache_dir)?;
    if !opts.endpoint.starts_with("https://") {
        return Err(GuardError("model endpoint must use https".into()));
    }
    let mut client = None;
    for f in &spec.files {
        let dest = dir.join(relative_path(&f.path)?);
        if dest.is_file() {
            match file_matches(&dest, f).await {
                Ok(()) => continue,
                Err(e) => {
                    tracing::warn!(file = %f.path, error = %e.0, "cached model file is invalid; downloading again")
                }
            }
        }
        let client = match &client {
            Some(c) => c,
            None => client.insert(http_client(opts)?),
        };
        let url = format!(
            "{}/{}/resolve/{}/{}",
            opts.endpoint.trim_end_matches('/'),
            spec.repo,
            spec.revision,
            f.path
        );
        tracing::info!(file = %f.path, bytes = f.size, "downloading model file");
        download(client, &url, &dest, f).await?;
    }
    Ok(dir)
}

/// Checks that every file of `spec` in `dir` has the pinned size and digest.
pub async fn verify(spec: &ModelSpec, dir: &Path) -> GuardResult<()> {
    spec.validate()?;
    for f in &spec.files {
        file_matches(&dir.join(relative_path(&f.path)?), f).await?;
    }
    Ok(())
}

fn http_client(opts: &FetchOptions) -> GuardResult<reqwest::Client> {
    let policy = reqwest::redirect::Policy::custom(|attempt| {
        if attempt.url().scheme() != "https" {
            attempt.error("refusing a non-https redirect")
        } else if attempt.previous().len() >= MAX_REDIRECTS {
            attempt.error("too many redirects")
        } else {
            attempt.follow()
        }
    });
    reqwest::Client::builder()
        .https_only(true)
        .redirect(policy)
        .connect_timeout(opts.connect_timeout)
        .read_timeout(opts.read_timeout)
        .user_agent(concat!("stoop-guard/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|e| GuardError(format!("http client: {e}")))
}

async fn file_matches(path: &Path, f: &ModelFile) -> GuardResult<()> {
    let meta = tokio::fs::metadata(path)
        .await
        .map_err(|e| GuardError(format!("model file {}: {e}", path.display())))?;
    if meta.len() != f.size {
        return Err(GuardError(format!(
            "model file {}: size {} != expected {}",
            path.display(),
            meta.len(),
            f.size
        )));
    }
    let owned = path.to_owned();
    let digest = tokio::task::spawn_blocking(move || sha256_file(&owned))
        .await
        .map_err(|e| GuardError(format!("hashing task failed: {e}")))??;
    if !digest.eq_ignore_ascii_case(&f.sha256) {
        return Err(GuardError(format!(
            "model file {}: sha256 mismatch",
            path.display()
        )));
    }
    Ok(())
}

fn sha256_file(path: &Path) -> GuardResult<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)
        .map_err(|e| GuardError(format!("open {}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| GuardError(format!("read {}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

async fn download(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    f: &ModelFile,
) -> GuardResult<()> {
    let parent = dest
        .parent()
        .ok_or_else(|| GuardError(format!("no parent for {}", dest.display())))?;
    tokio::fs::create_dir_all(parent)
        .await
        .map_err(|e| GuardError(format!("create {}: {e}", parent.display())))?;
    let part = dest.with_file_name(format!(
        "{}.part-{}",
        dest.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("download"),
        std::process::id()
    ));
    let result = stream_to(client, url, &part, f).await;
    if let Err(e) = result {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(e);
    }
    tokio::fs::rename(&part, dest)
        .await
        .map_err(|e| GuardError(format!("rename into {}: {e}", dest.display())))
}

async fn stream_to(
    client: &reqwest::Client,
    url: &str,
    part: &Path,
    f: &ModelFile,
) -> GuardResult<()> {
    let resp = client
        .get(url)
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| GuardError(format!("download {}: {e}", f.path)))?;
    let mut out = tokio::fs::File::create(part)
        .await
        .map_err(|e| GuardError(format!("create {}: {e}", part.display())))?;
    let mut hasher = Sha256::new();
    let mut received: u64 = 0;
    let mut body = resp.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|e| GuardError(format!("download {}: {e}", f.path)))?;
        received += chunk.len() as u64;
        if received > f.size {
            return Err(GuardError(format!(
                "download {}: larger than the expected {} bytes",
                f.path, f.size
            )));
        }
        hasher.update(&chunk);
        out.write_all(&chunk)
            .await
            .map_err(|e| GuardError(format!("write {}: {e}", part.display())))?;
    }
    out.flush()
        .await
        .map_err(|e| GuardError(format!("write {}: {e}", part.display())))?;
    out.sync_all()
        .await
        .map_err(|e| GuardError(format!("sync {}: {e}", part.display())))?;
    if received != f.size {
        return Err(GuardError(format!(
            "download {}: got {received} bytes, expected {}",
            f.path, f.size
        )));
    }
    let digest = hex::encode(hasher.finalize());
    if !digest.eq_ignore_ascii_case(&f.sha256) {
        return Err(GuardError(format!("download {}: sha256 mismatch", f.path)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_are_pinned_and_paths_are_contained() {
        for s in [ModelSpec::privacy_filter(), ModelSpec::injection_guard()] {
            s.validate().unwrap();
        }
        for bad in ["../x", "/etc/passwd", "a/../../b", "", "a\\b", "./a"] {
            assert!(relative_path(bad).is_err(), "{bad}");
        }
        let mut s = ModelSpec::injection_guard();
        s.revision = "main".into();
        assert!(s.dir_in(Path::new("/c")).is_err());
        let mut s = ModelSpec::injection_guard();
        s.repo = "../evil".into();
        assert!(s.dir_in(Path::new("/c")).is_err());
    }
}
