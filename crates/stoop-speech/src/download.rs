//! Model files: pinned downloads verified by SHA-256.

use std::path::{Path, PathBuf};

use futures::StreamExt;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::SpeechError;

/// A model file pinned to an immutable URL and its SHA-256 digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelAsset {
    pub file_name: &'static str,
    pub url: &'static str,
    /// Lower-case hex SHA-256 of the file.
    pub sha256: &'static str,
    pub size: u64,
}

/// Smart Turn v3.2, CPU (int8) build, BSD-2-Clause, pinned to its commit on
/// the Hugging Face hub.
pub const SMART_TURN_V3_2_CPU: ModelAsset = ModelAsset {
    file_name: "smart-turn-v3.2-cpu.onnx",
    url: "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
    sha256: "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
    size: 8_679_182,
};

/// Smart Turn v3.2, full-precision build for GPU / CoreML execution.
pub const SMART_TURN_V3_2_GPU: ModelAsset = ModelAsset {
    file_name: "smart-turn-v3.2-gpu.onnx",
    url: "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-gpu.onnx",
    sha256: "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be",
    size: 32_411_198,
};

/// CAM++ of 3D-Speaker, trained on Chinese and English speakers, Apache-2.0,
/// as sherpa-onnx publishes it.
pub const SPEAKER_CAMPPLUS: ModelAsset = ModelAsset {
    file_name: "3dspeaker-campplus-zh-en.onnx",
    url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx",
    sha256: "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
    size: 28_281_165,
};

/// SHA-256 of a file, as lower-case hex.
pub async fn sha256_file(path: &Path) -> Result<String, SpeechError> {
    let bytes = tokio::fs::read(path)
        .await
        .map_err(|e| SpeechError::io(path, e))?;
    Ok(hex::encode(Sha256::digest(&bytes)))
}

/// Returns the path of `asset` inside `dir`, downloading it first if it is
/// missing or does not match its digest. The download is written to a
/// temporary name in `dir`, verified, then renamed into place, so a partial
/// or corrupted file is never used.
pub async fn ensure_model(asset: &ModelAsset, dir: &Path) -> Result<PathBuf, SpeechError> {
    let path = dir.join(asset.file_name);
    if tokio::fs::try_exists(&path).await.unwrap_or(false) {
        if sha256_file(&path).await? == asset.sha256 {
            return Ok(path);
        }
        tracing::warn!(path = %path.display(), "model file does not match its digest; downloading it again");
    }
    tokio::fs::create_dir_all(dir)
        .await
        .map_err(|e| SpeechError::io(dir, e))?;
    let partial = dir.join(format!(".{}.partial", asset.file_name));
    let result = download(asset, &partial).await;
    if let Err(e) = result {
        let _ = tokio::fs::remove_file(&partial).await;
        return Err(e);
    }
    tokio::fs::rename(&partial, &path)
        .await
        .map_err(|e| SpeechError::io(&path, e))?;
    Ok(path)
}

async fn download(asset: &ModelAsset, to: &Path) -> Result<(), SpeechError> {
    let http = |e: reqwest::Error| SpeechError::Download(format!("{}: {e}", asset.url));
    let resp = reqwest::get(asset.url)
        .await
        .map_err(http)?
        .error_for_status()
        .map_err(http)?;
    let mut file = tokio::fs::File::create(to)
        .await
        .map_err(|e| SpeechError::io(to, e))?;
    let mut hasher = Sha256::new();
    let mut len = 0u64;
    let mut body = resp.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(http)?;
        len += chunk.len() as u64;
        if len > asset.size.saturating_mul(2) {
            return Err(SpeechError::Download(format!(
                "{} is larger than expected",
                asset.url
            )));
        }
        hasher.update(&chunk);
        file.write_all(&chunk)
            .await
            .map_err(|e| SpeechError::io(to, e))?;
    }
    file.flush().await.map_err(|e| SpeechError::io(to, e))?;
    file.sync_all().await.map_err(|e| SpeechError::io(to, e))?;
    let actual = hex::encode(hasher.finalize());
    if actual != asset.sha256 {
        return Err(SpeechError::Checksum {
            file: asset.file_name.to_owned(),
            expected: asset.sha256.to_owned(),
            actual,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn an_existing_verified_file_is_used_without_a_download() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        // lib.rs is not a model, but hashing a known file exercises the path
        // that skips the network.
        let digest = sha256_file(&dir.join("lib.rs")).await.unwrap();
        let leaked: &'static str = Box::leak(digest.into_boxed_str());
        let asset = ModelAsset {
            file_name: "lib.rs",
            url: "http://127.0.0.1:9/never",
            sha256: leaked,
            size: 1,
        };
        assert_eq!(
            ensure_model(&asset, &dir).await.unwrap(),
            dir.join("lib.rs")
        );
    }

    /// A scratch directory inside the build's target directory.
    fn scratch(name: &str) -> PathBuf {
        let exe = std::env::current_exe().unwrap();
        let dir = exe.parent().unwrap().join("stoop-speech-test").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    /// Serves `body` once per connection over plain HTTP.
    async fn serve(body: &'static [u8]) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = listener.accept().await {
                let mut buf = [0u8; 1024];
                let _ = tokio::io::AsyncReadExt::read(&mut s, &mut buf).await;
                let head = format!(
                    "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(head.as_bytes()).await;
                let _ = s.write_all(body).await;
            }
        });
        format!("http://{addr}/model.onnx")
    }

    #[tokio::test]
    async fn a_download_is_verified_before_it_is_used() {
        let url: &'static str = Box::leak(serve(b"model bytes").await.into_boxed_str());
        let good = hex::encode(Sha256::digest(b"model bytes"));
        let good: &'static str = Box::leak(good.into_boxed_str());

        let dir = scratch("verify");
        let bad = ModelAsset {
            file_name: "m.onnx",
            url,
            sha256: "00",
            size: 11,
        };
        let err = ensure_model(&bad, &dir).await.unwrap_err();
        assert!(matches!(err, SpeechError::Checksum { .. }), "{err}");
        assert!(!dir.join("m.onnx").exists() && !dir.join(".m.onnx.partial").exists());

        let ok = ModelAsset {
            sha256: good,
            ..bad
        };
        let path = ensure_model(&ok, &dir).await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"model bytes");

        // A corrupted file on disk is replaced.
        std::fs::write(&path, b"tampered").unwrap();
        ensure_model(&ok, &dir).await.unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), b"model bytes");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
