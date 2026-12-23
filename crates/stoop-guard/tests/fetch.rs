//! Cache verification without network access.

use std::path::PathBuf;

use sha2::{Digest, Sha256};
use stoop_guard::fetch::{FetchOptions, ModelFile, ModelSpec, fetch_with, verify};

fn scratch(name: &str) -> PathBuf {
    let dir =
        PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

#[tokio::test]
async fn cached_files_are_verified_and_corruption_is_an_error() {
    let root = scratch("fetch");
    let body = b"hello model";
    let spec = ModelSpec {
        repo: "a/b".into(),
        revision: "0123456789abcdef0123456789abcdef01234567".into(),
        files: vec![ModelFile::new(
            "onnx/m.onnx",
            &hex::encode(Sha256::digest(body)),
            body.len() as u64,
        )],
    };
    let dir = spec.dir_in(&root).unwrap();
    std::fs::create_dir_all(dir.join("onnx")).unwrap();
    let file = dir.join("onnx/m.onnx");
    std::fs::write(&file, body).unwrap();
    verify(&spec, &dir).await.unwrap();

    // Valid cached files are not downloaded again, so this unroutable
    // endpoint is never contacted.
    let offline = FetchOptions {
        endpoint: "https://invalid.invalid".into(),
        ..FetchOptions::default()
    };
    assert_eq!(fetch_with(&spec, &root, &offline).await.unwrap(), dir);

    // Same size, one byte flipped.
    std::fs::write(&file, b"hello modeL").unwrap();
    assert!(verify(&spec, &dir).await.is_err());
    // A corrupt file forces a re-download, which fails here: an error, not a pass.
    assert!(fetch_with(&spec, &root, &offline).await.is_err());
    assert!(
        !file
            .with_file_name(format!("m.onnx.part-{}", std::process::id()))
            .exists()
    );
    std::fs::write(&file, b"hello").unwrap();
    assert!(verify(&spec, &dir).await.is_err());

    let plain = FetchOptions {
        endpoint: "http://huggingface.co".into(),
        ..FetchOptions::default()
    };
    assert!(fetch_with(&spec, &root, &plain).await.is_err());
    let _ = std::fs::remove_dir_all(&root);
}
