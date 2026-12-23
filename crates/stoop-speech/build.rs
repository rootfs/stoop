//! ONNX Runtime's prebuilt Apple archives always contain the CoreML provider,
//! which calls `__isPlatformVersionAtLeast` (emitted for `@available`). That
//! symbol lives in clang's builtins archive, which rustc's link line does not
//! include, so link it explicitly for Apple targets.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=STOOP_CLANG_RT_DIR");
    if env::var_os("CARGO_FEATURE_SMART_TURN").is_none() {
        return;
    }
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let abi = env::var("CARGO_CFG_TARGET_ABI").unwrap_or_default();
    let lib = match (os.as_str(), abi.as_str()) {
        ("macos", _) => "clang_rt.osx",
        ("ios", "sim") => "clang_rt.iossim",
        ("ios", _) => "clang_rt.ios",
        _ => return,
    };
    let dir = match env::var_os("STOOP_CLANG_RT_DIR") {
        Some(dir) => PathBuf::from(dir),
        None => match resource_dir() {
            Some(dir) => dir.join("lib").join("darwin"),
            None => {
                println!(
                    "cargo:warning=could not locate clang builtins; set STOOP_CLANG_RT_DIR if linking fails"
                );
                return;
            }
        },
    };
    if !dir.join(format!("lib{lib}.a")).is_file() {
        println!(
            "cargo:warning=lib{lib}.a not found in {}; set STOOP_CLANG_RT_DIR",
            dir.display()
        );
        return;
    }
    println!("cargo:rustc-link-search=native={}", dir.display());
    // `-bundle`: the iOS archives are universal, which rustc cannot unpack
    // into an rlib; the final link resolves them instead.
    println!("cargo:rustc-link-lib=static:-bundle={lib}");
}

fn resource_dir() -> Option<PathBuf> {
    let out = Command::new("xcrun")
        .args(["clang", "--print-resource-dir"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let dir = String::from_utf8(out.stdout).ok()?;
    Some(PathBuf::from(dir.trim()))
}
