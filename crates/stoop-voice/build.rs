//! MLX asks at run time which macOS it is on, with a function of clang's
//! runtime, which rustc does not link by itself.
#![allow(clippy::print_stdout)]

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let target = |k: &str| std::env::var(k).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "macos" || target("CARGO_CFG_TARGET_ARCH") != "aarch64" {
        return;
    }
    let dir = std::process::Command::new("xcrun").args(["clang", "--print-runtime-dir"]).output();
    if let Some(dir) = dir.ok().and_then(|o| String::from_utf8(o.stdout).ok()) {
        println!("cargo:rustc-link-search=native={}", dir.trim());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }
}
