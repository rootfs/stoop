//! The assistant as a library, for the `stoop` command and for other
//! crates (the demo rig): building the full stack and running a spoken
//! conversation with [`talk::run`].

#[cfg(target_os = "macos")]
pub mod identity;
#[cfg(target_os = "macos")]
pub mod demo;
pub mod paths;
#[cfg(target_os = "macos")]
pub mod permissions;
pub mod scope;
pub mod speech;
pub mod stack;
mod stop;
pub mod talk;
pub mod term;
pub mod wake;
pub mod whose;
