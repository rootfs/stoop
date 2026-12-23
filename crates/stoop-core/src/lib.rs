//! Stoop core: the agent loop, model roles and the safety gate. No OS APIs;
//! everything platform-specific arrives through `stoop-platform` traits.

pub mod agent;
pub mod calibration;
pub mod memory;
pub mod model;
pub mod residency;
pub mod safety;
pub mod transport;
