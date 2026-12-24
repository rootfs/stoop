//! Talk to your Mac and have it done.
//!
//! GitHub Copilot CLI does the thinking ([`brain`]): models, conversation,
//! compaction, MCP. This Mac does what must be here: it listens and speaks
//! (`stoop_app::talk`), acts under guard ([`hands`]), and decides what may
//! leave ([`boundary`]). [`assistant`] joins them.

pub mod aside;
pub mod assistant;
pub mod boundary;
pub mod brain;
pub mod config;
pub mod crew;
pub mod doing;
pub mod given;
pub mod hands;
pub mod judge;
pub mod level;
pub mod notice;
pub mod path;
pub mod phone;
pub mod shorter;
pub mod told;
pub mod ui;
