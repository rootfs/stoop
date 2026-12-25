//! Safety and privacy: the action gate and its parts (design §8).

pub mod audit;
pub mod gate;
pub mod origin;
mod parcel;
pub mod policy;
pub mod provenance;

pub use audit::{AuditEntry, AuditSink, FileAudit};
pub use gate::{
    Cleared, ListRequest,
    AlignmentReviewer, Checks, Decision, Flag, Gate, GateConfig, GateOutcome, GuardError, GuardResult, InjectionDetector,
    PiiDetector, PiiKind, PiiSpan, Picture, ReviewRequest, ReviewVerdict, Sight, StepContext,
};
pub use origin::Origin;
pub use policy::{ActionClass, Effect, Policy, PolicyError, ProposedAction, TargetInfo};
pub use provenance::{Attribution, ProvenanceLedger, Trace};
