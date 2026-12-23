//! Environment calibration (design §9.2): `Probe`s measure one aspect each,
//! results live in an `EnvironmentProfile` keyed by a fingerprint of the
//! setup, and change events invalidate only the aspects that depend on them.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio_util::sync::CancellationToken;

/// One calibrated aspect of the environment (design §9.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Aspect {
    AudioRoute,
    EchoPath,
    NoiseFloor,
    OutputLevel,
    DisplayGeometry,
    AccessibilityCoverage,
    UiSettle,
    ModelPerformance,
    ModelResidency,
    PermissionIdentity,
}

/// Something in the environment changed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChangeEvent {
    /// An audio device appeared, disappeared or became the default.
    Device,
    Display,
    /// An application was launched or updated.
    App,
    /// The set of served models (or one model's files) changed.
    Models,
    /// Low Power Mode or thermal pressure.
    PowerOrThermal,
    /// Other apps have held memory pressure high for a while.
    SustainedMemoryPressure,
    /// A model was found not resident during a turn (design §9.4).
    ColdLoad { model: String },
    Launch,
}

impl ChangeEvent {
    /// The aspects this change invalidates.
    pub fn invalidates(&self) -> &'static [Aspect] {
        use Aspect::*;
        match self {
            ChangeEvent::Device => &[AudioRoute, EchoPath, NoiseFloor, OutputLevel],
            ChangeEvent::Display => &[DisplayGeometry],
            ChangeEvent::App => &[AccessibilityCoverage, UiSettle],
            ChangeEvent::Models => &[ModelPerformance, ModelResidency],
            ChangeEvent::PowerOrThermal => &[ModelPerformance],
            ChangeEvent::SustainedMemoryPressure | ChangeEvent::ColdLoad { .. } => &[ModelResidency],
            ChangeEvent::Launch => &[PermissionIdentity],
        }
    }
}

/// Identifies a setup: the device ids, the display layout and the model set.
/// Order-insensitive within each group.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Fingerprint(pub String);

impl Fingerprint {
    pub fn of(devices: &[&str], displays: &[&str], models: &[&str]) -> Self {
        let mut h = Sha256::new();
        for (tag, group) in [("devices", devices), ("displays", displays), ("models", models)] {
            let mut g: Vec<&str> = group.to_vec();
            g.sort_unstable();
            g.dedup();
            h.update(tag.as_bytes());
            for item in g {
                h.update((item.len() as u64).to_le_bytes());
                h.update(item.as_bytes());
            }
        }
        Self(hex::encode(&h.finalize()[..16]))
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Measured {
    /// Seconds since the Unix epoch.
    pub at: u64,
    pub value: serde_json::Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentProfile {
    pub fingerprint: Fingerprint,
    #[serde(default)]
    pub aspects: BTreeMap<Aspect, Measured>,
}

#[derive(Debug, thiserror::Error)]
pub enum CalibrationError {
    #[error("probe failed: {0}")]
    Probe(String),
    #[error("cancelled")]
    Cancelled,
    #[error("profile store: {0}")]
    Store(String),
}

impl EnvironmentProfile {
    pub fn new(fingerprint: Fingerprint) -> Self {
        Self { fingerprint, aspects: BTreeMap::new() }
    }

    pub fn get<T: DeserializeOwned>(&self, aspect: Aspect) -> Option<T> {
        self.aspects.get(&aspect).and_then(|m| serde_json::from_value(m.value.clone()).ok())
    }

    pub fn set<T: Serialize>(&mut self, aspect: Aspect, value: &T) -> Result<(), CalibrationError> {
        let value = serde_json::to_value(value).map_err(|e| CalibrationError::Probe(e.to_string()))?;
        self.aspects.insert(aspect, Measured { at: now(), value });
        Ok(())
    }

    /// Drops what `event` invalidates; returns the dropped aspects.
    pub fn invalidate(&mut self, event: &ChangeEvent) -> Vec<Aspect> {
        event.invalidates().iter().copied().filter(|a| self.aspects.remove(a).is_some()).collect()
    }

    /// The profile for a setup that differs from this one by `event`: a
    /// stored profile for `fingerprint` wins; otherwise everything `event`
    /// does not touch carries over.
    #[must_use]
    pub fn moved_to(&self, fingerprint: Fingerprint, event: &ChangeEvent, stored: Option<EnvironmentProfile>) -> Self {
        if let Some(p) = stored.filter(|p| p.fingerprint == fingerprint) {
            return p;
        }
        let mut p = Self { fingerprint, aspects: self.aspects.clone() };
        p.invalidate(event);
        p
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Profiles on disk, one JSON file per fingerprint.
#[derive(Debug, Clone)]
pub struct ProfileStore {
    dir: PathBuf,
}

impl ProfileStore {
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    fn path(&self, fp: &Fingerprint) -> PathBuf {
        self.dir.join(format!("{}.json", fp.0))
    }

    pub fn load(&self, fp: &Fingerprint) -> Option<EnvironmentProfile> {
        let bytes = std::fs::read(self.path(fp)).ok()?;
        serde_json::from_slice::<EnvironmentProfile>(&bytes).ok().filter(|p| &p.fingerprint == fp)
    }

    pub fn save(&self, p: &EnvironmentProfile) -> Result<(), CalibrationError> {
        let err = |e: &dyn std::fmt::Display| CalibrationError::Store(e.to_string());
        std::fs::create_dir_all(&self.dir).map_err(|e| err(&e))?;
        let bytes = serde_json::to_vec_pretty(p).map_err(|e| err(&e))?;
        let path = self.path(&p.fingerprint);
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, bytes).map_err(|e| err(&e))?;
        std::fs::rename(&tmp, &path).map_err(|e| err(&e))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

/// Measures one aspect using only platform and model traits.
#[async_trait]
pub trait Probe: Send + Sync {
    fn aspect(&self) -> Aspect;
    async fn measure(&self, cancel: CancellationToken) -> Result<serde_json::Value, CalibrationError>;
}

#[derive(Default, Clone)]
pub struct Calibrator {
    probes: Vec<Arc<dyn Probe>>,
}

impl std::fmt::Debug for Calibrator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let aspects: Vec<Aspect> = self.probes.iter().map(|p| p.aspect()).collect();
        f.debug_struct("Calibrator").field("probes", &aspects).finish()
    }
}

impl Calibrator {
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with(mut self, probe: Arc<dyn Probe>) -> Self {
        self.probes.push(probe);
        self
    }

    /// Runs the probes whose aspect is missing from `profile`, one at a time
    /// (model probes contend for the GPU). Failures leave the aspect missing
    /// so the next run retries it.
    pub async fn run(
        &self,
        profile: &mut EnvironmentProfile,
        cancel: &CancellationToken,
    ) -> Vec<(Aspect, Result<(), CalibrationError>)> {
        let mut out = Vec::new();
        for p in &self.probes {
            let aspect = p.aspect();
            if profile.aspects.contains_key(&aspect) {
                continue;
            }
            if cancel.is_cancelled() {
                out.push((aspect, Err(CalibrationError::Cancelled)));
                continue;
            }
            let r = p.measure(cancel.child_token()).await.map(|value| {
                profile.aspects.insert(aspect, Measured { at: now(), value });
            });
            if let Err(e) = &r {
                tracing::warn!(?aspect, error = %e, "calibration probe failed");
            }
            out.push((aspect, r));
        }
        out
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Count(Aspect, Arc<AtomicUsize>);

    #[async_trait]
    impl Probe for Count {
        fn aspect(&self) -> Aspect {
            self.0
        }
        async fn measure(&self, _: CancellationToken) -> Result<serde_json::Value, CalibrationError> {
            Ok(serde_json::json!(self.1.fetch_add(1, Ordering::SeqCst)))
        }
    }

    #[test]
    fn fingerprint_ignores_order_but_not_grouping() {
        let a = Fingerprint::of(&["mic", "spk"], &["d1"], &["m"]);
        assert_eq!(a, Fingerprint::of(&["spk", "mic"], &["d1"], &["m"]));
        assert_ne!(a, Fingerprint::of(&["mic"], &["spk", "d1"], &["m"]));
    }

    #[tokio::test]
    async fn events_invalidate_only_their_aspects_and_only_those_are_remeasured() {
        let n = Arc::new(AtomicUsize::new(0));
        let cal = Calibrator::new()
            .with(Arc::new(Count(Aspect::AudioRoute, n.clone())))
            .with(Arc::new(Count(Aspect::ModelResidency, n.clone())));
        let mut p = EnvironmentProfile::new(Fingerprint::of(&[], &[], &[]));
        let cancel = CancellationToken::new();
        cal.run(&mut p, &cancel).await;
        assert_eq!(n.load(Ordering::SeqCst), 2);
        assert_eq!(p.invalidate(&ChangeEvent::ColdLoad { model: "m".into() }), vec![Aspect::ModelResidency]);
        assert!(p.aspects.contains_key(&Aspect::AudioRoute));
        cal.run(&mut p, &cancel).await;
        assert_eq!(n.load(Ordering::SeqCst), 3);
        assert_eq!(p.get::<usize>(Aspect::ModelResidency), Some(2));
    }

    #[test]
    fn a_known_setup_loads_its_stored_profile_otherwise_unaffected_aspects_carry_over() {
        let dir = std::env::current_dir().unwrap().join("target-profile-test");
        let store = ProfileStore::new(&dir);
        let office = Fingerprint::of(&["display-mic"], &["studio"], &["m"]);
        let mut known = EnvironmentProfile::new(office.clone());
        known.set(Aspect::AudioRoute, &"display").unwrap();
        store.save(&known).unwrap();

        let mut here = EnvironmentProfile::new(Fingerprint::of(&["builtin"], &[], &["m"]));
        here.set(Aspect::AudioRoute, &"builtin").unwrap();
        here.set(Aspect::ModelResidency, &1).unwrap();
        let docked = here.moved_to(office.clone(), &ChangeEvent::Device, store.load(&office));
        assert_eq!(docked.get::<String>(Aspect::AudioRoute).as_deref(), Some("display"));

        let elsewhere = Fingerprint::of(&["usb"], &[], &["m"]);
        let moved = here.moved_to(elsewhere.clone(), &ChangeEvent::Device, store.load(&elsewhere));
        assert_eq!(moved.get::<String>(Aspect::AudioRoute), None);
        assert_eq!(moved.get::<i32>(Aspect::ModelResidency), Some(1));
        std::fs::remove_dir_all(dir).unwrap();
    }
}
