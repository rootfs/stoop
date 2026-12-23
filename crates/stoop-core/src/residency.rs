//! The model residency plan (design §9.4): which models stay resident on the
//! shared model server, which role each fills, and what gives way when they
//! do not all fit. `plan_residency` is pure; `apply` enforces a plan through
//! a [`ModelServer`].

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio_util::sync::CancellationToken;

use crate::model::{ModelError, ModelResult};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Pressure {
    #[default]
    Normal,
    Warning,
    Critical,
}

/// Unified memory and what the server reports about its own use.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryTelemetry {
    pub unified_bytes: u64,
    /// Memory the OS could hand out now without swapping.
    pub available_bytes: u64,
    pub pressure: Pressure,
    /// The most the server lets its models occupy.
    pub server_ceiling_bytes: Option<u64>,
    /// What the server's resident models occupy now.
    pub server_resident_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentModel {
    pub id: String,
    pub bytes: Option<u64>,
    pub pinned: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerCaps {
    /// Models can be pinned so the server never evicts them.
    pub pin: bool,
    pub load: bool,
    pub unload: bool,
    /// `resident()` and `memory()` report server-side figures.
    pub telemetry: bool,
    /// Idle models are unloaded after this long, if the server does that.
    pub idle_timeout: Option<Duration>,
}

/// A model server whose residency can be managed.
#[async_trait]
pub trait ModelServer: Send + Sync {
    async fn capabilities(&self) -> ModelResult<ServerCaps>;
    /// Models loaded now.
    async fn resident(&self) -> ModelResult<Vec<ResidentModel>>;
    async fn memory(&self) -> ModelResult<MemoryTelemetry>;
    /// Loads `model` (a no-op when resident); returns the time it took.
    async fn load(&self, model: &str) -> ModelResult<Duration>;
    async fn unload(&self, model: &str) -> ModelResult<()>;
    /// Pins or unpins `model`. `ModelError::Unsupported` means the caller
    /// must keep it warm with [`ModelServer::keep_alive`] instead.
    async fn pin(&self, model: &str, pinned: bool) -> ModelResult<()>;
    /// The cheapest request that counts as use of `model`.
    async fn keep_alive(&self, model: &str) -> ModelResult<()>;
}

/// What a candidate model can be used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Use {
    /// The reply/action model.
    Reply,
    /// The tier-2 alignment reviewer.
    Guard,
    Voice,
    /// Useful but not needed by a turn (for example embeddings).
    Extra,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Candidate {
    pub model: String,
    pub serves: Use,
    /// BCP-47 languages a voice speaks.
    #[serde(default)]
    pub languages: Vec<String>,
    /// Higher is better among candidates with the same use.
    pub quality: u32,
}

/// Calibrated figures for one model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelFigures {
    pub resident_bytes: u64,
    pub cold_load_ms: Option<f64>,
    pub warm_first_token_ms: Option<f64>,
    pub tokens_per_s: Option<f64>,
    /// Seconds of synthesis per second of speech.
    pub tts_rtf: Option<f64>,
}

/// The guard and the reply model running together on the shared GPU.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Contention {
    /// Reply tokens/s alone divided by tokens/s while the guard runs.
    pub reply_slowdown: f64,
    /// The voice's real-time factor while the guard runs.
    pub voice_rtf_with_guard: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Measurements {
    pub models: BTreeMap<String, ModelFigures>,
    pub contention: Option<Contention>,
}

/// Memory the plan may use. Every figure is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    /// What the server may occupy: unified memory minus what everything else
    /// uses and the OS headroom, capped by the server's own ceiling.
    pub limit_bytes: u64,
    /// KV cache for the longest expected context.
    pub kv_headroom_bytes: u64,
    /// Never-degraded safety components in the app process (tier-1
    /// classifiers; policy and provenance are negligible).
    pub safety_floor_bytes: u64,
}

impl Budget {
    pub fn from_telemetry(t: &MemoryTelemetry, os_headroom_bytes: u64, kv_headroom_bytes: u64, safety_floor_bytes: u64) -> Self {
        let server = t.server_resident_bytes.unwrap_or(0);
        let others = t.unified_bytes.saturating_sub(t.available_bytes).saturating_sub(server);
        let system = t.unified_bytes.saturating_sub(others).saturating_sub(os_headroom_bytes);
        let limit_bytes = t.server_ceiling_bytes.map_or(system, |c| c.min(system));
        Self { limit_bytes, kv_headroom_bytes, safety_floor_bytes }
    }

    /// What resident models may occupy with actions enabled.
    pub fn for_actions(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.kv_headroom_bytes).saturating_sub(self.safety_floor_bytes)
    }

    /// What resident models may occupy when the assistant only talks.
    pub fn for_talk(&self) -> u64 {
        self.limit_bytes.saturating_sub(self.kv_headroom_bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Guard {
    Dedicated(String),
    /// Tier 2 runs on the reply model under a policy prompt.
    SharedWithReply,
    /// Actions are disabled, so nothing reviews them.
    None,
}

/// One step down the fixed degradation order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "step")]
pub enum Degradation {
    /// 1. An idle extra is not kept resident.
    DropExtra { model: String },
    /// 2. Tier 2 is served by the reply model.
    GuardSharesReply { guard: String },
    /// 3. A smaller voice.
    SmallerVoice { from: String, to: String },
    /// 4. A smaller quantisation of the reply model.
    SmallerReply { from: String, to: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Full,
    /// The never-degraded safety floor does not fit: actions are disabled.
    TalkOnly,
    /// Not even a reply model and a voice fit.
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    pub mode: Mode,
    pub reply: Option<String>,
    pub guard: Guard,
    /// Active language → voice model.
    pub voices: BTreeMap<String, String>,
    /// Kept resident (pinned or kept warm). Every model a turn can use is here.
    pub resident: Vec<String>,
    /// Candidates the plan does not keep.
    pub unload: Vec<String>,
    pub steps: Vec<Degradation>,
    pub resident_bytes: u64,
    pub usable_bytes: u64,
    /// Run tier-2 calls only between speech chunks.
    pub serialize_guard: bool,
    /// Active languages no voice speaks.
    pub missing_voices: Vec<String>,
    /// Candidates skipped because they have no measured size.
    pub unmeasured: Vec<String>,
}

/// A voice whose real-time factor under guard load reaches this stutters.
pub const STUTTER_RTF: f64 = 0.8;
/// Without a voice figure, a reply slowed this much is treated the same way.
pub const STUTTER_SLOWDOWN: f64 = 2.0;

struct State<'a> {
    reply: &'a Candidate,
    guard: Option<&'a Candidate>,
    voices: BTreeMap<String, &'a Candidate>,
    extras: Vec<&'a Candidate>,
}

impl State<'_> {
    fn models(&self, with_guard: bool) -> BTreeSet<&str> {
        let mut s: BTreeSet<&str> = [self.reply.model.as_str()].into();
        if with_guard && let Some(g) = self.guard {
            s.insert(&g.model);
        }
        s.extend(self.voices.values().map(|v| v.model.as_str()));
        s.extend(self.extras.iter().map(|e| e.model.as_str()));
        s
    }
}

fn speaks(c: &Candidate, lang: &str) -> bool {
    c.languages.iter().any(|l| l.eq_ignore_ascii_case(lang) || l == "*")
}

/// The highest-quality role assignment whose resident set fits `budget`,
/// stepping down the fixed degradation order of design §9.4 until it does.
pub fn plan_residency(budget: &Budget, active_languages: &[String], candidates: &[Candidate], m: &Measurements) -> Plan {
    let size = |c: &str| m.models.get(c).map_or(0, |f| f.resident_bytes);
    let total = |s: &BTreeSet<&str>| s.iter().map(|c| size(c)).sum::<u64>();
    let (measured, unmeasured): (Vec<&Candidate>, Vec<&Candidate>) =
        candidates.iter().partition(|c| m.models.get(&c.model).is_some_and(|f| f.resident_bytes > 0));
    // Best first; equal quality prefers the smaller model.
    let ranked = |u: Use| {
        let mut v: Vec<&Candidate> = measured.iter().copied().filter(|c| c.serves == u).collect();
        v.sort_by(|a, b| b.quality.cmp(&a.quality).then(size(&a.model).cmp(&size(&b.model))));
        v
    };
    let (replies, guards, voices) = (ranked(Use::Reply), ranked(Use::Guard), ranked(Use::Voice));
    let mut plan = Plan {
        mode: Mode::Unavailable,
        reply: None,
        guard: Guard::None,
        voices: BTreeMap::new(),
        resident: Vec::new(),
        unload: Vec::new(),
        steps: Vec::new(),
        resident_bytes: 0,
        usable_bytes: budget.for_actions(),
        serialize_guard: false,
        missing_voices: Vec::new(),
        unmeasured: unmeasured.iter().map(|c| c.model.clone()).collect(),
    };
    let Some(&reply) = replies.first() else {
        plan.unload = measured.iter().map(|c| c.model.clone()).collect();
        return plan;
    };

    let mut chosen = BTreeMap::new();
    for lang in active_languages {
        match voices.iter().find(|v| speaks(v, lang)) {
            Some(v) => {
                chosen.insert(lang.clone(), *v);
            }
            None => plan.missing_voices.push(lang.clone()),
        }
    }
    // Voices for languages not in use are extras; an unchosen variant for an
    // active language is never used, so it is not kept at all.
    let mut extras: Vec<&Candidate> = measured
        .iter()
        .copied()
        .filter(|c| c.serves == Use::Extra || (c.serves == Use::Voice && !active_languages.iter().any(|l| speaks(c, l))))
        .collect();
    // Within one step, the largest goes first so the fewest are dropped.
    extras.sort_by_key(|c| std::cmp::Reverse(size(&c.model)));
    let mut st = State { reply, guard: guards.first().copied(), voices: chosen, extras };
    let fits = |st: &State, with_guard: bool, limit: u64| total(&st.models(with_guard)) <= limit;
    let limit = budget.for_actions();

    // 1. Idle extras.
    while !fits(&st, true, limit) && !st.extras.is_empty() {
        let e = st.extras.remove(0);
        plan.steps.push(Degradation::DropExtra { model: e.model.clone() });
    }
    // 2. Tier 2 on the reply model.
    if !fits(&st, true, limit)
        && let Some(g) = st.guard.take()
    {
        plan.steps.push(Degradation::GuardSharesReply { guard: g.model.clone() });
    }
    // 3. Smaller voices, the largest first, one notch at a time.
    while !fits(&st, true, limit) {
        let mut current: Vec<&Candidate> = st.voices.values().copied().collect();
        current.sort_by_key(|v| std::cmp::Reverse(size(&v.model)));
        current.dedup_by(|a, b| a.model == b.model);
        let step = current.iter().find_map(|from| {
            let langs: Vec<String> = st.voices.iter().filter(|(_, v)| v.model == from.model).map(|(l, _)| l.clone()).collect();
            let to = voices.iter().find(|v| size(&v.model) < size(&from.model) && langs.iter().all(|l| speaks(v, l)))?;
            Some((*from, *to, langs))
        });
        let Some((from, to, langs)) = step else { break };
        for l in langs {
            st.voices.insert(l, to);
        }
        plan.steps.push(Degradation::SmallerVoice { from: from.model.clone(), to: to.model.clone() });
    }
    // 4. A smaller quantisation of the reply model.
    while !fits(&st, true, limit) {
        let Some(to) = replies.iter().find(|r| size(&r.model) < size(&st.reply.model)) else { break };
        plan.steps.push(Degradation::SmallerReply { from: st.reply.model.clone(), to: to.model.clone() });
        st.reply = to;
    }

    let with_guard = if fits(&st, true, limit) {
        plan.mode = Mode::Full;
        plan.guard = st.guard.map_or(Guard::SharedWithReply, |g| Guard::Dedicated(g.model.clone()));
        true
    } else if fits(&st, false, budget.for_talk()) {
        // The safety floor is never shrunk; without it, nothing may act.
        st.guard = None;
        plan.mode = Mode::TalkOnly;
        plan.usable_bytes = budget.for_talk();
        false
    } else {
        plan.unload = measured.iter().map(|c| c.model.clone()).collect();
        return plan;
    };
    let resident = st.models(with_guard);
    plan.resident_bytes = total(&resident);
    plan.reply = Some(st.reply.model.clone());
    plan.voices = st.voices.iter().map(|(l, v)| (l.clone(), v.model.clone())).collect();
    plan.unload = measured.iter().map(|c| c.model.clone()).filter(|c| !resident.contains(c.as_str())).collect::<BTreeSet<_>>().into_iter().collect();
    plan.resident = resident.into_iter().map(str::to_owned).collect();
    plan.serialize_guard = plan.mode == Mode::Full
        && m.contention.as_ref().is_some_and(|c| {
            c.voice_rtf_with_guard.map_or(c.reply_slowdown >= STUTTER_SLOWDOWN, |r| r >= STUTTER_RTF)
        });
    plan
}

impl Plan {
    /// The one sentence the user hears when the plan changes what they get.
    pub fn notice(&self) -> Option<&'static str> {
        match self.mode {
            Mode::Unavailable => Some("There isn't enough free memory to run my models right now."),
            Mode::TalkOnly => Some("Memory is too short for my safety checks, so I'll talk but won't act on your computer."),
            Mode::Full if self.steps.iter().any(|s| matches!(s, Degradation::SmallerReply { .. })) => {
                Some("Memory is short, so I'm using a smaller model and may be less capable.")
            }
            Mode::Full if self.steps.iter().any(|s| matches!(s, Degradation::SmallerVoice { .. })) => {
                Some("Memory is short, so I'm using a lighter voice.")
            }
            Mode::Full => None,
        }
    }

    /// Same models in the same roles.
    pub fn same_assignment(&self, other: &Plan) -> bool {
        (&self.mode, &self.reply, &self.guard, &self.voices, &self.resident)
            == (&other.mode, &other.reply, &other.guard, &other.voices, &other.resident)
    }
}

/// A first token this far above the calibrated warm figure means the model
/// was evicted and reloaded.
pub fn eviction_suspected(warm_first_token: Duration, observed: Duration) -> bool {
    observed > (warm_first_token * 4).max(warm_first_token + Duration::from_millis(750))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Replan {
    /// The plan still fits: pin the evicted model again.
    Repin(String),
    /// Memory shrank: the new plan steps down (or back up) the order.
    Replace(Plan),
}

/// Re-plans after `evicted` was found cold, with a budget from live telemetry.
pub fn replan(current: &Plan, evicted: &str, budget: &Budget, active_languages: &[String], candidates: &[Candidate], m: &Measurements) -> Replan {
    let next = plan_residency(budget, active_languages, candidates, m);
    if next.same_assignment(current) { Replan::Repin(evicted.to_owned()) } else { Replan::Replace(next) }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Applied {
    pub pinned: Vec<String>,
    /// Kept resident by warm requests every `keep_alive_every`.
    pub keep_alive: Vec<String>,
    pub keep_alive_every: Duration,
    pub unloaded: Vec<String>,
}

/// Without an idle timeout, warm requests still keep a model at the recent
/// end of a server's least-recently-used eviction order.
pub const DEFAULT_KEEP_ALIVE: Duration = Duration::from_secs(120);

/// Unloads, loads and pins per `plan`. Models outside the plan's candidates
/// are left alone. Unloading first keeps the loads from making the server
/// evict; the unload list never contains a hot-path model.
pub async fn apply(server: &dyn ModelServer, plan: &Plan) -> ModelResult<Applied> {
    let caps = server.capabilities().await?;
    let every = caps.idle_timeout.map_or(DEFAULT_KEEP_ALIVE, |t| (t / 2).min(DEFAULT_KEEP_ALIVE));
    let mut out = Applied { keep_alive_every: every, ..Applied::default() };
    let resident: BTreeSet<String> = server.resident().await?.into_iter().map(|r| r.id).collect();
    for m in &plan.unload {
        if resident.contains(m) {
            if caps.pin {
                let _ = server.pin(m, false).await;
            }
            server.unload(m).await?;
            out.unloaded.push(m.clone());
        }
    }
    for m in &plan.resident {
        server.load(m).await?;
        match if caps.pin { server.pin(m, true).await } else { Err(ModelError::Unsupported("pin".into())) } {
            Ok(()) => out.pinned.push(m.clone()),
            Err(ModelError::Unsupported(_)) => out.keep_alive.push(m.clone()),
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

/// Sends a warm request to each model every `every` until cancelled.
pub async fn keep_warm(server: &dyn ModelServer, models: &[String], every: Duration, cancel: CancellationToken) {
    let mut tick = tokio::time::interval(every);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            () = cancel.cancelled() => return,
            _ = tick.tick() => {}
        }
        for m in models {
            if let Err(e) = server.keep_alive(m).await {
                tracing::warn!(model = %m, error = %e, "keep-alive failed");
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
