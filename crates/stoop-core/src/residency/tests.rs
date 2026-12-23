use std::sync::Mutex;

use proptest::prelude::*;

use super::*;

const GB: u64 = 1 << 30;

fn cand(model: &str, serves: Use, langs: &[&str], quality: u32) -> Candidate {
    Candidate { model: model.into(), serves, languages: langs.iter().map(|l| (*l).to_owned()).collect(), quality }
}

/// reply 40/20, guard 12, English voices 10/2, a French voice 3, embeddings 1.
fn setup() -> (Vec<Candidate>, Measurements) {
    let c = vec![
        cand("reply-8bit", Use::Reply, &[], 2),
        cand("reply-4bit", Use::Reply, &[], 1),
        cand("guard", Use::Guard, &[], 1),
        cand("voice-big", Use::Voice, &["en"], 3),
        cand("voice-small", Use::Voice, &["en"], 1),
        cand("voice-fr", Use::Voice, &["fr"], 2),
        cand("embed", Use::Extra, &[], 1),
    ];
    let sizes = [("reply-8bit", 40), ("reply-4bit", 20), ("guard", 12), ("voice-big", 10), ("voice-small", 2), ("voice-fr", 3), ("embed", 1)];
    let models = sizes.iter().map(|(m, g)| ((*m).to_owned(), ModelFigures { resident_bytes: g * GB, ..Default::default() })).collect();
    (c, Measurements { models, contention: None })
}

fn budget(gb: u64) -> Budget {
    // 2 GB of KV headroom and a 1 GB safety floor on top of `gb`.
    Budget { limit_bytes: (gb + 3) * GB, kv_headroom_bytes: 2 * GB, safety_floor_bytes: GB }
}

fn en() -> Vec<String> {
    vec!["en".into()]
}

fn plan(gb: u64) -> Plan {
    let (c, m) = setup();
    plan_residency(&budget(gb), &en(), &c, &m)
}

fn extra(m: &str) -> Degradation {
    Degradation::DropExtra { model: m.into() }
}

#[test]
fn everything_fits_so_nothing_degrades() {
    let p = plan(66);
    assert_eq!(p.mode, Mode::Full);
    assert_eq!(p.guard, Guard::Dedicated("guard".into()));
    assert_eq!(p.voices["en"], "voice-big");
    assert!(p.steps.is_empty());
    assert_eq!(p.resident, ["embed", "guard", "reply-8bit", "voice-big", "voice-fr"]);
    assert!(p.unload.contains(&"reply-4bit".to_owned()) && p.unload.contains(&"voice-small".to_owned()));
    assert_eq!(p.notice(), None);
}

#[test]
fn step_1_drops_idle_extras_largest_first_and_only_as_many_as_needed() {
    // The French voice is idle (only English is active).
    let p = plan(63);
    assert_eq!(p.steps, [extra("voice-fr")]);
    assert_eq!(p.guard, Guard::Dedicated("guard".into()));
    let p = plan(62);
    assert_eq!(p.steps, [extra("voice-fr"), extra("embed")]);
    assert_eq!(p.notice(), None);
}

#[test]
fn step_2_shares_the_reply_model_for_tier_2_only_after_extras_are_gone() {
    let p = plan(61);
    assert_eq!(p.steps, [extra("voice-fr"), extra("embed"), Degradation::GuardSharesReply { guard: "guard".into() }]);
    assert_eq!((p.mode, &p.guard), (Mode::Full, &Guard::SharedWithReply));
    assert_eq!(p.resident, ["reply-8bit", "voice-big"]);
    assert_eq!(p.notice(), None, "sharing the reply model is not user-visible");
}

#[test]
fn step_3_uses_a_smaller_voice() {
    let p = plan(45);
    assert_eq!(p.steps.len(), 4);
    assert_eq!(p.steps[3], Degradation::SmallerVoice { from: "voice-big".into(), to: "voice-small".into() });
    assert_eq!(p.voices["en"], "voice-small");
    assert_eq!(p.reply.as_deref(), Some("reply-8bit"));
    assert!(p.notice().is_some_and(|n| n.contains("voice")));
}

#[test]
fn step_4_uses_a_smaller_quantisation_of_the_reply_model_last() {
    let p = plan(30);
    assert_eq!(
        p.steps,
        [
            extra("voice-fr"),
            extra("embed"),
            Degradation::GuardSharesReply { guard: "guard".into() },
            Degradation::SmallerVoice { from: "voice-big".into(), to: "voice-small".into() },
            Degradation::SmallerReply { from: "reply-8bit".into(), to: "reply-4bit".into() },
        ]
    );
    assert_eq!((p.mode, p.reply.as_deref(), p.resident_bytes), (Mode::Full, Some("reply-4bit"), 22 * GB));
    assert!(p.notice().is_some_and(|n| n.contains("smaller model")));
}

#[test]
fn the_safety_floor_is_never_degraded_when_it_does_not_fit_actions_are_disabled() {
    // 22 GB of models fit in the talk budget but not alongside the floor.
    let b = Budget { limit_bytes: 24 * GB + GB / 2, kv_headroom_bytes: 2 * GB, safety_floor_bytes: GB };
    let (c, m) = setup();
    let p = plan_residency(&b, &en(), &c, &m);
    assert_eq!((p.mode, p.guard.clone()), (Mode::TalkOnly, Guard::None));
    assert_eq!(p.resident, ["reply-4bit", "voice-small"]);
    assert!(p.notice().is_some_and(|n| n.contains("won't act")));

    // A full plan always leaves the floor and the KV headroom free.
    for gb in 22..70 {
        let p = plan(gb);
        if p.mode == Mode::Full {
            assert!(p.resident_bytes + b.safety_floor_bytes + b.kv_headroom_bytes <= budget(gb).limit_bytes, "{gb}");
        }
    }
    let p = plan(10);
    assert_eq!((p.mode, p.resident.len()), (Mode::Unavailable, 0));
}

#[test]
fn unmeasured_models_are_never_planned_from_declared_sizes() {
    let (mut c, m) = setup();
    c.push(cand("mystery-reply", Use::Reply, &[], 9));
    let p = plan_residency(&budget(66), &en(), &c, &m);
    assert_eq!(p.reply.as_deref(), Some("reply-8bit"));
    assert_eq!(p.unmeasured, ["mystery-reply"]);
}

#[test]
fn a_language_without_a_voice_is_reported() {
    let (c, m) = setup();
    let p = plan_residency(&budget(66), &["en".into(), "ja".into()], &c, &m);
    assert_eq!(p.missing_voices, ["ja"]);
}

#[test]
fn guard_calls_are_serialised_only_where_speech_would_stutter() {
    let (c, mut m) = setup();
    m.contention = Some(Contention { reply_slowdown: 1.1, voice_rtf_with_guard: Some(0.3) });
    assert!(!plan_residency(&budget(66), &en(), &c, &m).serialize_guard);
    m.contention = Some(Contention { reply_slowdown: 1.1, voice_rtf_with_guard: Some(0.9) });
    assert!(plan_residency(&budget(66), &en(), &c, &m).serialize_guard);
    m.contention = Some(Contention { reply_slowdown: 2.5, voice_rtf_with_guard: None });
    assert!(plan_residency(&budget(66), &en(), &c, &m).serialize_guard);
}

#[test]
fn eviction_is_a_first_token_far_above_the_warm_figure() {
    let warm = Duration::from_millis(100);
    assert!(!eviction_suspected(warm, Duration::from_millis(300)));
    assert!(!eviction_suspected(warm, Duration::from_millis(840)));
    assert!(eviction_suspected(warm, Duration::from_millis(900)));
    assert!(eviction_suspected(Duration::from_secs(1), Duration::from_millis(4100)));
    assert!(!eviction_suspected(Duration::from_secs(1), Duration::from_millis(3900)));
}

#[test]
fn eviction_re_pins_when_the_plan_still_fits_and_steps_down_when_memory_shrank() {
    let (c, m) = setup();
    let t = MemoryTelemetry {
        unified_bytes: 128 * GB,
        available_bytes: 80 * GB,
        pressure: Pressure::Normal,
        server_ceiling_bytes: Some(77 * GB),
        server_resident_bytes: Some(40 * GB),
    };
    let b = Budget::from_telemetry(&t, 8 * GB, 2 * GB, GB);
    assert_eq!(b.limit_bytes, 77 * GB, "the server ceiling caps it");
    let p = plan_residency(&b, &en(), &c, &m);
    assert_eq!(p.mode, Mode::Full);
    assert_eq!(replan(&p, "guard", &b, &en(), &c, &m), Replan::Repin("guard".into()));

    // Another app took 50 GB.
    let squeezed = MemoryTelemetry { available_bytes: 30 * GB, pressure: Pressure::Warning, ..t };
    let b2 = Budget::from_telemetry(&squeezed, 8 * GB, 2 * GB, GB);
    assert_eq!(b2.limit_bytes, (128 - 58 - 8) * GB);
    match replan(&p, "guard", &b2, &en(), &c, &m) {
        Replan::Replace(next) => {
            assert!(next.steps.len() > p.steps.len());
            assert!(next.steps.contains(&Degradation::GuardSharesReply { guard: "guard".into() }));
        }
        r => panic!("expected a new plan, got {r:?}"),
    }
}

proptest! {
    /// No cold load on the hot path: every model a turn can use is resident,
    /// and the resident set fits the budget for its mode.
    #[test]
    fn every_role_model_is_resident_and_the_set_fits(gb in 0u64..80, kv in 0u64..8, floor in 0u64..4) {
        let (c, m) = setup();
        let b = Budget { limit_bytes: gb * GB, kv_headroom_bytes: kv * GB, safety_floor_bytes: floor * GB };
        let p = plan_residency(&b, &en(), &c, &m);
        let mut used: Vec<&String> = p.reply.iter().chain(p.voices.values()).collect();
        if let Guard::Dedicated(g) = &p.guard { used.push(g); }
        for u in used { prop_assert!(p.resident.contains(u), "{u} not resident"); }
        match p.mode {
            Mode::Full => {
                prop_assert!(p.resident_bytes <= b.for_actions());
                prop_assert!(p.guard != Guard::None);
            }
            Mode::TalkOnly => {
                prop_assert!(p.resident_bytes <= b.for_talk());
                prop_assert_eq!(&p.guard, &Guard::None);
            }
            Mode::Unavailable => prop_assert!(p.resident.is_empty()),
        }
        for r in &p.resident { prop_assert!(!p.unload.contains(r)); }
    }
}

#[derive(Default)]
struct FakeServer {
    pin: bool,
    resident: Vec<String>,
    log: Mutex<Vec<String>>,
}

impl FakeServer {
    fn log(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
}

#[async_trait]
impl ModelServer for FakeServer {
    async fn capabilities(&self) -> ModelResult<ServerCaps> {
        Ok(ServerCaps { pin: self.pin, load: true, unload: true, telemetry: true, idle_timeout: Some(Duration::from_secs(60)) })
    }
    async fn resident(&self) -> ModelResult<Vec<ResidentModel>> {
        Ok(self.resident.iter().map(|id| ResidentModel { id: id.clone(), bytes: None, pinned: false }).collect())
    }
    async fn memory(&self) -> ModelResult<MemoryTelemetry> {
        Ok(MemoryTelemetry::default())
    }
    async fn load(&self, model: &str) -> ModelResult<Duration> {
        self.log(format!("load {model}"));
        Ok(Duration::ZERO)
    }
    async fn unload(&self, model: &str) -> ModelResult<()> {
        self.log(format!("unload {model}"));
        Ok(())
    }
    async fn pin(&self, model: &str, pinned: bool) -> ModelResult<()> {
        if !self.pin {
            return Err(ModelError::Unsupported("pin".into()));
        }
        self.log(format!("pin {model} {pinned}"));
        Ok(())
    }
    async fn keep_alive(&self, model: &str) -> ModelResult<()> {
        self.log(format!("warm {model}"));
        Ok(())
    }
}

#[tokio::test]
async fn apply_pins_where_it_can_and_keeps_warm_where_it_cannot() {
    let p = plan(61);
    let other = "someone-elses-model".to_owned();
    let s = FakeServer { pin: true, resident: vec!["guard".into(), "embed".into(), other.clone()], ..Default::default() };
    let a = apply(&s, &p).await.unwrap();
    assert_eq!(a.pinned, p.resident);
    assert_eq!(a.unloaded, ["embed", "guard"]);
    let log = s.log.lock().unwrap().clone();
    assert!(!log.iter().any(|l| l.contains(&other)), "models outside the plan are left alone");
    assert!(log.iter().position(|l| l == "unload guard") < log.iter().position(|l| l == "load reply-8bit"));

    let s = FakeServer { pin: false, ..Default::default() };
    let a = apply(&s, &p).await.unwrap();
    assert_eq!((a.pinned.len(), a.keep_alive.clone()), (0, p.resident.clone()));
    assert_eq!(a.keep_alive_every, Duration::from_secs(30), "half the idle timeout");
}
