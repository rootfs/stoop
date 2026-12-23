//! Live calibration against the oMLX server on this machine. Measures every
//! role model for real, prints the figures and the residency plan, and puts
//! the server's resident set back as it found it.
//!
//! cargo test -p stoop-models --test residency_live -- --ignored --nocapture
#![allow(clippy::unwrap_used, clippy::print_stdout, clippy::cast_precision_loss)]

use std::collections::BTreeSet;
use std::path::Path;

use tokio_util::sync::CancellationToken;
use stoop_core::model::Voice;
use stoop_core::residency::{Budget, Candidate, ModelServer, Use, eviction_suspected, plan_residency, replan};
use stoop_models::calibrate::{ContentionSubjects, ModelProbe, Subject, restore, snapshot, time_chat};
use stoop_models::{Endpoint, OmlxServer, ReferenceClip};

const REPLY: &str = "Qwen3-Omni-30B-A3B-Instruct-8bit";
const GUARD: &str = "gpt-oss-safeguard-20b-MXFP4";
const EMBED: &str = "Qwen3-Embedding-0.6B-8bit";
const QWEN_TTS: &str = "Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit";
const TURBO: &str = "chatterbox-turbo-fp16";
const MULTI: &str = "chatterbox-multilingual-v3";
const FISH: &str = "fish-audio-drama-3-4bit";

const GB: f64 = (1u64 << 30) as f64;

fn voice(model: &str, name: Option<&str>) -> Voice {
    Voice { model: model.into(), voice: name.map(Into::into), language: "en".into(), expressive_tags: false, style: String::new(), tone: String::new() }
}

fn langs(l: &[&str]) -> Vec<String> {
    l.iter().map(|s| (*s).to_owned()).collect()
}

/// On-disk size of the tier-1 ONNX classifiers, which load whole.
fn tier1_bytes() -> u64 {
    fn walk(p: &Path) -> u64 {
        let Ok(rd) = std::fs::read_dir(p) else { return 0 };
        rd.flatten()
            .map(|e| {
                let p = e.path();
                let name = e.file_name().to_string_lossy().into_owned();
                if p.is_dir() && name != ".cache" {
                    walk(&p)
                } else if name.contains(".onnx") && !name.ends_with(".lock") && !name.ends_with(".metadata") {
                    e.metadata().map_or(0, |m| m.len())
                } else {
                    0
                }
            })
            .sum()
    }
    std::env::var_os("HOME").map_or(0, |h| walk(&Path::new(&h).join("Library/Caches/stoop/models")))
}

#[tokio::test]
#[ignore = "measures the real models on the local oMLX server; takes minutes"]
async fn calibrate_and_plan_on_this_machine() {
    let server = OmlxServer::new(Endpoint::new("http://127.0.0.1:8000/v1", false).unwrap());
    let caps = server.capabilities().await.unwrap();
    let before = snapshot(&server).await.unwrap();
    println!("capabilities: {caps:?}");
    println!("resident before: {before:?}");

    let subjects = vec![
        Subject::Chat { model: REPLY.into() },
        Subject::Chat { model: GUARD.into() },
        Subject::Speech { voice: voice(QWEN_TTS, Some("ryan")) },
        Subject::Speech { voice: voice(TURBO, None) },
        Subject::Speech { voice: voice(MULTI, Some("clone")) },
        Subject::Speech { voice: voice(FISH, None) },
        Subject::Embedding { model: EMBED.into() },
    ];
    let contention = ContentionSubjects { reply: REPLY.into(), guard: GUARD.into(), voice: Some(voice(QWEN_TTS, Some("ryan"))) };
    // Chatterbox multilingual only speaks as a clone of a reference clip.
    let clip = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../samples/ab-qwen-ryan-current.wav")).unwrap();
    let transcript = "Oh, nice, that worked! I opened Safari and your downloads folder is right there on the left. \
                      Hmm, I don't see the file you mentioned, though. Do you want me to search for it?";
    let clip = ReferenceClip { wav: clip.into(), transcript: Some(transcript.into()) };
    let probe = ModelProbe::residency(server.clone(), subjects, Some(contention)).with_clip("clone", clip);
    let cal = probe.calibrate(&CancellationToken::new()).await.unwrap();

    let t = &cal.telemetry;
    println!(
        "\nunified {:.1} GB, available {:.1} GB, pressure {:?}, server ceiling {:.1} GB, server resident {:.1} GB",
        t.unified_bytes as f64 / GB,
        t.available_bytes as f64 / GB,
        t.pressure,
        t.server_ceiling_bytes.unwrap_or(0) as f64 / GB,
        t.server_resident_bytes.unwrap_or(0) as f64 / GB
    );
    println!("{:<40} {:>9} {:>10} {:>11} {:>8} {:>7}", "model", "resident", "cold load", "warm first", "tok/s", "RTF");
    for (m, f) in &cal.measurements.models {
        let opt = |v: Option<f64>, d: usize| v.map_or("-".to_owned(), |x| format!("{x:.d$}"));
        println!(
            "{:<40} {:>6.2} GB {:>7} ms {:>8} ms {:>8} {:>7}",
            m,
            f.resident_bytes as f64 / GB,
            opt(f.cold_load_ms, 0),
            opt(f.warm_first_token_ms, 0),
            opt(f.tokens_per_s, 1),
            opt(f.tts_rtf, 3)
        );
    }
    println!("contention (guard generating): {:?}", cal.measurements.contention);
    println!("kv bytes/token: {:?}", cal.kv_bytes_per_token);

    // Budget: 4 GB OS headroom, KV for a 32k-token context, tier-1 floor.
    let kv = cal.kv_bytes_per_token.get(REPLY).copied().unwrap_or(0) * 32_768;
    let floor = tier1_bytes();
    let budget = Budget::from_telemetry(t, 4 << 30, kv, floor);
    println!(
        "\nbudget: limit {:.1} GB, KV headroom {:.2} GB, safety floor {:.2} GB -> {:.1} GB for models",
        budget.limit_bytes as f64 / GB,
        kv as f64 / GB,
        floor as f64 / GB,
        budget.for_actions() as f64 / GB
    );
    let candidates = vec![
        Candidate { model: REPLY.into(), serves: Use::Reply, languages: vec![], quality: 1 },
        Candidate { model: GUARD.into(), serves: Use::Guard, languages: vec![], quality: 1 },
        Candidate { model: FISH.into(), serves: Use::Voice, languages: langs(&["en", "zh", "ja"]), quality: 4 },
        Candidate { model: QWEN_TTS.into(), serves: Use::Voice, languages: langs(&["en", "zh", "ja", "ko", "de", "fr", "ru", "pt", "es", "it"]), quality: 3 },
        Candidate { model: TURBO.into(), serves: Use::Voice, languages: langs(&["en"]), quality: 2 },
        Candidate { model: MULTI.into(), serves: Use::Voice, languages: langs(&["*"]), quality: 1 },
        Candidate { model: EMBED.into(), serves: Use::Extra, languages: vec![], quality: 1 },
    ];
    let active = langs(&["en"]);
    let plan = plan_residency(&budget, &active, &candidates, &cal.measurements);
    println!("\nplan: {}", serde_json::to_string_pretty(&plan).unwrap());
    println!("notice: {:?}", plan.notice());
    let hold = if caps.pin { "pin" } else { "keep-alive" };
    println!("enforcement: {hold} for {:?}", plan.resident);
    let bilingual = langs(&["en", "fr"]);
    let p = plan_residency(&budget, &bilingual, &candidates, &cal.measurements);
    println!("plan for {bilingual:?}: voices {:?}, steps {:?}", p.voices, p.steps);
    assert!(plan.reply.is_some());

    // The eviction signal, for real: unload the guard and time its first
    // token against the calibrated warm figure.
    let warm = cal.measurements.models[GUARD].warm_first_token_ms.unwrap();
    let before_evict = snapshot(&server).await.unwrap();
    server.unload(GUARD).await.unwrap();
    let cold = time_chat(&server, GUARD, "Say hi.", 4).await.unwrap();
    let suspected = eviction_suspected(std::time::Duration::from_secs_f64(warm / 1000.0), cold.first_token);
    println!(
        "\neviction check: warm first token {warm:.0} ms, after unload {:.0} ms (server load {:?}) -> evicted: {suspected}",
        cold.first_token.as_secs_f64() * 1000.0,
        cold.model_load
    );
    println!("replan: {:?}", replan(&plan, GUARD, &budget, &active, &candidates, &cal.measurements));
    let touched: BTreeSet<String> = [GUARD.to_owned()].into();
    restore(&server, &before_evict, &touched).await.unwrap();
    restore(&server, &before, &touched).await.unwrap();
    assert!(suspected, "a cold load must register as an eviction");

    let after = snapshot(&server).await.unwrap();
    println!("resident after: {after:?}");
    assert!(before.is_subset(&after), "every model resident before is resident again");
}
