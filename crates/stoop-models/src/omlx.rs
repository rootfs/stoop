//! oMLX as a [`ModelServer`]. What oMLX 0.8 offers, from its routes:
//!
//! - `GET /v1/models/status`: per model `loaded`, `pinned`, `actual_size`
//!   (measured process-memory delta after the load settles) and
//!   `estimated_size`, plus the pool's `final_ceiling` and
//!   `current_model_memory`.
//! - `POST /v1/models/{id}/load` (blocks until loaded) and
//!   `POST /v1/models/{id}/unload` (202 while active requests drain).
//! - Pinning is the per-model `is_pinned` setting, set through the admin
//!   route `PUT /admin/api/models/{id}/settings`; pinned models are exempt
//!   from LRU eviction and idle TTL. The admin routes need the server's main
//!   API key, so without one pinning is unavailable and a plan falls back to
//!   keep-alive requests. Any request refreshes a model's `last_access`, which
//!   both the idle TTL and the LRU eviction order use.
//! - The idle timeout (`idle_timeout.idle_timeout_seconds`, or per-model
//!   `ttl_seconds`) is only readable through `GET /admin/api/global-settings`.
//!
//! Unified memory and live pressure come from the OS, not the server.

use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use stoop_core::model::{ModelError, ModelResult};
use stoop_core::residency::{MemoryTelemetry, ModelServer, Pressure, ResidentModel, ServerCaps};

use crate::endpoint::Endpoint;

#[derive(Debug, Clone, Deserialize)]
pub struct OmlxModel {
    pub id: String,
    #[serde(default)]
    pub loaded: bool,
    #[serde(default)]
    pub is_loading: bool,
    #[serde(default)]
    pub pinned: bool,
    pub estimated_size: Option<u64>,
    pub actual_size: Option<u64>,
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub engine_type: String,
    pub model_path: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OmlxStatus {
    pub final_ceiling: Option<u64>,
    pub current_model_memory: Option<u64>,
    #[serde(default)]
    pub models: Vec<OmlxModel>,
}

impl OmlxStatus {
    pub fn model(&self, id: &str) -> Option<&OmlxModel> {
        self.models.iter().find(|m| m.id == id)
    }
}

#[derive(Debug, Clone)]
pub struct OmlxServer {
    endpoint: Endpoint,
}

const STATUS_TIMEOUT: Duration = Duration::from_secs(5);
const LOAD_TIMEOUT: Duration = Duration::from_secs(300);

fn segment(id: &str) -> ModelResult<&str> {
    if id.is_empty() || id.contains(['/', '?', '#', '%']) || id.contains("..") {
        return Err(ModelError::Protocol(format!("unexpected model id {id:?}")));
    }
    Ok(id)
}

impl OmlxServer {
    /// `endpoint` is the server's `/v1` root.
    pub fn new(endpoint: Endpoint) -> Self {
        Self { endpoint }
    }

    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    pub async fn status(&self) -> ModelResult<OmlxStatus> {
        let v = self.endpoint.get_json("models/status", STATUS_TIMEOUT).await?;
        serde_json::from_value(v).map_err(|e| ModelError::Protocol(e.to_string()))
    }

    /// The global settings, readable only with the admin key.
    async fn admin_settings(&self) -> ModelResult<Value> {
        self.endpoint.get_json("../admin/api/global-settings", STATUS_TIMEOUT).await
    }

    /// Waits until `id` is reported unloaded.
    async fn wait_unloaded(&self, id: &str, within: Duration) -> ModelResult<()> {
        let t = Instant::now();
        loop {
            let s = self.status().await?;
            if !s.model(id).is_some_and(|m| m.loaded || m.is_loading) {
                return Ok(());
            }
            if t.elapsed() > within {
                return Err(ModelError::Timeout);
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
}

fn ram() -> ModelResult<(u64, u64)> {
    let mut sys = sysinfo::System::new().map_err(|e| ModelError::Unsupported(format!("memory statistics: {e}")))?;
    sys.refresh_memory_specifics(sysinfo::MemoryRefreshKind::nothing().with_ram());
    Ok((sys.total_memory(), sys.available_memory()))
}

/// Unified memory, what is available now, and the OS's pressure level.
pub fn system_memory() -> ModelResult<(u64, u64, Pressure)> {
    let (total, available) = ram()?;
    Ok((total, available, pressure(total, available)))
}

#[cfg(target_os = "macos")]
fn pressure(_: u64, _: u64) -> Pressure {
    use sysctl::Sysctl;
    // 1 normal, 2 warning, 4 critical (`DISPATCH_MEMORYPRESSURE_*`).
    let level = sysctl::Ctl::new("kern.memorystatus_vm_pressure_level").and_then(|c| c.value());
    match level {
        Ok(sysctl::CtlValue::Int(2)) => Pressure::Warning,
        Ok(sysctl::CtlValue::Int(4)) => Pressure::Critical,
        _ => Pressure::Normal,
    }
}

#[cfg(not(target_os = "macos"))]
fn pressure(total: u64, available: u64) -> Pressure {
    match available.saturating_mul(100).checked_div(total) {
        Some(p) if p < 5 => Pressure::Critical,
        Some(p) if p < 15 => Pressure::Warning,
        _ => Pressure::Normal,
    }
}

#[async_trait]
impl ModelServer for OmlxServer {
    async fn capabilities(&self) -> ModelResult<ServerCaps> {
        self.status().await?;
        let admin = self.admin_settings().await;
        let idle_timeout = admin
            .as_ref()
            .ok()
            .and_then(|v| v.pointer("/idle_timeout/idle_timeout_seconds").and_then(Value::as_u64))
            .map(Duration::from_secs);
        Ok(ServerCaps { pin: admin.is_ok(), load: true, unload: true, telemetry: true, idle_timeout })
    }

    async fn resident(&self) -> ModelResult<Vec<ResidentModel>> {
        Ok(self
            .status()
            .await?
            .models
            .into_iter()
            .filter(|m| m.loaded)
            .map(|m| ResidentModel { bytes: m.actual_size.or(m.estimated_size), id: m.id, pinned: m.pinned })
            .collect())
    }

    async fn memory(&self) -> ModelResult<MemoryTelemetry> {
        let s = self.status().await?;
        let (unified_bytes, available_bytes, pressure) = tokio::task::spawn_blocking(system_memory)
            .await
            .map_err(|e| ModelError::Protocol(e.to_string()))??;
        Ok(MemoryTelemetry {
            unified_bytes,
            available_bytes,
            pressure,
            server_ceiling_bytes: s.final_ceiling.filter(|c| *c > 0),
            server_resident_bytes: s.current_model_memory,
        })
    }

    async fn load(&self, model: &str) -> ModelResult<Duration> {
        let t = Instant::now();
        self.endpoint.post(&format!("models/{}/load", segment(model)?), &json!({}), LOAD_TIMEOUT).await?;
        Ok(t.elapsed())
    }

    async fn unload(&self, model: &str) -> ModelResult<()> {
        match self.endpoint.post(&format!("models/{}/unload", segment(model)?), &json!({}), Duration::from_secs(60)).await {
            // 400: not loaded.
            Ok(_) | Err(ModelError::Http { status: 400, .. }) => self.wait_unloaded(model, Duration::from_secs(60)).await,
            Err(e) => Err(e),
        }
    }

    async fn pin(&self, model: &str, pinned: bool) -> ModelResult<()> {
        let path = format!("../admin/api/models/{}/settings", segment(model)?);
        match self.endpoint.put(&path, &json!({ "is_pinned": pinned }), STATUS_TIMEOUT).await {
            Ok(_) => Ok(()),
            Err(ModelError::Http { status: 401 | 403, .. }) => Err(ModelError::Unsupported("pinning needs the oMLX admin key".into())),
            Err(e) => Err(e),
        }
    }

    async fn keep_alive(&self, model: &str) -> ModelResult<()> {
        let s = self.status().await?;
        let kind = s.model(model).map(|m| m.model_type.as_str()).unwrap_or_default();
        let t = Duration::from_secs(30);
        match kind {
            "embedding" => self.endpoint.post("embeddings", &json!({ "model": model, "input": "." }), t).await,
            "audio_tts" => {
                let body = json!({ "model": model, "input": "Hi.", "response_format": "wav", "stream": false });
                self.endpoint.post("audio/speech", &body, t).await
            }
            "audio_stt" => return self.load(model).await.map(|_| ()),
            _ => {
                let body = json!({ "model": model, "messages": [{"role": "user", "content": "."}], "max_tokens": 1, "stream": false });
                self.endpoint.post("chat/completions", &body, t).await
            }
        }
        .map(|_| ())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn status_parses_the_fields_residency_needs() {
        let v = json!({"final_ceiling": 82_502_958_252_u64, "current_model_memory": 44_500_870_575_u64, "models": [
            {"id": "Qwen3-Omni", "loaded": true, "pinned": false, "estimated_size": 40_700_597_296_u64, "actual_size": 39_034_006_672_u64, "model_type": "vlm", "engine_type": "vlm"},
            {"id": "voice", "loaded": false, "estimated_size": 2_512_974_377_u64, "actual_size": null, "model_type": "audio_tts"}
        ]});
        let s: OmlxStatus = serde_json::from_value(v).unwrap();
        assert_eq!(s.model("Qwen3-Omni").and_then(|m| m.actual_size), Some(39_034_006_672));
        assert!(!s.model("voice").unwrap().loaded);
    }

    #[test]
    fn model_ids_cannot_escape_their_path_segment() {
        assert!(segment("Qwen3-Omni-30B-A3B-Instruct-8bit").is_ok());
        for bad in ["", "../admin", "a/b", "a?x=1", "a#b", "a%2F"] {
            assert!(segment(bad).is_err(), "{bad}");
        }
    }
}
