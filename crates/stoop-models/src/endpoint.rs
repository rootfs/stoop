//! A model server endpoint. Local by construction: unless explicitly allowed,
//! only loopback addresses are accepted and system proxies are bypassed, so
//! screenshots, audio and transcripts cannot leave the machine.

use std::net::IpAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio_tungstenite::tungstenite::{self, client::IntoClientRequest, handshake::client::Response};
use tokio_tungstenite::{Connector, MaybeTlsStream, WebSocketStream};

use serde_json::Value;
use stoop_core::model::{ModelError, ModelResult};

#[derive(Clone)]
pub struct Endpoint {
    base: url::Url,
    client: reqwest::Client,
    api_key: Option<String>,
    /// Pinned TLS for a paired remote server.
    tls: Option<Arc<rustls::ClientConfig>>,
}

pub type WebSocket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

/// Never prints the key.
impl std::fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Endpoint")
            .field("base", &self.base.as_str())
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("pinned", &self.tls.is_some())
            .finish()
    }
}

#[derive(Debug, Clone, thiserror::Error)]
pub enum EndpointError {
    #[error("invalid server URL: {0}")]
    Invalid(String),
    #[error("{0} is not on this machine; remote model servers must be allowed explicitly")]
    Remote(String),
}

fn is_loopback(u: &url::Url) -> bool {
    match u.host() {
        Some(url::Host::Domain(d)) => d.eq_ignore_ascii_case("localhost"),
        Some(url::Host::Ipv4(ip)) => IpAddr::V4(ip).is_loopback(),
        Some(url::Host::Ipv6(ip)) => IpAddr::V6(ip).is_loopback(),
        None => false,
    }
}

impl Endpoint {
    /// `base` is the API root, e.g. `http://127.0.0.1:8000/v1`.
    pub fn new(base: &str, allow_remote: bool) -> Result<Self, EndpointError> {
        let mut u = url::Url::parse(base).map_err(|e| EndpointError::Invalid(e.to_string()))?;
        if !matches!(u.scheme(), "http" | "https") {
            return Err(EndpointError::Invalid(base.to_owned()));
        }
        if !allow_remote && !is_loopback(&u) {
            return Err(EndpointError::Remote(base.to_owned()));
        }
        if !u.path().ends_with('/') {
            u.set_path(&format!("{}/", u.path()));
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(Duration::from_secs(3))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .map_err(|e| EndpointError::Invalid(e.to_string()))?;
        Ok(Self { base: u, client, api_key: None, tls: None })
    }

    /// A paired server elsewhere on the network, reached over HTTPS with
    /// `tls`, which pins the server's certificate and presents this device's
    /// (see `stoop-link`). Proxies are bypassed as for local servers.
    pub fn paired(base: &str, tls: Arc<rustls::ClientConfig>) -> Result<Self, EndpointError> {
        let mut u = url::Url::parse(base).map_err(|e| EndpointError::Invalid(e.to_string()))?;
        if u.scheme() != "https" {
            return Err(EndpointError::Invalid(format!("{base}: a paired server is reached over https")));
        }
        if !u.path().ends_with('/') {
            u.set_path(&format!("{}/", u.path()));
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .tls_backend_preconfigured((*tls).clone())
            .connect_timeout(Duration::from_secs(5))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .map_err(|e| EndpointError::Invalid(e.to_string()))?;
        Ok(Self { base: u, client, api_key: None, tls: Some(tls) })
    }

    /// Opens a WebSocket on this endpoint with the same TLS settings as its
    /// HTTP requests, and with Nagle off so small audio frames go out at once.
    pub async fn connect_ws(&self, req: impl IntoClientRequest + Unpin) -> Result<(WebSocket, Response), tungstenite::Error> {
        let connector = self.tls.clone().map(Connector::Rustls);
        tokio_tungstenite::connect_async_tls_with_config(req, None, true, connector).await
    }

    /// Sends `Authorization: Bearer <key>` (servers started with a key).
    #[must_use]
    pub fn with_api_key(mut self, key: Option<String>) -> Self {
        self.api_key = key.filter(|k| !k.is_empty());
        self
    }

    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// The WebSocket URL of `path` (`ws://` or `wss://`).
    pub fn ws_url(&self, path: &str) -> ModelResult<url::Url> {
        let mut u = self.url(path)?;
        let scheme = if u.scheme() == "https" { "wss" } else { "ws" };
        u.set_scheme(scheme).map_err(|()| ModelError::Protocol("cannot form a WebSocket URL".into()))?;
        Ok(u)
    }

    pub fn client(&self) -> &reqwest::Client {
        &self.client
    }

    fn authorize(&self, r: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        match &self.api_key {
            Some(k) => r.bearer_auth(k),
            None => r,
        }
    }

    pub async fn post_multipart(&self, path: &str, form: reqwest::multipart::Form, timeout: Duration) -> ModelResult<reqwest::Response> {
        let req = self.authorize(self.client.post(self.url(path)?)).multipart(form).timeout(timeout);
        check(req.send().await.map_err(map_err)?).await
    }

    pub fn base(&self) -> &str {
        self.base.as_str()
    }

    fn url(&self, path: &str) -> ModelResult<url::Url> {
        self.base.join(path.trim_start_matches('/')).map_err(|e| ModelError::Protocol(e.to_string()))
    }

    pub async fn post(&self, path: &str, body: &Value, timeout: Duration) -> ModelResult<reqwest::Response> {
        let resp = self
            .authorize(self.client.post(self.url(path)?))
            .json(body)
            .timeout(timeout)
            .send()
            .await
            .map_err(map_err)?;
        check(resp).await
    }

    pub async fn put(&self, path: &str, body: &Value, timeout: Duration) -> ModelResult<reqwest::Response> {
        let resp = self
            .authorize(self.client.put(self.url(path)?))
            .json(body)
            .timeout(timeout)
            .send()
            .await
            .map_err(map_err)?;
        check(resp).await
    }

    pub async fn get_json(&self, path: &str, timeout: Duration) -> ModelResult<Value> {
        let resp = self.authorize(self.client.get(self.url(path)?)).timeout(timeout).send().await.map_err(map_err)?;
        check(resp).await?.json().await.map_err(|e| ModelError::Protocol(e.to_string()))
    }
}

fn map_err(e: reqwest::Error) -> ModelError {
    if e.is_timeout() { ModelError::Timeout } else { ModelError::Unreachable(e.to_string()) }
}

async fn check(resp: reqwest::Response) -> ModelResult<reqwest::Response> {
    let status = resp.status();
    if status.is_success() {
        return Ok(resp);
    }
    let body = resp.text().await.unwrap_or_default();
    Err(ModelError::Http { status: status.as_u16(), body: body.chars().take(500).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_loopback_servers_are_accepted_by_default() {
        for ok in ["http://127.0.0.1:8000/v1", "http://localhost:1234/v1", "http://[::1]:8080/v1"] {
            assert!(Endpoint::new(ok, false).is_ok(), "{ok}");
        }
        for bad in ["http://192.168.1.5:8000/v1", "https://api.example.com/v1", "http://127.0.0.1.example.com/v1"] {
            assert!(matches!(Endpoint::new(bad, false), Err(EndpointError::Remote(_))), "{bad}");
        }
        assert!(Endpoint::new("https://api.example.com/v1", true).is_ok());
        assert!(Endpoint::new("file:///etc/passwd", true).is_err());
    }

    #[test]
    fn paths_join_under_the_api_root() {
        let e = Endpoint::new("http://127.0.0.1:8000/v1", false).expect("endpoint");
        assert_eq!(e.url("/chat/completions").expect("url").as_str(), "http://127.0.0.1:8000/v1/chat/completions");
        assert_eq!(e.ws_url("realtime").expect("url").as_str(), "ws://127.0.0.1:8000/v1/realtime");
    }

    #[test]
    fn debug_output_never_contains_the_key() {
        let e = Endpoint::new("http://127.0.0.1:8000/v1", false).expect("endpoint").with_api_key(Some("sk-secret".into()));
        assert!(!format!("{e:?}").contains("sk-secret"));
    }
}
