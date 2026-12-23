//! HTTPS requests to public addresses only, with a size limit.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use reqwest::dns::{Addrs, Name, Resolve, Resolving};
use reqwest::redirect;
use url::{Host, Url};
use stoop_platform::{PlatformError, Result};

const TIMEOUT: Duration = Duration::from_secs(30);
const MAX_REDIRECTS: usize = 5;
/// Some sites refuse clients that do not say what they are.
const USER_AGENT: &str = concat!("Stoop/", env!("CARGO_PKG_VERSION"), " (personal desktop assistant)");

#[derive(Debug)]
pub(crate) struct Fetched {
    /// The address after redirects.
    pub url: Url,
    pub body: Vec<u8>,
    pub is_html: bool,
}

#[derive(Debug)]
pub(crate) struct Fetcher {
    client: reqwest::Client,
}

impl Fetcher {
    pub fn new() -> std::result::Result<Self, String> {
        let policy = redirect::Policy::custom(|a| {
            if a.previous().len() > MAX_REDIRECTS {
                return a.error("too many redirects");
            }
            match check(a.url()) {
                Ok(()) => a.follow(),
                Err(e) => a.error(e),
            }
        });
        let client = reqwest::Client::builder()
            .https_only(true)
            // A proxy would look names up itself, past the check here.
            .no_proxy()
            .dns_resolver(Arc::new(PublicOnly))
            .redirect(policy)
            .referer(false)
            .user_agent(USER_AGENT)
            .timeout(TIMEOUT)
            .build()
            .map_err(|e| e.to_string())?;
        Ok(Self { client })
    }

    pub async fn get(&self, url: &Url, max: usize) -> Result<Fetched> {
        check(url).map_err(PlatformError::Refused)?;
        let failed = |e: reqwest::Error| PlatformError::Os(format!("{url}: {}", reason(&e)));
        let r = self.client.get(url.clone()).send().await.map_err(failed)?;
        if !r.status().is_success() {
            return Err(PlatformError::Os(format!("{url}: the site answered {}", r.status())));
        }
        let final_url = r.url().clone();
        // Without a type, most of what is on the web is a page.
        let is_html = r
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_none_or(|t| t.contains("html") || t.contains("xml"));
        let mut body = Vec::new();
        let mut stream = r.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(failed)?;
            if body.len() + chunk.len() > max {
                return Err(PlatformError::Refused(format!("{url} is larger than {} MB", max >> 20)));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(Fetched { url: final_url, body, is_html })
    }
}

/// The innermost cause: reqwest's own message only says a request failed.
fn reason(e: &reqwest::Error) -> String {
    let mut cause: &dyn std::error::Error = e;
    while let Some(next) = cause.source() {
        cause = next;
    }
    cause.to_string()
}

/// Whether an address may be requested at all. Names are checked again when
/// they are looked up.
pub(crate) fn check(url: &Url) -> std::result::Result<(), String> {
    if url.scheme() != "https" {
        return Err(format!("{url}: only https addresses can be fetched"));
    }
    if !url.username().is_empty() || url.password().is_some() || url.port().is_some() {
        return Err(format!("{url}: addresses with a login or a port are not fetched"));
    }
    let public = match url.host() {
        Some(Host::Ipv4(ip)) => is_public(IpAddr::V4(ip)),
        Some(Host::Ipv6(ip)) => is_public(IpAddr::V6(ip)),
        Some(Host::Domain(_)) => true,
        None => false,
    };
    if public { Ok(()) } else { Err(format!("{url} is not a public address")) }
}

/// Looks names up, and drops every answer inside a private network, so a
/// public name cannot lead to this Mac, the router or an office server.
struct PublicOnly;

impl Resolve for PublicOnly {
    fn resolve(&self, name: Name) -> Resolving {
        let host = name.as_str().to_owned();
        Box::pin(async move {
            let all = tokio::net::lookup_host((host.as_str(), 0)).await?;
            let public: Vec<SocketAddr> = all.filter(|a| is_public(a.ip())).collect();
            if public.is_empty() {
                return Err(format!("{host} is not on the public internet").into());
            }
            Ok(Box::new(public.into_iter()) as Addrs)
        })
    }
}

fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => is_public_v4(ip),
        IpAddr::V6(ip) => is_public_v6(ip),
    }
}

fn is_public_v4(ip: Ipv4Addr) -> bool {
    let [a, b, c, _] = ip.octets();
    !(ip.is_private()
        || ip.is_loopback()
        || ip.is_link_local()
        || ip.is_multicast()
        || ip.is_documentation()
        || a == 0
        || a >= 240
        || (a == 100 && (64..128).contains(&b))
        || (a == 192 && b == 0 && c == 0)
        || (a == 198 && (b == 18 || b == 19)))
}

fn is_public_v6(ip: Ipv6Addr) -> bool {
    let s = ip.segments();
    let embedded = |hi: u16, lo: u16| {
        let ([a, b], [c, d]) = (hi.to_be_bytes(), lo.to_be_bytes());
        is_public_v4(Ipv4Addr::new(a, b, c, d))
    };
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_v4(v4);
    }
    match s {
        // NAT64 and 6to4 carry an IPv4 address.
        [0x64, 0xff9b, 0, 0, 0, 0, hi, lo] => embedded(hi, lo),
        [0x2002, hi, lo, ..] => embedded(hi, lo),
        // Teredo and documentation.
        [0x2001, 0, ..] | [0x2001, 0xdb8, ..] => false,
        // Only 2000::/3 is assigned as global unicast.
        [first, ..] => first & 0xe000 == 0x2000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_inside_private_networks_are_not_public() {
        for ip in [
            "127.0.0.1", "10.1.2.3", "172.16.0.1", "192.168.1.1", "169.254.169.254", "100.64.0.1", "0.0.0.0", "198.18.0.1",
            "224.0.0.1", "255.255.255.255", "::1", "::", "fe80::1", "fd00::1", "::ffff:127.0.0.1", "::ffff:192.168.0.1",
            "64:ff9b::7f00:1", "2002:7f00:1::", "2001:db8::1",
        ] {
            assert!(!is_public(ip.parse().unwrap()), "{ip}");
        }
        for ip in ["1.1.1.1", "208.80.154.224", "2620:0:861:ed1a::1", "2606:4700::1111", "64:ff9b::101:101"] {
            assert!(is_public(ip.parse().unwrap()), "{ip}");
        }
    }

    #[test]
    fn only_plain_https_addresses_are_requested() {
        let ok = |u: &str| check(&Url::parse(u).unwrap()).is_ok();
        assert!(ok("https://example.com/a.png"));
        for u in [
            "http://example.com/a.png", "file:///etc/passwd", "https://user:pw@example.com/", "https://example.com:8443/",
            "https://127.0.0.1/", "https://2130706433/", "https://0x7f.1/", "https://[::1]/", "https://169.254.169.254/latest/",
        ] {
            assert!(!ok(u), "{u}");
        }
    }

    #[tokio::test]
    async fn a_name_for_this_mac_is_refused_when_looked_up() {
        let r = Fetcher::new().unwrap().get(&Url::parse("https://localhost/").unwrap(), 1000).await;
        assert!(matches!(&r, Err(PlatformError::Os(m)) if m.contains("not on the public internet")), "{r:?}");
    }
}
