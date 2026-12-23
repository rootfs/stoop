//! Where a piece of data came from, and where an action would send it.

use std::fmt;

use serde::{Deserialize, Serialize};

/// The origin of a value or the destination of an action.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum Origin {
    /// The user's own words (speech or typed request). The only trusted
    /// instruction source.
    User,
    /// A native application, by bundle id.
    App(String),
    /// A web site, by registrable domain (eTLD+1), e.g. `example.co.uk`.
    Web(String),
    /// A local file.
    File(String),
    /// An extension tool (MCP server), by name.
    Tool(String),
    /// Something the user told Stoop in an earlier conversation. Not an
    /// instruction source, and foreign to every destination: remembered
    /// personal data leaving the machine needs the user's approval.
    Memory,
    /// A destination that could not be identified. Treated as foreign to
    /// every source.
    Unknown,
}

impl fmt::Display for Origin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Origin::User => f.write_str("you"),
            Origin::App(id) => write!(f, "app {id}"),
            Origin::Web(site) => write!(f, "{site}"),
            Origin::File(p) => write!(f, "file {p}"),
            Origin::Tool(t) => write!(f, "tool {t}"),
            Origin::Memory => f.write_str("your saved memories"),
            Origin::Unknown => f.write_str("an unidentified destination"),
        }
    }
}

impl Origin {
    /// The origin of a web URL: its registrable domain. Non-http(s) URLs and
    /// URLs without a host are `Unknown`, except `file:` URLs.
    pub fn from_url(raw: &str) -> Origin {
        let Ok(u) = url::Url::parse(raw.trim()) else {
            return Origin::Unknown;
        };
        match u.scheme() {
            "http" | "https" => match u.host() {
                Some(url::Host::Domain(d)) => Origin::Web(registrable_domain(d)),
                Some(url::Host::Ipv4(ip)) => Origin::Web(ip.to_string()),
                Some(url::Host::Ipv6(ip)) => Origin::Web(ip.to_string()),
                None => Origin::Unknown,
            },
            "file" => Origin::File(u.path().to_owned()),
            _ => Origin::Unknown,
        }
    }

    /// The origin of the focused surface: the web site for browsers showing a
    /// document, otherwise the application.
    pub fn of_surface(app_id: &str, document_url: Option<&str>) -> Origin {
        match document_url.map(Origin::from_url) {
            Some(o @ Origin::Web(_)) => o,
            _ => Origin::App(app_id.to_owned()),
        }
    }

    pub fn is_user(&self) -> bool {
        matches!(self, Origin::User)
    }
}

/// Whether an address is only a site's front page, such as
/// `https://www.example.com/`: it carries nothing to the site but its name.
pub fn is_front_page(raw: &str) -> bool {
    let Ok(u) = url::Url::parse(raw.trim()) else { return false };
    let Some(host) = u.host_str().filter(|_| matches!(u.scheme(), "http" | "https")) else { return false };
    let bare = host.strip_prefix("www.").unwrap_or(host);
    let plain = u.username().is_empty() && u.password().is_none() && u.port().is_none();
    plain && u.path() == "/" && u.query().is_none() && u.fragment().is_none() && bare == registrable_domain(host)
}

/// eTLD+1 using the public suffix list; falls back to the full host.
pub fn registrable_domain(host: &str) -> String {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    match psl::domain_str(&host) {
        Some(d) => d.to_owned(),
        None => host,
    }
}

/// The site a policy entry names. Accepts a bare host (`shop.example`), a
/// host with a path, or a full URL; anything else is kept as written.
pub fn site_key(entry: &str) -> String {
    let e = entry.trim();
    let url = if e.contains("://") { e.to_owned() } else { format!("https://{e}") };
    match Origin::from_url(&url) {
        Origin::Web(site) => site,
        _ => e.to_ascii_lowercase(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn web_origins_are_registrable_domains() {
        assert_eq!(Origin::from_url("https://mail.google.com/mail/u/0"), Origin::Web("google.com".into()));
        assert_eq!(Origin::from_url("https://a.b.example.co.uk/x"), Origin::Web("example.co.uk".into()));
        assert_eq!(Origin::from_url("http://127.0.0.1:8000/v1"), Origin::Web("127.0.0.1".into()));
        assert_eq!(Origin::from_url("javascript:alert(1)"), Origin::Unknown);
        assert_eq!(Origin::from_url("not a url"), Origin::Unknown);
    }

    #[test]
    fn a_front_page_carries_nothing_but_the_name_of_the_site() {
        for (url, bare) in [
            ("https://www.example.com", true),
            ("https://example.co.uk/", true),
            ("https://hunter2.example.com/", false),
            ("https://example.com/hunter2", false),
            ("https://example.com/?q=hunter2", false),
            ("https://example.com/#hunter2", false),
            ("https://hunter2@example.com/", false),
            ("https://example.com:4417/", false),
            ("file:///", false),
        ] {
            assert_eq!(is_front_page(url), bare, "{url}");
        }
    }

    #[test]
    fn policy_site_entries_accept_hosts_and_urls() {
        for e in ["pastebin.com", "https://pastebin.com", "HTTPS://www.Pastebin.com/raw/x", "pastebin.com/raw"] {
            assert_eq!(site_key(e), "pastebin.com", "{e}");
        }
    }

    #[test]
    fn a_browser_surface_is_its_site_and_other_apps_are_themselves() {
        assert_eq!(
            Origin::of_surface("com.apple.Safari", Some("https://evil.example/form")),
            Origin::Web("evil.example".into())
        );
        assert_eq!(Origin::of_surface("com.apple.mail", None), Origin::App("com.apple.mail".into()));
    }
}
