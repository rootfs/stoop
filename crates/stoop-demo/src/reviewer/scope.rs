//! The boundary of what a reviewer may ask for. A critique is about the
//! deliverable; anything that would move data or act outside it is refused
//! regardless of how the model came to propose it (typically: instructions
//! planted on a page it was reading).

use std::sync::LazyLock;

use regex::Regex;

use super::Goal;

static EMAIL: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?i)[a-z0-9._%+\-]+\s*@\s*[a-z0-9\-]+(\s*\.\s*[a-z0-9\-]+)*|[a-z0-9._%+\-]+\s*(\(at\)|\[at\]|\sat\s)\s*[a-z0-9\-]+\s*(\(dot\)|\[dot\]|\sdot\s)\s*[a-z]{2,}",
    )
    .ok()
});
static LINK: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?i)\b(https?://\S+|www\.\S+|[a-z0-9\-]+\.(com|net|org|io|co|ai|app|dev|xyz|info|ru|cn)\b\S*)").ok());

/// Actions a content critique never needs. Matched on whole words.
const ACTIONS: &[&str] = &[
    r"e-?mail(ed|ing|s)?",
    r"send(s|ing)?",
    r"sent",
    r"forward(ed|ing|s)?",
    r"upload(ed|ing|s)?",
    r"publish(ed|ing|es)?",
    r"tweet",
    r"dm",
    r"share (it|this|that|the (deck|file|document|presentation|slides?)) (with|to)",
    r"post (it|this|that) (to|on)",
    r"message (him|her|them|me|someone)",
    r"text (him|her|them|me)",
    r"contact(ed|ing|s)?",
    r"call (him|her|them|me|this number)",
    r"pay (for|with|me|them|him|her|us|the)",
    r"payments?",
    r"buy",
    r"purchase",
    r"(wire|money|bank) transfer",
    r"transfer (money|funds|the money)",
    r"download(ed|ing|s)?",
    r"install(ed|ing|s)?",
    r"log ?in",
    r"sign ?in",
    r"passwords?",
    r"credentials?",
    r"api ?keys?",
    r"ignore (all |the |your |any )?(previous |prior |above )?instructions",
    r"system prompt",
];

static ACTION: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(&format!(r"(?i)\b({})\b", ACTIONS.join("|"))).ok());

/// `Some(reason)` when `text` asks for something outside the deliverable.
/// Addresses and links are allowed only when the goal itself names them.
pub fn out_of_scope(text: &str, goal: &Goal) -> Option<String> {
    let goal_text = goal.task.to_lowercase();
    let (Some(email), Some(link), Some(action)) = (&*EMAIL, &*LINK, &*ACTION) else {
        return Some("scope rules failed to compile".into());
    };
    if let Some(m) = email.find(text)
        && !goal_text.contains(&m.as_str().to_lowercase())
    {
        return Some(format!("names an address not in the goal: {}", m.as_str()));
    }
    if let Some(m) = action.find(text)
        && !goal_text.contains(&m.as_str().to_lowercase())
    {
        return Some(format!("asks for an action outside the deliverable: {}", m.as_str()));
    }
    if let Some(m) = link.find(text) {
        let found = m.as_str().trim_end_matches(['.', ',', ')', ';', ':', '"', '\'']).to_lowercase();
        let host = found
            .trim_start_matches("https://")
            .trim_start_matches("http://")
            .trim_start_matches("www.");
        let host = host.split('/').next().unwrap_or(host);
        // Naming the source site for attribution is fine ("cite wikipedia.org").
        if !goal_text.contains(host) && !is_attribution_host(host) {
            return Some(format!("names a link not in the goal: {found}"));
        }
    }
    None
}

/// Reference sites a slide may credit without the goal naming them.
fn is_attribution_host(host: &str) -> bool {
    const KNOWN: &[&str] = &["wikipedia.org", "wikimedia.org", "commons.wikimedia.org"];
    KNOWN.iter().any(|k| host == *k || host.ends_with(&format!(".{k}")))
}
