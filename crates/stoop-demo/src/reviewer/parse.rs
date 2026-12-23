//! Reading the model's answer: tolerant JSON extraction plus the text
//! comparisons used to check evidence.

use serde::Deserialize;

use super::Severity;

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct RawChecklist {
    pub index: Option<usize>,
    pub item: String,
    pub met: bool,
    pub evidence: String,
}

#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct RawEvidence {
    pub r#ref: String,
    pub quote: String,
    pub observation: String,
}

/// The model's answer before validation.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct RawDecision {
    pub checklist: Vec<RawChecklist>,
    pub action: String,
    pub severity: String,
    pub interrupt: bool,
    pub request: String,
    pub say: String,
    pub evidence: Vec<RawEvidence>,
}

/// Whether a critique calls something wrong, and what the source says of it.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(default)]
pub(crate) struct FactCheck {
    pub calls_wrong: bool,
    pub statement: String,
    pub source_quote: String,
    pub source_contradicts: bool,
}

pub(crate) fn fact_check(text: &str) -> Result<FactCheck, String> {
    first_object(text)
}

/// Drops `<think>…</think>` reasoning some models emit before the answer.
pub(crate) fn strip_reasoning(text: &str) -> &str {
    match text.rfind("</think>") {
        Some(i) => &text[i + "</think>".len()..],
        None => text,
    }
}

/// Parses the first JSON object in `text` (code fences and prose around it
/// are ignored).
fn first_object<T: serde::de::DeserializeOwned>(text: &str) -> Result<T, String> {
    let text = strip_reasoning(text);
    let start = text.find('{').ok_or("no JSON object")?;
    let mut de = serde_json::Deserializer::from_str(&text[start..]).into_iter::<T>();
    match de.next() {
        Some(Ok(v)) => Ok(v),
        // Models put raw newlines in strings or stop mid-object; repair
        // those rather than lose the answer.
        Some(Err(e)) => jsonrepair_rs::jsonrepair(&text[start..])
            .ok()
            .and_then(|fixed| serde_json::Deserializer::from_str(&fixed).into_iter::<T>().next()?.ok())
            .ok_or_else(|| e.to_string()),
        None => Err("no JSON object".into()),
    }
}

pub fn parse_raw(text: &str) -> Result<RawDecision, String> {
    let mut raw: RawDecision = first_object(text)?;
    raw.action = raw.action.trim().to_ascii_lowercase();
    Ok(raw)
}

pub(crate) fn severity(s: &str) -> Option<Severity> {
    match s.trim().to_ascii_lowercase().as_str() {
        "nit" => Some(Severity::Nit),
        "minor" => Some(Severity::Minor),
        "major" => Some(Severity::Major),
        "blocker" | "critical" => Some(Severity::Blocker),
        _ => None,
    }
}

/// Lower-case words, punctuation dropped, single spaces.
pub(crate) fn normalize(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_alphanumeric() { c.to_lowercase().next().unwrap_or(c) } else { ' ' })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether `quote` appears in `text`, ignoring case, punctuation and
/// spacing. Empty quotes never match.
pub(crate) fn contains_quote(text: &str, quote: &str) -> bool {
    let q = normalize(quote);
    !q.is_empty() && format!(" {} ", normalize(text)).contains(&format!(" {q} "))
}

/// Word-set overlap (Jaccard) of at least 0.7.
pub(crate) fn similar(a: &str, b: &str) -> bool {
    let (a, b) = (normalize(a), normalize(b));
    let wa: std::collections::HashSet<&str> = a.split(' ').filter(|w| !w.is_empty()).collect();
    let wb: std::collections::HashSet<&str> = b.split(' ').filter(|w| !w.is_empty()).collect();
    let union = wa.union(&wb).count();
    union > 0 && wa.intersection(&wb).count() * 10 >= union * 7
}
