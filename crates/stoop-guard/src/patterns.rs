//! Deterministic recognisers for structured identifiers and credentials.
//!
//! These complement the model: they need no weights (so they also run where
//! ONNX Runtime does not), they are language independent (Chinese text has no
//! word boundaries around numbers, which they handle explicitly), and every
//! numeric identifier is confirmed by its checksum (Luhn, ISO 13616 mod-97,
//! GB 11643) to keep false alarms low. Secret formats follow the published
//! token prefixes of the issuing services.

use async_trait::async_trait;
use regex::Regex;
use stoop_core::safety::gate::{GuardError, GuardResult, PiiDetector, PiiKind, PiiSpan};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Check {
    None,
    Luhn,
    Iban,
    CnResidentId,
}

/// What may touch a match without it being part of a longer token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edge {
    /// Not an ASCII letter or digit.
    Alnum,
    /// Not an ASCII letter, digit, `_` or `-`.
    Token,
    /// Not an ASCII letter, digit or one of `._%+-` (local part of an email).
    Email,
    Free,
}

#[derive(Debug)]
struct Rule {
    name: &'static str,
    kind: PiiKind,
    score: f32,
    re: Regex,
    check: Check,
    edge: Edge,
}

const RULES: &[(&str, PiiKind, f32, &str, Check, Edge)] = &[
    (
        "email",
        PiiKind::Email,
        0.99,
        r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]*[A-Za-z0-9])?)*\.[A-Za-z]{2,24}",
        Check::None,
        Edge::Email,
    ),
    (
        "payment_card_grouped",
        PiiKind::AccountNumber,
        0.97,
        r"[0-9]{4}(?:[ \-][0-9]{4}){3}",
        Check::Luhn,
        Edge::Alnum,
    ),
    (
        "payment_card_amex",
        PiiKind::AccountNumber,
        0.97,
        r"3[47][0-9]{2}[ \-][0-9]{6}[ \-][0-9]{5}",
        Check::Luhn,
        Edge::Alnum,
    ),
    (
        "payment_card",
        PiiKind::AccountNumber,
        0.97,
        r"[0-9]{13,19}",
        Check::Luhn,
        Edge::Alnum,
    ),
    (
        "iban",
        PiiKind::AccountNumber,
        0.97,
        r"[A-Z]{2}[0-9]{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?",
        Check::Iban,
        Edge::Alnum,
    ),
    (
        "cn_resident_id",
        PiiKind::AccountNumber,
        0.97,
        r"[1-9][0-9]{5}(?:18|19|20)[0-9]{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx]",
        Check::CnResidentId,
        Edge::Alnum,
    ),
    (
        "cn_mobile",
        PiiKind::Phone,
        0.9,
        r"(?:\+?86[ \-]?)?1[3-9][0-9][ \-]?[0-9]{4}[ \-]?[0-9]{4}",
        Check::None,
        Edge::Alnum,
    ),
    (
        "aws_access_key",
        PiiKind::Secret,
        0.99,
        r"(?:AKIA|ASIA|AGPA|AIDA|AROA)[0-9A-Z]{16}",
        Check::None,
        Edge::Alnum,
    ),
    (
        "github_token",
        PiiKind::Secret,
        0.99,
        r"(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{50,255})",
        Check::None,
        Edge::Token,
    ),
    (
        "gitlab_token",
        PiiKind::Secret,
        0.99,
        r"glpat-[A-Za-z0-9_\-]{20,}",
        Check::None,
        Edge::Token,
    ),
    (
        "openai_anthropic_key",
        PiiKind::Secret,
        0.99,
        r"sk-(?:proj-|ant-|svcacct-)?[A-Za-z0-9_\-]{20,}",
        Check::None,
        Edge::Token,
    ),
    (
        "stripe_key",
        PiiKind::Secret,
        0.99,
        r"(?:sk|rk)_live_[0-9A-Za-z]{20,}",
        Check::None,
        Edge::Token,
    ),
    (
        "slack_token",
        PiiKind::Secret,
        0.99,
        r"xox[abposr]-[A-Za-z0-9\-]{10,}",
        Check::None,
        Edge::Token,
    ),
    (
        "google_api_key",
        PiiKind::Secret,
        0.99,
        r"AIza[0-9A-Za-z_\-]{35}",
        Check::None,
        Edge::Token,
    ),
    (
        "huggingface_token",
        PiiKind::Secret,
        0.99,
        r"hf_[A-Za-z0-9]{30,}",
        Check::None,
        Edge::Token,
    ),
    (
        "jwt",
        PiiKind::Secret,
        0.95,
        r"eyJ[A-Za-z0-9_\-]{8,}\.eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}",
        Check::None,
        Edge::Token,
    ),
    (
        "private_key",
        PiiKind::Secret,
        0.99,
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----(?s:.*?)(?:-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----|\z)",
        Check::None,
        Edge::Free,
    ),
];

/// Checksum-validated identifiers and well-known credential formats.
#[derive(Debug)]
pub struct PatternPiiDetector {
    rules: Vec<Rule>,
}

impl PatternPiiDetector {
    pub fn new() -> GuardResult<Self> {
        let rules = RULES
            .iter()
            .map(|&(name, kind, score, pattern, check, edge)| {
                Regex::new(pattern)
                    .map(|re| Rule {
                        name,
                        kind,
                        score,
                        re,
                        check,
                        edge,
                    })
                    .map_err(|e| GuardError(format!("pattern {name}: {e}")))
            })
            .collect::<GuardResult<Vec<_>>>()?;
        Ok(Self { rules })
    }

    /// Synchronous scan; cheap enough to run on the caller's thread.
    pub fn scan(&self, text: &str) -> Vec<PiiSpan> {
        let mut out: Vec<PiiSpan> = Vec::new();
        for rule in &self.rules {
            for m in rule.re.find_iter(text) {
                if !edges_ok(text, m.start(), m.end(), rule.edge)
                    || !checksum_ok(m.as_str(), rule.check)
                {
                    continue;
                }
                tracing::trace!(rule = rule.name, "pattern matched");
                if !out
                    .iter()
                    .any(|s| s.kind == rule.kind && s.text == m.as_str())
                {
                    out.push(PiiSpan {
                        kind: rule.kind,
                        text: m.as_str().to_owned(),
                        score: rule.score,
                    });
                }
            }
        }
        out
    }
}

#[async_trait]
impl PiiDetector for PatternPiiDetector {
    async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>> {
        Ok(self.scan(text))
    }
}

fn edges_ok(text: &str, start: usize, end: usize, edge: Edge) -> bool {
    let joins = |c: char| match edge {
        Edge::Alnum => c.is_ascii_alphanumeric(),
        Edge::Token => c.is_ascii_alphanumeric() || c == '_' || c == '-',
        Edge::Email => c.is_ascii_alphanumeric() || "._%+-".contains(c),
        Edge::Free => false,
    };
    let before = text[..start].chars().next_back();
    let after = text[end..].chars().next();
    // An email may end a sentence: only a following letter or digit extends it.
    let after_joins = match edge {
        Edge::Email => after.is_some_and(|c| c.is_ascii_alphanumeric() || c == '@'),
        _ => after.is_some_and(joins),
    };
    !before.is_some_and(joins) && !after_joins
}

fn checksum_ok(s: &str, check: Check) -> bool {
    match check {
        Check::None => true,
        Check::Luhn => luhn(s),
        Check::Iban => iban(s),
        Check::CnResidentId => cn_resident_id(s),
    }
}

fn luhn(s: &str) -> bool {
    let digits: Vec<u32> = s.chars().filter_map(|c| c.to_digit(10)).collect();
    if !(13..=19).contains(&digits.len()) || digits.iter().all(|d| *d == digits[0]) {
        return false;
    }
    let sum: u32 = digits
        .iter()
        .rev()
        .enumerate()
        .map(|(i, &d)| {
            if i % 2 == 1 {
                if d * 2 > 9 { d * 2 - 9 } else { d * 2 }
            } else {
                d
            }
        })
        .sum();
    sum.is_multiple_of(10)
}

fn iban(s: &str) -> bool {
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if !(15..=34).contains(&compact.len()) {
        return false;
    }
    let (head, tail) = compact.split_at(4);
    let mut rem: u32 = 0;
    for c in tail.chars().chain(head.chars()) {
        let v = match c.to_digit(36) {
            Some(v) => v,
            None => return false,
        };
        rem = if v < 10 {
            (rem * 10 + v) % 97
        } else {
            (rem * 100 + v) % 97
        };
    }
    rem == 1
}

fn cn_resident_id(s: &str) -> bool {
    const W: [u32; 17] = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2];
    const CHECK: [char; 11] = ['1', '0', 'X', '9', '8', '7', '6', '5', '4', '3', '2'];
    let chars: Vec<char> = s.chars().collect();
    if chars.len() != 18 {
        return false;
    }
    let mut sum = 0;
    for (c, w) in chars.iter().zip(W) {
        match c.to_digit(10) {
            Some(d) => sum += d * w,
            None => return false,
        }
    }
    CHECK[(sum % 11) as usize] == chars[17].to_ascii_uppercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<(PiiKind, String)> {
        PatternPiiDetector::new()
            .unwrap()
            .scan(text)
            .into_iter()
            .map(|s| (s.kind, s.text))
            .collect()
    }

    #[test]
    fn checksums() {
        assert!(luhn("4111 1111 1111 1111"));
        assert!(!luhn("4111 1111 1111 1112"));
        assert!(!luhn("0000000000000000"));
        assert!(iban("DE44 5001 0517 5407 3249 31"));
        assert!(iban("GB82WEST12345698765432"));
        assert!(!iban("GB82WEST12345698765433"));
        assert!(cn_resident_id("11010519491231002X"));
        assert!(!cn_resident_id("110105194912310021"));
    }

    #[test]
    fn finds_identifiers_inside_chinese_text_without_word_breaks() {
        let found =
            kinds("我的身份证号是11010519491231002X，手机13812345678，卡号4111111111111111。");
        assert!(
            found.contains(&(PiiKind::AccountNumber, "11010519491231002X".into())),
            "{found:?}"
        );
        assert!(
            found.contains(&(PiiKind::Phone, "13812345678".into())),
            "{found:?}"
        );
        assert!(
            found.contains(&(PiiKind::AccountNumber, "4111111111111111".into())),
            "{found:?}"
        );
    }

    #[test]
    fn finds_english_identifiers_and_secrets() {
        let text = "Mail jane.doe+x@example.co.uk. Card 4111-1111-1111-1111, IBAN DE44 5001 0517 5407 3249 31. \
                    key AKIAIOSFODNN7EXAMPLE and ghp_abcdefghijklmnopqrstuvwxyz0123456789 \
                    -----BEGIN OPENSSH PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjE=\n-----END OPENSSH PRIVATE KEY-----";
        let found = kinds(text);
        for (k, t) in [
            (PiiKind::Email, "jane.doe+x@example.co.uk"),
            (PiiKind::AccountNumber, "4111-1111-1111-1111"),
            (PiiKind::AccountNumber, "DE44 5001 0517 5407 3249 31"),
            (PiiKind::Secret, "AKIAIOSFODNN7EXAMPLE"),
            (PiiKind::Secret, "ghp_abcdefghijklmnopqrstuvwxyz0123456789"),
        ] {
            assert!(found.contains(&(k, t.into())), "{t}: {found:?}");
        }
        assert!(
            found
                .iter()
                .any(|(k, t)| *k == PiiKind::Secret && t.ends_with("PRIVATE KEY-----")),
            "{found:?}"
        );
    }

    #[test]
    fn ignores_look_alikes() {
        // Failing checksums, numbers embedded in longer digit runs, order and
        // tracking numbers, and prefixes inside longer identifiers.
        for text in [
            "Order 4111111111111112 shipped",
            "ref 941111111111111111111",
            "tracking 1Z999AA10123456784",
            "身份证110105194912310021",
            "build 213812345678901",
            "mask_AKIAIOSFODNN7EXAMPLEX",
            "Meeting at 10:30 on 2024-05-01, room 401.",
            "价格是1380元，共3件",
        ] {
            assert!(kinds(text).is_empty(), "{text}: {:?}", kinds(text));
        }
    }
}
