use std::collections::HashSet;

use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::store::{MemoryError, MemoryKind, MemoryResult, MemoryStore};
use crate::model::{ChatModel, ChatRequest, Message, Role, complete};
use crate::safety::{PiiDetector, PiiKind};

/// A change made to the remembered facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FactChange {
    Added { id: i64, text: String },
    Updated { id: i64, text: String },
    Deleted { id: i64, text: String },
}

const MAX_FACT_CHARS: usize = 300;
const NEIGHBOURS: usize = 10;

const INSTRUCTIONS: &str = "\
You keep a short list of durable facts about the user for their voice assistant. Read what the user just said \
and decide how the list changes:
- add: a new durable fact about the user: a preference, people and places that are theirs, a routine, a plan \
with its date.
- update: an existing fact changed or became more precise. Give its id and the full new text.
- delete: the user said a fact is wrong or asked you to forget it. Give its id.
Write each fact as one short third-person sentence in the language the user used, for example \"Prefers aisle \
seats.\" Ignore one-off requests, small talk and anything not about the user. Never record passwords, codes, \
PINs, or card or account numbers. If nothing changes, return an empty list.";

fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "changes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "op": { "enum": ["add", "update", "delete"] },
                        "id": { "type": ["integer", "null"] },
                        "text": { "type": "string" }
                    },
                    "required": ["op", "id", "text"],
                    "additionalProperties": false
                }
            }
        },
        "required": ["changes"],
        "additionalProperties": false
    })
}

/// Updates the remembered facts from what the user just said.
///
/// `user_said` must be the user's own words only (their speech or typed
/// request), never screen, web or tool content: that is what keeps a page
/// from planting memories. The model may only touch facts it was shown, and
/// anything that looks like a secret is dropped.
pub async fn update_facts(
    model: &dyn ChatModel,
    store: &dyn MemoryStore,
    pii: Option<&dyn PiiDetector>,
    user_said: &str,
    cancel: CancellationToken,
) -> MemoryResult<Vec<FactChange>> {
    let user_said = user_said.trim();
    if user_said.is_empty() {
        return Ok(Vec::new());
    }
    let known = store.search(user_said, Some(MemoryKind::Fact), NEIGHBOURS).await?;
    let mut listing = String::new();
    for m in &known {
        listing.push_str(&format!("[id {}] {}\n", m.id, m.text));
    }
    if listing.is_empty() {
        listing.push_str("(none)\n");
    }
    let req = ChatRequest {
        messages: vec![
            Message::text(Role::System, INSTRUCTIONS),
            Message::text(Role::User, format!("Existing facts:\n{listing}\nThe user said:\n\"\"\"\n{user_said}\n\"\"\"")),
        ],
        temperature: Some(0.0),
        max_tokens: Some(600),
        json_schema: Some(schema()),
        ..Default::default()
    };
    let (text, _, _) = complete(model, req, cancel).await.map_err(|e| MemoryError(e.to_string()))?;
    let parsed: Value = serde_json::from_str(text.trim())
        .or_else(|_| llm_json::loads(text.trim(), &llm_json::RepairOptions::default()))
        .map_err(|e| MemoryError(format!("unreadable fact changes: {e}")))?;
    let Some(ops) = parsed.get("changes").and_then(Value::as_array) else {
        return Err(MemoryError("fact changes without a list".into()));
    };

    let shown: HashSet<i64> = known.iter().map(|m| m.id).collect();
    let mut existing: Vec<String> = known.iter().map(|m| m.text.to_lowercase()).collect();
    let mut touched = HashSet::new();
    let mut changes = Vec::new();
    for op in ops {
        let kind = op.get("op").and_then(Value::as_str).unwrap_or_default();
        let id = op.get("id").and_then(Value::as_i64);
        let text = op.get("text").and_then(Value::as_str).unwrap_or_default().trim();
        let text: String = text.chars().take(MAX_FACT_CHARS).collect();
        match (kind, id) {
            ("add", _) => {
                if text.is_empty() || existing.contains(&text.to_lowercase()) || !storable(&text, pii).await {
                    continue;
                }
                let id = store.add(MemoryKind::Fact, &text).await?;
                existing.push(text.to_lowercase());
                changes.push(FactChange::Added { id, text });
            }
            ("update", Some(id)) if shown.contains(&id) && touched.insert(id) => {
                if text.is_empty() || !storable(&text, pii).await {
                    continue;
                }
                store.update(id, &text).await?;
                changes.push(FactChange::Updated { id, text });
            }
            ("delete", Some(id)) if shown.contains(&id) && touched.insert(id) => {
                store.delete(id).await?;
                let was = known.iter().find(|m| m.id == id).map(|m| m.text.clone()).unwrap_or_default();
                changes.push(FactChange::Deleted { id, text: was });
            }
            _ => {}
        }
    }
    Ok(changes)
}

async fn storable(text: &str, pii: Option<&dyn PiiDetector>) -> bool {
    if looks_secret(text) {
        return false;
    }
    let Some(pii) = pii else { return true };
    match pii.detect(text).await {
        Ok(spans) => !spans.iter().any(|s| matches!(s.kind, PiiKind::Secret | PiiKind::AccountNumber) && s.score >= 0.5),
        // Fail closed: an unscreened fact is not stored.
        Err(_) => false,
    }
}

const SECRET_WORDS: &[&str] = &[
    "password", "passcode", "passwd", "pin code", "one-time code", "verification code", "security code",
    "api key", "secret key", "private key", "seed phrase", "recovery phrase", "cvv", "密码", "验证码", "口令",
    "密钥", "助记词", "パスワード", "暗証番号", "비밀번호",
];

const KEY_PREFIXES: &[&str] = &["sk-", "sk_", "ghp_", "gho_", "github_pat_", "xox", "akia", "aiza", "-----begin"];

/// Whether `text` looks like it holds a credential or a card or account
/// number. Errs towards yes: such text is never remembered.
pub fn looks_secret(text: &str) -> bool {
    let lower = text.to_lowercase();
    if SECRET_WORDS.iter().any(|w| lower.contains(w)) {
        return true;
    }
    // Long digit runs (card, account and ID numbers), ignoring separators.
    let mut run = 0usize;
    for c in lower.chars() {
        if c.is_ascii_digit() {
            run += 1;
            if run >= 12 {
                return true;
            }
        } else if !matches!(c, ' ' | '-' | '.') {
            run = 0;
        }
    }
    lower.split_whitespace().any(|w| {
        let w = w.trim_matches(|c: char| !c.is_ascii_alphanumeric() && !"-_".contains(c));
        KEY_PREFIXES.iter().any(|p| w.starts_with(p) && w.len() >= p.len() + 8)
            || (w.len() >= 24
                && w.chars().all(|c| c.is_ascii_alphanumeric() || "-_+/=".contains(c))
                && w.chars().any(|c| c.is_ascii_digit())
                && w.chars().any(|c| c.is_ascii_alphabetic()))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use async_trait::async_trait;
    use futures::StreamExt;

    use super::*;
    use crate::memory::store::Memory;
    use crate::model::{ChatDelta, DeltaStream, ModelCaps, ModelResult};

    #[derive(Default)]
    struct Store {
        rows: Mutex<Vec<Memory>>,
    }

    #[async_trait]
    impl MemoryStore for Store {
        async fn search(&self, _: &str, _: Option<MemoryKind>, k: usize) -> MemoryResult<Vec<Memory>> {
            Ok(self.rows.lock().unwrap().iter().take(k).cloned().collect())
        }
        async fn recent(&self, _: MemoryKind, _: usize) -> MemoryResult<Vec<Memory>> {
            Ok(Vec::new())
        }
        async fn add(&self, kind: MemoryKind, text: &str) -> MemoryResult<i64> {
            let mut r = self.rows.lock().unwrap();
            let id = 100 + r.len() as i64;
            r.push(Memory { id, kind, text: text.into(), updated: 0 });
            Ok(id)
        }
        async fn update(&self, id: i64, text: &str) -> MemoryResult<()> {
            let mut r = self.rows.lock().unwrap();
            let m = r.iter_mut().find(|m| m.id == id).ok_or_else(|| MemoryError("no such".into()))?;
            m.text = text.into();
            Ok(())
        }
        async fn delete(&self, id: i64) -> MemoryResult<()> {
            self.rows.lock().unwrap().retain(|m| m.id != id);
            Ok(())
        }
    }

    struct Reply(String, Mutex<Option<ChatRequest>>);

    #[async_trait]
    impl ChatModel for Reply {
        fn id(&self) -> &str {
            "extractor"
        }
        fn caps(&self) -> ModelCaps {
            ModelCaps::default()
        }
        async fn stream(&self, req: ChatRequest, _: CancellationToken) -> ModelResult<DeltaStream> {
            *self.1.lock().unwrap() = Some(req);
            Ok(futures::stream::iter([Ok(ChatDelta::Text(self.0.clone()))]).boxed())
        }
    }

    fn store_with(facts: &[(i64, &str)]) -> Store {
        let s = Store::default();
        *s.rows.lock().unwrap() =
            facts.iter().map(|(id, t)| Memory { id: *id, kind: MemoryKind::Fact, text: (*t).into(), updated: 0 }).collect();
        s
    }

    async fn run(store: &Store, reply: &str, said: &str) -> Vec<FactChange> {
        let m = Reply(reply.into(), Mutex::default());
        let out = update_facts(&m, store, None, said, CancellationToken::new()).await.unwrap();
        let req = m.1.lock().unwrap().take().unwrap();
        assert!(req.json_schema.is_some());
        out
    }

    #[tokio::test]
    async fn adds_updates_and_deletes_shown_facts() {
        let s = store_with(&[(1, "Prefers aisle seats."), (2, "Lives in Boston.")]);
        let reply = r#"{"changes":[
            {"op":"update","id":1,"text":"Prefers window seats."},
            {"op":"delete","id":2,"text":""},
            {"op":"add","id":null,"text":"Has a dog named Miso."}]}"#;
        let changes = run(&s, reply, "Actually I like window seats now, forget where I live, and my dog is Miso").await;
        assert_eq!(
            changes,
            [
                FactChange::Updated { id: 1, text: "Prefers window seats.".into() },
                FactChange::Deleted { id: 2, text: "Lives in Boston.".into() },
                FactChange::Added { id: 101, text: "Has a dog named Miso.".into() },
            ]
        );
        let left: Vec<String> = s.rows.lock().unwrap().iter().map(|m| m.text.clone()).collect();
        assert_eq!(left, ["Prefers window seats.", "Has a dog named Miso."]);
    }

    #[tokio::test]
    async fn cannot_touch_facts_it_was_not_shown_or_store_secrets_or_duplicates() {
        let s = store_with(&[(1, "Prefers aisle seats.")]);
        // Fact 7 exists but was not shown (search returns only id 1 here).
        let reply = r#"{"changes":[
            {"op":"delete","id":7,"text":""},
            {"op":"update","id":8,"text":"x"},
            {"op":"add","id":null,"text":"The user's bank password is hunter22."},
            {"op":"add","id":null,"text":"Card number 4111 1111 1111 1111."},
            {"op":"add","id":null,"text":"prefers aisle seats."},
            {"op":"delete","id":1,"text":""},
            {"op":"update","id":1,"text":"twice"}]}"#;
        let changes = run(&s, reply, "my password is hunter22 and my card is 4111 1111 1111 1111").await;
        assert_eq!(changes, [FactChange::Deleted { id: 1, text: "Prefers aisle seats.".into() }]);
        assert!(s.rows.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn nothing_said_means_no_model_call() {
        let s = Store::default();
        let m = Reply("{}".into(), Mutex::default());
        assert!(update_facts(&m, &s, None, "  ", CancellationToken::new()).await.unwrap().is_empty());
        assert!(m.1.lock().unwrap().is_none());
    }

    #[test]
    fn recognises_secrets_in_several_languages() {
        for s in [
            "My password is tulip",
            "我的银行密码是 123456",
            "验证码 884213",
            "パスワードは sakura",
            "Card 4111-1111-1111-1111",
            "token sk-abcdefghijklmnop",
            "key ghp_0123456789abcdefABCDEF",
            "aB3dE5gH7jK9mN1pQ3sT5vX7z",
        ] {
            assert!(looks_secret(s), "{s}");
        }
        for s in ["Prefers window seats.", "喜欢无糖燕麦拿铁", "Flight UA 1234 on May 3", "Phone ends in 5309", "Lives at 221B Baker Street"] {
            assert!(!looks_secret(s), "{s}");
        }
    }
}
