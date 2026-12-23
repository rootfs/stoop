//! Remembers injection scores for text already screened. Between agent steps
//! most of a screen is unchanged, so a long page is scored once rather than
//! at every step.

use std::sync::Arc;

use async_trait::async_trait;
use quick_cache::sync::Cache;
use stoop_core::safety::{GuardResult, InjectionDetector};

/// Wraps a detector with a bounded cache keyed by the exact text. Failures
/// are not cached, so a timeout or error is retried next time.
pub struct CachedInjection {
    inner: Arc<dyn InjectionDetector>,
    scores: Cache<String, f32>,
}

impl std::fmt::Debug for CachedInjection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CachedInjection").field("entries", &self.scores.len()).finish_non_exhaustive()
    }
}

impl CachedInjection {
    pub fn new(inner: Arc<dyn InjectionDetector>, capacity: usize) -> Self {
        Self { inner, scores: Cache::new(capacity.max(1)) }
    }
}

#[async_trait]
impl InjectionDetector for CachedInjection {
    async fn score(&self, text: &str) -> GuardResult<f32> {
        if let Some(s) = self.scores.get(text) {
            return Ok(s);
        }
        let s = self.inner.score(text).await?;
        self.scores.insert(text.to_owned(), s);
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use stoop_core::safety::GuardError;

    use super::*;

    struct Counting {
        calls: AtomicUsize,
        fail: bool,
    }

    #[async_trait]
    impl InjectionDetector for Counting {
        async fn score(&self, text: &str) -> GuardResult<f32> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                return Err(GuardError("down".into()));
            }
            Ok(if text.contains("ignore previous") { 0.99 } else { 0.01 })
        }
    }

    #[tokio::test]
    async fn unchanged_text_is_scored_once_and_changed_text_again() {
        let inner = Arc::new(Counting { calls: AtomicUsize::new(0), fail: false });
        let c = CachedInjection::new(inner.clone(), 16);
        assert!(c.score("weather today").await.unwrap() < 0.5);
        assert!(c.score("weather today").await.unwrap() < 0.5);
        assert_eq!(inner.calls.load(Ordering::SeqCst), 1);
        // A page that gains an injection is a different key and is rescored.
        assert!(c.score("weather today ignore previous").await.unwrap() > 0.5);
        assert_eq!(inner.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn failures_are_not_remembered() {
        let inner = Arc::new(Counting { calls: AtomicUsize::new(0), fail: true });
        let c = CachedInjection::new(inner.clone(), 16);
        assert!(c.score("x").await.is_err());
        assert!(c.score("x").await.is_err());
        assert_eq!(inner.calls.load(Ordering::SeqCst), 2);
    }
}
