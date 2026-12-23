//! Running several PII detectors as one.

use std::sync::Arc;

use async_trait::async_trait;
use stoop_core::safety::gate::{GuardResult, PiiDetector, PiiSpan};

/// Union of several detectors, run concurrently. If any of them fails the
/// whole detection fails: a partial answer could hide what the failed
/// detector would have found.
#[derive(Clone)]
pub struct UnionPiiDetector {
    detectors: Vec<Arc<dyn PiiDetector>>,
}

impl std::fmt::Debug for UnionPiiDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnionPiiDetector")
            .field("detectors", &self.detectors.len())
            .finish()
    }
}

impl UnionPiiDetector {
    pub fn new(detectors: Vec<Arc<dyn PiiDetector>>) -> Self {
        Self { detectors }
    }
}

#[async_trait]
impl PiiDetector for UnionPiiDetector {
    async fn detect(&self, text: &str) -> GuardResult<Vec<PiiSpan>> {
        let results =
            futures::future::join_all(self.detectors.iter().map(|d| d.detect(text))).await;
        let mut out: Vec<PiiSpan> = Vec::new();
        for spans in results {
            for s in spans? {
                match out
                    .iter_mut()
                    .find(|o| o.kind == s.kind && o.text == s.text)
                {
                    Some(o) => o.score = o.score.max(s.score),
                    None => out.push(s),
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use stoop_core::safety::gate::{GuardError, PiiKind};

    use super::*;

    struct Fixed(GuardResult<Vec<PiiSpan>>);
    #[async_trait]
    impl PiiDetector for Fixed {
        async fn detect(&self, _: &str) -> GuardResult<Vec<PiiSpan>> {
            self.0.clone()
        }
    }

    fn span(kind: PiiKind, text: &str, score: f32) -> PiiSpan {
        PiiSpan {
            kind,
            text: text.into(),
            score,
        }
    }

    #[tokio::test]
    async fn merges_spans_and_fails_closed() {
        let a = Arc::new(Fixed(Ok(vec![span(PiiKind::Email, "a@b.example", 0.6)])));
        let b = Arc::new(Fixed(Ok(vec![
            span(PiiKind::Email, "a@b.example", 0.99),
            span(PiiKind::Phone, "555", 0.7),
        ])));
        let u = UnionPiiDetector::new(vec![a.clone(), b.clone()]);
        let got = u.detect("x").await.unwrap();
        assert_eq!(
            got,
            vec![
                span(PiiKind::Email, "a@b.example", 0.99),
                span(PiiKind::Phone, "555", 0.7)
            ]
        );

        let broken = Arc::new(Fixed(Err(GuardError("model missing".into()))));
        let u = UnionPiiDetector::new(vec![a, broken, b]);
        assert!(u.detect("x").await.is_err());
    }
}
