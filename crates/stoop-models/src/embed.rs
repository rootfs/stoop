//! OpenAI-compatible text embeddings (`/v1/embeddings`), for memory search.

use std::time::Duration;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use stoop_core::memory::{Embedder, MemoryError, MemoryResult};

use crate::endpoint::Endpoint;

const TIMEOUT: Duration = Duration::from_secs(20);
/// Inputs per request; keeps one batch from monopolising the server.
const BATCH: usize = 32;

#[derive(Debug, Clone)]
pub struct OpenAiEmbedder {
    endpoint: Endpoint,
    model: String,
}

impl OpenAiEmbedder {
    pub fn new(endpoint: Endpoint, model: impl Into<String>) -> Self {
        Self { endpoint, model: model.into() }
    }
}

#[derive(Deserialize)]
struct Response {
    data: Vec<Item>,
}

#[derive(Deserialize)]
struct Item {
    index: usize,
    embedding: Vec<f32>,
}

#[async_trait]
impl Embedder for OpenAiEmbedder {
    fn model(&self) -> &str {
        &self.model
    }

    async fn embed(&self, texts: &[String]) -> MemoryResult<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(BATCH) {
            let body = json!({ "model": self.model, "input": chunk, "encoding_format": "float" });
            let resp = self.endpoint.post("embeddings", &body, TIMEOUT).await.map_err(|e| MemoryError(e.to_string()))?;
            let parsed: Response = resp.json().await.map_err(|e| MemoryError(format!("embeddings: {e}")))?;
            out.extend(order(parsed.data, chunk.len())?);
        }
        Ok(out)
    }
}

/// Puts vectors back in input order, normalised to unit length so a dot
/// product is the cosine.
fn order(mut data: Vec<Item>, expected: usize) -> MemoryResult<Vec<Vec<f32>>> {
    data.sort_by_key(|i| i.index);
    let dims = data.first().map(|i| i.embedding.len()).unwrap_or(0);
    if data.len() != expected
        || data.iter().enumerate().any(|(n, i)| i.index != n || i.embedding.len() != dims)
        || dims == 0
    {
        return Err(MemoryError(format!("embeddings: expected {expected} vectors of one size")));
    }
    Ok(data
        .into_iter()
        .map(|i| {
            let mut v = i.embedding;
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                v.iter_mut().for_each(|x| *x /= norm);
            }
            v
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(index: usize, embedding: &[f32]) -> Item {
        Item { index, embedding: embedding.to_vec() }
    }

    #[test]
    fn vectors_come_back_in_input_order_and_unit_length() {
        let v = order(vec![item(1, &[0.0, 2.0]), item(0, &[3.0, 4.0])], 2).unwrap();
        assert_eq!(v, [vec![0.6, 0.8], vec![0.0, 1.0]]);
    }

    #[test]
    fn short_or_ragged_replies_are_errors() {
        assert!(order(vec![item(0, &[1.0])], 2).is_err());
        assert!(order(vec![item(0, &[1.0]), item(1, &[1.0, 2.0])], 2).is_err());
        assert!(order(vec![item(0, &[1.0]), item(0, &[1.0])], 2).is_err());
    }
}
