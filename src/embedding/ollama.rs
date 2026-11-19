// Ollama embedding provider implementation

use async_trait::async_trait;
use reqwest::Client;
use serde::{Serialize, Deserialize};

use super::{EmbeddingError, EmbeddingProvider};

/// Configuration for the Ollama embedding provider.
#[derive(Debug, Clone)]
pub struct OllamaConfig {
    /// The base URL of the Ollama API (e.g., "http://localhost:11434").
    pub base_url: String,
    /// The name of the model to use for embeddings (e.g., "mistral").
    pub model: String,
}

/// Ollama embedding provider.
///
/// This provider forwards embedding requests to the Ollama API.
pub struct OllamaEmbeddingProvider {
    client: Client,
    config: OllamaConfig,
}

impl OllamaEmbeddingProvider {
    /// Creates a new `OllamaEmbeddingProvider` with the given configuration.
    ///
    /// # Arguments
    /// * `config` - The configuration for the Ollama provider.
    pub fn new(config: OllamaConfig) -> Self {
        Self {
            client: Client::new(),
            config,
        }
    }
}

#[async_trait]
impl EmbeddingProvider for OllamaEmbeddingProvider {
    /// Embeds `input` via Ollama's `/api/embed` endpoint.
    ///
    /// * `input` - the text to embed; must not be blank.
    ///
    /// Returns the first (only) vector of the response's `embeddings`
    /// array, or an error for blank input, HTTP failure or an empty result.
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        if input.trim().is_empty() {
            return Err(EmbeddingError::InvalidInput("Input text cannot be empty".to_string()));
        }

        let request = OllamaEmbeddingRequest {
            model: self.config.model.clone(),
            input: input.to_string(),
        };

        let response = self
            .client
            .post(format!("{}/api/embed", self.config.base_url.trim_end_matches('/')))
            .json(&request)
            .send()
            .await?;

        if !response.status().is_success() {
            let status = response.status();
            let error_msg = response.text().await.unwrap_or_default();
            return Err(EmbeddingError::ProviderError(format!(
                "Ollama API error: {} - {}",
                status, error_msg
            )));
        }

        let embedding_response: OllamaEmbeddingResponse = response.json().await?;
        embedding_response
            .embeddings
            .into_iter()
            .next()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| EmbeddingError::ProviderError("Ollama returned no embedding".to_string()))
    }

    /// Provider name used in logs.
    fn name(&self) -> &str {
        "Ollama"
    }
}

/// Request payload for Ollama's `/api/embed` endpoint.
#[derive(Debug, Serialize)]
struct OllamaEmbeddingRequest {
    model: String,
    input: String,
}

/// Response payload from `/api/embed`: one vector per input.
#[derive(Debug, Deserialize)]
struct OllamaEmbeddingResponse {
    embeddings: Vec<Vec<f32>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Provider pointed at a mock server.
    fn provider(url: String) -> OllamaEmbeddingProvider {
        OllamaEmbeddingProvider::new(OllamaConfig { base_url: url, model: "nomic".into() })
    }

    /// Calls `/api/embed` with `input` and returns `embeddings[0]`.
    #[tokio::test]
    async fn uses_api_embed_and_parses_first_vector() {
        let mut server = mockito::Server::new_async().await;
        let mock = server
            .mock("POST", "/api/embed")
            .match_body(mockito::Matcher::Json(serde_json::json!({"model": "nomic", "input": "hello"})))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(r#"{"model":"nomic","embeddings":[[0.1,0.2,0.3]]}"#)
            .create_async()
            .await;
        let v = provider(format!("{}/", server.url())).generate_embeddings("hello").await.unwrap();
        assert_eq!(v, vec![0.1, 0.2, 0.3]);
        mock.assert_async().await;
    }

    /// An empty `embeddings` array is an error, not an empty vector.
    #[tokio::test]
    async fn empty_embeddings_is_error() {
        let mut server = mockito::Server::new_async().await;
        let _mock = server
            .mock("POST", "/api/embed")
            .with_status(200)
            .with_body(r#"{"embeddings":[]}"#)
            .create_async()
            .await;
        let err = provider(server.url()).generate_embeddings("hello").await.unwrap_err();
        assert!(matches!(err, EmbeddingError::ProviderError(_)), "{err:?}");
    }
}
