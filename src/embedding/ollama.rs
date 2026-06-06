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
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        if input.trim().is_empty() {
            return Err(EmbeddingError::InvalidInput("Input text cannot be empty".to_string()));
        }

        let request = OllamaEmbeddingRequest {
            model: self.config.model.clone(),
            prompt: input.to_string(),
        };

        let response = self
            .client
            .post(format!("{}/api/embeddings", self.config.base_url))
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
        Ok(embedding_response.embeddings)
    }

    fn name(&self) -> &str {
        "Ollama"
    }
}

/// Request payload for the Ollama embedding API.
#[derive(Debug, Serialize)]
struct OllamaEmbeddingRequest {
    model: String,
    prompt: String,
}

/// Response payload from the Ollama embedding API.
#[derive(Debug, Deserialize)]
struct OllamaEmbeddingResponse {
    embeddings: Vec<f32>,
}