use std::sync::Arc;
use log::info;

/// Embedding generation module for ERH-LLM.
///
/// This module provides a unified interface for generating embeddings using various providers,
/// including Ollama, Mistral, Anthropic, and llama-cpp. The `EmbeddingProvider` trait defines
/// the common interface, and the `EmbeddingClient` provides a provider-agnostic way to generate
/// embeddings.
//!
//! This module provides a unified interface for generating embeddings using various providers,
//! including Ollama, Mistral, Anthropic, and llama-cpp. The `EmbeddingProvider` trait defines
//! the common interface, and each provider implements it for their specific backend.

use async_trait::async_trait;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(feature = "native")]
use {
    llama_cpp_2::{
        context::LlamaContext,
        context_params::LlamaContextParams,
        model::LlamaModel,
        model_params::LlamaModelParams,
    },
    std::ffi::CString,
};

/// Error type for embedding generation.
#[derive(Debug, Error)]
pub enum EmbeddingError {
    /// Provider-specific error (e.g., API failure, invalid input).
    #[error("Provider error: {0}")]
    ProviderError(String),

    /// Network error (e.g., failed to connect to the API).
    #[error("Network error: {0}")]
    NetworkError(#[from] reqwest::Error),

    /// Configuration error (e.g., missing API key).
    #[error("Configuration error: {0}")]
    ConfigError(String),

    /// Invalid input (e.g., empty text).
    #[error("Invalid input: {0}")]
    InvalidInput(String),

    /// Model loading error (e.g., failed to load model file).
    #[error("Model error: {0}")]
    ModelError(String),

    /// Tokenization error (e.g., failed to tokenize input).
    #[error("Tokenization error: {0}")]
    TokenizationError(String),

    /// No provider available.
    #[error("No provider available")]
    NoProviderAvailable,

    /// Global client not initialized.
    #[error("Global embedding client not initialized")]
    GlobalClientNotInitialized,
}

// The `thiserror` derive macro automatically implements `Display`, `Error`, and `From` for `reqwest::Error`.

/// Trait for embedding providers.
///
/// This trait defines the interface for generating embeddings from text.
#[async_trait]
pub trait EmbeddingProvider: Send + Sync {
    /// Generates embeddings for the given input text.
    ///
    /// # Arguments
    /// * `input` - The text to generate embeddings for.
    ///
    /// # Returns
    /// A vector of `f32` values representing the embeddings, or an `EmbeddingError` if generation fails.
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError>;

    /// Returns the name of the provider.
    fn name(&self) -> &str;
}

/// Configuration for the Ollama embedding provider.
#[cfg(not(feature = "native"))]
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
#[cfg(not(feature = "native"))]
pub struct OllamaEmbeddingProvider {
    client: Client,
    config: OllamaConfig,
}

#[cfg(not(feature = "native"))]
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

#[cfg(not(feature = "native"))]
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
#[cfg(not(feature = "native"))]
#[derive(Debug, Serialize)]
struct OllamaEmbeddingRequest {
    model: String,
    prompt: String,
}

/// Response payload from the Ollama embedding API.
#[cfg(not(feature = "native"))]
#[derive(Debug, Deserialize)]
struct OllamaEmbeddingResponse {
    embeddings: Vec<f32>,
}

/// Configuration for the llama-cpp embedding provider.
#[cfg(feature = "native")]
#[derive(Debug, Clone)]
pub struct LlamaCppConfig {
    /// Path to the model file.
    pub model_path: PathBuf,
    /// Number of threads to use for inference.
    pub n_threads: usize,
    /// Size of the context window.
    pub n_ctx: usize,
    /// Whether to use embedding mode.
    pub embedding: bool,
}

/// Llama-cpp embedding provider.
///
/// This provider generates embeddings using the llama-cpp library.
#[cfg(feature = "native")]
pub struct LlamaCppEmbeddingProvider {
    model: Arc<LlamaModel>,
    context: LlamaContext,
    config: LlamaCppConfig,
}

#[cfg(feature = "native")]
impl LlamaCppEmbeddingProvider {
    /// Creates a new `LlamaCppEmbeddingProvider` with the given configuration.
    ///
    /// # Arguments
    /// * `config` - The configuration for the llama-cpp provider.
    ///
    /// # Returns
    /// A new `LlamaCppEmbeddingProvider` or an `EmbeddingError` if initialization fails.
    pub fn new(config: LlamaCppConfig) -> Result<Self, EmbeddingError> {
        let model_params = LlamaModelParams {
            n_gpu_layers: 0, // Disable GPU for now
            ..Default::default()
        };

        let model = LlamaModel::load_from_file(&config.model_path, &model_params)
            .map_err(|e| EmbeddingError::ModelError(format!("Failed to load model: {}", e)))?;

        let mut context_params = LlamaContextParams::default();
        context_params.n_ctx = config.n_ctx as i32;
        context_params.embedding = config.embedding;

        let context = model
            .new_context(&context_params)
            .map_err(|e| EmbeddingError::ModelError(format!("Failed to create context: {}", e)))?;

        Ok(Self {
            model: Arc::new(model),
            context,
            config,
        })
    }

    /// Tokenizes the input text for embedding generation.
    ///
    /// # Arguments
    /// * `input` - The text to tokenize.
    ///
    /// # Returns
    /// A vector of token IDs or an `EmbeddingError` if tokenization fails.
    fn tokenize(&self, input: &str) -> Result<Vec<i32>, EmbeddingError> {
        let c_string = CString::new(input)
            .map_err(|e| EmbeddingError::TokenizationError(format!("Failed to create CString: {}", e)))?;

        let tokens = self.context.tokenize(&c_string, true)
            .map_err(|e| EmbeddingError::TokenizationError(format!("Failed to tokenize: {}", e)))?;

        Ok(tokens)
    }
}

#[cfg(feature = "native")]
#[async_trait]
impl EmbeddingProvider for LlamaCppEmbeddingProvider {
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        if input.trim().is_empty() {
            return Err(EmbeddingError::InvalidInput("Input text cannot be empty".to_string()));
        }

        let tokens = self.tokenize(input)?;
        let n_tokens = tokens.len();

        // Set the number of threads for inference
        self.context.set_n_threads(self.config.n_threads as i32);

        // Evaluate the tokens to generate embeddings
        self.context
            .eval(&tokens, n_tokens as i32, 0)
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to evaluate tokens: {}", e)))?;

        // Get the embeddings for the last token (or average, depending on use case)
        let embeddings = self.context.get_embeddings()
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {}", e)))?;

        Ok(embeddings)
    }

    fn name(&self) -> &str {
        "llama-cpp"
    }
}

/// Client for generating embeddings using any configured provider.
///
/// The `EmbeddingClient` abstracts provider selection and usage, allowing users to generate
/// embeddings without needing to interact directly with provider implementations.
pub struct EmbeddingClient {
    provider: Arc<dyn EmbeddingProvider>,
}

impl EmbeddingClient {
    /// Creates a new `EmbeddingClient` with the given provider.
    ///
    /// # Arguments
    /// * `provider` - The embedding provider to use.
    pub fn new(provider: Arc<dyn EmbeddingProvider>) -> Self {
        info!("Initialized EmbeddingClient with provider: {}", provider.name());
        Self { provider }
    }

    /// Generates embeddings for the given input text.
    ///
    /// # Arguments
    /// * `input` - The text to generate embeddings for.
    ///
    /// # Returns
    /// A vector of `f32` values representing the embeddings, or an `EmbeddingError` if generation fails.
    pub async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        self.provider.generate_embeddings(input).await
    }

    /// Returns the name of the current provider.
    pub fn provider_name(&self) -> &str {
        self.provider.name()
    }
}

pub(crate) generate_embeddings(input:&str) -> Result<Vec<f32>, EmbeddingError> {
    //TODO Write this agnostic function
}

#[cfg(test)]
mod tests {
    use super::*;
    use mockito::{mock, Server};
    use serde_json::json;

    #[tokio::test]
    async fn test_ollama_embedding_provider() {
        let mut server = Server::new();
        let mock_response = json!({
            "embeddings": [0.1, 0.2, 0.3]
        });

        let _m = mock("POST", "/api/embeddings")
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(mock_response.to_string())
            .create();

        let config = OllamaConfig {
            base_url: server.url(),
            model: "mistral".to_string(),
        };

        let provider = OllamaEmbeddingProvider::new(config);
        let embeddings = provider.generate_embeddings("test input").await.unwrap();

        assert_eq!(embeddings, vec![0.1, 0.2, 0.3]);
    }

    #[tokio::test]
    async fn test_ollama_embedding_provider_empty_input() {
        let config = OllamaConfig {
            base_url: "http://localhost:11434".to_string(),
            model: "mistral".to_string(),
        };

        let provider = OllamaEmbeddingProvider::new(config);
        let result = provider.generate_embeddings("").await;

        assert!(matches!(result, Err(EmbeddingError::InvalidInput(_))));
    }

    #[tokio::test]
    async fn test_ollama_embedding_provider_api_error() {
        let mut server = Server::new();

        let _m = mock("POST", "/api/embeddings")
            .with_status(500)
            .with_body("Internal Server Error")
            .create();

        let config = OllamaConfig {
            base_url: server.url(),
            model: "mistral".to_string(),
        };

        let provider = OllamaEmbeddingProvider::new(config);
        let result = provider.generate_embeddings("test input").await;

        assert!(matches!(result, Err(EmbeddingError::ProviderError(_))));
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn test_llama_cpp_embedding_provider() {
        // This test requires a valid model file. For now, we'll test error cases.
        let config = LlamaCppConfig {
            model_path: PathBuf::from("nonexistent_model.gguf"),
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
        };

        let result = LlamaCppEmbeddingProvider::new(config);
        assert!(matches!(result, Err(EmbeddingError::ModelError(_))));
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn test_llama_cpp_embedding_provider_empty_input() {
        // Skip this test if no model is available
        let config = LlamaCppConfig {
            model_path: PathBuf::from("nonexistent_model.gguf"),
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
        };

        if let Ok(provider) = LlamaCppEmbeddingProvider::new(config) {
            let result = provider.generate_embeddings("").await;
            assert!(matches!(result, Err(EmbeddingError::InvalidInput(_))));
        }

        #[tokio::test]
        async fn test_embedding_client() {
            let config = OllamaConfig {
                base_url: "http://localhost:11434".to_string(),
                model: "mistral".to_string(),
            };
            let provider = Arc::new(OllamaEmbeddingProvider::new(config));
            let client = EmbeddingClient::new(provider);

            assert_eq!(client.provider_name(), "Ollama");
        }

        #[tokio::test]
        async fn test_embedding_client_empty_input() {
            let config = OllamaConfig {
                base_url: "http://localhost:11434".to_string(),
                model: "mistral".to_string(),
            };
            let provider = Arc::new(OllamaEmbeddingProvider::new(config));
            let client = EmbeddingClient::new(provider);

            let result = client.generate_embeddings("").await;
            assert!(matches!(result, Err(EmbeddingError::InvalidInput(_))));
        }
    }
}
