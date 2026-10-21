// Embedding generation module for ERH-LLM.
//
// This module provides a unified interface for generating embeddings using various providers,
// including Ollama and llama-cpp. The `EmbeddingProvider` trait defines the common interface,
// and the `EmbeddingClient` provides a provider-agnostic way to generate embeddings.

use std::sync::Arc;
use log::info;
use async_trait::async_trait;
use thiserror::Error;

#[cfg(not(feature="native"))]
pub mod ollama;
#[cfg(not(feature="native"))]
pub use ollama::{OllamaConfig, OllamaEmbeddingProvider};

#[cfg(feature = "native")]
pub mod native;
#[cfg(feature = "native")]
pub use native::{LlamaCppConfig, LlamaCppEmbeddingProvider, PoolingStrategy};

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

    /// The embed worker's job queue is full (back-pressure under load).
    #[error("Embedding queue full — worker is saturated, try again later")]
    QueueFull,

    /// The embed worker did not finish the job within the configured timeout.
    #[error("Embedding request timed out")]
    Timeout,

    /// Global client not initialized.
    #[error("Global embedding client not initialized")]
    GlobalClientNotInitialized,

    /// Llama.cpp model load error
    #[error("Llama model load error: {0}")]
    LlamaModelLoadError(String),

    /// Llama.cpp context load error
    #[error("Llama context load error: {0}")]
    LlamaContextLoadError(String),
}

#[cfg(feature = "native")]
impl From<llama_cpp_2::LlamaModelLoadError> for EmbeddingError {
    fn from(err: llama_cpp_2::LlamaModelLoadError) -> Self {
        EmbeddingError::LlamaModelLoadError(err.to_string())
    }
}

#[cfg(feature = "native")]
impl From<llama_cpp_2::LlamaContextLoadError> for EmbeddingError {
    fn from(err: llama_cpp_2::LlamaContextLoadError) -> Self {
        EmbeddingError::LlamaContextLoadError(err.to_string())
    }
}

// The `thiserror` derive macro automatically implements `Display`, `Error`, and `From` for `reqwest::Error`.

/// Trait for embedding providers.
///
/// This trait defines the interface for generating embeddings from text.
#[async_trait]
pub trait EmbeddingProvider {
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
