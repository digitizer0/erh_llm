use std::sync::Arc;
use log::info;

/// Embedding generation module for ERH-LLM.
///
/// This module provides a unified interface for generating embeddings using various providers,
/// including Ollama, Mistral, Anthropic, and llama-cpp. The `EmbeddingProvider` trait defines
/// the common interface, and the `EmbeddingClient` provides a provider-agnostic way to generate
/// embeddings.

use async_trait::async_trait;


use std::path::PathBuf;

use thiserror::Error;

#[cfg(feature = "native")]
use {
    llama_cpp_2::{

        context::params::LlamaContextParams,
        llama_backend::LlamaBackend,
        model::LlamaModel,
        model::params::LlamaModelParams,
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

    /// Llama.cpp model load error
    #[error("Llama model load error: {0}")]
    LlamaModelLoadError(String),

    /// Llama.cpp context load error
    #[error("Llama context load error: {0}")]
    LlamaContextLoadError(String),
}

impl From<llama_cpp_2::LlamaModelLoadError> for EmbeddingError {
    fn from(err: llama_cpp_2::LlamaModelLoadError) -> Self {
        EmbeddingError::LlamaModelLoadError(err.to_string())
    }
}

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
    config: LlamaCppConfig,
    backend: LlamaBackend,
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
        let backend = LlamaBackend::init()
            .map_err(|e| EmbeddingError::ModelError(format!("Failed to initialize backend: {}", e)))?;

        let mut model_params = LlamaModelParams::default();
        model_params = model_params.with_n_gpu_layers(0); // Disable GPU for now

        let model = LlamaModel::load_from_file(&backend, &config.model_path, &model_params)
            .map_err(|e| EmbeddingError::LlamaModelLoadError(e.to_string()))?;


        Ok(Self {
            model: Arc::new(model),
            config,
            backend,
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

        let tokens = self.model.str_to_token(c_string.to_str().unwrap(), llama_cpp_2::model::AddBos::Always)
            .map_err(|e| EmbeddingError::TokenizationError(format!("Failed to tokenize: {}", e)))?;

        Ok(tokens.into_iter().map(|t| t.0).collect())
    }
}

#[cfg(feature = "native")]
#[async_trait]
impl EmbeddingProvider for LlamaCppEmbeddingProvider {
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        if input.trim().is_empty() {
            return Err(EmbeddingError::InvalidInput("Input text cannot be empty".to_string()));
        }

        // Create a new context for this request
        let mut context_params = LlamaContextParams::default();
        context_params = context_params.with_n_ctx(Some(std::num::NonZeroU32::new(self.config.n_ctx as u32).unwrap()));
        context_params = context_params.with_embeddings(self.config.embedding);

        let mut context = self.model.new_context(&self.backend, context_params)
            .map_err(|e| EmbeddingError::LlamaContextLoadError(e.to_string()))?;

        let tokens = self.tokenize(input)?;
        let n_tokens = tokens.len();

        // Create a batch for evaluation
        let mut batch = llama_cpp_2::llama_batch::LlamaBatch::new(n_tokens, 1);
        for (i, &token) in tokens.iter().enumerate() {
            batch.add(llama_cpp_2::token::LlamaToken(token), i as i32, &[0], false);
        }

        // Evaluate the tokens to generate embeddings
        context.decode(&mut batch)
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to evaluate tokens: {}", e)))?;

        // Get the embeddings for the last token (or average, depending on use case)
        let embeddings = context.embeddings_ith(n_tokens as i32 - 1)
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {}", e)))?
            .to_vec();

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

pub(crate) fn generate_embeddings(_input:&str) -> Result<Vec<f32>, EmbeddingError> {
    //TODO Write this agnostic function
    Err(EmbeddingError::NoProviderAvailable)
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

    /// Helper function to check if a model file exists and is accessible.
    #[cfg(feature = "native")]
    fn model_file_exists(model_path: &str) -> bool {
        std::path::Path::new(model_path).exists()
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn test_llama_cpp_embedding_provider_valid_initialization() {
        // Use a default model path for testing
        let model_path = "ggml-model-q4_0.gguf";

        if !model_file_exists(model_path) {
            eprintln!(
                "Skipping test: Model file not found at {}. \
                To run this test, download a model file (e.g., from HuggingFace) and place it at {}.",
                model_path, model_path
            );
            return;
        }

        let config = LlamaCppConfig {
            model_path: PathBuf::from(model_path),
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
        };

        let result = LlamaCppEmbeddingProvider::new(config);
        assert!(result.is_ok(), "Failed to initialize LlamaCppEmbeddingProvider: {:?}", result.err());
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn test_llama_cpp_embedding_provider_tokenize() {
        // Use a default model path for testing
        let model_path = "ggml-model-q4_0.gguf";

        if !model_file_exists(model_path) {
            eprintln!(
                "Skipping test: Model file not found at {}. \
                To run this test, download a model file (e.g., from HuggingFace) and place it at {}.",
                model_path, model_path
            );
            return;
        }

        let config = LlamaCppConfig {
            model_path: PathBuf::from(model_path),
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
        };

        let provider = LlamaCppEmbeddingProvider::new(config).expect("Failed to initialize provider");
        let result = provider.tokenize("test input");
        assert!(result.is_ok(), "Failed to tokenize input: {:?}", result.err());

        let tokens = result.unwrap();
        assert!(!tokens.is_empty(), "Tokenization returned empty tokens");

        // Test empty input
        let result = provider.tokenize("");
        assert!(result.is_ok(), "Failed to tokenize empty input: {:?}", result.err());

        // Test input with special characters
        let result = provider.tokenize("test input with special chars: !@#$%^&*()");
        assert!(result.is_ok(), "Failed to tokenize input with special characters: {:?}", result.err());
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn test_llama_cpp_embedding_provider_generate_embeddings() {
        // Use a default model path for testing
        let model_path = "ggml-model-q4_0.gguf";

        if !model_file_exists(model_path) {
            eprintln!(
                "Skipping test: Model file not found at {}. \
                To run this test, download a model file (e.g., from HuggingFace) and place it at {}.",
                model_path, model_path
            );
            return;
        }

        let config = LlamaCppConfig {
            model_path: PathBuf::from(model_path),
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
        };

        let provider = LlamaCppEmbeddingProvider::new(config).expect("Failed to initialize provider");
        let result = provider.generate_embeddings("test input").await;
        assert!(result.is_ok(), "Failed to generate embeddings: {:?}", result.err());

        let embeddings = result.unwrap();
        assert!(!embeddings.is_empty(), "Embeddings are empty");
        assert!(embeddings.iter().all(|&x| x != 0.0), "Embeddings contain zeros");
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn test_llama_cpp_embedding_provider_context_window() {
        // Use a default model path for testing
        let model_path = "ggml-model-q4_0.gguf";

        if !model_file_exists(model_path) {
            eprintln!(
                "Skipping test: Model file not found at {}. \
                To run this test, download a model file (e.g., from HuggingFace) and place it at {}.",
                model_path, model_path
            );
            return;
        }

        // Use a small context window to test overflow
        let config = LlamaCppConfig {
            model_path: PathBuf::from(model_path),
            n_threads: 4,
            n_ctx: 10, // Small context window
            embedding: true,
        };

        let provider = LlamaCppEmbeddingProvider::new(config).expect("Failed to initialize provider");

        // Generate a long input that exceeds the context window
        let long_input = "This is a very long input that should exceed the small context window size. ".repeat(5);
        let result = provider.generate_embeddings(&long_input).await;

        // The provider should handle this gracefully, but the exact behavior depends on the model
        assert!(result.is_ok(), "Failed to handle long input: {:?}", result.err());
    }

    #[cfg(feature = "native")]
    #[tokio::test]
    async fn test_llama_cpp_model_file_check() {
        // Use a default model path for testing
        let model_path = "ggml-model-q4_0.gguf";

        if !model_file_exists(model_path) {
            eprintln!(
                "\n=== Model File Check ===\n\
                Model file not found at {}.\n\n\
                To run tests with llama-cpp, you need to download a model file.\n\
                Here are the steps to set up the model:\n\n\
                1. Download a model file (e.g., from HuggingFace Hub):\n\
                   - Example: https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_0.gguf\n\
                2. Place the model file in the project root directory.\n\
                3. Rename the model file to 'ggml-model-q4_0.gguf' or update the test configuration.\n\n\
                Note: Model files can be large (several GB), so ensure you have enough disk space.\n",
                model_path
            );
        } else {
            println!("Model file found at {}. Tests can be run with this model.", model_path);
        }
    }
}
