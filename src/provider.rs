//! LLM Provider trait for abstracting different LLM backends.
//!
//! This module defines the [`LlmProvider`] trait which provides a common interface
//! for interacting with different LLM providers (Ollama, Anthropic, Mistral, etc.).

use crate::errors::Result;
use crate::{ChatMessage as ErhChatMessage, ModelConfig};
#[cfg(feature = "tools")]
use crate::ComponentRegistry;

/// Trait for LLM provider implementations.
///
/// This trait abstracts the common operations needed for LLM interactions:
/// - Generating embeddings
/// - Chat completions
/// - Chat completions with system messages
///
/// Each provider implementation can define its own options type through
/// the associated `Options` type.
#[async_trait::async_trait]
pub trait LlmProvider: Send + Sync {
    /// Provider-specific options type (e.g., ModelOptions for Ollama).
    ///
    /// This allows each provider to have its own configuration while
    /// maintaining a common interface.
    type Options: Default + Clone + Send + Sync;

    /// Generates a vector embedding for the given text chunk.
    ///
    /// # Arguments
    ///
    /// * `model` - The model configuration to use
    /// * `chunk` - The text to generate embeddings for
    ///
    /// # Returns
    ///
    /// A vector of floating-point values representing the embedding,
    /// or an error if the operation fails.
    async fn embed(&self, model: &ModelConfig, chunk: String) -> Result<Vec<f32>>;

    /// Sends a user message to the LLM with optional chat history.
    ///
    /// # Arguments
    ///
    /// * `model` - The model configuration to use
    /// * `history` - Previous chat messages for context
    /// * `options` - Provider-specific options
    /// * `user_text` - The user's message
    /// * `components` - Optional tool/component registry (requires `tools` feature)
    ///
    /// # Returns
    ///
    /// The LLM's response as a string, or an error if the operation fails.
    async fn chat(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        options: Self::Options,
        user_text: String,
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String>;

    /// Sends a system message and user message to the LLM with optional chat history.
    ///
    /// # Arguments
    ///
    /// * `model` - The model configuration to use
    /// * `history` - Previous chat messages for context
    /// * `options` - Provider-specific options
    /// * `system` - The system message/prompt to set context
    /// * `user_query` - The user's message
    /// * `components` - Optional tool/component registry (requires `tools` feature)
    ///
    /// # Returns
    ///
    /// The LLM's response as a string, or an error if the operation fails.
    async fn chat_with_system(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        options: Self::Options,
        system: String,
        user_query: String,
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String>;

    /// Streaming variant of [`chat_with_system`].
    #[allow(clippy::too_many_arguments)]
    ///
    /// Calls `on_chunk` for every text delta as it arrives from the provider.
    /// Returns the complete response text when the stream ends.
    ///
    /// The default implementation falls back to [`chat_with_system`] and calls
    /// `on_chunk` once with the full response, so providers that have not yet
    /// implemented native streaming still work correctly.
    async fn stream_chat_with_system(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        options: Self::Options,
        system: String,
        user_query: String,
        on_chunk: &mut (dyn FnMut(String) + Send),
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        let response = self.chat_with_system(
            model, history, options, system, user_query,
            #[cfg(feature = "tools")] components,
        ).await?;
        on_chunk(response.clone());
        Ok(response)
    }
}

/// Configuration for creating an Ollama provider instance.
#[derive(Debug, Clone)]
pub struct OllamaConfig {
    pub host: String,
    pub port: u16,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            host: "http://localhost".to_string(),
            port: 11434,
        }
    }
}

/// Configuration for creating an Anthropic provider instance.
#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    pub api_key: String,
    pub base_url: Option<String>,
}

impl AnthropicConfig {
    pub fn new(api_key: String) -> Self {
        Self {
            api_key,
            base_url: None,
        }
    }

    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = Some(base_url);
        self
    }
}

/// Configuration for creating a Mistral provider instance.
#[derive(Debug, Clone)]
pub struct MistralConfig {
    pub api_key: String,
    pub base_url: Option<String>,
}

impl MistralConfig {
    pub fn new(api_key: String) -> Self {
        Self {
            api_key,
            base_url: None,
        }
    }

    pub fn with_base_url(mut self, base_url: String) -> Self {
        self.base_url = Some(base_url);
        self
    }
}

/// Configuration for creating an OpenAI-compatible provider instance
/// (llama.cpp `llama-server`, vLLM, LM Studio, the OpenAI API, ...).
#[derive(Debug, Clone)]
pub struct OpenAiConfig {
    /// API root including the version segment, e.g. `http://host:8080/v1`.
    pub base_url: String,
    /// Bearer token; `None` for servers that need no authentication.
    pub api_key: Option<String>,
}

impl OpenAiConfig {
    pub fn new(base_url: impl Into<String>) -> Self {
        Self { base_url: base_url.into(), api_key: None }
    }

    pub fn with_api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }
}

/// Configuration for creating a native llama-cpp provider instance (e.g. Intel Arc via Vulkan).
///
/// Wraps [`crate::native::model::LlamaCppConfig`] – use [`NativeConfig::new`] with a path to a
/// GGUF model file, or build a [`crate::native::model::LlamaCppConfig`] directly for full control.
#[cfg(feature = "native")]
#[derive(Debug, Clone)]
pub struct NativeConfig {
    pub model_config: crate::native::model::LlamaCppConfig,
}

#[cfg(feature = "native")]
impl NativeConfig {
    /// Create a config pointing at the given GGUF model file with default parameters.
    pub fn new(model_path: impl Into<std::path::PathBuf>) -> Self {
        Self {
            model_config: crate::native::model::LlamaCppConfig::new(model_path),
        }
    }

    /// Use a fully constructed [`LlamaCppConfig`](crate::native::model::LlamaCppConfig).
    pub fn from_native_config(model_config: crate::native::model::LlamaCppConfig) -> Self {
        Self { model_config }
    }
}
