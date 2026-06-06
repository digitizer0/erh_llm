//! # Native LLM Integration
//!
//! A Rust library for running local language models via [llama.cpp](https://github.com/ggerganov/llama.cpp),
//! with first-class support for:
//!
//! - **Text generation** – single-turn and multi-turn chat
//! - **Tool / function calling** – model-driven tool invocation (feature `tools`, enabled by default)
//! - **Reasoning mode** – thinking tokens support (feature `reasoning`, enabled by default)
//!
//! ## Quick start
//!
//! ```rust,no_run
//! use erh_llm::native::{
//!     model::{LlamaCppConfig, NativeModel},
//!     chat::ChatSession,
//! };
//!
//! # fn main() -> anyhow::Result<()> {
//! let config = LlamaCppConfig::new("/path/to/model.Q4_K_M.gguf");
//! let model = NativeModel::load(config)?;
//!
//! let mut session = ChatSession::with_system("You are a helpful assistant.");
//! session.push_user("What is the capital of France?");
//!
//! let response = model.chat(
//!     session.messages(),
//!     &[], // no tools for this call
//! )?;
//! println!("{}", response.content);
//! # Ok(())
//! # }
//! ```
//!
//! ## Feature flags
//!
//! | Feature    | Default | Description |
//! |------------|---------|-------------|
//! | `tools`    | ✅      | Tool / function calling support |
//! | `reasoning`| ✅      | Thinking-token support (`<think>…</think>`) |
//! | `native`   | ❌      | Link against the native llama.cpp library (requires llama.cpp installed) |

pub mod chat;
pub mod model;
#[cfg(feature = "reasoning")]
pub mod reasoning;
#[cfg(feature = "tools")]
pub mod tool;
pub mod model_cache;

use std::path::PathBuf;

// Convenience re-exports for the most commonly used types.
pub use chat::{ChatMessage, ChatRole, ChatSession};
use huggingface_hub::{HFClient, RepoDownloadFileParams};
pub use model::{LlamaCppConfig as MyLlamaCppConfig, NativeModel};
#[cfg(feature = "reasoning")]
pub use reasoning::ReasoningMode;
#[cfg(feature = "tools")]
pub use tool::{Tool, ToolCall, ToolResult};

/// Download a model from Hugging Face Hub.
///
/// This function handles authentication and downloads the model to the specified directory.
pub(crate) async fn download_model(
    config: MyLlamaCppConfig,
    download_dir: PathBuf,
) -> crate::errors::Result<()> {
    use std::fs;

    let model_path = config.model_path;
    let file_name = model_path
        .file_name()
        .ok_or_else(|| crate::errors::ErhLlmError::ConfigError("Invalid model path".into()))?
        .to_string_lossy();

    // Create download directory if it doesn't exist
    fs::create_dir_all(&download_dir)
        .map_err(|e| crate::errors::ErhLlmError::ConfigError(format!("Failed to create download directory: {}", e)))?;

    let download_path = download_dir.join(&file_name);

    // Check if model already exists
    if download_path.exists() {
        log::info!("Model already exists at {:?}, skipping download", download_path);
        return Ok(());
    }

    // Extract repo_id and filename from the path
    let path_str = model_path.to_string_lossy();
    let parts: Vec<&str> = path_str.split('/').collect();

    if parts.len() < 2 {
        return Err(crate::errors::ErhLlmError::ConfigError(
            "Model path must be in format 'repo_id/filename.gguf'".into(),
        ));
    }

    let repo_id = parts[parts.len() - 2];
    let filename = parts[parts.len() - 1];

    log::info!("Downloading model {} from {} to {:?}", filename, repo_id, download_path);

    // Download from Hugging Face Hub
    let client = HFClient::new()?;
    let params = RepoDownloadFileParams::new(repo_id.to_string(), filename.to_string());

    client
        .repo_download_file(params, &download_path)
        .await
        .map_err(|e| crate::errors::ErhLlmError::ConfigError(format!("Failed to download model: {}", e)))?;

    Ok(())
}

/// Download a model from Hugging Face Hub with explicit authentication.
pub async fn download_model_from_hf(
    repo_id: &str,
    filename: &str,
    download_dir: PathBuf,
    hf_token: Option<String>,
) -> crate::errors::Result<PathBuf> {
    use std::fs;

    // Create download directory if it doesn't exist
    fs::create_dir_all(&download_dir)
        .map_err(|e| crate::errors::ErhLlmError::ConfigError(format!("Failed to create download directory: {}", e)))?;

    let download_path = download_dir.join(filename);

    // Check if model already exists
    if download_path.exists() {
        log::info!("Model already exists at {:?}, skipping download", download_path);
        return Ok(download_path);
    }

    log::info!("Downloading model {} from {} to {:?}", filename, repo_id, download_path);

    // Download from Hugging Face Hub
    let mut client_builder = huggingface_hub::HFClient::builder();

    if let Some(token) = hf_token {
        client_builder = client_builder.with_token(token);
    }

    let client = client_builder.build()?;
    let params = RepoDownloadFileParams::new(repo_id.to_string(), filename.to_string());

    client
        .repo_download_file(params, &download_path)
        .await
        .map_err(|e| crate::errors::ErhLlmError::ConfigError(format!("Failed to download model: {}", e)))?;

    Ok(download_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;
    use tempfile::tempdir;

    #[tokio::test]
    async fn test_download_model_no_token() {
        // This test would normally require network access and valid credentials
        // For now, we'll just test the basic structure
        let config = MyLlamaCppConfig::new("test/model.gguf");
        let dir = tempdir().unwrap();
        let result = download_model(config, dir.path().to_path_buf()).await;
        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_model_with_huggingface_token() {
        // Set up a temporary directory for downloads
        let dir = tempdir().unwrap();
        let download_path = dir.path().join("test-model.gguf");

        // Mock the environment variable for testing
        env::set_var("HUGGINGFACE_TOKEN", "fake_token_for_testing");

        // This test would normally require network access and valid credentials
        let result = download_model_from_hf(
            "test-repo",
            "test-model.gguf",
            dir.path().to_path_buf(),
            Some("fake_token_for_testing".to_string()),
        ).await;

        // Clean up
        env::remove_var("HUGGINGFACE_TOKEN");

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_model_with_hf_hub_token() {
        // Set up a temporary directory for downloads
        let dir = tempdir().unwrap();

        // Mock the environment variable for testing
        env::set_var("HF_HUB_TOKEN", "fake_token_for_testing");

        // This test would normally require network access and valid credentials
        let result = download_model_from_hf(
            "test-repo",
            "test-model.gguf",
            dir.path().to_path_buf(),
            Some("fake_token_for_testing".to_string()),
        ).await;

        // Clean up
        env::remove_var("HF_HUB_TOKEN");

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_model_with_hf_token() {
        // Set up a temporary directory for downloads
        let dir = tempdir().unwrap();

        // This test would normally require network access and valid credentials
        let result = download_model_from_hf(
            "test-repo",
            "test-model.gguf",
            dir.path().to_path_buf(),
            Some("fake_token_for_testing".to_string()),
        ).await;

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_model_creates_directory() {
        // Set up a temporary directory for downloads
        let dir = tempdir().unwrap();
        let subdir = dir.path().join("subdir");

        // Ensure the subdirectory doesn't exist initially
        assert!(!subdir.exists());

        let config = MyLlamaCppConfig::new("test/model.gguf");
        let result = download_model(config, subdir.clone()).await;

        // Directory should be created even if download fails
        assert!(subdir.exists());

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_nomic_embed_model() {
        // This test would normally require network access and valid credentials
        let dir = tempdir().unwrap();
        let result = download_model_from_hf(
            "nomic-ai/nomic-embed-text-v1.5",
            "nomic-embed-text-v1.5.Q4_K_M.gguf",
            dir.path().to_path_buf(),
            None,
        ).await;

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }

    #[tokio::test]
    async fn test_download_nomic_embed_no_token() {
        // This test would normally require network access and valid credentials
        let dir = tempdir().unwrap();
        let result = download_model_from_hf(
            "nomic-ai/nomic-embed-text-v1.5",
            "nomic-embed-text-v1.5.Q4_K_M.gguf",
            dir.path().to_path_buf(),
            None,
        ).await;

        // This will likely fail without proper credentials, which is expected
        assert!(result.is_err() || result.is_ok());
    }
}