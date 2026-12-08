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
//! # fn main() -> erh_llm::Result<()> {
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

pub mod agent;
pub mod chat;
pub mod model;
pub use crate::gate as generation_gate;
#[cfg(feature = "reasoning")]
pub mod reasoning;
#[cfg(feature = "tools")]
pub mod tool;
pub mod model_cache;


#[cfg(test)]
mod tests;

pub mod backend;

use std::path::PathBuf;

// Convenience re-exports for the most commonly used types.
pub use chat::{ChatMessage, ChatRole, ChatSession};
use huggingface_hub::RepoDownloadFileParams;
pub use model::{LlamaCppConfig as MyLlamaCppConfig, NativeModel};
#[cfg(feature = "reasoning")]
pub use reasoning::{ReasoningMode, ThinkBudget};
#[cfg(feature = "tools")]
pub use tool::{Tool, ToolCall, ToolResult};

/// Download a model from Hugging Face Hub with explicit authentication.
pub async fn download_model_from_hf(
    repo_id: &str,
    filename: &str,
    download_dir: PathBuf,
    hf_token: Option<String>,
) -> crate::errors::Result<PathBuf> {
    use std::fs;

    // Validate inputs before touching the filesystem or network. The repo id must be
    // exactly two non-empty segments, and the filename is joined onto `download_dir`,
    // so it must not be absolute or contain `..` (path traversal).
    let repo_parts: Vec<&str> = repo_id.split('/').collect();
    let segment_ok = |s: &str| {
        !s.is_empty() && s != "." && s != ".." && !s.chars().any(|c| c.is_whitespace() || c.is_control())
    };
    if repo_parts.len() != 2 || !repo_parts.iter().all(|s| segment_ok(s)) {
        return Err(crate::errors::ErhLlmError::ConfigError(
            "Repository ID must be in format 'owner/repo'".into(),
        ));
    }
    {
        use std::path::Component;
        let fname = std::path::Path::new(filename);
        if filename.is_empty()
            || fname.components().any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(crate::errors::ErhLlmError::ConfigError(format!(
                "Unsafe model filename {filename:?}: must be a relative path without '..'"
            )));
        }
    }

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

    // Download from Hugging Face Hub (repo_parts validated above)
    let mut client_builder = huggingface_hub::HFClient::builder();

    if let Some(token) = hf_token {
        client_builder = client_builder.token(token);
    }

    let client = client_builder.build()?;
    let model = client.model(repo_parts[0], repo_parts[1]);
    let params = RepoDownloadFileParams::builder()
        .filename(filename.to_string())
        .local_dir(download_dir)
        .build();

    model
        .download_file(&params)
        .await
        .map_err(|e| crate::errors::ErhLlmError::ConfigError(format!("Failed to download model: {}", e)))?;

    Ok(download_path)
}
