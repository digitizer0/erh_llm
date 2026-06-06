//! # qwen-rs
//!
//! A Rust library for running [Qwen 3.5](https://huggingface.co/Qwen) models locally
//! via [llama.cpp](https://github.com/ggerganov/llama.cpp), with first-class support for:
//!
//! - **Text generation** – single-turn and multi-turn chat
//! - **Tool / function calling** – model-driven tool invocation (feature `tools`, enabled by default)
//! - **Reasoning mode** – Qwen3 `/think` thinking tokens (feature `reasoning`, enabled by default)
//!
//! ## Quick start
//!
//! ```rust,no_run
//! use qwen_rs::{
//!     model::{LlamaCppConfig, QwenModel},
//!     chat::ChatSession,
//! };
//!
//! # fn main() -> anyhow::Result<()> {
//! let config = LlamaCppConfig::new("/path/to/qwen3.5.Q4_K_M.gguf");
//! let model = QwenModel::load(config)?;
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
//! | `reasoning`| ✅      | Qwen3 thinking-token support (`<think>…</think>`) |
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
pub use model::{LlamaCppConfig, QwenModel};
#[cfg(feature = "reasoning")]
pub use reasoning::ReasoningMode;
#[cfg(feature = "tools")]
pub use tool::{Tool, ToolCall, ToolResult};


pub(crate) async fn download_model(_config: LlamaCppConfig, modeldir: PathBuf) -> crate::errors::Result<()> {
    // Hugging Face models may require authentication. Check common
    // environment variables and provide a clear error if none are set so
    // callers understand how to authenticate.
    let hf_token = std::env::var("HUGGINGFACE_TOKEN")
        .or_else(|_| std::env::var("HUGGINGFACE_HUB_TOKEN"))
        .or_else(|_| std::env::var("HF_TOKEN"))
        .ok();

    if hf_token.is_none() {
        return Err(crate::errors::ErhLlmError::ConfigError(
            "Failed to download model: Authentication required. Set a Hugging Face token in one of the environment variables: HUGGINGFACE_TOKEN, HUGGINGFACE_HUB_TOKEN or HF_TOKEN. Example: export HUGGINGFACE_TOKEN=\"<your_token>\"".into()
        ));
    }

    let api = HFClient::new().map_err(|e| crate::errors::ErhLlmError::ConfigError(format!("Failed to create Hugging Face client: {e}")))?;
    let repo = api.model("unsloth", "Qwen3.5-4B-GUFF");

    let _path = repo.download_file(
        &RepoDownloadFileParams::builder()
            .filename("Qwen3.5-4B-Q4_K_M.gguf")
            .local_dir(modeldir)
            .build()
    ).await.map_err(|e| {
        let msg = e.to_string();
        if msg.to_lowercase().contains("auth") || msg.to_lowercase().contains("authentication") {
            crate::errors::ErhLlmError::ConfigError(format!("Failed to download model: Authentication required or invalid token. Ensure your Hugging Face token is set in HUGGINGFACE_TOKEN/HUGGINGFACE_HUB_TOKEN/HF_TOKEN. Original error: {msg}"))
        } else {
            crate::errors::ErhLlmError::Unknown(msg)
        }
    })?;

    // After downloading the required files, load the model using the provided config.
    Ok(())
}
