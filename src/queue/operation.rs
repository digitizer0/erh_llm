//! Concrete operation implementations

#[cfg(feature = "native")]
use std::sync::Arc;
use uuid::Uuid;

use crate::errors::Result;
#[cfg(feature = "native")]
use crate::native::{MyLlamaCppConfig, model_cache::ModelCache};
#[cfg(feature = "native")]
use crate::native::chat::{ChatSession, ChatMessage};

use super::types::*;
use super::native_queue::QueueableOperation;

/// A concrete LLM query operation
#[cfg(feature = "native")]
pub struct LlmQueryOperation {
    metadata: OperationMetadata,
    config: MyLlamaCppConfig,
    system_prompt: String,
    user_query: String,
    history: Vec<ChatMessage>,
    model_cache: Arc<ModelCache>,
}

#[cfg(feature = "native")]
impl LlmQueryOperation {
    /// Create a new LLM query operation
    pub fn new(
        config: MyLlamaCppConfig,
        system_prompt: String,
        user_query: String,
        history: Vec<ChatMessage>,
        model_cache: Arc<ModelCache>,
    ) -> Self {
        Self {
            metadata: OperationMetadata {
                request_id: Uuid::new_v4(),
                created_at: std::time::Instant::now(),
                enqueued_at: None,
                started_at: None,
                timeout: std::time::Duration::from_secs(30),
                priority: None,
                provider: "native".to_string(),
                model: Some(config.model_path.to_string_lossy().into_owned()),
            },
            config,
            system_prompt,
            user_query,
            history,
            model_cache,
        }
    }
}

#[cfg(feature = "native")]
#[async_trait::async_trait]
impl QueueableOperation for LlmQueryOperation {
    async fn execute(&self) -> Result<String> {
        // Use ModelCache to load and cache the model
        let model_key = self.config.model_path.to_string_lossy().into_owned();
        let model = self.model_cache.load_and_hold(model_key, self.config.clone(), None).await?;

        // Create chat session
        let mut session = ChatSession::with_system(&self.system_prompt);

        // Add history
        for msg in &self.history {
            match msg.role {
                crate::native::chat::ChatRole::User => session.push_user(&msg.content),
                crate::native::chat::ChatRole::Assistant => session.push_assistant(&msg.content),
                crate::native::chat::ChatRole::System => session.push_user(&msg.content),
                crate::native::chat::ChatRole::Tool => session.push_user(&msg.content),
            }
        }

        // Add user query
        session.push_user(&self.user_query);

        // Execute the query
        let response = model.chat(
            session.messages(),
            #[cfg(feature = "tools")] &[],
            #[cfg(not(feature = "tools"))] &[],
        )?;

        Ok(response.content)
    }

    fn metadata(&self) -> &OperationMetadata {
        &self.metadata
    }

    fn operation_type(&self) -> OperationType {
        OperationType::LlmQuery
    }
}

/// A concrete embedding operation
pub struct EmbeddingOperation {
    metadata: OperationMetadata,
    text: String,
    #[allow(dead_code)]
    model: String,
}

impl EmbeddingOperation {
    /// Create a new embedding operation
    pub fn new(provider: &str, model: &str, text: String) -> Self {
        Self {
            metadata: OperationMetadata {
                request_id: Uuid::new_v4(),
                created_at: std::time::Instant::now(),
                enqueued_at: None,
                started_at: None,
                timeout: std::time::Duration::from_secs(30),
                priority: None,
                provider: provider.to_string(),
                model: Some(model.to_string()),
            },
            text,
            model: model.to_string(),
        }
    }
}

#[async_trait::async_trait]
impl QueueableOperation for EmbeddingOperation {
    async fn execute(&self) -> Result<String> {
        // Embedding operations should bypass the queue
        // In a real implementation, this would call the appropriate embedding provider
        Ok(format!("Embedding for: {}", self.text))
    }

    fn metadata(&self) -> &OperationMetadata {
        &self.metadata
    }

    fn operation_type(&self) -> OperationType {
        OperationType::Embedding
    }
}

/// A concrete tool call operation
pub struct ToolCallOperation {
    metadata: OperationMetadata,
    tool_name: String,
    parameters: String,
}

impl ToolCallOperation {
    /// Create a new tool call operation
    pub fn new(provider: &str, tool_name: String, parameters: String) -> Self {
        Self {
            metadata: OperationMetadata {
                request_id: Uuid::new_v4(),
                created_at: std::time::Instant::now(),
                enqueued_at: None,
                started_at: None,
                timeout: std::time::Duration::from_secs(30),
                priority: None,
                provider: provider.to_string(),
                model: None,
            },
            tool_name,
            parameters,
        }
    }
}

#[async_trait::async_trait]
impl QueueableOperation for ToolCallOperation {
    async fn execute(&self) -> Result<String> {
        // In a real implementation, this would call the appropriate tool
        Ok(format!("Tool {} called with parameters: {}", self.tool_name, self.parameters))
    }

    fn metadata(&self) -> &OperationMetadata {
        &self.metadata
    }

    fn operation_type(&self) -> OperationType {
        OperationType::ToolCall
    }
}


