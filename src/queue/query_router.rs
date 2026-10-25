//! Query router for directing operations to appropriate queues
//!
//! The QueryRouter is responsible for routing different types of operations
//! to the appropriate queue based on the operation type and provider.

use std::collections::HashMap;
use std::sync::Arc;

use super::types::*;
use super::native_queue::{NativeQueue, QueueableOperation, QueuedRequest as NativeQueuedRequest};
use super::rate_limited_queue::{RateLimitedQueue, QueuedRequest as ApiQueuedRequest};

/// Query router that directs operations to appropriate queues
pub struct QueryRouter {
    /// Native queue for LLM operations (mandatory for native provider)
    native_queue: Option<Arc<NativeQueue>>,
    /// Ollama queue (optional client-side queue)
    ollama_queue: Option<Arc<NativeQueue>>,
    /// API queues for external providers (Mistral, Anthropic, etc.)
    api_queues: HashMap<String, Arc<RateLimitedQueue>>,
}

impl QueryRouter {
    /// Create a new QueryRouter
    pub fn new(
        native_queue: Option<Arc<NativeQueue>>,
        ollama_queue: Option<Arc<NativeQueue>>,
        api_queues: HashMap<String, Arc<RateLimitedQueue>>,
    ) -> Self {
        Self {
            native_queue,
            ollama_queue,
            api_queues,
        }
    }

    /// The API queue for `provider`, if one is configured.
    pub fn api_queue(&self, provider: &str) -> Option<&Arc<RateLimitedQueue>> {
        self.api_queues.get(provider)
    }

    /// Route an operation to the appropriate queue or execute directly
    pub async fn route(&self, operation: impl QueueableOperation + 'static) -> crate::errors::Result<String> {
        // Embeddings bypass queue entirely
        if operation.operation_type() == OperationType::Embedding {
            return operation.execute().await;
        }

        // Check if operation has high priority and should bypass queue
        if operation.metadata().priority == Some(0) {
            return operation.execute().await;
        }

        // Route based on provider
        let provider = operation.metadata().provider.clone();
        match provider.as_str() {
            "native" => self.route_to_native(operation).await,
            "ollama" => self.route_to_ollama(operation).await,
            _ => self.route_to_api(&provider, operation).await,
        }
    }

    /// Route to native queue
    async fn route_to_native(&self, operation: impl QueueableOperation + 'static) -> crate::errors::Result<String> {
        if let Some(queue) = &self.native_queue {
            self.execute_via_queue(queue, operation).await
        } else {
            // Fallback to direct execution if no queue configured
            operation.execute().await
        }
    }

    /// Route to Ollama queue
    async fn route_to_ollama(&self, operation: impl QueueableOperation + 'static) -> crate::errors::Result<String> {
        if let Some(queue) = &self.ollama_queue {
            self.execute_via_queue(queue, operation).await
        } else {
            // Fallback to direct execution if no queue configured
            operation.execute().await
        }
    }

    /// Route to API queue
    async fn route_to_api(&self, provider: &str, operation: impl QueueableOperation + 'static) -> crate::errors::Result<String> {
        if let Some(queue) = self.api_queues.get(provider) {
            self.execute_via_api_queue(queue, operation).await
        } else {
            // Fallback to direct execution if no queue configured
            operation.execute().await
        }
    }

    /// Execute an operation via a native queue
    async fn execute_via_queue(
        &self,
        queue: &Arc<NativeQueue>,
        operation: impl QueueableOperation + 'static,
    ) -> crate::errors::Result<String> {
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();

        let request = NativeQueuedRequest {
            metadata: operation.metadata().clone(),
            operation: Box::new(operation),
            response_tx,
        };

        // Enqueue the request
        queue.enqueue(request).await?;

        // Wait for the response
        response_rx.await
            .map_err(|_| crate::errors::ErhLlmError::QueueError("Failed to receive response from queue".into()))?
    }

    /// Execute an operation via an API queue
    async fn execute_via_api_queue(
        &self,
        queue: &Arc<RateLimitedQueue>,
        operation: impl QueueableOperation + 'static,
    ) -> crate::errors::Result<String> {
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();

        let request = ApiQueuedRequest {
            metadata: operation.metadata().clone(),
            operation: Box::new(operation),
            response_tx,
        };

        // Enqueue the request
        queue.enqueue(request).await?;

        // Wait for the response
        response_rx.await
            .map_err(|_| crate::errors::ErhLlmError::QueueError("Failed to receive response from queue".into()))?
    }
}