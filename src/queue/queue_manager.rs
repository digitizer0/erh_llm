//! Queue manager that routes operations to appropriate queues

use std::sync::Arc;
use std::collections::HashMap;

use super::types::*;
use super::native_queue::{NativeQueue, QueueableOperation, QueuedRequest};

/// Queue manager that handles routing of operations to appropriate queues
pub struct QueueManager {
    /// Native queue for LLM operations
    native_queue: Option<Arc<NativeQueue>>,
}

impl QueueManager {
    /// Create a new queue manager
    pub fn new(
        native_queue: Option<Arc<NativeQueue>>,
    ) -> Self {
        Self {
            native_queue,
        }
    }

    /// Execute an operation with automatic routing
    pub async fn execute<O>(&self, operation: O) -> Result<String, crate::errors::ErhLlmError>
    where
        O: QueueableOperation + 'static,
    {
        // Embeddings bypass queue entirely
        if operation.operation_type() == OperationType::Embedding {
            return operation.execute().await;
        }

        // Route to appropriate queue based on provider
        match operation.metadata().provider.as_str() {
            "native" => {
                if let Some(queue) = &self.native_queue {
                    self.execute_via_queue(queue, operation).await
                } else {
                    // Fallback to direct execution if no queue configured
                    operation.execute().await
                }
            }
            _ => {
                // For other providers, execute directly (for now)
                // TODO: Add queues for other providers
                operation.execute().await
            }
        }
    }

    /// Execute an operation via a specific queue
    async fn execute_via_queue(
        &self,
        queue: &Arc<NativeQueue>,
        operation: impl QueueableOperation + 'static,
    ) -> Result<String, crate::errors::ErhLlmError> {
        let (response_tx, response_rx) = tokio::sync::oneshot::channel();

        let request = QueuedRequest {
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

    /// Get statistics for all queues
    pub async fn stats(&self) -> HashMap<String, QueueStats> {
        let mut stats_map = HashMap::new();

        if let Some(queue) = &self.native_queue {
            stats_map.insert("native".to_string(), queue.stats().await);
        }

        stats_map
    }
}