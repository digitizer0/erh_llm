//! Tests for the queue system
//!
//! This module contains comprehensive tests for the QueryRouter, queues, and queue manager.

use std::sync::Arc;
use std::time::Duration;
use uuid::Uuid;

use super::native_queue::{NativeQueue, NativeQueueConfig};
use super::rate_limited_queue::{RateLimitedQueue, RateLimitConfig, QueuedRequest as ApiQueuedRequest};
use super::query_router::QueryRouter;
use super::queue_manager::QueueManager;
use super::types::*;
use super::native_queue::QueueableOperation;
use super::operation::{EmbeddingOperation, ToolCallOperation};

/// Mock operation for testing
struct MockOperation {
    metadata: OperationMetadata,
    result: String,
    operation_type: OperationType,
}

#[async_trait::async_trait]
impl QueueableOperation for MockOperation {
    async fn execute(&self) -> crate::errors::Result<String> {
        Ok(self.result.clone())
    }

    fn metadata(&self) -> &OperationMetadata {
        &self.metadata
    }

    fn operation_type(&self) -> OperationType {
        self.operation_type
    }
}

impl MockOperation {
    pub fn new(provider: &str, result_value: String, operation_type: OperationType) -> Self {
        Self {
            metadata: OperationMetadata {
                request_id: Uuid::new_v4(),
                created_at: std::time::Instant::now(),
                enqueued_at: None,
                started_at: None,
                timeout: Duration::from_secs(30),
                priority: None,
                provider: provider.to_string(),
                model: Some(format!("{}-model", provider)),
            },
            result: result_value,
            operation_type,
        }
    }

    pub fn with_priority(mut self, priority: Option<u8>) -> Self {
        self.metadata.priority = priority;
        self
    }
}

#[tokio::test]
async fn test_query_router_embedding_bypass() {
    // Create a router with no queues
    let router = QueryRouter::new(None, None, std::collections::HashMap::new());

    // Create an embedding operation
    let operation = MockOperation::new("native", "embedding_result".to_string(), OperationType::Embedding);

    // Embeddings should bypass queues entirely
    let result = router.route(operation).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "embedding_result");
}

#[tokio::test]
async fn test_query_router_native_routing() {
    // Create a native queue
    let event_handler = Arc::new(LoggingEventHandler);
    let model_cache = Arc::new(crate::native::model_cache::ModelCache::new());
    let mut native_queue = NativeQueue::new(
        NativeQueueConfig {
            capacity: 10,
            model_cache_ttl: Duration::from_secs(300),
            default_timeout: Duration::from_secs(30),
        },
        model_cache,
        event_handler.clone(),
    );
    native_queue.start();

    // Create a router with the native queue
    let router = QueryRouter::new(
        Some(Arc::new(native_queue)),
        None,
        std::collections::HashMap::new(),
    );

    // Create a native LLM operation
    let operation = MockOperation::new("native", "native_result".to_string(), OperationType::LlmQuery);

    // This should route to the native queue
    let result = router.route(operation).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "native_result");
}

#[tokio::test]
async fn test_query_router_ollama_routing() {
    // Create an Ollama queue
    let event_handler = Arc::new(LoggingEventHandler);
    let model_cache = Arc::new(crate::native::model_cache::ModelCache::new());
    let mut ollama_queue = NativeQueue::new(
        NativeQueueConfig {
            capacity: 10,
            model_cache_ttl: Duration::from_secs(300),
            default_timeout: Duration::from_secs(30),
        },
        model_cache,
        event_handler.clone(),
    );
    ollama_queue.start();

    // Create a router with the Ollama queue
    let router = QueryRouter::new(
        None,
        Some(Arc::new(ollama_queue)),
        std::collections::HashMap::new(),
    );

    // Create an Ollama operation
    let operation = MockOperation::new("ollama", "ollama_result".to_string(), OperationType::LlmQuery);

    // This should route to the Ollama queue
    let result = router.route(operation).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "ollama_result");
}

#[tokio::test]
async fn test_query_router_api_routing() {
    // Create an API queue for Mistral
    let event_handler = Arc::new(LoggingEventHandler);
    let mut mistral_queue = RateLimitedQueue::new(
        RateLimitConfig {
            requests_per_minute: 60,
            burst_size: 10,
            capacity: 100,
            default_timeout: Duration::from_secs(30),
        },
        event_handler.clone(),
    );
    mistral_queue.start();

    // Create API queues map
    let mut api_queues = std::collections::HashMap::new();
    api_queues.insert("mistral".to_string(), Arc::new(mistral_queue));

    // Create a router with the API queue
    let router = QueryRouter::new(
        None,
        None,
        api_queues,
    );

    // Create a Mistral operation
    let operation = MockOperation::new("mistral", "mistral_result".to_string(), OperationType::LlmQuery);

    // This should route to the Mistral API queue
    let result = router.route(operation).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "mistral_result");
}

#[tokio::test]
async fn test_query_router_fallback() {
    // Create a router with no queues
    let router = QueryRouter::new(None, None, std::collections::HashMap::new());

    // Create an operation for an unknown provider
    let operation = MockOperation::new("unknown", "fallback_result".to_string(), OperationType::LlmQuery);

    // This should fall back to direct execution
    let result = router.route(operation).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "fallback_result");
}

#[tokio::test]
async fn test_query_router_priority_bypass() {
    // Create a router with a native queue
    let event_handler = Arc::new(LoggingEventHandler);
    let model_cache = Arc::new(crate::native::model_cache::ModelCache::new());
    let mut native_queue = NativeQueue::new(
        NativeQueueConfig {
            capacity: 10,
            model_cache_ttl: Duration::from_secs(300),
            default_timeout: Duration::from_secs(30),
        },
        model_cache,
        event_handler.clone(),
    );
    native_queue.start();

    let router = QueryRouter::new(
        Some(Arc::new(native_queue)),
        None,
        std::collections::HashMap::new(),
    );

    // Create a high-priority operation (priority 0 should bypass queue)
    let operation = MockOperation::new("native", "priority_result".to_string(), OperationType::LlmQuery)
        .with_priority(Some(0));

    // This should bypass the queue due to high priority
    let result = router.route(operation).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "priority_result");
}

#[tokio::test]
async fn test_queue_manager_execution() {
    // Create a queue manager with default configuration
    let event_handler = Arc::new(LoggingEventHandler);
    let config = ProviderQueueConfig::default();

    let manager = QueueManager::new(config, event_handler);

    // Create a mock operation
    let operation = MockOperation::new("native", "manager_result".to_string(), OperationType::LlmQuery);

    // This should route through the queue manager
    let result = manager.execute(operation).await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "manager_result");
}

#[tokio::test]
async fn test_embedding_operation() {
    // Create an embedding operation
    let operation = EmbeddingOperation::new("native", "text-embedding-ada-002", "Hello world".to_string());

    // Embeddings should execute directly
    let result = operation.execute().await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "Embedding for: Hello world");
}

#[tokio::test]
async fn test_tool_call_operation() {
    // Create a tool call operation
    let operation = ToolCallOperation::new("native", "search".to_string(), "{\"query\": \"test\"}".to_string());

    // Tool calls should execute directly
    let result = operation.execute().await;
    assert!(result.is_ok());
    assert_eq!(result.unwrap(), "Tool search called with parameters: {\"query\": \"test\"}");
}

#[tokio::test]
async fn test_rate_limited_queue_priority() {
    // Create a rate-limited queue
    let event_handler = Arc::new(LoggingEventHandler);
    let config = RateLimitConfig {
        requests_per_minute: 60,
        burst_size: 10,
        capacity: 100,
        default_timeout: Duration::from_secs(30),
    };

    let mut queue = RateLimitedQueue::new(config, event_handler.clone());
    queue.start();

    // Create operations with different priorities
    let high_priority_op = MockOperation::new("mistral", "high_priority".to_string(), OperationType::LlmQuery)
        .with_priority(Some(0));
    let low_priority_op = MockOperation::new("mistral", "low_priority".to_string(), OperationType::LlmQuery)
        .with_priority(Some(2));

    // Enqueue operations
    let (high_tx, high_rx) = tokio::sync::oneshot::channel();
    let high_request = ApiQueuedRequest {
        metadata: high_priority_op.metadata().clone(),
        operation: Box::new(high_priority_op),
        response_tx: high_tx,
    };

    let (low_tx, low_rx) = tokio::sync::oneshot::channel();
    let low_request = ApiQueuedRequest {
        metadata: low_priority_op.metadata().clone(),
        operation: Box::new(low_priority_op),
        response_tx: low_tx,
    };

    // Enqueue low priority first, then high priority
    queue.enqueue(low_request).await.unwrap();
    queue.enqueue(high_request).await.unwrap();

    // High priority should complete first
    let high_result = high_rx.await;
    assert!(high_result.is_ok());
    let high_result = high_result.unwrap();
    assert!(high_result.is_ok());
    assert_eq!(high_result.unwrap(), "high_priority");

    // Low priority should complete later
    let low_result = low_rx.await;
    assert!(low_result.is_ok());
    let low_result = low_result.unwrap();
    assert!(low_result.is_ok());
    assert_eq!(low_result.unwrap(), "low_priority");
}