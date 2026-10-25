//! Native queue implementation for LLM models
//!
//! The local model is the one resource that genuinely cannot be shared: it
//! lives on one GPU/CPU and can generate for one request at a time. This queue
//! therefore runs a single request at a time and applies no rate limit.
//!
//! It is a thin wrapper over [`RateLimitedQueue`] configured for exactly that
//! (unlimited rate, one slot), so it behaves like every other provider queue:
//! priority then arrival order, a hard capacity (`QueueFull`), per-request
//! timeouts, accurate statistics, and a `shutdown` that answers every waiting
//! request instead of leaving it hanging.

use std::sync::Arc;

use crate::errors::Result;

use super::rate_limited_queue::{RateLimitConfig, RateLimitedQueue};
use super::types::*;

/// A queued request that can be executed (shared by all provider queues).
pub use super::rate_limited_queue::QueuedRequest;

/// Configuration for the native queue
#[derive(Debug, Clone)]
pub struct NativeQueueConfig {
    /// Maximum number of waiting requests
    pub capacity: usize,
    /// Timeout for each operation once it starts running
    pub default_timeout: std::time::Duration,
}

impl Default for NativeQueueConfig {
    fn default() -> Self {
        Self {
            capacity: 100,
            default_timeout: std::time::Duration::from_secs(30),
        }
    }
}

/// Trait for operations that can be queued
#[async_trait::async_trait]
pub trait QueueableOperation: Send + Sync {
    /// Execute the operation
    async fn execute(&self) -> Result<String>;
    /// Get operation metadata
    fn metadata(&self) -> &OperationMetadata;
    /// Check if this is an LLM query (vs embedding)
    fn is_llm_query(&self) -> bool {
        matches!(self.operation_type(), OperationType::LlmQuery)
    }
    /// Get operation type
    fn operation_type(&self) -> OperationType;
}

/// Single-slot queue for the local model: one request at a time, no rate limit.
pub struct NativeQueue {
    inner: RateLimitedQueue,
}

impl NativeQueue {
    /// Create a new native queue. Call [`NativeQueue::start`] to begin serving.
    pub fn new(config: NativeQueueConfig, event_handler: Arc<dyn QueueEventHandler>) -> Self {
        let inner = RateLimitedQueue::new(
            RateLimitConfig {
                requests_per_minute: 0, // unlimited: only the model is the bottleneck
                burst_size: 1,
                capacity: config.capacity,
                default_timeout: config.default_timeout,
                max_concurrent: 1, // one model, one turn at a time
            },
            event_handler,
        );
        Self { inner }
    }

    /// Start serving requests. Calling it again has no effect.
    pub fn start(&mut self) {
        self.inner.start();
    }

    /// Enqueue a request; fails with `QueueFull` when `capacity` are waiting.
    pub async fn enqueue(&self, request: QueuedRequest) -> Result<()> {
        self.inner.enqueue(request).await
    }

    /// Current queue statistics
    pub async fn stats(&self) -> QueueStats {
        self.inner.stats().await
    }

    /// Shut down: waiting requests are answered with `Cancelled`; a request
    /// already running finishes normally.
    pub async fn shutdown(&mut self) {
        self.inner.shutdown().await;
    }
}
