//! Common types for the queue system

use std::time::Duration;
use uuid::Uuid;

/// Types of operations that can be queued
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OperationType {
    /// LLM query operations (text generation, chat, etc.)
    LlmQuery,
    /// Embedding generation operations (bypass LLM queue)
    Embedding,
    /// Tool execution operations
    ToolCall,
}

/// Metadata for queued operations
#[derive(Debug, Clone)]
pub struct OperationMetadata {
    /// Unique request identifier
    pub request_id: Uuid,
    /// When the request was created
    pub created_at: std::time::Instant,
    /// When the request was enqueued
    pub enqueued_at: Option<std::time::Instant>,
    /// When execution started
    pub started_at: Option<std::time::Instant>,
    /// Timeout duration
    pub timeout: Duration,
    /// Optional priority (for priority queues)
    pub priority: Option<u8>,
    /// Provider identifier
    pub provider: String,
    /// Model identifier
    pub model: Option<String>,
}

/// Queue statistics
#[derive(Debug, Clone, Default)]
pub struct QueueStats {
    pub pending: usize,
    pub in_flight: usize,
    pub completed: u64,
    pub failed: u64,
    pub timed_out: u64,
    pub cancelled: u64,
    pub avg_wait_time_ms: f64,
    pub avg_execution_time_ms: f64,
}

/// Queue event for logging/monitoring
#[derive(Debug, Clone)]
pub enum QueueEvent {
    Enqueued {
        request_id: Uuid,
        provider: String,
        position: usize,
    },
    Started {
        request_id: Uuid,
        wait_time_ms: u64,
    },
    Completed {
        request_id: Uuid,
        execution_time_ms: u64,
    },
    Failed {
        request_id: Uuid,
        error: String,
    },
    TimedOut {
        request_id: Uuid,
        after_ms: u64,
    },
    Cancelled {
        request_id: Uuid,
    },
    QueueFull {
        provider: String,
        capacity: usize,
    },
}

/// Event handler trait for observability
pub trait QueueEventHandler: Send + Sync {
    fn handle_event(&self, event: QueueEvent);
}

/// Built-in logging event handler
pub struct LoggingEventHandler;

impl QueueEventHandler for LoggingEventHandler {
    fn handle_event(&self, event: QueueEvent) {
        match event {
            QueueEvent::Enqueued { request_id, provider, position } => {
                log::info!("Request {} enqueued for {} at position {}", request_id, provider, position);
            }
            QueueEvent::Started { request_id, wait_time_ms } => {
                log::debug!("Request {} started after {}ms wait", request_id, wait_time_ms);
            }
            QueueEvent::Completed { request_id, execution_time_ms } => {
                log::debug!("Request {} completed in {}ms", request_id, execution_time_ms);
            }
            QueueEvent::Failed { request_id, error } => {
                log::error!("Request {} failed: {}", request_id, error);
            }
            QueueEvent::TimedOut { request_id, after_ms } => {
                log::warn!("Request {} timed out after {}ms", request_id, after_ms);
            }
            QueueEvent::Cancelled { request_id } => {
                log::info!("Request {} was cancelled", request_id);
            }
            QueueEvent::QueueFull { provider, capacity } => {
                log::warn!("Queue full for provider {} (capacity: {})", provider, capacity);
            }
        }
    }
}