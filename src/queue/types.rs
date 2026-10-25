//! Common types for the queue system

use std::time::Duration;
use uuid::Uuid;

/// Provider queue configuration
#[derive(Debug, Clone)]
pub struct ProviderQueueConfig {
    /// Native provider configuration
    pub native: NativeQueueConfig,
    /// Ollama queue limits (see [`ExternalApiQueueConfig::ollama`]). Ollama has
    /// no rate limit and queues inside its own server, so this is mainly a
    /// concurrency cap plus priority ordering.
    pub ollama: ExternalApiQueueConfig,
    /// Default limits for the cloud API providers (`mistral`, `anthropic`).
    /// Each provider still gets its OWN queue built from it.
    pub external_api: ExternalApiQueueConfig,
    /// Per-provider overrides keyed by provider name (`"ollama"`, `"mistral"`,
    /// `"anthropic"`). A provider with no entry uses its default
    /// ([`ProviderQueueConfig::ollama`] or [`ProviderQueueConfig::external_api`]);
    /// an entry with `enabled: false` bypasses that provider's queue only.
    pub providers: std::collections::HashMap<String, ExternalApiQueueConfig>,
    /// Embedding provider configuration
    pub embedding: EmbeddingQueueConfig,
}

impl ProviderQueueConfig {
    /// The queue limits for one non-native provider: its override if present,
    /// otherwise the default for its kind (Ollama or cloud API).
    pub fn limits_for(&self, provider: &str) -> &ExternalApiQueueConfig {
        let default = if provider == "ollama" { &self.ollama } else { &self.external_api };
        self.providers.get(provider).unwrap_or(default)
    }
}

/// Native queue configuration
#[derive(Debug, Clone)]
pub struct NativeQueueConfig {
    /// Whether the queue is enabled
    pub enabled: bool,
    /// Maximum capacity of the queue
    pub capacity: usize,
    /// Timeout in seconds for each request once it starts running
    pub timeout_secs: u64,
}

impl Default for NativeQueueConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            capacity: 10,
            timeout_secs: 30,
        }
    }
}

/// Queue limits for a non-native provider (Ollama or a cloud API).
#[derive(Debug, Clone)]
pub struct ExternalApiQueueConfig {
    /// Whether the queue is enabled
    pub enabled: bool,
    /// Rate limit in requests per minute
    pub rate_limit_rpm: u32,
    /// Burst size for rate limiting
    pub burst_size: usize,
    /// Maximum capacity of the queue
    pub capacity: usize,
    /// Maximum number of requests running at once for this provider
    pub max_concurrent: usize,
}

impl Default for ExternalApiQueueConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            rate_limit_rpm: 60,
            burst_size: 10,
            capacity: 100,
            max_concurrent: 4,
        }
    }
}

impl ExternalApiQueueConfig {
    /// Defaults for Ollama: no rate limit (`0` = unlimited) and two requests
    /// at a time. The Ollama server queues anything beyond its own
    /// parallelism, so this only bounds what one client sends at once.
    pub fn ollama() -> Self {
        Self {
            enabled: true,
            rate_limit_rpm: 0,
            burst_size: 10,
            capacity: 100,
            max_concurrent: 2,
        }
    }
}

/// Embedding queue configuration
#[derive(Debug, Clone)]
pub struct EmbeddingQueueConfig {
    /// Whether the queue is enabled
    pub enabled: bool,
    /// Maximum capacity of the queue
    pub capacity: usize,
}

impl Default for EmbeddingQueueConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            capacity: 10,
        }
    }
}

impl Default for ProviderQueueConfig {
    fn default() -> Self {
        Self {
            native: NativeQueueConfig::default(),
            ollama: ExternalApiQueueConfig::ollama(),
            external_api: ExternalApiQueueConfig::default(),
            providers: std::collections::HashMap::new(),
            embedding: EmbeddingQueueConfig::default(),
        }
    }
}

/// Rate limit configuration for API queues
#[derive(Debug, Clone)]
pub struct RateLimitConfig {
    /// Maximum requests per minute
    pub requests_per_minute: u32,
    /// Maximum burst size (tokens available at once)
    pub burst_size: usize,
    /// Queue capacity
    pub capacity: usize,
    /// Default timeout for queue operations
    pub default_timeout: Duration,
    /// Maximum concurrent requests
    pub max_concurrent: usize,
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            requests_per_minute: 60, // 1 request per second
            burst_size: 10,
            capacity: 100,
            default_timeout: Duration::from_secs(30),
            max_concurrent: 4,
        }
    }
}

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

