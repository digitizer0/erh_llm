//! Queue manager that routes operations to appropriate queues

use std::collections::HashMap;
use std::sync::Arc;

#[cfg(feature = "native")]
use super::native_queue::{NativeQueue, NativeQueueConfig, QueueableOperation};
use super::query_router::QueryRouter;
use super::rate_limited_queue::RateLimitedQueue;
use super::types::{QueueEventHandler, ProviderQueueConfig};

/// Queue manager that handles routing of operations to appropriate queues
pub struct QueueManager {
    router: QueryRouter,
    event_handler: Arc<dyn QueueEventHandler>,
}

impl QueueManager {
    /// Create a new queue manager with configuration
    pub fn new(
        config: ProviderQueueConfig,
        event_handler: Arc<dyn QueueEventHandler>,
    ) -> Self {
        // Create queues based on configuration
        let native_queue = if config.native.enabled {
            let model_cache = Arc::new(crate::native::model_cache::ModelCache::new());
            let mut queue = NativeQueue::new(
                NativeQueueConfig {
                    capacity: config.native.capacity,
                    model_cache_ttl: std::time::Duration::from_secs(config.native.model_cache_ttl),
                    default_timeout: std::time::Duration::from_secs(30),
                },
                model_cache,
                event_handler.clone(),
            );
            queue.start();
            Some(Arc::new(queue))
        } else {
            None
        };

        let ollama_queue = if config.ollama.enabled {
            let model_cache = Arc::new(crate::native::model_cache::ModelCache::new());
            let mut queue = NativeQueue::new(
                NativeQueueConfig {
                    capacity: config.ollama.capacity,
                    model_cache_ttl: std::time::Duration::from_secs(300),
                    default_timeout: std::time::Duration::from_secs(30),
                },
                model_cache,
                event_handler.clone(),
            );
            queue.start();
            Some(Arc::new(queue))
        } else {
            None
        };

        // Create API queues for external providers
        let mut api_queues = HashMap::new();
        if config.external_api.enabled {
            let api_config = super::rate_limited_queue::RateLimitConfig {
                requests_per_minute: config.external_api.rate_limit_rpm,
                burst_size: config.external_api.burst_size,
                capacity: config.external_api.capacity,
                default_timeout: std::time::Duration::from_secs(30),
            };

            let mut queue = RateLimitedQueue::new(api_config, event_handler.clone());
            queue.start();
            let q =  Arc::new(queue);
            api_queues.insert("mistral".to_string(), q.clone());
            api_queues.insert("anthropic".to_string(), q.clone());
        }

        let router = QueryRouter::new(native_queue, ollama_queue, api_queues);

        Self { router, event_handler }
    }

    /// Execute an operation with automatic routing
    #[cfg(feature = "native")]
    pub async fn execute<O>(&self, operation: O) -> crate::errors::Result<String>
    where
        O: QueueableOperation + 'static,
    {
        self.router.route(operation).await
    }

    /// Fallback execution method when native feature is not available
    #[cfg(not(feature = "native"))]
    pub async fn execute<O>(&self, operation: O) -> crate::errors::Result<String>
    where
        O: std::future::Future<Output = crate::errors::Result<String>> + 'static,
    {
        operation.await
    }

    /// Get the event handler for observability
    pub fn event_handler(&self) -> &Arc<dyn QueueEventHandler> {
        &self.event_handler
    }
}
