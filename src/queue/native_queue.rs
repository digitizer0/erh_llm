//! Native queue implementation for LLM models
//!
//! This queue ensures that only one LLM model can be used simultaneously
//! for native providers, which have strict GPU/CPU resource constraints.

use std::sync::Arc;
use tokio::sync::{mpsc, Mutex, Semaphore};
use tokio::task::JoinHandle;


use crate::errors::Result;
use crate::native::model_cache::ModelCache;

use super::types::*;

/// Configuration for the native queue
#[derive(Debug, Clone)]
pub struct NativeQueueConfig {
    /// Maximum queue capacity
    pub capacity: usize,
    /// Model cache TTL (time-to-live)
    pub model_cache_ttl: std::time::Duration,
    /// Default timeout for queue operations
    pub default_timeout: std::time::Duration,
}

impl Default for NativeQueueConfig {
    fn default() -> Self {
        Self {
            capacity: 100,
            model_cache_ttl: std::time::Duration::from_secs(300), // 5 minutes
            default_timeout: std::time::Duration::from_secs(30),
        }
    }
}

/// A queued request that can be executed
pub struct QueuedRequest {
    pub metadata: OperationMetadata,
    pub operation: Box<dyn QueueableOperation>,
    pub response_tx: tokio::sync::oneshot::Sender<Result<String>>,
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

/// Native queue implementation that ensures single-model access
pub struct NativeQueue {
    /// Channel for sending requests
    sender: mpsc::Sender<QueuedRequest>,
    /// Receiver for processing requests
    receiver: Arc<Mutex<mpsc::Receiver<QueuedRequest>>>,
    /// Semaphore to ensure only one model is used at a time
    semaphore: Arc<Semaphore>,
    /// Model cache for reusing loaded models
    model_cache: Arc<ModelCache>,
    /// Queue statistics
    stats: Arc<tokio::sync::RwLock<QueueStats>>,
    /// Event handler for observability
    event_handler: Arc<dyn QueueEventHandler>,
    /// Configuration
    config: NativeQueueConfig,
    /// Worker task handle
    worker_handle: Option<JoinHandle<()>>,
}

impl NativeQueue {
    /// Create a new native queue
    pub fn new(
        config: NativeQueueConfig,
        model_cache: Arc<ModelCache>,
        event_handler: Arc<dyn QueueEventHandler>,
    ) -> Self {
        let (sender, receiver) = mpsc::channel(config.capacity);
        let semaphore = Arc::new(Semaphore::new(1)); // Only one model at a time

        Self {
            sender,
            receiver: Arc::new(Mutex::new(receiver)),
            semaphore,
            model_cache,
            stats: Arc::new(tokio::sync::RwLock::new(QueueStats::default())),
            event_handler,
            config,
            worker_handle: None,
        }
    }

    /// Start the queue worker
    pub fn start(&mut self) {
        let receiver = self.receiver.clone();
        let semaphore = self.semaphore.clone();
        let _model_cache = self.model_cache.clone();
        let stats = self.stats.clone();
        let event_handler = self.event_handler.clone();
        let config = self.config.clone();

        self.worker_handle = Some(tokio::spawn(async move {
            let mut receiver = receiver.lock().await;

            while let Some(request) = receiver.recv().await {
                let request_id = request.metadata.request_id;
                let _provider = request.metadata.provider.clone();

                // Update stats - request is now in flight
                {
                    let mut stats = stats.write().await;
                    stats.pending -= 1;
                    stats.in_flight += 1;
                }

                // Record start time
                let start_time = std::time::Instant::now();
                if let Some(enqueued_at) = request.metadata.enqueued_at {
                    event_handler.handle_event(QueueEvent::Started {
                        request_id,
                        wait_time_ms: start_time.duration_since(enqueued_at).as_millis() as u64,
                    });
                }

                // Acquire semaphore to ensure single-model access
                let _permit = semaphore.acquire().await;

                // Execute the operation with timeout
                let result = tokio::time::timeout(
                    config.default_timeout,
                    request.operation.execute()
                ).await;

                // Check if operation was successful before consuming result
                let operation_succeeded = matches!(result, Ok(Ok(_)));

                // Determine the result to send back
                let send_result = match result {
                    Ok(Ok(response)) => Ok(response),
                    Ok(Err(e)) => Err(e),
                    Err(_) => Err(crate::errors::ErhLlmError::TimeoutError(
                        "Queue operation timed out".into()
                    )),
                };

                // Send the response back
                let _ = request.response_tx.send(send_result);

                // Update stats - request completed
                {
                    let mut stats = stats.write().await;
                    stats.in_flight -= 1;
                    if operation_succeeded {
                        stats.completed += 1;
                    } else {
                        stats.failed += 1;
                    }
                }

                event_handler.handle_event(QueueEvent::Completed {
                    request_id,
                    execution_time_ms: start_time.elapsed().as_millis() as u64,
                });
            }
        }));
    }

    /// Enqueue a request
    pub async fn enqueue(&self, mut request: QueuedRequest) -> Result<()> {
        // Check if queue is full
        if self.sender.capacity() == 0 {
            self.event_handler.handle_event(QueueEvent::QueueFull {
                provider: request.metadata.provider.clone(),
                capacity: self.config.capacity,
            });
            return Err(crate::errors::ErhLlmError::QueueFull);
        }

        // Update metadata with enqueue time
        request.metadata.enqueued_at = Some(std::time::Instant::now());

        // Update stats - new pending request
        {
            let mut stats = self.stats.write().await;
            stats.pending += 1;
        }

        // Send the request
        self.sender.send(request).await
            .map_err(|_| crate::errors::ErhLlmError::QueueError("Failed to send request to queue".into()))
    }

    /// Get current queue statistics
    pub async fn stats(&self) -> QueueStats {
        self.stats.read().await.clone()
    }

    /// Shutdown the queue gracefully
    pub async fn shutdown(&mut self) {
        if let Some(handle) = self.worker_handle.take() {
            handle.abort();
            let _ = handle.await;
        }
    }
}