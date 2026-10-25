//! Rate-limited queue for external API providers
//!
//! This queue implements token bucket rate limiting to control the rate
//! of requests to external API providers like Mistral and Anthropic.

use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, Mutex, RwLock, Semaphore};
#[cfg(feature = "native")]
use super::native_queue::QueueableOperation;
use super::types::OperationMetadata;
use tokio::task::JoinHandle;

use super::types::{QueueStats, QueueEvent, QueueEventHandler};

/// Configuration for rate-limited queues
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
}

impl Default for RateLimitConfig {
    fn default() -> Self {
        Self {
            requests_per_minute: 60, // 1 request per second
            burst_size: 10,
            capacity: 100,
            default_timeout: Duration::from_secs(30),
        }
    }
}

/// A queued request that can be executed
pub struct QueuedRequest {
    pub metadata: OperationMetadata,
    pub operation: Box<dyn QueueableOperation>,
    pub response_tx: tokio::sync::oneshot::Sender<crate::errors::Result<String>>,
}

impl PartialEq for QueuedRequest {
    fn eq(&self, other: &Self) -> bool {
        self.metadata.priority == other.metadata.priority
    }
}

impl Eq for QueuedRequest {}

impl PartialOrd for QueuedRequest {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedRequest {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Lower priority number = higher priority
        match (self.metadata.priority, other.metadata.priority) {
            (Some(a), Some(b)) => b.cmp(&a), // Reverse comparison for priority
            (Some(_), None) => std::cmp::Ordering::Less, // Priority request comes first
            (None, Some(_)) => std::cmp::Ordering::Greater, // Non-priority request comes later
            (None, None) => std::cmp::Ordering::Equal, // Equal priority
        }
    }
}

/// Rate-limited queue implementation
pub struct RateLimitedQueue {
    /// Channel for sending requests
    sender: mpsc::Sender<QueuedRequest>,
    /// Priority queue for requests
    priority_queue: Arc<Mutex<BinaryHeap<QueuedRequest>>>,
    /// Receiver for processing requests
    receiver: Arc<Mutex<mpsc::Receiver<QueuedRequest>>>,
    /// Semaphore for rate limiting (token bucket)
    token_bucket: Arc<Semaphore>,
    /// Task handle for token refill
    refill_task: Option<JoinHandle<()>>,
    /// Queue statistics
    stats: Arc<RwLock<QueueStats>>,
    /// Event handler for observability
    event_handler: Arc<dyn QueueEventHandler>,
    /// Configuration
    config: RateLimitConfig,
    /// Shutdown flag
    shutdown: Arc<tokio::sync::Notify>,
    /// Wakes the processing loop when a request has been queued, so an empty
    /// queue sleeps instead of spinning.
    work: Arc<tokio::sync::Notify>,
}

impl RateLimitedQueue {
    /// Create a new rate-limited queue
    pub fn new(
        config: RateLimitConfig,
        event_handler: Arc<dyn QueueEventHandler>,
    ) -> Self {
        let (sender, receiver) = mpsc::channel(config.capacity);
        let token_bucket = Arc::new(Semaphore::new(config.burst_size));
        let shutdown = Arc::new(tokio::sync::Notify::new());

        let mut queue = Self {
            sender,
            priority_queue: Arc::new(Mutex::new(BinaryHeap::new())),
            receiver: Arc::new(Mutex::new(receiver)),
            token_bucket,
            refill_task: None,
            stats: Arc::new(RwLock::new(QueueStats::default())),
            event_handler,
            config,
            shutdown,
            work: Arc::new(tokio::sync::Notify::new()),
        };

        // Start the token refill task
        queue.start_refill_task();

        queue
    }

    /// Start the token refill task
    fn start_refill_task(&mut self) {
        let token_bucket = self.token_bucket.clone();
        let shutdown = self.shutdown.clone();
        let requests_per_minute = self.config.requests_per_minute;
        let burst_size = self.config.burst_size;

        // Calculate refill interval: 60 seconds / requests_per_minute
        let refill_interval = Duration::from_secs_f64(60.0 / requests_per_minute as f64);

        self.refill_task = Some(tokio::spawn(async move {
            let mut interval = tokio::time::interval(refill_interval);

            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        // Add one token to the bucket, but don't exceed burst size
                        let current_permits = token_bucket.available_permits();
                        if current_permits < burst_size {
                            token_bucket.add_permits(1);
                        }
                    }
                    _ = shutdown.notified() => {
                        break;
                    }
                }
            }
        }));
    }

    /// Enqueue a request
    pub async fn enqueue(&self, mut request: QueuedRequest) -> crate::errors::Result<()> {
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

        // Send the request to channel
        self.sender.send(request).await
            .map_err(|_| crate::errors::ErhLlmError::QueueError("Failed to send request to queue".into()))
    }

    /// Start processing requests
    pub fn start(&mut self) {
        let receiver = self.receiver.clone();
        let priority_queue = self.priority_queue.clone();
        let token_bucket = self.token_bucket.clone();
        let stats = self.stats.clone();
        let event_handler = self.event_handler.clone();
        let config = self.config.clone();
        let work = self.work.clone();
        let shutdown = self.shutdown.clone();

        // Spawn a task to move requests from channel to priority queue
        tokio::spawn({
            let priority_queue = priority_queue.clone();
            let receiver = receiver.clone();
            let work = work.clone();
            async move {
                let mut receiver = receiver.lock().await;
                while let Some(request) = receiver.recv().await {
                    let mut queue = priority_queue.lock().await;
                    queue.push(request);
                    drop(queue);
                    work.notify_one();
                }
            }
        });

        // Spawn the main processing task
        tokio::spawn(async move {
            let priority_queue = priority_queue.clone();
            let shutdown = shutdown.clone();
            let work = work.clone();

            loop {
                tokio::select! {
                    _ = shutdown.notified() => {
                        break;
                    }
                    _ = async {
                        let mut queue = priority_queue.lock().await;
                        if let Some(request) = queue.pop() {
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

                            // Acquire token from bucket (rate limiting)
                            let _permit = token_bucket.acquire().await;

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
                        } else {
                            // Nothing queued: release the lock and sleep until a
                            // request arrives (a stored permit is never lost).
                            drop(queue);
                            work.notified().await;
                        }
                    } => {}
                }
            }
        });
    }

    /// Get current queue statistics
    pub async fn stats(&self) -> QueueStats {
        self.stats.read().await.clone()
    }

    /// Shutdown the queue gracefully
    pub async fn shutdown(&mut self) {
        self.shutdown.notify_one();

        if let Some(handle) = self.refill_task.take() {
            handle.abort();
            let _ = handle.await;
        }
    }
}
