//! Rate-limited queue for external API providers
//!
//! Requests are served by a single dispatcher in priority order (FIFO within a
//! priority). Starting a request needs two things, both obtained *before* the
//! request is taken off the queue so priority is decided at the last moment:
//!
//! * a **rate token** from a token bucket that holds up to `burst_size` tokens
//!   and refills at `requests_per_minute`, so a burst is allowed but the
//!   sustained start rate never exceeds the configured limit;
//! * a **concurrency slot**: at most `max_concurrent` requests run at once, so
//!   a slow call does not hold up the others (and a flood of slow calls cannot
//!   pile up without bound).
//!
//! Each provider gets its own queue, so one provider's limits and backlog never
//! affect another's.

use std::collections::BinaryHeap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{Mutex, Notify, RwLock, Semaphore};
use tokio::task::JoinHandle;
use tokio::time::Instant as TokioInstant;
use tokio_util::sync::CancellationToken;

#[cfg(feature = "native")]
use super::native_queue::QueueableOperation;
use super::types::OperationMetadata;
use super::types::{QueueEvent, QueueEventHandler, QueueStats};

/// Configuration for rate-limited queues
#[derive(Debug, Clone)]
pub struct RateLimitConfig {
    /// Sustained start rate in requests per minute (`0` = unlimited).
    pub requests_per_minute: u32,
    /// Token bucket size: how many requests may start back-to-back after an
    /// idle period (minimum 1).
    pub burst_size: usize,
    /// Maximum number of waiting requests; beyond it `enqueue` fails with
    /// [`crate::errors::ErhLlmError::QueueFull`].
    pub capacity: usize,
    /// Timeout applied to each operation once it starts running.
    pub default_timeout: Duration,
    /// Maximum number of requests running at the same time (minimum 1).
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

/// A queued request that can be executed
pub struct QueuedRequest {
    pub metadata: OperationMetadata,
    pub operation: Box<dyn QueueableOperation>,
    pub response_tx: tokio::sync::oneshot::Sender<crate::errors::Result<String>>,
}

impl PartialEq for QueuedRequest {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for QueuedRequest {}

impl PartialOrd for QueuedRequest {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueuedRequest {
    /// Greater = served first: lower priority number first, then the one that
    /// has waited longest (FIFO within a priority).
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        let by_priority = match (self.metadata.priority, other.metadata.priority) {
            (Some(a), Some(b)) => b.cmp(&a), // lower number = higher priority
            (Some(_), None) => std::cmp::Ordering::Greater,
            (None, Some(_)) => std::cmp::Ordering::Less,
            (None, None) => std::cmp::Ordering::Equal,
        };
        by_priority.then_with(|| other.metadata.enqueued_at.cmp(&self.metadata.enqueued_at))
    }
}

/// Mutable state of a [`TokenBucket`].
struct BucketState {
    tokens: f64,
    last_refill: TokioInstant,
}

/// A token bucket: holds up to `capacity` tokens and refills continuously.
///
/// Unlike a semaphore whose permits are handed back, a taken token is gone for
/// good and only returns through the refill - that is what makes the sustained
/// rate a real limit.
struct TokenBucket {
    state: std::sync::Mutex<BucketState>,
    capacity: f64,
    /// Tokens added per second; `0.0` means unlimited.
    refill_per_sec: f64,
}

impl TokenBucket {
    /// Creates a full bucket for `requests_per_minute` (0 = unlimited) and `burst`.
    fn new(requests_per_minute: u32, burst: usize) -> Self {
        let capacity = burst.max(1) as f64;
        Self {
            state: std::sync::Mutex::new(BucketState {
                tokens: capacity,
                last_refill: TokioInstant::now(),
            }),
            capacity,
            refill_per_sec: f64::from(requests_per_minute) / 60.0,
        }
    }

    /// Takes a token if one is available and returns `Duration::ZERO`;
    /// otherwise takes nothing and returns how long until one will be.
    fn try_take(&self) -> Duration {
        if self.refill_per_sec == 0.0 {
            return Duration::ZERO;
        }
        let mut s = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let now = TokioInstant::now();
        let elapsed = now.duration_since(s.last_refill).as_secs_f64();
        s.tokens = (s.tokens + elapsed * self.refill_per_sec).min(self.capacity);
        s.last_refill = now;
        if s.tokens >= 1.0 {
            s.tokens -= 1.0;
            Duration::ZERO
        } else {
            Duration::from_secs_f64((1.0 - s.tokens) / self.refill_per_sec)
        }
    }

    /// Waits for and takes a token. Returns `false` if `cancel` fired first.
    async fn acquire(&self, cancel: &CancellationToken) -> bool {
        loop {
            let wait = self.try_take();
            if wait.is_zero() {
                return true;
            }
            tokio::select! {
                _ = tokio::time::sleep(wait) => {}
                _ = cancel.cancelled() => return false,
            }
        }
    }
}

/// State shared between the queue handle, its dispatcher and running requests.
struct Shared {
    heap: Mutex<BinaryHeap<QueuedRequest>>,
    /// Wakes the dispatcher when a request is queued.
    work: Notify,
    bucket: TokenBucket,
    slots: Arc<Semaphore>,
    stats: RwLock<QueueStats>,
    event_handler: Arc<dyn QueueEventHandler>,
    config: RateLimitConfig,
    cancel: CancellationToken,
}

/// Rate-limited queue implementation
pub struct RateLimitedQueue {
    shared: Arc<Shared>,
    dispatcher: Option<JoinHandle<()>>,
}

impl RateLimitedQueue {
    /// Create a new rate-limited queue. Call [`RateLimitedQueue::start`] to
    /// begin serving requests.
    pub fn new(config: RateLimitConfig, event_handler: Arc<dyn QueueEventHandler>) -> Self {
        let shared = Arc::new(Shared {
            heap: Mutex::new(BinaryHeap::new()),
            work: Notify::new(),
            bucket: TokenBucket::new(config.requests_per_minute, config.burst_size),
            slots: Arc::new(Semaphore::new(config.max_concurrent.max(1))),
            stats: RwLock::new(QueueStats::default()),
            event_handler,
            config,
            cancel: CancellationToken::new(),
        });
        Self {
            shared,
            dispatcher: None,
        }
    }

    /// Enqueue a request.
    ///
    /// Fails with [`crate::errors::ErhLlmError::QueueFull`] when `capacity`
    /// requests are already waiting.
    pub async fn enqueue(&self, mut request: QueuedRequest) -> crate::errors::Result<()> {
        let provider = request.metadata.provider.clone();
        let request_id = request.metadata.request_id;

        let position = {
            let mut heap = self.shared.heap.lock().await;
            if heap.len() >= self.shared.config.capacity {
                drop(heap);
                self.shared.event_handler.handle_event(QueueEvent::QueueFull {
                    provider,
                    capacity: self.shared.config.capacity,
                });
                return Err(crate::errors::ErhLlmError::QueueFull);
            }
            request.metadata.enqueued_at = Some(std::time::Instant::now());
            heap.push(request);
            heap.len()
        };

        self.shared.stats.write().await.pending += 1;
        self.shared.work.notify_one();
        self.shared.event_handler.handle_event(QueueEvent::Enqueued {
            request_id,
            provider,
            position,
        });
        Ok(())
    }

    /// Start serving requests. Calling it again has no effect.
    pub fn start(&mut self) {
        if self.dispatcher.is_some() {
            return;
        }
        self.dispatcher = Some(tokio::spawn(dispatch(Arc::clone(&self.shared))));
    }

    /// Get current queue statistics
    pub async fn stats(&self) -> QueueStats {
        self.shared.stats.read().await.clone()
    }

    /// Shut the queue down: stop dispatching, answer every still-waiting
    /// request with [`crate::errors::ErhLlmError::Cancelled`], and return once
    /// the dispatcher has stopped. Requests already running finish normally.
    pub async fn shutdown(&mut self) {
        self.shared.cancel.cancel();
        if let Some(handle) = self.dispatcher.take() {
            let _ = handle.await;
        }
    }
}

impl Drop for RateLimitedQueue {
    /// Stops the dispatcher so a dropped queue does not leak a running task.
    fn drop(&mut self) {
        self.shared.cancel.cancel();
    }
}

/// The dispatcher: for each request it obtains a concurrency slot and a rate
/// token, then takes the best waiting request and runs it on its own task.
async fn dispatch(shared: Arc<Shared>) {
    'serve: loop {
        // Sleep until something is waiting. A stored `notify_one` permit means a
        // request queued between the check and the wait is never missed.
        loop {
            if !shared.heap.lock().await.is_empty() {
                break;
            }
            tokio::select! {
                _ = shared.work.notified() => {}
                _ = shared.cancel.cancelled() => break 'serve,
            }
        }

        let slot = tokio::select! {
            slot = Arc::clone(&shared.slots).acquire_owned() => match slot {
                Ok(slot) => slot,
                Err(_) => break 'serve,
            },
            _ = shared.cancel.cancelled() => break 'serve,
        };

        if !shared.bucket.acquire(&shared.cancel).await {
            break 'serve;
        }

        // Pick the best request only now, so a high-priority arrival while we
        // waited for a slot or token still goes first.
        let Some(request) = shared.heap.lock().await.pop() else {
            continue; // emptied meanwhile; the slot is released on drop
        };

        {
            let mut stats = shared.stats.write().await;
            stats.pending = stats.pending.saturating_sub(1);
            stats.in_flight += 1;
        }
        tokio::spawn(run_request(Arc::clone(&shared), request, slot));
    }

    // Shutting down: nothing waiting may be left hanging.
    let mut heap = shared.heap.lock().await;
    let mut stats = shared.stats.write().await;
    while let Some(request) = heap.pop() {
        stats.pending = stats.pending.saturating_sub(1);
        stats.cancelled += 1;
        shared.event_handler.handle_event(QueueEvent::Cancelled {
            request_id: request.metadata.request_id,
        });
        let _ = request.response_tx.send(Err(crate::errors::ErhLlmError::Cancelled));
    }
}

/// Runs one request, reports its outcome and releases its concurrency slot.
async fn run_request(
    shared: Arc<Shared>,
    request: QueuedRequest,
    _slot: tokio::sync::OwnedSemaphorePermit,
) {
    let request_id = request.metadata.request_id;
    let started = std::time::Instant::now();
    if let Some(enqueued_at) = request.metadata.enqueued_at {
        shared.event_handler.handle_event(QueueEvent::Started {
            request_id,
            wait_time_ms: started.duration_since(enqueued_at).as_millis() as u64,
        });
    }

    let timeout = shared.config.default_timeout;
    let outcome = tokio::time::timeout(timeout, request.operation.execute()).await;

    let timed_out = outcome.is_err();
    let result = match outcome {
        Ok(result) => result,
        Err(_) => Err(crate::errors::ErhLlmError::TimeoutError(
            "Queue operation timed out".into(),
        )),
    };
    let succeeded = result.is_ok();
    let failure = result.as_ref().err().map(ToString::to_string);

    // Record the outcome BEFORE answering, so a caller that reads the stats the
    // moment its answer arrives always sees them up to date.
    {
        let mut stats = shared.stats.write().await;
        stats.in_flight = stats.in_flight.saturating_sub(1);
        if succeeded {
            stats.completed += 1;
        } else {
            stats.failed += 1;
            if timed_out {
                stats.timed_out += 1;
            }
        }
    }

    let _ = request.response_tx.send(result);

    shared.event_handler.handle_event(if succeeded {
        QueueEvent::Completed {
            request_id,
            execution_time_ms: started.elapsed().as_millis() as u64,
        }
    } else if timed_out {
        QueueEvent::TimedOut {
            request_id,
            after_ms: timeout.as_millis() as u64,
        }
    } else {
        QueueEvent::Failed {
            request_id,
            error: failure.unwrap_or_default(),
        }
    });
}

#[cfg(test)]
mod bucket_tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn burst_then_steady_rate() {
        // 60 rpm = 1 token/s, burst 3.
        let bucket = TokenBucket::new(60, 3);
        for i in 0..3 {
            assert_eq!(bucket.try_take(), Duration::ZERO, "burst token {i}");
        }
        // Empty now: the next token is a full second away.
        assert_eq!(bucket.try_take(), Duration::from_secs(1));

        tokio::time::advance(Duration::from_millis(400)).await;
        let wait = bucket.try_take();
        assert!(
            wait > Duration::from_millis(590) && wait <= Duration::from_millis(600),
            "{wait:?}"
        );

        tokio::time::advance(Duration::from_millis(600)).await;
        assert_eq!(bucket.try_take(), Duration::ZERO, "one token refilled");
        assert!(!bucket.try_take().is_zero(), "and only one");
    }

    #[tokio::test(start_paused = true)]
    async fn refill_never_exceeds_burst() {
        let bucket = TokenBucket::new(60, 2);
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert_eq!(bucket.try_take(), Duration::ZERO);
        tokio::time::advance(Duration::from_secs(3600)).await;
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert!(!bucket.try_take().is_zero(), "an idle hour must not bank more than the burst");
    }

    #[tokio::test(start_paused = true)]
    async fn taken_tokens_are_not_returned() {
        let bucket = TokenBucket::new(6, 1); // 1 token / 10 s
        assert_eq!(bucket.try_take(), Duration::ZERO);
        assert_eq!(bucket.try_take(), Duration::from_secs(10));
        assert_eq!(bucket.try_take(), Duration::from_secs(10), "waiting does not consume");
    }

    #[tokio::test(start_paused = true)]
    async fn zero_rate_means_unlimited_and_zero_burst_is_one() {
        let unlimited = TokenBucket::new(0, 1);
        for _ in 0..1000 {
            assert_eq!(unlimited.try_take(), Duration::ZERO);
        }
        let one = TokenBucket::new(60, 0);
        assert_eq!(one.try_take(), Duration::ZERO);
        assert!(!one.try_take().is_zero());
    }

    #[tokio::test(start_paused = true)]
    async fn acquire_waits_and_can_be_cancelled() {
        let bucket = TokenBucket::new(60, 1);
        let cancel = CancellationToken::new();
        assert!(bucket.acquire(&cancel).await);

        let started = TokioInstant::now();
        assert!(bucket.acquire(&cancel).await);
        assert_eq!(started.elapsed(), Duration::from_secs(1));

        cancel.cancel();
        assert!(!bucket.acquire(&cancel).await, "cancelled while empty");
    }
}
