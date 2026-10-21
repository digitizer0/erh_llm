# Feature: Operation Queueing System (erh-queue)

Task instruction for the agent implementing this feature. For durable project rules, follow `AGENTS.md` — this document is the spec for THIS feature only and can be deleted once the work lands. Document for implementing this feature is placed in `features/Operation Queueing System.md`.

## Landed implementation (2026-10-21): the generation gate

The parts of this spec that all surfaces actually needed shipped as
[`crate::native::generation_gate`] (`src/native/generation_gate.rs`) — a
bounded, prioritized admission gate for native (llama.cpp) generation — plus a
`Query` integration layer. The older `queue` module (`ResourceLimitedQueue`,
`NativeQueue`, `QueryRouter`) remains as library scaffolding but is **not wired
into the chat paths**; the gate superseded it for the serving use case because
generation is serialized by the model's internal `generation_lock` anyway, and
what was missing was bounded, prioritized *admission*, not another executor.

What the gate provides (see the module docs for rationale):

- **Bounded waiting room** — `GenerationGateConfig { capacity, max_wait }`
  (default 8 / 120 s). Beyond capacity: `ErhLlmError::QueueFull`, which the
  Ullabella facade maps to HTTP 503 (before a stream starts) or 500-family
  status replies (non-stream).
- **Priority** — `Priority::Interactive` (default) before `Priority::Batch`;
  FIFO within a class. `Query::with_priority` sets it; batch callers
  (harvesters, teacher runs) should opt down to `Priority::Batch`.
- **Wait timeout** — `ErhLlmError::TimeoutError` after `max_wait`.
- **Cancellation** — `Query::cancel()` / `Query::cancel_flag()` plus automatic
  cancellation: a dropped acquire future or dropped granted turn marks the
  request stopped, and the generation loops poll the flag between tokens and
  abort with `ErhLlmError::Cancelled`. A disconnected client (send fails in
  the chunk forwarder) cancels the generation instead of burning the token
  budget while holding the gate.
- **Process-wide gate** — `install_global_gate` (Ullabella calls it at startup
  from `[llama_cpp.generation_queue]` in `config.toml`), `global_gate()` for
  default-configured access.

Also fixed as part of the same task: the non-stream native `Query` arms now run
the synchronous llama.cpp call via `spawn_blocking` (previously it occupied a
Tokio runtime worker for the whole generation); the streaming arm already used
`block_in_place`.

Coverage: `native::generation_gate::tests` (7 tests: fast-path grant, queue
behind held turn, QueueFull, wait timeout, interactive-preempts-batch with
FIFO tie-break, dropped-waiter slot reaping, release-on-drop).

## Goal

Implement a priority-based queueing system for managing LLM queries, embedding generation, and tool calls. The system must support configurable rate limits, resource constraints, and load balancing across multiple providers. Key objectives:

- **Priority-Based Queueing**: Ensure high-priority operations (e.g., user-facing queries) are processed before low-priority ones (e.g., background tasks).
- **Rate Limiting**: Enforce rate limits for external API providers to avoid hitting quotas or incurring excessive costs.
- **Resource Management**: Limit concurrent operations to prevent resource exhaustion (e.g., GPU memory, CPU usage).
- **Load Balancing**: Distribute operations across multiple providers or queues to optimize throughput and latency.
- **Observability**: Provide metrics and logging for monitoring queue performance and diagnosing issues.
- **Graceful Shutdown**: Ensure in-flight operations are completed or safely terminated during shutdown.

## Hard Design Constraints

1. **Modular Architecture**: The queueing system must be implemented as a standalone module with no direct dependencies on embedding providers or memory backends. Shared functionality should be abstracted into common traits or utilities.
2. **Asynchronous Operations**: All queue operations must be non-blocking and support cancellation via `CancellationToken`.
3. **Configurable**: Queue behavior (e.g., capacity, rate limits, priority) must be configurable via `config.toml` or environment variables. No hardcoded values.
4. **Error Handling**: All queue operations must propagate errors using the `QueueError` enum, which should cover common failure modes (e.g., queue full, timeout, provider failure).
5. **Thread Safety**: The queueing system must be thread-safe and support concurrent enqueue/dequeue operations.
6. **Testing**: The system must include unit tests for core functionality and integration tests for queue-specific edge cases.

## Core Traits and Types

### `QueueableOperation` Trait
```rust
pub trait QueueableOperation: Send + Sync {
    /// The output type of the operation.
    type Output: Send + 'static;
    /// The error type of the operation.
    type Error: Send + 'static + std::fmt::Debug;

    /// Executes the operation.
    async fn execute(&self) -> Result<Self::Output, Self::Error>;

    /// Returns metadata about the operation (e.g., priority, timeout).
    fn metadata(&self) -> OperationMetadata;

    /// Returns whether the operation is an LLM query.
    fn is_llm_query(&self) -> bool {
        false
    }

    /// Returns the type of the operation (e.g., `LlmQuery`, `Embedding`, `ToolCall`).
    fn operation_type(&self) -> OperationType;
}
```

### `OperationType` Enum
```rust
pub enum OperationType {
    /// An LLM query (e.g., chat completion, text generation).
    LlmQuery,
    /// An embedding generation request.
    Embedding,
    /// A tool call (e.g., external API, function execution).
    ToolCall,
}
```

### `OperationMetadata` Struct
```rust
pub struct OperationMetadata {
    /// The priority of the operation (lower values = higher priority).
    pub priority: u32,
    /// The timeout for the operation in milliseconds.
    pub timeout_ms: u64,
    /// The provider to use for the operation (e.g., "ollama", "mistral").
    pub provider: Option<String>,
    /// Additional metadata for observability.
    pub extra: HashMap<String, String>,
}
```

### `QueueStrategy` Trait
```rust
pub trait QueueStrategy: Send + Sync {
    /// Enqueues an operation for processing.
    async fn enqueue(&self, operation: Box<dyn QueueableOperation>) -> Result<(), QueueError>;

    /// Processes the next operation in the queue.
    async fn process_next(&self) -> Option<Result<Box<dyn Any + Send>, QueueError>>;

    /// Returns statistics about the queue (e.g., size, processing rate).
    fn stats(&self) -> QueueStats;

    /// Shuts down the queue, draining in-flight operations.
    async fn shutdown(&self);
}
```

### `QueueError` Enum
```rust
pub enum QueueError {
    /// The queue is full and cannot accept new operations.
    QueueFull,
    /// The operation timed out.
    Timeout,
    /// The operation was cancelled.
    Cancelled,
    /// The provider is unavailable (e.g., API unreachable, model not loaded).
    ProviderUnavailable(String),
    /// The operation failed (e.g., provider error, internal error).
    OperationFailed(String),
    /// An internal error occurred (e.g., queue corruption, resource exhaustion).
    InternalError(String),
}
```

### `QueueStats` Struct
```rust
pub struct QueueStats {
    /// The number of operations currently in the queue.
    pub queue_size: usize,
    /// The number of operations currently being processed.
    pub in_flight: usize,
    /// The total number of operations processed.
    pub processed: usize,
    /// The total number of operations that failed.
    pub failed: usize,
    /// The average processing time in milliseconds.
    pub avg_processing_time_ms: f64,
}
```

## Queue Implementations

### `ResourceLimitedQueue`
- **Description**: A queue that limits the number of concurrent operations to prevent resource exhaustion (e.g., GPU memory, CPU usage).
- **Configuration**:
  ```toml
  [queue.resource_limited]
  capacity = 10  # Maximum number of concurrent operations
  model_cache_ttl = 3600  # Time-to-live for cached models in seconds
  ```
- **Implementation Details**:
  - Uses a `tokio::sync::Semaphore` to limit concurrent operations.
  - Supports model caching for local providers (e.g., `llama-cpp`).
  - Implements graceful shutdown using `CancellationToken`.
- **Error Handling**:
  - Returns `QueueError::QueueFull` if the queue is at capacity.
  - Returns `QueueError::Timeout` if the operation times out.

### `RateLimitedQueue`
- **Description**: A queue that enforces rate limits for external API providers to avoid hitting quotas or incurring excessive costs.
- **Configuration**:
  ```toml
  [queue.rate_limited]
  requests_per_minute = 60  # Maximum requests per minute
  burst_size = 10  # Maximum burst size
  capacity = 100  # Maximum queue size
  ```
- **Implementation Details**:
  - Uses a token bucket algorithm for rate limiting.
  - Supports burstable requests within the configured limits.
  - Implements graceful shutdown using `tokio::sync::Notify`.
- **Error Handling**:
  - Returns `QueueError::QueueFull` if the queue is at capacity.
  - Returns `QueueError::Timeout` if the operation times out.

### `PriorityQueue`
- **Description**: A queue that processes operations based on their priority (lower values = higher priority).
- **Configuration**:
  ```toml
  [queue.priority]
  capacity = 100  # Maximum queue size
  ```
- **Implementation Details**:
  - Uses a `BinaryHeap` to prioritize operations.
  - Supports priority-based bypass for high-priority operations.
  - Implements graceful shutdown using `CancellationToken`.
- **Error Handling**:
  - Returns `QueueError::QueueFull` if the queue is at capacity.
  - Returns `QueueError::Timeout` if the operation times out.

## `QueryRouter` Implementation

### `QueryRouter` Struct
```rust
pub struct QueryRouter {
    /// Queue for native (local) operations.
    native_queue: Box<dyn QueueStrategy>,
    /// Queue for Ollama operations.
    ollama_queue: Box<dyn QueueStrategy>,
    /// Queues for external API providers (e.g., Mistral, Anthropic).
    api_queues: HashMap<String, Box<dyn QueueStrategy>>,
    /// Event handler for queue events (e.g., enqueued, started, completed).
    event_handler: Box<dyn QueueEventHandler>,
}
```

### `QueueEventHandler` Trait
```rust
pub trait QueueEventHandler: Send + Sync {
    /// Called when an operation is enqueued.
    fn on_enqueued(&self, operation: &dyn QueueableOperation);
    /// Called when an operation starts processing.
    fn on_started(&self, operation: &dyn QueueableOperation);
    /// Called when an operation completes successfully.
    fn on_completed(&self, operation: &dyn QueueableOperation, output: &dyn Any);
    /// Called when an operation fails.
    fn on_failed(&self, operation: &dyn QueueableOperation, error: &QueueError);
}
```

### Key Methods
```rust
impl QueryRouter {
    /// Creates a new `QueryRouter` with the given queues and event handler.
    pub fn new(
        native_queue: Box<dyn QueueStrategy>,
        ollama_queue: Box<dyn QueueStrategy>,
        api_queues: HashMap<String, Box<dyn QueueStrategy>>,
        event_handler: Box<dyn QueueEventHandler>,
    ) -> Self;

    /// Routes an operation to the appropriate queue based on its metadata.
    pub async fn route(&self, operation: Box<dyn QueueableOperation>) -> Result<(), QueueError>;

    /// Shuts down all queues, draining in-flight operations.
    pub async fn shutdown(&self);
}
```

## `QueueManager` Implementation

### `QueueManager` Struct
```rust
pub struct QueueManager {
    /// The `QueryRouter` for routing operations to queues.
    router: QueryRouter,
    /// The event handler for queue events.
    event_handler: Box<dyn QueueEventHandler>,
    /// Configuration for the queue system.
    config: QueueConfig,
}
```

### `QueueConfig` Struct
```rust
pub struct QueueConfig {
    /// Configuration for the native queue.
    pub native: ProviderQueueConfig,
    /// Configuration for the Ollama queue.
    pub ollama: ProviderQueueConfig,
    /// Configuration for external API queues.
    pub api: HashMap<String, ProviderQueueConfig>,
    /// Default timeout for operations in milliseconds.
    pub default_timeout_ms: u64,
}
```

### `ProviderQueueConfig` Enum
```rust
pub enum ProviderQueueConfig {
    /// Configuration for a native (local) queue.
    Native {
        enabled: bool,
        capacity: usize,
        model_cache_ttl: u64,
    },
    /// Configuration for an Ollama queue.
    Ollama {
        enabled: bool,
        capacity: usize,
        enable_priority: bool,
    },
    /// Configuration for an external API queue.
    ExternalApi {
        enabled: bool,
        rate_limit_rpm: u32,
        burst_size: u32,
        capacity: usize,
    },
    /// Configuration for an embedding queue.
    Embedding {
        enabled: bool,
        capacity: usize,
    },
}
```

### Key Methods
```rust
impl QueueManager {
    /// Creates a new `QueueManager` with the given configuration.
    pub fn new(config: QueueConfig) -> Result<Self, QueueError>;

    /// Executes an operation using the queue system.
    pub async fn execute<O: QueueableOperation>(&self, operation: O) -> Result<O::Output, QueueError>;

    /// Shuts down the queue system, draining in-flight operations.
    pub async fn shutdown(&self);
}
```

## Configuration

### `config.toml` Example
```toml
[queue]
default_timeout_ms = 30000  # 30 seconds

[queue.native]
enabled = true
capacity = 10
model_cache_ttl = 3600  # 1 hour

[queue.ollama]
enabled = true
capacity = 20
enable_priority = true

[queue.api.mistral]
enabled = true
rate_limit_rpm = 60
burst_size = 10
capacity = 100

[queue.api.anthropic]
enabled = true
rate_limit_rpm = 30
burst_size = 5
capacity = 50

[queue.embedding]
enabled = true
capacity = 10
```

## Error Handling and Retry Logic

### Retry Policy
- **Max Retries**: 3 (configurable).
- **Backoff Strategy**: Exponential backoff with jitter.
- **Retryable Errors**: `QueueError::Timeout`, `QueueError::ProviderUnavailable`, `QueueError::OperationFailed` (transient errors).

### Example Retry Logic
```rust
pub async fn with_retry<O: QueueableOperation>(
    operation: O,
    max_retries: usize,
    queue_manager: &QueueManager,
) -> Result<O::Output, QueueError> {
    let mut retries = 0;
    let mut last_error = None;

    while retries < max_retries {
        match queue_manager.execute(operation).await {
            Ok(result) => return Ok(result),
            Err(e) => {
                last_error = Some(e);
                retries += 1;
                tokio::time::sleep(backoff(retries)).await;
            }
        }
    }

    Err(last_error.unwrap_or_else(|| QueueError::InternalError("Max retries exceeded".to_string())))
}
```

## Testing

### Unit Tests
- **Queue-Specific Tests**: Test each queue's `enqueue` and `process_next` methods with valid and invalid operations.
- **Error Handling**: Test error propagation and retry logic.
- **Priority Handling**: Test priority-based routing and bypass.
- **Configuration**: Test queue initialization with various configurations.

### Integration Tests
- **Queue Routing**: Test `QueryRouter` routing logic for different operation types and providers.
- **Load Balancing**: Test load balancing across multiple queues or providers.
- **Concurrency**: Test concurrent enqueue/dequeue operations.
- **Graceful Shutdown**: Test shutdown behavior with in-flight operations.

### Example Test
```rust
#[tokio::test]
async fn test_priority_queue() {
    let queue = PriorityQueue::new(10);
    let operation1 = TestOperation::new(1, 1000);  // High priority
    let operation2 = TestOperation::new(2, 1000);  // Low priority

    queue.enqueue(Box::new(operation1)).await.unwrap();
    queue.enqueue(Box::new(operation2)).await.unwrap();

    let result = queue.process_next().await.unwrap();
    assert_eq!(result.unwrap().downcast_ref::<u32>(), Some(&1));
}
```

```
<!-- BEGIN queueing_system (generated — do not edit by hand) -->
... rendered active rules for this context ...
<!-- END queueing_system -->
```

## MVP Scope

### In Scope
- Implementation of `ResourceLimitedQueue`, `RateLimitedQueue`, and `PriorityQueue`.
- `QueryRouter` for routing operations to the appropriate queue.
- `QueueManager` for managing the queue system and executing operations.
- Basic error handling and retry logic.
- Configuration via `config.toml`.
- Unit and integration tests for core functionality.
- Observability via `QueueStats` and `QueueEventHandler`.

### Out of Scope (Future Work)
- **Dynamic Configuration**: Support for runtime reconfiguration of queues.
- **Load Balancing**: Distribute operations across multiple queues or providers.
- **Advanced Observability**: Support for custom event handlers (e.g., Prometheus metrics, OpenTelemetry).
- **Semantic Caching**: Cache operation results to avoid redundant computations.
- **Distributed Queueing**: Support for distributed queueing across multiple machines.
- **GPU Acceleration**: Full support for GPU-accelerated operations.

## Open Decisions

1. **Queue Persistence**: Should queues persist operations across restarts? (Current decision: no, but may be added later.)
2. **Operation Deduplication**: Should duplicate operations be deduplicated? (Current decision: no, but may be added later.)
3. **Priority Inversion**: How should priority inversion be handled? (Current decision: ignore for MVP, but may be addressed later.)

## Definition of Done

- All queues implement the `QueueStrategy` trait.
- `QueryRouter` and `QueueManager` are fully implemented and tested.
- Configuration is fully supported via `config.toml` or environment variables.
- Error handling covers all common failure modes.
- Unit and integration tests pass for all implemented queues.
- Documentation includes usage examples and configuration guides.
- No hardcoded values for queue capacities, rate limits, or timeouts.
- The module is self-contained and can be extracted into a separate crate if needed.
- Observability metrics are exposed via `QueueStats` and `QueueEventHandler`.
