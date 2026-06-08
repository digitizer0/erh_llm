# ERH_LLM TODO

## Completed Work

### Ollama and llama-cpp Providers
- [x] Implemented `EmbeddingProvider` trait for unified embedding generation.
- [x] Added `OllamaEmbeddingProvider` to forward requests to Ollama's API.
- [x] Added `LlamaCppEmbeddingProvider` to generate embeddings locally using `llama-cpp-rs`.
- [x] Added comprehensive error handling for all providers.
- [x] Added unit tests for error cases (e.g., invalid input, API failures).

### Infrastructure
- [x] **Add `direnv` and Nix flake for self-sustained testing** (2026-06-02)
  Implemented a reproducible development environment using:
  - `direnv` for automatic environment variable management
  - Nix flake for dependency management and isolation
  - This includes:
    - All required system dependencies
    - Rust toolchain configuration
    - Development shell with all necessary tools
    - CI integration for testing the flake
    - Documentation for setup and usage

## Unfinished Tasks

### Mistral Provider
- [ ] Implement `MistralEmbeddingProvider` to forward requests to Mistral's API.
  - [ ] Add `MistralConfig` for API key, model selection, and endpoint configuration.
  - [ ] Implement `generate_embeddings` to call Mistral's embedding endpoint.
  - [ ] Add error handling for API failures, rate limiting, and invalid input.
  - [ ] Add unit tests with mocked HTTP requests.
  - [ ] Add integration tests with a real Mistral API key.

### Anthropic Provider
- [ ] Implement `AnthropicEmbeddingProvider` to forward requests to Anthropic's API.
  - [ ] Add `AnthropicConfig` for API key, model selection, and endpoint configuration.
  - [ ] Implement `generate_embeddings` to call Anthropic's embedding endpoint.
  - [ ] Add error handling for API failures, rate limiting, and invalid input.
  - [ ] Add unit tests with mocked HTTP requests.
  - [ ] Add integration tests with a real Anthropic API key.

### Unified Embedding Client
- [ ] Implement `EmbeddingClient` to abstract provider selection and usage.
  - [ ] Add support for dynamic provider switching at runtime.
  - [ ] Add configuration for default provider and fallback providers.
  - [ ] Add logging and metrics for embedding generation.
  - [ ] Add unit tests for provider switching and error handling.

### Testing and Validation
- [ ] **Create comprehensive testing for all `llama-cpp` functions**
  Implement thorough testing for the `llama-cpp` integration including:
  - [x] Unit tests for all public functions and methods
  - [ ] Integration tests with different model configurations
  - [x] Error case testing (invalid inputs, model loading failures)
  - [ ] Performance benchmarking
  - [ ] Memory usage testing
  - [x] Thread safety verification
  - [ ] Test with various model sizes and quantization levels

- [ ] Test `LlamaCppEmbeddingProvider` with a real model file (e.g., `ggml-model-q4_0.gguf`).
  - [ ] Verify embedding generation and performance.
  - [ ] Test with different model sizes and quantization levels.
- [ ] Benchmark embedding generation for all providers.
  - [ ] Compare performance and resource usage.
  - [ ] Optimize `llama-cpp` integration for better performance.
  - [x] Created benchmarking script (`benches/embedding_benchmark.rs`) for performance measurement
  - [x] Added documentation for testing procedures in `TESTING.md`

### Documentation
- [x] Add docstrings to all functions, structs, and traits. (2026-01-02)
- [x] Document provider-specific configuration and usage. (2026-01-02)
- [x] Provide examples for initializing and using the `EmbeddingClient`. (2026-01-02)
- [x] Add a guide for downloading and using `llama-cpp` models. (2026-01-02)
- [x] Added comprehensive testing documentation in `TESTING.md` (2026-01-02)

### Infrastructure
- [ ] **Implement query queueing for busy models**
  Add a queueing system to handle queries when the model is busy. This should:
  - Queue incoming requests when the model is at capacity
  - Provide feedback to clients about their position in the queue
  - Implement fair scheduling (FIFO or priority-based)
  - Handle timeouts and cancellation requests
  - Include configuration options for queue size limits
  - Implement true async support in `erh_llm` to properly handle concurrent model requests
  - Note: This should be implemented with:
    - Async/await support for model inference
    - Semaphore-based concurrency control
    - Queue management with configurable capacity
    - Integration with the existing streaming infrastructure

- [ ] **Implement provider-agnostic query queue system for LLM models**
  Design and implement a comprehensive query queue system that ensures only one LLM model (excluding embedding models) can be used simultaneously, regardless of provider. This is a critical infrastructure component for resource management.
  Ollama implementations is *Low Priority*
  Native implementations is * Priority*
  
  **Investigation Phase:**
  - [x] Analyze current provider architecture and identify all LLM model usage points
    - **Providers identified:**
      - Ollama (external service, host:port connection)
      - Mistral (API-based, requires API key)
      - Anthropic (API-based, requires API key)
      - Native/llama-cpp (local, requires native feature flag)
      - Embedding providers (separate from LLM, already use Arc for sharing)
    - **Current concurrency patterns:**
      - NO queue system exists for any provider
      - NO semaphores or mutexes for model access control
      - Arc is used for sharing (embedding clients, tool callbacks)
      - ModelCache exists for Native models (src/native/model_cache.rs) with TTL-based eviction
      - Native backend currently loads model on EVERY request in send_raw_with_system
      - No centralized singleton pattern for model management
    - **Critical findings:**
      - Native/llama-cpp: MUST have queueing - GPU/CPU resource constraints, expensive model loading
      - ModelCache exists but isn't consistently used across all code paths
      - Ollama: External service that likely handles its own queueing - VERIFY in docs
      - Mistral/Anthropic: Cloud APIs with server-side rate limiting - queueing mainly for cost/rate control
    - **Recommendation:** Implement separate queue strategies:
      - Strict single-model queue for Native (resource constraint)
      - Optional rate-limiting queue for external APIs (cost/quota management)
      - Ollama behavior needs verification - may need queue or may rely on Ollama's internal queue
  
  - [ ] Verify Ollama's concurrency behavior
    - Test multiple concurrent requests to Ollama service
      - Create test script: `tests/ollama_concurrency_test.rs`
      - Test with concurrent requests using tokio::spawn
      - Measure response times and observe behavior
      - Test with different model sizes (small like gemma:2b, large like llama2:70b)
    - Document Ollama's internal behavior:
      - Ollama server uses internal queue/scheduler (llama.cpp runner)
      - Multiple requests to same model: queued and processed sequentially by llama.cpp
      - Multiple requests to different models: can run in parallel if resources allow
      - KV cache management: model stays loaded in memory with configurable TTL (default 5 min)
    - **Finding**: Ollama DOES queue requests internally at the model runner level
      - Client-side queue may still be useful for:
        - Request prioritization (Ollama doesn't expose priority)
        - Better error handling and retry logic
        - Cross-model fairness (prevent one model from starving others)
        - Request cancellation and timeout management
    - Decision: Implement optional client-side queue with configurable enable/disable
  
  - [x] Research queue implementation strategies
    
    **Queue Type Recommendations:**
    - **FIFO (First-In-First-Out)**: ✅ RECOMMENDED
      - Fair ordering, no request starvation
      - Predictable behavior for users
      - Simple to implement and reason about
      - Ring buffer NOT recommended (silent request dropping is bad for LLM queries)
    
    **Channel Implementation:**
    - **tokio::sync::mpsc**: ✅ RECOMMENDED for all queues
      - Native async support (works seamlessly with tokio runtime)
      - Bounded channels prevent unbounded memory growth
      - Built-in backpressure handling
      - Examples: `mpsc::channel(capacity)` for bounded queue
      - crossbeam NOT needed (adds complexity for mixed sync/async)
    
    **Priority Queue (Optional):**
    - Use for Ollama optional client-side queue only
      - Native queue must stay strict FIFO (prevents starvation)
      - External APIs don't need priority (simple rate limiting)
    - Implementation options:
      - `async-priority-queue` crate (if needed)
      - Custom: `BinaryHeap` + tokio::sync::Notify
      - Consider: Is priority worth the complexity? Start with FIFO
    
    **Timeout and Cancellation Patterns:**
    - **tokio::time::timeout**: Wrap queue operations and model calls
      - Example: `timeout(Duration::from_secs(30), queue.pop()).await`
    - **tokio::sync::CancellationToken**: For graceful shutdown
      - Pass token through request chain
      - Cancel pending requests on shutdown
    - **tokio::select!**: For handling multiple futures with cancellation
      - Example: Wait for either result or cancellation signal
    
    **Memory Implications:**
    - Request metadata is small (~100 bytes per request)
      - Request ID (UUID): 16 bytes
      - Timestamps: 16 bytes
      - Priority/timeout: 8-16 bytes
      - Total: ~50-100 bytes + Arc pointers
    - Bounded channel prevents memory exhaustion
      - Recommended capacity: 100-1000 requests
      - At 1000 requests: ~100KB metadata (negligible)
    - Actual request/response data uses Arc (shared, not duplicated)
    
    **Specific Queue Types:**
    
    1. **ResourceLimitedQueue (Native provider - REQUIRED)**:
       - Components:
         - `tokio::sync::Semaphore` (permits = 1, ensures single model access)
         - `tokio::sync::mpsc::channel` (bounded, FIFO ordering)
         - ModelCache integration (reuse loaded model)
       - Flow: Request → Queue → Acquire semaphore → Execute → Release semaphore
       - Memory: Bounded by channel capacity
    
    2. **RateLimitedQueue (External APIs - OPTIONAL)**:
       - Algorithm: Token bucket (simple, effective)
         - Tokens refill at configured rate (e.g., 60 per minute)
         - Each request consumes 1 token
         - If no tokens available, request waits
       - Implementation:
         - `tokio::sync::Semaphore` (permits = max burst size)
         - `tokio::time::interval` (for token refill)
         - `tokio::sync::mpsc::channel` (request queue)
       - Alternative: Leaky bucket (more complex, smoother rate)
    
    3. **ClientQueue (Ollama - OPTIONAL)**:
       - Same as ResourceLimitedQueue but optional
       - Can add priority if needed (advanced use case)
       - Default: disabled (Ollama handles internally)
    
    **Recommended Crates:**
    - ✅ `tokio` (already used): mpsc, Semaphore, time, select!
    - ✅ `uuid` (for request IDs)
    - ❌ `crossbeam` (not needed for async-only queues)
    - 🤔 `async-priority-queue` (only if priority queue needed for Ollama)
    - 🤔 `governor` (rate limiting crate - alternative to custom token bucket)
    
    **Decision: Start Simple**
    - Implement ResourceLimitedQueue first (FIFO + Semaphore)
    - Add RateLimitedQueue second (Token bucket + FIFO)
    - Consider priority queue later if users request it
    - Use tokio primitives exclusively (avoid mixing sync/async)
  
  - [x] Design queue architecture
    
    **Core Traits and Interfaces:**
    
    ```rust
    /// Trait for any operation that can be queued
    #[async_trait]
    pub trait QueueableOperation: Send + Sync {
        type Output: Send;
        type Error: Send;
        
        /// Execute the operation
        async fn execute(&self) -> Result<Self::Output, Self::Error>;
        
        /// Get operation metadata
        fn metadata(&self) -> &OperationMetadata;
        
        /// Check if this is an LLM query (vs embedding)
        fn is_llm_query(&self) -> bool {
            matches!(self.operation_type(), OperationType::LlmQuery)
        }
        
        fn operation_type(&self) -> OperationType;
    }
    
    /// Types of operations
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum OperationType {
        LlmQuery,      // Text generation, chat, etc.
        Embedding,     // Embedding generation (bypasses LLM queue)
        ToolCall,      // Tool execution
    }
    
    /// Queue strategy trait - implemented by different queue types
    #[async_trait]
    pub trait QueueStrategy: Send + Sync {
        /// Enqueue a request
        async fn enqueue(&self, request: QueuedRequest) -> Result<RequestHandle>;
        
        /// Try to dequeue and execute next request
        async fn process_next(&self) -> Result<Option<QueuedRequest>>;
        
        /// Get queue statistics
        fn stats(&self) -> QueueStats;
        
        /// Shutdown the queue gracefully
        async fn shutdown(&self);
    }
    ```
    
    **Queue Metadata Structure:**
    
    ```rust
    /// Metadata for queued operations
    #[derive(Debug, Clone)]
    pub struct OperationMetadata {
        /// Unique request identifier
        pub request_id: Uuid,
        
        /// When the request was created
        pub created_at: Instant,
        
        /// When the request was enqueued
        pub enqueued_at: Option<Instant>,
        
        /// When execution started
        pub started_at: Option<Instant>,
        
        /// Timeout duration
        pub timeout: Duration,
        
        /// Optional priority (for priority queues)
        pub priority: Option<u8>,
        
        /// Provider identifier
        pub provider: String,
        
        /// Model identifier
        pub model: Option<String>,
    }
    
    /// A request in the queue
    pub struct QueuedRequest {
        pub metadata: OperationMetadata,
        pub operation: Box<dyn QueueableOperation<Output=String, Error=ErhLlmError>>,
        pub response_tx: oneshot::Sender<Result<String, ErhLlmError>>,
        pub cancel_token: CancellationToken,
    }
    
    /// Handle to track queued request
    pub struct RequestHandle {
        pub request_id: Uuid,
        pub position: usize,
        pub cancel_token: CancellationToken,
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
    ```
    
    **Provider-Specific Queue Strategies:**
    
    ```rust
    /// Configuration for provider queue behavior
    #[derive(Debug, Clone)]
    pub enum ProviderQueueConfig {
        /// Native provider - mandatory strict queue
        Native {
            enabled: bool,  // Always true, cannot disable
            capacity: usize,
            model_cache_ttl: Duration,
        },
        
        /// Ollama - optional client-side queue
        Ollama {
            enabled: bool,  // Default: false
            capacity: usize,
            enable_priority: bool,
        },
        
        /// External API with rate limiting
        ExternalApi {
            enabled: bool,  // Default: false
            rate_limit_rpm: u32,  // 0 = disabled
            burst_size: usize,
            capacity: usize,
        },
        
        /// Embedding - no queue (bypass)
        Embedding {
            // Embeddings always bypass LLM queue
        },
    }
    
    /// Queue strategy for Native provider
    pub struct ResourceLimitedQueue {
        channel: mpsc::Sender<QueuedRequest>,
        semaphore: Arc<Semaphore>,
        model_cache: Arc<ModelCache>,
        stats: Arc<RwLock<QueueStats>>,
        shutdown_token: CancellationToken,
    }
    
    /// Queue strategy for external APIs
    pub struct RateLimitedQueue {
        channel: mpsc::Sender<QueuedRequest>,
        token_bucket: Arc<Semaphore>,
        refill_task: JoinHandle<()>,
        stats: Arc<RwLock<QueueStats>>,
        config: RateLimitConfig,
    }
    
    /// Rate limiting configuration
    #[derive(Debug, Clone)]
    pub struct RateLimitConfig {
        pub requests_per_minute: u32,
        pub burst_size: usize,
    }
    ```
    
    **Differentiating LLM vs Embedding Queries:**
    
    ```rust
    /// Query router - decides if operation should be queued
    pub struct QueryRouter {
        native_queue: Option<Arc<ResourceLimitedQueue>>,
        ollama_queue: Option<Arc<ResourceLimitedQueue>>,
        api_queues: HashMap<String, Arc<RateLimitedQueue>>,
    }
    
    impl QueryRouter {
        /// Route operation to appropriate queue or execute directly
        pub async fn route(&self, op: impl QueueableOperation) -> Result<String> {
            // Embeddings bypass queue entirely
            if op.operation_type() == OperationType::Embedding {
                return op.execute().await;
            }
            
            // LLM queries go through provider-specific queue
            let provider = op.metadata().provider.as_str();
            match provider {
                "native" => self.route_to_native(op).await,
                "ollama" => self.route_to_ollama(op).await,
                "mistral" | "anthropic" => self.route_to_api(provider, op).await,
                _ => op.execute().await, // Direct execution
            }
        }
    }
    ```
    
    **Monitoring and Observability:**
    
    ```rust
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
                    info!("Request {} enqueued for {} at position {}", 
                          request_id, provider, position);
                }
                QueueEvent::TimedOut { request_id, after_ms } => {
                    warn!("Request {} timed out after {}ms", request_id, after_ms);
                }
                // ... handle other events
            }
        }
    }
    
    /// Metrics collector (optional integration with prometheus/statsd)
    pub struct MetricsCollector {
        queue_length: Gauge,
        requests_total: Counter,
        request_duration: Histogram,
    }
    ```
    
    **Provider-Agnostic Abstraction:**
    
    ```rust
    /// High-level queue manager - facade pattern
    pub struct QueueManager {
        router: Arc<QueryRouter>,
        event_handler: Arc<dyn QueueEventHandler>,
        config: QueueConfig,
    }
    
    impl QueueManager {
        /// Execute operation with automatic routing
        pub async fn execute<O>(&self, operation: O) -> Result<O::Output>
        where
            O: QueueableOperation,
        {
            let handle = self.enqueue(operation).await?;
            self.wait_for_result(handle).await
        }
        
        /// Get statistics for all queues
        pub fn stats(&self) -> HashMap<String, QueueStats> {
            // Aggregate stats from all queue strategies
        }
    }
    ```
    
    **Configuration Structure:**
    
    ```rust
    /// Complete queue configuration
    #[derive(Debug, Clone, Deserialize)]
    pub struct QueueConfig {
        pub native: NativeQueueConfig,
        pub ollama: OllamaQueueConfig,
        pub mistral: ApiQueueConfig,
        pub anthropic: ApiQueueConfig,
        pub global: GlobalQueueConfig,
    }
    
    #[derive(Debug, Clone, Deserialize)]
    pub struct GlobalQueueConfig {
        pub default_timeout_ms: u64,
        pub enable_metrics: bool,
        pub log_level: LogLevel,
    }
    
    #[derive(Debug, Clone, Deserialize)]
    pub struct NativeQueueConfig {
        pub enabled: bool,  // Always true, cannot disable
        pub capacity: usize,
        pub model_cache_ttl_seconds: u64,
    }
    
    #[derive(Debug, Clone, Deserialize)]
    pub struct OllamaQueueConfig {
        pub enable_client_queue: bool,
        pub capacity: usize,
        pub enable_priority: bool,
    }
    
    #[derive(Debug, Clone, Deserialize)]
    pub struct ApiQueueConfig {
        pub rate_limit_rpm: u32,  // 0 = disabled
        pub burst_size: usize,
        pub capacity: usize,
    }
    ```
    
    **Architecture Summary:**
    - ✅ Trait-based design for extensibility
    - ✅ Clear separation between LLM and embedding operations
    - ✅ Provider-specific queue strategies (Native, Ollama, APIs)
    - ✅ Rich metadata for tracking and observability
    - ✅ Event-driven monitoring with pluggable handlers
    - ✅ Configuration-driven behavior
    - ✅ Type-safe with strong Rust idioms (async_trait, Arc, tokio primitives)
  
  **Implementation Tasks:**
  - [x] Fix Native model loading to consistently use ModelCache
    - Updated `send_raw_with_system` in lib.rs to use ModelCache instead of loading on every call
    - Updated `send_raw` and `stream_execute` to also use ModelCache
    - Added configuration for ModelCache TTL via `Query::with_model_cache_ttl()`
    - Added comprehensive documentation for ModelCache behavior and configuration options
    - Added unit test to verify ModelCache integration
  
  - [x] Create core queue infrastructure
    - Implement `QueryQueue` struct with configurable capacity
    - Add `QueuedRequest` type with metadata (ID, timestamp, timeout, priority)
    - Implement queue selection logic (FIFO vs priority-based)
    - Add semaphore or mutex for single-model-at-a-time enforcement
    - Implement async task spawning for queue processing
    - Create separate queue types: `ResourceLimitedQueue` and `RateLimitedQueue`
  
  - [ ] Integrate with provider system
    - Create `LlmQueryExecutor` trait or wrapper for all providers
    - Wrap all LLM model calls (chat, completion, etc.) with queue system
    - Ensure embedding models bypass the queue system
    - Add provider-specific adapters if needed
    - Maintain backward compatibility with existing provider interfaces
    - Integrate Native provider with ModelCache and ResourceLimitedQueue (REQUIRED)
    - Add optional client-side queue for Ollama (configurable, default: disabled)
      - Ollama already queues internally, but client-side queue provides:
        - Request prioritization
        - Better timeout/cancellation management
        - Cross-model fairness
    - Add optional RateLimitedQueue for Mistral/Anthropic (configurable, default: disabled)
  
  - [ ] Add queue management features
    - Implement request enqueueing with validation
    - Add queue position tracking and reporting
    - Implement configurable timeout handling per request
    - Add cancellation support (tokio CancellationToken or similar)
    - Implement queue overflow handling (reject or wait strategies)
    - Add queue draining and graceful shutdown
  
  - [ ] Add configuration options
    - Add `queue_capacity` setting (default: 100)
    - Add `queue_strategy` setting (FIFO, priority, etc.)
    - Add `default_timeout_ms` setting
    - Add `enable_queue_metrics` flag
    - Add `queue_overflow_strategy` (reject/wait)
    - Add `model_cache_ttl_seconds` for Native models (default: 300)
    - Add per-provider queue configuration:
      - `native.use_queue` (default: true, REQUIRED - cannot be disabled)
      - `ollama.use_queue` (default: false - Ollama queues internally)
      - `ollama.enable_client_queue` (default: false - optional client-side features)
      - `mistral.rate_limit_rpm` (requests per minute, 0 = disabled)
      - `anthropic.rate_limit_rpm` (requests per minute, 0 = disabled)
    - Document all options and when to enable/disable each
    - Document Ollama's internal queueing behavior and when client-side queue adds value
  
  - [ ] Implement observability
    - Add structured logging for queue operations
    - Implement metrics collection (queue length, wait times, timeouts)
    - Add tracing spans for request lifecycle
    - Create debug endpoints for queue inspection
    - Log provider-specific information with each request
  
  - [ ] Testing and validation
    - Unit tests for queue operations (enqueue, dequeue, timeout)
    - Integration tests with multiple concurrent requests
    - Test queue behavior under load
    - Test cancellation and timeout scenarios
    - Test with different providers (Ollama, llama-cpp, etc.)
    - Verify embedding models are not queued
    - Performance benchmarks comparing queued vs non-queued
    - Test queue overflow scenarios
    - Test graceful shutdown with pending requests
    - Specific test for Native: verify model is loaded once and reused via ModelCache
    - Specific test for Native: verify concurrent requests are serialized properly
    - Test Ollama concurrent request behavior (based on investigation findings)
    - Test rate limiting for external APIs with configurable RPM limits
  
  - [ ] Documentation
    - Document queue architecture and design decisions
    - Add usage examples for different scenarios
    - Document configuration options and their effects
    - Add troubleshooting guide for common issues
    - Document performance characteristics and limitations
    - Document ModelCache integration and TTL behavior
    - Explain provider-specific queueing strategies and when to use each
  
  **Architecture Summary:**
  Based on investigation, the system currently has:
  - ✅ ModelCache for Native models (with TTL-based eviction, default 5 minutes)
  - ❌ NO queue system for any provider
  - ❌ Native models being loaded on every request in some code paths (bypassing cache)
  - ❌ NO concurrency control (no mutexes/semaphores for model access)
  
  **Proposed Solution:**
  1. **Native Provider (llama-cpp):**
     - REQUIRED: Strict single-model queue with semaphore enforcement
     - Fix: Consistently use ModelCache across all code paths
     - Rationale: GPU/CPU resource constraints, expensive model loading
     - Implementation: Mandatory, cannot be disabled
  
  2. **External APIs (Mistral, Anthropic):**
     - OPTIONAL: Rate-limiting queue (configurable RPM limits)
     - Default: Disabled (APIs handle their own rate limiting)
     - Rationale: Cost control and API quota management
     - Implementation: Configurable per-provider
  
  3. **Ollama:**
     - FINDING: Ollama DOES queue internally (llama.cpp runner level)
     - Default: No client-side queue (Ollama handles it)
     - OPTIONAL: Client-side queue for advanced features:
       - Request prioritization (Ollama doesn't expose this)
       - Better timeout/cancellation management
       - Cross-model fairness (when using multiple models)
     - Implementation: Configurable, disabled by default
     - Rationale: Ollama's internal queue is sufficient for most use cases
  
  4. **Embedding Models:**
     - NO QUEUEING: Already use Arc for safe sharing
     - Can run concurrently with LLM models
     - Separate concern from LLM query queue
  
  **Next Steps:**
  1. ✅ Ollama investigation completed - queues internally, client-side optional
  2. Fix Native model loading to use ModelCache consistently
  3. Implement ResourceLimitedQueue for Native provider (mandatory)
  4. Implement optional RateLimitedQueue for external APIs (default: disabled)
  5. Implement optional ClientQueue for Ollama (default: disabled)
  6. Add comprehensive testing and configuration options
  7. Document when to enable optional queues for each provider

### Future Improvements
- [ ] **Add native HuggingFace model download support**
  Implement automatic model downloading from HuggingFace Hub for native implementation:
  - [x] Add configuration for HuggingFace model repository and authentication
  - [ ] Implement model download and caching system
  - [ ] Add checksum verification for downloaded models
  - [x] Implement error handling for network failures and invalid model IDs
  - [x] Add support for private repository authentication
  - [ ] Implement cache management and cleanup
  - [x] Add download progress reporting
  - [ ] Test with various model sizes and types
  - [ ] Verify compatibility with existing embedding generation code

- [ ] Add support for batch embedding generation.
- [ ] Add caching for embeddings to improve performance.
- [ ] Add support for custom embedding models (e.g., Sentence-BERT).
- [ ] Add support for GPU acceleration in `llama-cpp`.
- [ ] Add support for distributed embedding generation.
- [ ] **Implement Mistral and Anthropic providers**
  - [ ] Implement `MistralEmbeddingProvider` with full API integration
  - [ ] Implement `AnthropicEmbeddingProvider` with full API integration
  - [ ] Add comprehensive error handling and rate limiting
  - [ ] Create integration tests with real API keys
  - [ ] Add configuration options for both providers
