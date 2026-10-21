
# Feature: Embedding Providers (erh-embedding)

Task instruction for the agent implementing this feature. For durable project rules, follow `AGENTS.md` — this document is the spec for THIS feature only and can be deleted once the work lands. Document for implementing this feature is placed in `features/Embedding Providers.md`.

## Goal

Provide a unified, extensible interface for generating embeddings using various backends (Ollama, `llama-cpp`, Mistral, Anthropic, etc.). The system must support both local and API-based providers, enable seamless switching between providers, and allow for future expansion without breaking changes.

Key objectives:
- Unified interface for all embedding providers.
- Support for synchronous and asynchronous operations.
- Configurable provider selection and fallback mechanisms.
- Performance optimizations for local model inference.
- Comprehensive error handling and retry logic.

## Hard Design Constraints

1. **Modular Architecture**: Each provider must be implemented as a standalone module with no direct dependencies on other providers. Shared functionality should be abstracted into common traits or utilities.
2. **Unified Interface**: All providers must implement the `EmbeddingProvider` trait, ensuring consistent behavior and error handling.
3. **Configuration-Driven**: Provider selection, model parameters, and API endpoints must be configurable via `config.toml` or environment variables. No hardcoded values.
4. **Error Handling**: All providers must propagate errors using the `EmbeddingError` enum, which should cover common failure modes (e.g., rate limits, model loading failures, network errors).
5. **Performance**: Local providers (e.g., `llama-cpp`) must support GPU acceleration and model caching to minimize latency.
6. **Testing**: Each provider must include unit tests for core functionality and integration tests for provider-specific edge cases.

## Core Traits and Types

### `EmbeddingProvider` Trait
```rust
pub trait EmbeddingProvider: Send + Sync {
    /// Generates embeddings for the given input text.
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError>;

    /// Returns the name of the provider (e.g., "ollama", "llama_cpp").
    fn provider_name(&self) -> &'static str;

    /// Returns the model name used by the provider (e.g., "llama3", "nomic-embed-text").
    fn model_name(&self) -> &str;
}
```

### `EmbeddingError` Enum
```rust
pub enum EmbeddingError {
    /// The provider is not available (e.g., API unreachable, model not loaded).
    ProviderUnavailable(String),
    /// The input text is invalid (e.g., empty, too long).
    InvalidInput(String),
    /// The provider returned an error (e.g., rate limit exceeded, model error).
    ProviderError(String),
    /// A network error occurred (e.g., timeout, connection refused).
    NetworkError(String),
    /// An internal error occurred (e.g., model loading failed).
    InternalError(String),
}
```

### `ProviderConfig` Struct
```rust
pub struct ProviderConfig {
    /// Whether the provider is enabled.
    pub enabled: bool,
    /// Base URL for API-based providers (e.g., "http://localhost:11434").
    pub base_url: Option<String>,
    /// Path to the model file for local providers (e.g., "/path/to/model.gguf").
    pub model_path: Option<String>,
    /// Model name (e.g., "llama3", "nomic-embed-text").
    pub model_name: String,
    /// Additional provider-specific configuration.
    pub extra: HashMap<String, String>,
}
```

## Provider Implementations

### Ollama Provider
- **Description**: API-based provider for generating embeddings using Ollama.
- **Configuration**:
  ```toml
  [embedding_providers.ollama]
  enabled = true
  base_url = "http://localhost:11434"
  model_name = "llama3"
  ```
- **Implementation Details**:
  - Uses HTTP POST requests to Ollama's `/api/embeddings` endpoint.
  - Supports streaming responses for large inputs.
  - Implements retry logic for transient errors (e.g., rate limits, network timeouts).
- **Error Handling**:
  - Maps Ollama API errors to `EmbeddingError::ProviderError`.
  - Handles network errors with `EmbeddingError::NetworkError`.

### `llama-cpp` Provider
- **Description**: Local provider for generating embeddings using `llama-cpp`.
- **Configuration**:
  ```toml
  [embedding_providers.llama_cpp]
  enabled = true
  model_path = "/path/to/model.gguf"
  model_name = "nomic-embed-text"
  ```
- **Implementation Details**:
  - Uses `llama-cpp-rs` for local model inference.
  - Runs on a dedicated embed worker thread that owns the model and reuses a single llama context for the process
    lifetime — no llama.cpp C work runs on async runtime threads, so a burst of embed requests cannot starve a host
    process's other async work (chat, servers).
  - Back-pressure: jobs are queued on a bounded channel (`queue_depth`, default 64); a full queue returns
    `EmbeddingError::QueueFull` immediately instead of growing without bound, and jobs that outlive `timeout`
    (default 30 s) surface as `EmbeddingError::Timeout`.
  - Panic isolation: a panic inside a job is caught, the context is rebuilt from the leaked model, and the worker
    keeps serving the next job — an embed crash is no longer a full-process outage.
  - Model loading happens at construction (fail fast on bad path/corrupt GGUF); the model is deliberately leaked at
    a stable address so the persistent context can hold `&'static LlamaModel`.
  - The KV cache is cleared before every job so sequential results cannot leak state between requests.
  - Batch sizing: non-causal (BERT-style) embedding models such as nomic-embed must process the whole input in one
    micro-batch. llama.cpp defaults `n_ubatch` to 512 and aborts the whole process (`GGML_ASSERT`) on longer input, so
    `n_batch` and `n_ubatch` are both set to `n_ctx` (default 2048).
  - Over-long input: tokens beyond `n_ctx` are truncated with a warning instead of failing (matches Ollama's default
    `truncate=true`).
- **Testing**:
  - Unit tests pin the `n_batch = n_ubatch = n_ctx` invariant without a model.
  - End-to-end regression tests (input over 512 tokens, input over `n_ctx`, short input, sequential-reuse parity,
    queue-full back-pressure, timeout, worker panic recovery, concurrent burst) are `#[ignore]`d and need a
    nomic-embed-text-v1.5 GGUF:
    `ERH_TEST_EMBEDDING_MODEL=/path/to/model.gguf cargo test --features embedding,native --lib embedding:: -- --ignored`.
    Without the batch or truncation fix they abort with SIGABRT.
- **Error Handling**:
  - Maps `llama-cpp` errors to `EmbeddingError::InternalError`.
  - Handles model loading failures with `EmbeddingError::ProviderUnavailable`.

### Mistral Provider
- **Description**: API-based provider for generating embeddings using Mistral's API.
- **Configuration**:
  ```toml
  [embedding_providers.mistral]
  enabled = true
  base_url = "https://api.mistral.ai"
  model_name = "mistral-embed"
  api_key = "your-api-key"  # Loaded from environment variables
  ```
- **Implementation Details**:
  - Uses HTTP POST requests to Mistral's embeddings endpoint.
  - Supports API key authentication.
  - Implements rate limiting and retry logic.
- **Error Handling**:
  - Maps Mistral API errors to `EmbeddingError::ProviderError`.
  - Handles authentication errors with `EmbeddingError::ProviderUnavailable`.

### Anthropic Provider
- **Description**: API-based provider for generating embeddings using Anthropic's API.
- **Configuration**:
  ```toml
  [embedding_providers.anthropic]
  enabled = true
  base_url = "https://api.anthropic.com"
  model_name = "claude-embed"
  api_key = "your-api-key"  # Loaded from environment variables
  ```
- **Implementation Details**:
  - Uses HTTP POST requests to Anthropic's embeddings endpoint.
  - Supports API key authentication.
  - Implements rate limiting and retry logic.
- **Error Handling**:
  - Maps Anthropic API errors to `EmbeddingError::ProviderError`.
  - Handles authentication errors with `EmbeddingError::ProviderUnavailable`.

## Unified Embedding Client

### `EmbeddingClient` Struct
```rust
pub struct EmbeddingClient {
    providers: Vec<Box<dyn EmbeddingProvider>>,
    fallback_strategy: FallbackStrategy,
}
```

### `FallbackStrategy` Enum
```rust
pub enum FallbackStrategy {
    /// Use the first available provider.
    FirstAvailable,
    /// Round-robin across available providers.
    RoundRobin,
    /// Use the provider with the lowest latency.
    LowestLatency,
}
```

### Key Methods
```rust
impl EmbeddingClient {
    /// Creates a new `EmbeddingClient` with the given providers and fallback strategy.
    pub fn new(providers: Vec<Box<dyn EmbeddingProvider>>, fallback_strategy: FallbackStrategy) -> Self;

    /// Generates embeddings using the configured fallback strategy.
    pub async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError>;

    /// Adds a provider to the client.
    pub fn add_provider(&mut self, provider: Box<dyn EmbeddingProvider>);

    /// Removes a provider from the client.
    pub fn remove_provider(&mut self, provider_name: &str);
}
```

## Configuration

### `config.toml` Example
```toml
[embedding_providers]
fallback_strategy = "first_available"  # Options: "first_available", "round_robin", "lowest_latency"

[embedding_providers.ollama]
enabled = true
base_url = "http://localhost:11434"
model_name = "llama3"

[embedding_providers.llama_cpp]
enabled = true
model_path = "/path/to/model.gguf"
model_name = "nomic-embed-text"

[embedding_providers.mistral]
enabled = true
base_url = "https://api.mistral.ai"
model_name = "mistral-embed"
api_key = "your-api-key"  # Loaded from environment variables

[embedding_providers.anthropic]
enabled = true
base_url = "https://api.anthropic.com"
model_name = "claude-embed"
api_key = "your-api-key"  # Loaded from environment variables
```

## Error Handling and Retry Logic

### Retry Policy
- **Max Retries**: 3 (configurable).
- **Backoff Strategy**: Exponential backoff with jitter.
- **Retryable Errors**: `EmbeddingError::NetworkError`, `EmbeddingError::ProviderError` (rate limits, transient errors).

### Example Retry Logic
```rust
pub async fn with_retry<F, Fut>(operation: F, max_retries: usize) -> Result<Vec<f32>, EmbeddingError>
where
    F: Fn() -> Fut,
    Fut: Future<Output = Result<Vec<f32>, EmbeddingError>>,
{
    let mut retries = 0;
    let mut last_error = None;

    while retries < max_retries {
        match operation().await {
            Ok(result) => return Ok(result),
            Err(e) => {
                last_error = Some(e);
                retries += 1;
                tokio::time::sleep(backoff(retries)).await;
            }
        }
    }

    Err(last_error.unwrap_or_else(|| EmbeddingError::InternalError("Max retries exceeded".to_string())))
}
```

## Testing

### Unit Tests
- **Provider-Specific Tests**: Test each provider's `generate_embeddings` method with valid and invalid inputs.
- **Error Handling**: Test error propagation and retry logic.
- **Configuration**: Test provider initialization with various configurations.

### Integration Tests
- **Provider Switching**: Test fallback strategies (e.g., round-robin, lowest latency).
- **Performance**: Benchmark embedding generation latency for local and API-based providers.
- **Concurrency**: Test concurrent embedding generation with multiple providers.

### Example Test
```rust
#[tokio::test]
async fn test_ollama_provider() {
    let config = ProviderConfig {
        enabled: true,
        base_url: Some("http://localhost:11434".to_string()),
        model_path: None,
        model_name: "llama3".to_string(),
        extra: HashMap::new(),
    };
    let provider = OllamaProvider::new(config).unwrap();
    let embeddings = provider.generate_embeddings("Hello, world!").await.unwrap();
    assert!(!embeddings.is_empty());
}
```


```
<!-- BEGIN embedding_providers (generated — do not edit by hand) -->
... rendered active rules for this context ...
<!-- END embedding_providers -->
```

## MVP Scope

### In Scope
- Implementation of `OllamaProvider` and `llama_cppProvider`.
- Unified `EmbeddingClient` with `FirstAvailable` fallback strategy.
- Basic error handling and retry logic.
- Configuration via `config.toml`.
- Unit and integration tests for core functionality.

### Out of Scope (Future Work)
- **Mistral and Anthropic Providers**: Planned for future implementation.
- **Advanced Fallback Strategies**: Round-robin and lowest-latency strategies.
- **Semantic Caching**: Cache embeddings to avoid redundant computations.
- **Dynamic Provider Switching**: Switch providers at runtime based on performance or availability.
- **GPU Acceleration**: Full support for CUDA and Metal in `llama-cpp`.
- **Model Quantization**: Support for quantized models to reduce memory usage.

## Open Decisions

1. **API Key Management**: Should API keys be stored in `config.toml` or loaded from environment variables? (Current decision: environment variables for security.)
2. **Model Caching**: Should models be cached in memory or reloaded for each request? (Current decision: cached for local providers.)
3. **Rate Limiting**: Should rate limiting be implemented at the provider level or the client level? (Current decision: provider level for API-based providers.)

## Definition of Done

- All providers implement the `EmbeddingProvider` trait.
- `EmbeddingClient` supports at least one fallback strategy (`FirstAvailable`).
- Configuration is fully supported via `config.toml` or environment variables.
- Error handling covers all common failure modes.
- Unit and integration tests pass for all implemented providers.
- Documentation includes usage examples and configuration guides.
- No hardcoded values for API endpoints, model paths, or API keys.
- The module is self-contained and can be extracted into a separate crate if needed.
