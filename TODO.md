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

### Future Improvements
- [ ] **Add native HuggingFace model download support**
  Implement automatic model downloading from HuggingFace Hub for native implementation:
  - [ ] Add configuration for HuggingFace model repository and authentication
  - [ ] Implement model download and caching system
  - [ ] Add checksum verification for downloaded models
  - [ ] Implement error handling for network failures and invalid model IDs
  - [ ] Add support for private repository authentication
  - [ ] Implement cache management and cleanup
  - [ ] Add download progress reporting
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
