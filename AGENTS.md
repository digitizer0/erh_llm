
# ERH_LLM Agent Guide

## Project Overview

`erh_llm` is a Rust-based library and toolkit designed to facilitate the development of intelligent, LLM-powered applications. The system provides a modular and extensible foundation for retrieval-augmented generation (RAG), prompt engineering, document management, and memory backends. Key components include:

1. **Embedding Generation**:
   - Unified interface for generating embeddings using various backends (Ollama, `llama-cpp`, with planned support for Mistral, Anthropic, and others).
   - Support for both local and API-based providers.
   - Ongoing work to expand provider support and optimize performance.

2. **Prompt Engineering**:
   - Utilities for crafting, managing, and optimizing prompts for LLM interactions.
   - Support for dynamic prompt templates and context injection.

3. **Document Management**:
   - Tools for handling documents, context, and metadata in RAG workflows.
   - Planned enhancements for document chunking, embedding, and retrieval.

4. **Memory Backends**:
   - Pluggable storage for chat history, supporting in-memory, MySQL, and SQLite backends.
   - Future work to expand backend support and improve performance.

5. **Admission, Rate Limiting and Queues**:
   - One admission gate per supplier (`erh_llm::gate`): bounded waiting room, priority, concurrency cap and optional token-bucket rate limit. Suppliers never share a limiter; only Native is limited to one turn at a time.
   - Cloud suppliers retry throttled responses themselves (`RetryPolicy`).
   - `queue` module (`QueueManager`, `RateLimitedQueue`, `NativeQueue`) for operation-based callers. See `features/Operation Queueing System.md`.

6. **Infrastructure**:
   - Reproducible development environments using Nix flake and direnv.
   - Ongoing improvements to CI/CD pipelines and testing frameworks.

7. **Testing and Validation**:
   - Comprehensive unit and integration tests for all components.
   - Planned performance benchmarks and edge case testing.

## Key Implementation Areas

### Embedding Providers
- **Current State**:
  - Implemented providers: Ollama, `llama-cpp`.
  - Unified interface for generating embeddings with consistent error handling.
  - Support for synchronous and asynchronous operations.

- **Ongoing Work**:
  - Integration with Mistral and Anthropic APIs.
  - Performance optimizations for local model inference.
  - Expanded test coverage with mocked and real API responses.

- **Future Directions**:
  - Load balancing across multiple providers.
  - Automatic fallback for failed requests.
  - Provider-specific configuration guides.

### Local Model Integration
- **Current State**:
  - `llama-cpp` integration for local model inference.
  - Support for various model sizes and quantization levels.

- **Ongoing Work**:
  - GPU acceleration support.
  - Performance benchmarks for different model configurations.
  - Memory management optimizations.

- **Future Directions**:
  - Support for additional local backends (e.g., ONNX, TensorRT).
  - Model caching and reuse for improved performance.

### Admission, Rate Limiting and Queues
- **Current State**:
  - Per-supplier gates used by every `Query` call (`erh_llm::gate`), with defaults per supplier and `install_provider_gate` for custom limits.
  - Token-bucket rate limiting and concurrency caps; interactive-before-batch priority; bounded waiting rooms (`QueueFull`) and wait timeouts.
  - Retry with backoff for Mistral and Anthropic (`erh_llm::retry`).
  - `queue` module: one `RateLimitedQueue` per non-native supplier plus `NativeQueue`, routed by `QueryRouter`.

- **Ongoing Work**:
  - Routing more callers through the gates (embeddings are not admitted yet).

- **Future Directions**:
  - Limits shared across processes using one API key.
  - Adapting rate limits to the provider's reported headroom.

### Infrastructure
- **Current State**:
  - Reproducible development environments using Nix flake and direnv.
  - Basic CI/CD pipelines for testing.

- **Ongoing Work**:
  - Expanded CI/CD pipelines for performance benchmarking and deployment.
  - Documentation for setup and configuration.

- **Future Directions**:
  - Containerization for easier deployment.
  - Integration with cloud-based development environments.

### Testing and Validation
- **Current State**:
  - Unit tests for public interfaces.
  - Integration tests for provider interactions.

- **Ongoing Work**:
  - Performance benchmarks for embedding generation and local model inference.
  - Edge case testing for error conditions and rate limits.

- **Future Directions**:
  - Automated test coverage reporting.
  - Integration with CI/CD pipelines for continuous validation.

### Documentation
- **Current State**:
  - Documentation are not part of regular coding, ONLY funktion level documentation are created during regular coding.
  - Function-level docstrings for public interfaces.
  - Basic usage examples in the `examples/` directory.
  - Feature specifications in the [`features/`](./features) directory, covering:
    - Embedding providers (Ollama, `llama-cpp`, Mistral, Anthropic)
    - Operation queueing system (priority-based queueing, rate limiting)
    - Memory backends (in-memory, SQLite, MySQL)

- **Ongoing Work**:
  - Provider-specific configuration guides.
  - Model download and setup instructions.
  - Expanded usage examples for RAG and conversational AI workflows.
  - Feature documentation updates in the [`features/`](./features) directory.

- **Future Directions**:
  - Comprehensive API documentation.
  - Tutorials for common use cases (e.g., chatbots, document retrieval).

## Development Guidelines

### Code Organization
- Group related functionality (e.g., providers, utilities, backends).
- Maintain clear separation between components (e.g., embeddings, prompts, memory).
- Follow Rust naming conventions and best practices.

### Configuration
- Add configurable options to appropriate files (e.g., `config.toml`).
- Provide sensible defaults for all configuration options.
- Document all configuration options in the example file.

### Documentation
- Add function-level docstrings with parameters and return values.
- Update `README.md` with major features and usage examples.
- Maintain feature specifications in the [`features/`](file:///home/rikard/git/erh_llm/features) directory.
- No additional documentation is required beyond function-level docstrings.

### Performance
- Consider performance implications of new features (e.g., streaming, RAG, queueing).
- Implement proper queueing for resource-intensive operations (e.g., embedding generation, model inference).
- Include benchmarking for critical paths (e.g., embedding generation, queue performance).

### Security
- Handle sensitive data appropriately (e.g., API keys, session tokens).
- Implement proper error handling and input validation.
- Follow the principle of least privilege for all components.

## Future Directions

### Unified Embedding Client
- Abstract interactions with multiple embedding providers.
- Enable seamless switching and load balancing across providers.
- Support for automatic fallback and retry mechanisms.

### Advanced Queueing System
- Priority-based queueing for LLM queries, embeddings, and tool calls.
- Support for rate limiting, resource constraints, and load balancing.
- Integration with metrics collection for monitoring and optimization.

### Expanded Provider Support
- Integration with additional API-based providers (e.g., Mistral, Anthropic).
- Support for new local backends (e.g., ONNX, TensorRT).
- Performance benchmarks and optimizations for all providers.

### Enhanced Testing
- Performance benchmarks for embedding generation and model inference.
- Edge case testing for error conditions and rate limits.
- Automated test coverage reporting and CI/CD integration.

### Improved Documentation
- Comprehensive guides for configuration, usage, and deployment.
- Tutorials for common use cases (e.g., chatbots, document retrieval).
- API documentation for all public interfaces.
