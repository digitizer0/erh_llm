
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

## Rust general design rules

These rules apply to all new Rust projects in this repo. For older projects where these rules have not yet been applied, they should not be retroactively enforced, but noted for the user.

The core rules (through "Don't use `unwrap` or `expect`") are adapted from the Google Style Guides; the remaining sections add complementary conventions.

### Follow public Rust style rules

Follow the official public Rust style rules to the extent they don't conflict with this style guide:

- [Rust Style Guide](https://doc.rust-lang.org/nightly/style-guide/)

  - Most code formatting conventions are enforced automatically by `rustfmt`.

- [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/)

  - Conventions for the design of public APIs (naming: `snake_case` functions/variables, `CamelCase` types, `SCREAMING_SNAKE_CASE` constants; getters take no `get_` prefix).

### Accept flexible references for immutable data

When functions accept borrowed, immutable data, use a reference type that affords the most flexibility. Pass references to the data itself instead of references to smart pointers, containers, or wrappers.

| Use          | Instead of   | Why                                             |
| ------------ | ------------ | ----------------------------------------------- |
| `&T`         | `&Box<T>`    | Borrow the data inside the box                  |
| `&[T]`       | `&Vec<T>`    | Accept any slice instead of specific containers |
| `&str`       | `&String`    | Accept a string slice instead of owned strings  |
| `Option<&T>` | `&Option<T>` | Borrow the data inside the `Option`             |

Exceptions:

- When expecting non-linear character data such as `Rope`/`Cord`.

For context, see the Clippy lints `borrowed_box` and `ptr_arg`.

**Rationale:** accepting reference types that don't mention specific smart pointers, containers, or wrappers makes functions more versatile and performant — callers can pass data held in a variety of ways without copying it first.

### Avoid `Rc` and `Arc`

Prefer unique ownership and borrowing over `Rc` and `Arc` for managing memory.

Exception:

- Use `Rc`/`Arc` when the alternative ownership and borrowing structure would be unreasonably complex to write, understand, or maintain. This is a judgment call to be discussed during code review.

**Rationale:** generally, Rust allows representing object graphs without shared-ownership smart pointers. These pointers add runtime overhead and their own unique complexity, and engineers coming from other languages tend to reach for them too quickly. Related: add `Arc`/`Mutex` only when the compiler can't prove single ownership.

### Prefer borrows over deep copies

Use `.clone()` only when you genuinely need a deep copy of an object.

- Avoid `.clone()` as a substitute for borrowing — design code that works naturally with Rust's ownership and borrowing rules. If the borrowing relationships become excessively complex, `.clone()` can be a pragmatic choice.
- Consider the performance needs of the code when choosing between cloning and borrowing.
- Only take owned values (`String`, `Vec<T>`) in arguments when the callee needs to keep them.

**Note:** this does not apply to cloning `Rc`/`Arc` pointers — cloning a reference-counted pointer does not create a deep copy and is an expected way to use them.

**Rationale:** deep copies can be expensive due to memory allocation and data copying.

### Don't use glob imports

Don't use glob imports, except in these situations where you may optionally do so at your own discretion:

- `use super::*` for inline modules
- `use enum::*` in method bodies of enums, and in functions primarily dealing with that enum
- `pub use submodule::*` for non-leaf modules

If using third-party crates that encourage a prelude, it is up to the reviewer's discretion to allow it. This also means **defining preludes should be avoided**.

### Prefer pattern matching over check-then-unwrap

Avoid potentially panicking operations when the input data guarantees they cannot panic. Instead of `Option::unwrap` on a value known to be valid, use pattern matching to prove correctness to the compiler:

```rust
// Good: the match arm proves to the compiler that `x` is `Some`.
if let Some(value) = option {
    use_value(value);
}

// Bad: correctness of `unwrap` relies on a runtime check.
if option.is_some() {
    use_value(option.unwrap());
}
```

### Don't use `unwrap` or `expect`

`unwrap` and `expect` turn an invalid value into a panic that aborts the whole process. Don't use them on values that come from files, user input, or any fallible operation — handle the `None`/`Err` case instead:

- **Handle it**: `match`, `if let`, `let ... else` — the code states what a missing value means.
- **Propagate it**: `ok_or`/`ok_or_else` to turn an `Option` into a `Result`, then `?` so the caller decides how to report it.
- **Substitute it**: `unwrap_or`, `unwrap_or_else`, `unwrap_or_default` when a default is genuinely acceptable.

`expect` is not a gentler `unwrap`: the message names the invariant for the developer, but the process still dies before the user sees anything.

Exceptions:

- Tests and examples, where a panic *is* the failure.

Related error-handling rules:

- Use `Result<T, E>` for recoverable errors; `panic!` only for programmer errors (invariant violations, unreachable states).
- Define a crate-level error enum (e.g. `thiserror`) with one variant per failure mode; use `#[from]` for conversions. Don't use `Box<dyn Error>` as your public error type except at application boundaries.
- Propagate with `?`, don't `match` just to re-wrap. Add context with `.context(...)` (anyhow) at the layer that knows what the operation *meant*.
- Errors should be actionable: include the offending value, path, or ID in the message (without leaking secrets).

### Avoid global constants and statics

Don't introduce `static` or module-level `const` items as a way to share configuration, state, or lookup tables across the codebase. Prefer passing values explicitly:

- **Pass config as a parameter** — a `Config` struct threaded through constructors (`&Config`) or a context object. This keeps functions pure, testable, and lets different callers use different values.
- **Build lookup tables at startup** and store them in a struct (e.g. `HashMap`) that is passed down or held in an `Arc` only where shared ownership is genuinely needed (see "Avoid `Rc` and `Arc`").
- **`const` is fine for true compile-time constants** — unit conversions, fixed sizes, enum discriminant-like values, short literal strings used in one place. The problem is *global mutable-looking shared state and hidden dependencies*, not the `const` keyword itself.
- **`static` (especially `static mut` or `LazyLock`/`OnceLock` globals) hides dependencies**: functions that read them can't be unit-tested in isolation, and behavior changes depending on call order. `unsafe` is required for `static mut` — a red flag by itself.
- **Exceptions**: genuinely universal constants (e.g. `const MAX_RETRIES: u32 = 3;` used by one module), process-wide singletons at the application entry point (a logger, a global allocator), and FFI-required statics. Discuss in review, same as `Rc`/`Arc`.

**Rationale:** explicit parameters make data flow visible, enable testing with different inputs, and avoid surprising hidden coupling. Globals make code harder to reason about, test, and reuse.

### API design extras

- **Constructors**: `new()` for the default constructor, `try_from`/`From` for alternatives. `impl Default` rather than a do-nothing `new()`.
- **Consume builders, borrow accessors**: builder methods take `mut self` and return `Self`; accessors return `&T` (C-CONSUME / C-BORROW).
- **Return iterators, not collections**: `impl Iterator<Item = T>` so callers decide to collect, take, or process lazily.
- **Prefer `impl Trait`** in argument position for flexibility, in return position for hiding concrete types. Don't expose concrete internal types in public signatures.
- **Make invalid states unrepresentable**: enums instead of flag booleans, newtypes for domain values (`struct UserId(u64)`), private fields with constructors/getters instead of public fields that can be set inconsistently. Validate at construction (`try_from`, fallible constructors).
- **`#[non_exhaustive]`** on public enums/structs in libraries so adding variants later isn't a breaking change.

### Types, modules, and crate layout

- **Newtypes over raw primitives** for anything with units, IDs, or semantics (`Port(u16)`, `Bytes(u64)`, `UserId`).
- **One concept per module; keep modules small** — split by responsibility, not by size alone. Re-export important types at the crate root so users don't need deep paths.
- **Workspace for multi-crate projects**: one root `Cargo.toml` workspace, one crate per library/binary under `crates/` (or `src/bin/` for small binaries). Shared config (lints, profile, deps) in `[workspace.*]`, inherited with `lints.workspace = true`.
- **Libraries expose a small public API**: keep `main.rs`/`lib.rs` thin; binaries are thin wrappers over the library so logic is testable.
- **Pin versions deliberately**: commit `Cargo.lock` for applications, not for libraries. Prefer minimal, well-maintained dependencies; check `cargo tree -d` for duplicates and run `cargo audit`/`cargo deny` in CI.
- **Features for optional functionality**: default features should be the common case; heavy deps (TLS, GUI, DB drivers) go behind non-default features.

### Performance, testing, and docs

- **Measure first**: `cargo bench` (Criterion) / benches and `cargo flamegraph` before optimizing — don't guess.
- **Avoid allocations in hot paths**: reuse buffers (`&mut Vec<u8>`, `BytesMut`), `SmallVec`/`ArrayVec` for small inline data, `&str`/`&[u8]` over `String`/`Vec<u8>` in signatures, `Cow<'_, str>` when you sometimes allocate.
- **Async**: prefer `tokio` in this workspace; `spawn_blocking` for blocking work; never block the async runtime. `async fn` in traits (Rust 1.75+) or `async-trait` when dyn compatibility is needed. In myoffice, enable the `tokio` feature on both `iced` and `zbus` so they share one runtime; Camel runs on its own GLib worker thread, never on the async runtime.
- **Tests**: unit tests in `#[cfg(test)] mod tests`, integration tests in `tests/`, doc tests on public APIs (they run under `cargo test`). Property tests with `proptest` for parsers/serializers; `cargo fuzz` for untrusted input.
- **Quality gates in CI**: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` — all must pass before merge. Enable `pedantic`/`nursery` clippy groups selectively, not wholesale.
- **Docs**: `///` on all public items with a runnable example; `#![warn(missing_docs)]` on libraries; module-level `//!` docs. Comments explain the *why* (invariants, workarounds, performance reasons), not the what. Remove commented-out code — git has it.

### Unsafe / FFI specifics

- **`unsafe` is a last resort**: every `unsafe` block needs a `// SAFETY:` comment explaining why the invariants hold. Encapsulate it behind a safe API so callers never see it.
- **Don't fight the borrow checker** — restructure data (split borrows, extract helpers, return owned data) rather than sprinkling `RefCell` or unsafe.
- FFI rules: `extern "C"` blocks, `#[repr(C)]` structs, no panics across the FFI boundary (`std::panic::catch_unwind` at the boundary), raw pointers only at the edge.
