# erh_llm

`erh_llm` is a Rust-based library and toolkit for building LLM-powered applications with a focus on retrieval-augmented generation (RAG) and conversational AI. The project provides modular components for embedding generation, prompt engineering, document management, and memory backends, enabling developers to create scalable and extensible LLM workflows.

## Features

### Current Capabilities
- **Embedding Generation**: Unified interface for generating embeddings using Ollama and `llama-cpp` backends.
- **Prompt Engineering**: Utilities for crafting and managing prompts for LLM interactions.
- **Document Management**: Tools for handling documents and context in RAG workflows.
- **Memory Backends**: Pluggable storage for chat history (in-memory, MySQL, SQLite).
- **Infrastructure**: Reproducible development environments using Nix flake and direnv.
- **Testing Framework**: Comprehensive unit and integration tests for all components.
- **Multi-Provider Chat**: Native (llama.cpp), Ollama, Mistral, Anthropic and OpenAI-compatible servers are all available in the same build and process (no feature excludes another).
- **Live Provider Harness**: `scripts/test-providers.sh` runs one contract against all five real backends (see `TESTING.md`).
- **Per-Provider Admission and Rate Limiting**: every `Query` call passes through its own supplier's gate (bounded waiting room, interactive-before-batch priority, concurrency cap, optional token-bucket rate limit), so a backlog on one supplier never delays another. Native is the only supplier with a one-at-a-time limit (one local model). See [`features/Operation Queueing System.md`](./features/Operation%20Queueing%20System.md).
- **Retry on Throttling**: Mistral, Anthropic and OpenAI retry 429/503/529 with exponential backoff, jitter and `Retry-After` (`RetryPolicy`).
- **Same Behaviour on Every Supplier**: system prompt first, tools, streaming and history replay work the same through `Query` for Native, Ollama, Mistral, Anthropic and OpenAI.
- **OpenAI-Compatible Servers**: `LLM::OpenAi(base_url, api_key, model)` (feature `openai`) talks to any server with an OpenAI `/v1` API (llama.cpp `llama-server`, vLLM, Ollama's `/v1`, the OpenAI API). The key is optional. Reasoning (`reasoning_content` / `reasoning`) is streamed as `__THINK__:` chunks, as for Ollama and Native.

### Planned Enhancements
Feature specifications are maintained in the [`features/`](./features) directory, covering:
- **Embedding Providers**: Unified interface for Ollama, `llama-cpp`, Mistral, and Anthropic.
- **Memory Backends**: Pluggable storage for chat history (in-memory, SQLite, MySQL).
- **Enhanced Testing**: Performance benchmarks, edge case testing, and tool-call validation.
- **Improved Documentation**: Provider-specific configuration guides and usage examples.

## Roadmap

### Short-Term Goals
- Implement feature specifications from the [`features/`](./features) directory:
  - Mistral and Anthropic embedding providers.
  - Unified embedding client for seamless provider switching.
- Add comprehensive testing for all embedding providers.
- Expand documentation with usage examples and configuration guides.

### Long-Term Goals
- Implement feature specifications from the [`features/`](./features) directory:
  - Memory backends for scalable chat history storage.
- Add GPU acceleration support for local model inference.
- Create a training dataset exporter for generating labeled interaction datasets.

## Getting Started

### Prerequisites
- Rust (latest stable version)
- Nix (optional, for reproducible environments)
- direnv (optional, for environment management)

### Installation
1. Clone the repository:
   ```sh
   git clone https://github.com/yourusername/erh_llm.git
   cd erh_llm
   ```

2. Build the project:
   ```sh
   cargo build --release
   ```

3. (Optional) Set up the development environment using Nix:
   ```sh
   nix develop
   ```

### Configuration
Configure the library using environment variables or a configuration file. Example:
```toml
[embedding_providers.ollama]
enabled = true
base_url = "http://localhost:11434"

[embedding_providers.llama_cpp]
enabled = true
model_path = "/path/to/model.gguf"
```

### Usage
Here’s a basic example of generating embeddings using the Ollama provider:
```rust
use erh_llm::embedding::providers::ollama::OllamaProvider;
use erh_llm::embedding::EmbeddingProvider;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let provider = OllamaProvider::new("http://localhost:11434", "llama3");
    let embeddings = provider.generate_embeddings("Hello, world!").await?;
    println!("Embeddings: {:?}", embeddings);
    Ok(())
}
```

For more examples, see the `examples/` directory in the repository.

## Contributing
Contributions are welcome! Please open an issue or submit a pull request for any bugs, features, or improvements.

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.
```

Now, let's update the `AGENTS.md` file to reflect the ongoing and planned tasks.
