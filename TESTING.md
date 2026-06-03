# ERH_LLM Testing Guide

This document provides instructions for testing the `erh_llm` project, including how to set up model files for testing the `llama-cpp` integration.

---

## Table of Contents

- [Prerequisites](#prerequisites)
- [Unit Tests](#unit-tests)
- [Integration Tests](#integration-tests)
- [Downloading Model Files](#downloading-model-files)
- [Running Tests](#running-tests)
- [Performance Benchmarking](#performance-benchmarking)
- [Memory Usage Testing](#memory-usage-testing)
- [Thread Safety Verification](#thread-safety-verification)

---

## Prerequisites

1. **Rust Toolchain**: Ensure you have the latest stable Rust toolchain installed.
   ```sh
   rustup update stable
   ```

2. **Nix Flake (Optional)**: If you're using Nix, you can enter the development shell with:
   ```sh
   nix develop
   ```

3. **Model Files**: For testing the `llama-cpp` integration, you'll need a model file in the `GGUF` format. See [Downloading Model Files](#downloading-model-files) for instructions.

---

## Unit Tests

Unit tests are located in the `src/` directory and cover individual functions and methods. To run the unit tests:

```sh
cargo test --lib
```

### Skipped Tests

Some tests require a model file to run. If the model file is not found, the tests will be skipped with instructions for downloading the model.

---

## Integration Tests

Integration tests are located in the `tests/` directory and cover the interaction between components. To run the integration tests:

```sh
cargo test --test '*'
```

### Testing with a Real Model File

To test the `LlamaCppEmbeddingProvider` with a real model file:

1. Download a model file (see [Downloading Model Files](#downloading-model-files)).
2. Place the model file in the project root directory.
3. Run the tests:
   ```sh
   cargo test --features native
   ```

---

## Downloading Model Files

To test the `llama-cpp` integration, you'll need a model file in the `GGUF` format. Here are the steps to download a model file:

### Option 1: Download from HuggingFace Hub

1. Visit the HuggingFace Hub and search for a model in the `GGUF` format. For example:
   - [Llama-2-7B-GGUF](https://huggingface.co/TheBloke/Llama-2-7B-GGUF)
   - [Mistral-7B-GGUF](https://huggingface.co/TheBloke/Mistral-7B-v0.1-GGUF)

2. Download a quantized model (e.g., `Q4_0` for 4-bit quantization):
   ```sh
   wget https://huggingface.co/TheBloke/Llama-2-7B-GGUF/resolve/main/llama-2-7b.Q4_0.gguf
   ```

3. Place the model file in the project root directory and rename it to `ggml-model-q4_0.gguf`:
   ```sh
   mv llama-2-7b.Q4_0.gguf ggml-model-q4_0.gguf
   ```

### Option 2: Use a Smaller Model

For faster testing, you can use a smaller model (e.g., 1.1B parameters):

1. Download a smaller model:
   ```sh
   wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v0.3-GGUF/resolve/main/tinyllama-1.1b-chat-v0.3.Q4_0.gguf
   ```

2. Place the model file in the project root directory and rename it to `ggml-model-q4_0.gguf`:
   ```sh
   mv tinyllama-1.1b-chat-v0.3.Q4_0.gguf ggml-model-q4_0.gguf
   ```

---

## Running Tests

### Run All Tests

```sh
cargo test --all-features
```

### Run Tests with Native Features

```sh
cargo test --features native
```

### Run a Specific Test

```sh
cargo test test_llama_cpp_embedding_provider --features native -- --nocapture
```

---

## Performance Benchmarking

To benchmark the performance of embedding generation:

1. Run the benchmark tests:
   ```sh
   cargo bench
   ```

2. Compare performance across different model sizes and quantization levels.

---

## Memory Usage Testing

To monitor memory usage during embedding generation:

1. Use tools like `valgrind` or `heaptrack`:
   ```sh
   valgrind --tool=massif cargo test --features native
   ```

2. Analyze the output to identify memory leaks or excessive memory usage.

---

## Thread Safety Verification

To verify thread safety:

1. Run the tests in a multi-threaded environment:
   ```sh
   cargo test --features native -- --test-threads=4
   ```

2. Verify that no race conditions or crashes occur.

---

## Troubleshooting

### Model Loading Errors

If you encounter errors while loading the model:
- Ensure the model file is not corrupt.
- Verify that the model file is compatible with the `llama-cpp` integration.
- Check that the model file path is correct in the test configuration.

### Tokenization Errors

If tokenization fails:
- Ensure the input text is valid UTF-8.
- Verify that the model supports the input language.

### Embedding Generation Errors

If embedding generation fails:
- Ensure the model is loaded correctly.
- Verify that the input text is not empty.
- Check that the context window size (`n_ctx`) is large enough for the input.