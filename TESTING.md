# ERH_LLM Testing Guide

This document provides instructions for testing the `erh_llm` project, including how to set up model files for testing the `llama-cpp` integration.

---

## Table of Contents

- [Prerequisites](#prerequisites)
- [Unit Tests](#unit-tests)
- [Integration Tests](#integration-tests)
- [HuggingFace Model Download Tests](#huggingface-model-download-tests)
- [Downloading Model Files](#downloading-model-files)
- [Running Tests](#running-tests)
- [Performance Benchmarking](#performance-benchmarking)
- [Memory Usage Testing](#memory-usage-testing)
- [Thread Safety Verification](#thread-safety-verification)

---

## Provider Harness (Native, Ollama, Mistral, Anthropic, OpenAI)

`tests/providers/` is a **live** regression harness: nothing is mocked, every test talks to the real backend. It runs one contract through `Query` (what Ullabella uses) for all five backends, the `LlmProvider` trait contract for Ollama/Mistral/Anthropic/OpenAI, typed-failure tests, and a coexistence test that guards against any backend being compiled out by another (all five must exist in one build and run in one process).

Run it with `scripts/test-providers.sh` (extra args go to `cargo test`, e.g. `scripts/test-providers.sh ollama`). The script sources `~/.config/erh/test-providers.env` (override with `ERH_TEST_ENV_FILE`):

```sh
ERH_TEST_OLLAMA_URL=http://100.97.45.94:11434
ERH_TEST_OLLAMA_MODEL=qwen3.5:4b
ERH_TEST_OLLAMA_EMBED_MODEL=nomic-embed-text   # optional
MISTRAL_API_KEY=...
ANTHROPIC_API_KEY=...
ERH_TEST_NATIVE_MODEL=/path/to/chat-model.gguf
ERH_TEST_NATIVE_TOOLS=1                         # if that model can call tools
ERH_TEST_MISTRAL_MODEL=mistral-small-latest     # optional
ERH_TEST_ANTHROPIC_MODEL=claude-haiku-4-5       # optional
ERH_TEST_OPENAI_URL=http://100.97.45.94:11434/v1   # any OpenAI-compatible /v1
ERH_TEST_OPENAI_MODEL=qwen3.5:4b
ERH_TEST_OPENAI_EMBED_MODEL=nomic-embed-text    # optional
OPENAI_API_KEY=...                              # optional, only if the server wants one
```

* A backend with no configuration is **skipped** (a `SKIPPED:` line is printed; use `-- --nocapture` to see it). Set `ERH_TEST_REQUIRE_ALL=1` (CI / pre-release) to make a missing backend **fail** instead.
* `ERH_TEST_OFFLINE=1` skips the two tests that need internet but no key (bad-key 401 checks).
* Tests are named `query_suite::<scenario>::<backend>`, `provider_suite::<backend>::<scenario>`, so `cargo test --test providers anthropic` runs one backend.
* The `provider_suite` tests send the provider's default options, except for OpenAI, where the model's temperature (0) is sent: at the default temperature a thinking model behind Ollama's `/v1` (qwen3.5:4b) sometimes returned empty `content` with the answer only in its reasoning.
* Assertions are deliberately lenient (answer *contains* a word, temperature 0) because real models are non-deterministic; a failure that reproduces is a real regression.
* The harness needs the opt-in `anthropic`, `mistral` and `openai` features, and `native` (on by default through `intel-arc`). `scripts/test-providers.sh` passes the opt-in ones and runs both binaries; a bare `cargo test`, or a build without `native`, skips them (`required-features`). Without a feature, the matching `LLM::Anthropic` / `LLM::MistralAI` / `LLM::OpenAi` returns a `ConfigError` saying so.

### Rate limits, retries and queues

Full description: [`features/Operation Queueing System.md`](features/Operation%20Queueing%20System.md). In short:

* **Every `Query` call goes through its own supplier's gate** (`erh_llm::gate`): bounded waiting room (`QueueFull`), wait timeout (`TimeoutError`), interactive-before-batch priority, a concurrency cap and an optional token-bucket rate limit. Gates share nothing. Defaults: Native one turn at a time; Ollama 2; Mistral, Anthropic and OpenAI 8; no rate limit anywhere (set `requests_per_minute` with `install_provider_gate` to match your plan).
* **Mistral, Anthropic and OpenAI retry throttling inside the provider** (`RetryPolicy`): 429/503/529, 3 retries, 1 s doubling to 30 s with jitter, honouring `Retry-After`. Auth errors are never retried. `with_retry(RetryPolicy::none())` disables it.
* `ERH_TEST_BURST=<n>` (e.g. `15`) enables `cloud_burst_is_absorbed_and_isolated`, which fires `n` concurrent requests at each cloud provider (real API calls) and checks they all succeed while Ollama is unaffected.

### No-interference tests (`tests/interference/`)

A second binary proves one supplier never affects another. Suppliers share process-global state (the native generation gate, the native model cache, the runtime), so it is a separate binary, installs a capacity-1 gate, and runs its tests serially. Backends that are not configured are skipped as above.

| Test | Needs | Proves |
|---|---|---|
| `saturated_native_gate_does_not_block_other_suppliers` | 1 non-native backend (+ native for the converse) | A fully saturated native gate never delays or fails Ollama/Mistral/Anthropic; native itself is gated; the gate recovers |
| `busy_native_does_not_delay_other_suppliers` | native + 1 other | Others answer while native is mid-generation; native recovers after a cancel |
| `failing_suppliers_do_not_affect_working_ones` | 1 backend | Unreachable Ollama, bad Mistral/Anthropic keys and a missing GGUF, all in flight with working suppliers, fail with their own typed error and break nothing |
| `context_and_history_do_not_leak_between_suppliers` | 2 backends | Concurrent per-supplier secrets/history never appear in another supplier's answer |
| `cancelling_one_query_does_not_affect_others` | 1 backend | `Query::cancel` on one query leaves every other query (same or other supplier) untouched |
| `saturating_one_providers_gate_affects_only_that_provider` | 2 backends | For each configured backend in turn: fill its gate completely; its own `Query` calls get `QueueFull` at once, every other backend keeps answering, and it recovers when drained |
| `interleaved_reuse_keeps_answers_correct` | 2 backends | Reused `Query` objects interleaved across suppliers keep answering correctly |

Run just this binary: `cargo test --features anthropic,mistral,openai --test interference -- --test-threads=1`.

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

## HuggingFace Model Download Tests

The library includes comprehensive tests for the HuggingFace model download functionality located in `src/native/mod.rs`. These tests verify:

### Authentication Tests

1. **No Token Test** (`test_download_model_no_token`):
   - Verifies that download fails with a clear error when no HuggingFace token is set
   - Tests all three supported environment variables: `HUGGINGFACE_TOKEN`, `HUGGINGFACE_HUB_TOKEN`, `HF_TOKEN`

2. **Token Recognition Tests**:
   - `test_download_model_with_huggingface_token`: Verifies `HUGGINGFACE_TOKEN` is recognized
   - `test_download_model_with_hf_hub_token`: Verifies `HUGGINGFACE_HUB_TOKEN` is recognized
   - `test_download_model_with_hf_token`: Verifies `HF_TOKEN` is recognized

### Error Handling Tests

3. **Invalid Model Test** (`test_download_model_invalid_model`):
   - Tests error handling with invalid authentication tokens
   - Verifies errors are returned as appropriate error types (`ConfigError` or `Unknown`)

4. **Directory Creation Test** (`test_download_model_creates_directory`):
   - Ensures the download process handles directory creation appropriately

### Running HuggingFace Download Tests

To run all HuggingFace download tests:

```sh
cargo test --package erh_llm download_model --features native -- --nocapture
```

To run a specific download test:

```sh
cargo test --package erh_llm test_download_model_no_token --features native -- --nocapture
```

To run the nomic-embed model download test (requires a valid HuggingFace token):

```sh
cargo test --package erh_llm test_download_nomic_embed_model --features native -- --nocapture
```

### Setting Up for Integration Tests

Some tests require a valid HuggingFace token to run properly. To enable full integration testing:

1. Create a HuggingFace account at [huggingface.co](https://huggingface.co)
2. Generate an access token from your account settings
3. Set one of the environment variables:
   ```sh
   export HUGGINGFACE_TOKEN="your_token_here"
   # OR
   export HUGGINGFACE_HUB_TOKEN="your_token_here"
   # OR
   export HF_TOKEN="your_token_here"
   ```

Tests that require a real token will be skipped if no token is available, ensuring tests can run in environments without authentication.

### Nomic-Embed Model Download Test

The `test_download_nomic_embed_model` test performs a complete integration test by:

1. **Downloading** the `nomic-ai/nomic-embed-text-v1.5-GGUF` model (Q4_K_M quantization)
2. **Verifying file existence** - Ensures the file was actually downloaded
3. **Checking file size** - Validates the file size is reasonable (70-90 MB for Q4_K_M)
4. **Validating GGUF format** - Reads and verifies the GGUF magic bytes (`GGUF`)
5. **Confirming filename** - Ensures the downloaded file has the correct name

This test is useful for:
- Verifying the HuggingFace download functionality works end-to-end
- Testing with a real, public model repository
- Validating GGUF file integrity after download
- Ensuring proper cleanup of downloaded files

**Note**: This test downloads approximately 80 MB and will be skipped if no HuggingFace token is available.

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