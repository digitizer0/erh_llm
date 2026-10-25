#!/bin/sh
# Runs the live provider harness (tests/providers) against Native, Ollama,
# Mistral and Anthropic. Nothing is mocked.
#
# Configuration is read from ~/.config/erh/test-providers.env (override with
# ERH_TEST_ENV_FILE). Example contents:
#
#   ERH_TEST_OLLAMA_URL=http://100.97.45.94:11434
#   ERH_TEST_OLLAMA_MODEL=qwen3.5:4b
#   MISTRAL_API_KEY=...
#   ANTHROPIC_API_KEY=...
#   ERH_TEST_NATIVE_MODEL=/path/to/model.gguf
#   ERH_TEST_REQUIRE_ALL=1        # fail instead of skip when a backend is missing
#
# Extra arguments are passed to `cargo test`, e.g.
#   scripts/test-providers.sh ollama            # only tests matching "ollama"
#   scripts/test-providers.sh -- --nocapture
set -eu

cd "$(dirname "$0")/.."

env_file="${ERH_TEST_ENV_FILE:-$HOME/.config/erh/test-providers.env}"
if [ -f "$env_file" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$env_file"
    set +a
else
    echo "note: $env_file not found; unconfigured backends will be skipped" >&2
fi

# A leftover VK_ICD_FILENAMES pointing at lavapipe (software Vulkan) silently
# runs the native model on the CPU at ~1.5 tok/s instead of the GPU at ~37.
unset VK_ICD_FILENAMES

# `anthropic` and `mistral` are opt-in features but the harness covers all four suppliers.
# One thread per test keeps the shared GPU/native model and rate limits sane.
# `providers` checks each supplier; `interference` checks they do not affect
# each other.
cargo test --features anthropic,mistral --test providers "$@" -- --test-threads=1
exec cargo test --features anthropic,mistral --test interference "$@" -- --test-threads=1
