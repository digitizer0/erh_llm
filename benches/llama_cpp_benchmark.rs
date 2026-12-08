//! Benchmarking script for LlamaCppEmbeddingProvider in ERH_LLM.
//!
//! This script measures the performance of embedding generation using the
//! LlamaCppEmbeddingProvider with different model configurations. It includes
//! benchmarks for:
//! - Different model sizes
//! - Various quantization levels
//! - Context window sizes
//!
//! Usage:
//! ```sh
//! cargo bench --bench llama_cpp_benchmark --features "native"
//! ```

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use erh_llm::embedding::{
    EmbeddingClient, LlamaCppConfig, LlamaCppEmbeddingProvider,
};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::runtime::Runtime;

/// Helper function to check if a model file exists and is accessible.
fn model_file_exists(model_path: &str) -> bool {
    std::path::Path::new(model_path).exists()
}

/// Benchmark the LlamaCppEmbeddingProvider with a small model.
fn benchmark_llama_cpp_embedding_provider_small(c: &mut Criterion) {
    let rt = Runtime::new().expect("Failed to create Tokio runtime");

    // Use a default model path for testing
    let model_path = "ggml-model-q4_0.gguf";

    if !model_file_exists(model_path) {
        eprintln!(
            "Skipping benchmark: Model file not found at {}. \
            To run this benchmark, download a model file (e.g., from HuggingFace) and place it at {}.",
            model_path, model_path
        );
        return;
    }

    let config = LlamaCppConfig {
        n_threads: 4,
        n_ctx: 512,
        embedding: true,
        ..LlamaCppConfig::new(PathBuf::from(model_path))
    };

    let provider = Arc::new(
        LlamaCppEmbeddingProvider::new(config)
            .expect("Failed to initialize LlamaCppEmbeddingProvider"),
    );
    let client = EmbeddingClient::new(provider);

    c.bench_function("LlamaCppEmbeddingProvider (Small Model)", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = black_box(
                client
                    .generate_embeddings("This is a test input for benchmarking.")
                    .await,
            );
        })
    });
}

/// Benchmark the LlamaCppEmbeddingProvider with a large model.
#[cfg(feature = "native")]
fn benchmark_llama_cpp_embedding_provider_large(c: &mut Criterion) {
    let rt = Runtime::new().expect("Failed to create Tokio runtime");

    // Use a default model path for testing
    let model_path = "ggml-model-large-q4_0.gguf";

    if !model_file_exists(model_path) {
        eprintln!(
            "Skipping benchmark: Model file not found at {}. \
            To run this benchmark, download a large model file (e.g., from HuggingFace) and place it at {}.",
            model_path, model_path
        );
        return;
    }

    let config = LlamaCppConfig {
        n_threads: 8,
        n_ctx: 2048,
        embedding: true,
        ..LlamaCppConfig::new(PathBuf::from(model_path))
    };

    let provider = Arc::new(
        LlamaCppEmbeddingProvider::new(config)
            .expect("Failed to initialize LlamaCppEmbeddingProvider"),
    );
    let client = EmbeddingClient::new(provider);

    c.bench_function("LlamaCppEmbeddingProvider (Large Model)", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = black_box(
                client
                    .generate_embeddings("This is a test input for benchmarking.")
                    .await,
            );
        })
    });
}

/// Benchmark the LlamaCppEmbeddingProvider with different quantization levels.
#[cfg(feature = "native")]
fn benchmark_llama_cpp_embedding_provider_quantization(c: &mut Criterion) {
    let rt = Runtime::new().expect("Failed to create Tokio runtime");

    // Test with Q4_0 quantization
    let model_path_q4 = "ggml-model-q4_0.gguf";
    if model_file_exists(model_path_q4) {
        let config = LlamaCppConfig {
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
            ..LlamaCppConfig::new(PathBuf::from(model_path_q4))
        };

        let provider = Arc::new(
            LlamaCppEmbeddingProvider::new(config)
                .expect("Failed to initialize LlamaCppEmbeddingProvider"),
        );
        let client = EmbeddingClient::new(provider);

        c.bench_function("LlamaCppEmbeddingProvider (Q4_0)", |b| {
            b.to_async(&rt).iter(|| async {
                let _ = black_box(
                    client
                        .generate_embeddings("This is a test input for benchmarking.")
                        .await,
                );
            })
        });
    }

    // Test with Q5_1 quantization
    let model_path_q5 = "ggml-model-q5_1.gguf";
    if model_file_exists(model_path_q5) {
        let config = LlamaCppConfig {
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
            ..LlamaCppConfig::new(PathBuf::from(model_path_q5))
        };

        let provider = Arc::new(
            LlamaCppEmbeddingProvider::new(config)
                .expect("Failed to initialize LlamaCppEmbeddingProvider"),
        );
        let client = EmbeddingClient::new(provider);

        c.bench_function("LlamaCppEmbeddingProvider (Q5_1)", |b| {
            b.to_async(&rt).iter(|| async {
                let _ = black_box(
                    client
                        .generate_embeddings("This is a test input for benchmarking.")
                        .await,
                );
            })
        });
    }

    // Test with Q8_0 quantization
    let model_path_q8 = "ggml-model-q8_0.gguf";
    if model_file_exists(model_path_q8) {
        let config = LlamaCppConfig {
            n_threads: 4,
            n_ctx: 512,
            embedding: true,
            ..LlamaCppConfig::new(PathBuf::from(model_path_q8))
        };

        let provider = Arc::new(
            LlamaCppEmbeddingProvider::new(config)
                .expect("Failed to initialize LlamaCppEmbeddingProvider"),
        );
        let client = EmbeddingClient::new(provider);

        c.bench_function("LlamaCppEmbeddingProvider (Q8_0)", |b| {
            b.to_async(&rt).iter(|| async {
                let _ = black_box(
                    client
                        .generate_embeddings("This is a test input for benchmarking.")
                        .await,
                );
            })
        });
    }
}

/// Benchmark the LlamaCppEmbeddingProvider with different context window sizes.
#[cfg(feature = "native")]
fn benchmark_llama_cpp_embedding_provider_context_window(c: &mut Criterion) {
    let rt = Runtime::new().expect("Failed to create Tokio runtime");

    let model_path = "ggml-model-q4_0.gguf";

    if !model_file_exists(model_path) {
        eprintln!(
            "Skipping benchmark: Model file not found at {}. \
            To run this benchmark, download a model file (e.g., from HuggingFace) and place it at {}.",
            model_path, model_path
        );
        return;
    }

    // Test with small context window
    let config_small_ctx = LlamaCppConfig {
        n_threads: 4,
        n_ctx: 256,
        embedding: true,
        ..LlamaCppConfig::new(PathBuf::from(model_path))
    };

    let provider_small_ctx = Arc::new(
        LlamaCppEmbeddingProvider::new(config_small_ctx)
            .expect("Failed to initialize LlamaCppEmbeddingProvider"),
    );
    let client_small_ctx = EmbeddingClient::new(provider_small_ctx);

    c.bench_function("LlamaCppEmbeddingProvider (Context Window: 256)", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = black_box(
                client_small_ctx
                    .generate_embeddings("This is a test input for benchmarking.")
                    .await,
            );
        })
    });

    // Test with medium context window
    let config_medium_ctx = LlamaCppConfig {
        n_threads: 4,
        n_ctx: 1024,
        embedding: true,
        ..LlamaCppConfig::new(PathBuf::from(model_path))
    };

    let provider_medium_ctx = Arc::new(
        LlamaCppEmbeddingProvider::new(config_medium_ctx)
            .expect("Failed to initialize LlamaCppEmbeddingProvider"),
    );
    let client_medium_ctx = EmbeddingClient::new(provider_medium_ctx);

    c.bench_function("LlamaCppEmbeddingProvider (Context Window: 1024)", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = black_box(
                client_medium_ctx
                    .generate_embeddings("This is a test input for benchmarking.")
                    .await,
            );
        })
    });

    // Test with large context window
    let config_large_ctx = LlamaCppConfig {
        n_threads: 8,
        n_ctx: 2048,
        embedding: true,
        ..LlamaCppConfig::new(PathBuf::from(model_path))
    };

    let provider_large_ctx = Arc::new(
        LlamaCppEmbeddingProvider::new(config_large_ctx)
            .expect("Failed to initialize LlamaCppEmbeddingProvider"),
    );
    let client_large_ctx = EmbeddingClient::new(provider_large_ctx);

    c.bench_function("LlamaCppEmbeddingProvider (Context Window: 2048)", |b| {
        b.to_async(&rt).iter(|| async {
            let _ = black_box(
                client_large_ctx
                    .generate_embeddings("This is a test input for benchmarking.")
                    .await,
            );
        })
    });
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10);
    targets =
        benchmark_llama_cpp_embedding_provider_small,
        benchmark_llama_cpp_embedding_provider_large,
        benchmark_llama_cpp_embedding_provider_quantization,
        benchmark_llama_cpp_embedding_provider_context_window,
}

criterion_main!(benches);
