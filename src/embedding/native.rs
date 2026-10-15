// Native Llama-CPP embedding provider implementation

use std::sync::Arc;
use std::ffi::CString;
use std::path::PathBuf;
use async_trait::async_trait;
use log::warn;
use llama_cpp_2::{
    context::params::LlamaContextParams,
    model::LlamaModel,
    model::params::LlamaModelParams,
};

use super::{EmbeddingError, EmbeddingProvider};
use crate::native::backend::get_global_backend;

/// Pooling strategy for embedding generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingStrategy {
    /// Use sequence-level embeddings (model's built-in pooling, recommended).
    Sequence,
    /// Use the last token's embedding.
    LastToken,
    /// Use mean pooling across all tokens.
    Mean,
}

impl Default for PoolingStrategy {
    fn default() -> Self {
        PoolingStrategy::Sequence
    }
}

/// Configuration for the llama-cpp embedding provider.
#[derive(Debug, Clone)]
pub struct LlamaCppConfig {
    /// Path to the model file.
    pub model_path: PathBuf,
    /// Number of threads to use for inference.
    pub n_threads: usize,
    /// Size of the context window.
    pub n_ctx: usize,
    /// Whether to use embedding mode.
    pub embedding: bool,
    /// Pooling strategy for generating embeddings.
    pub pooling: PoolingStrategy,
    /// Whether to L2 normalize the embeddings.
    pub normalize: bool,
}

impl LlamaCppConfig {
    /// Creates a new `LlamaCppConfig` with the given model path and default settings.
    ///
    /// # Arguments
    /// * `model_path` - Path to the GGUF model file.
    ///
    /// # Default Settings
    /// - `n_threads`: Number of CPU cores available
    /// - `n_ctx`: 2048 tokens
    /// - `embedding`: true
    /// - `pooling`: Sequence (uses model's built-in pooling)
    /// - `normalize`: true (recommended for similarity search)
    pub fn new(model_path: PathBuf) -> Self {
        Self {
            model_path,
            n_threads: std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4),
            n_ctx: 2048,
            embedding: true,
            pooling: PoolingStrategy::default(),
            normalize: true,
        }
    }

    /// Sets the number of threads to use for inference.
    pub fn with_n_threads(mut self, n_threads: usize) -> Self {
        self.n_threads = n_threads;
        self
    }

    /// Sets the context window size.
    pub fn with_n_ctx(mut self, n_ctx: usize) -> Self {
        self.n_ctx = n_ctx;
        self
    }

    /// Sets the pooling strategy for embeddings.
    pub fn with_pooling(mut self, pooling: PoolingStrategy) -> Self {
        self.pooling = pooling;
        self
    }

    /// Sets whether to L2 normalize the embeddings.
    pub fn with_normalize(mut self, normalize: bool) -> Self {
        self.normalize = normalize;
        self
    }
}

/// Llama-cpp embedding provider.
///
/// This provider generates embeddings using the llama-cpp library.
///
/// # Embedding Extraction Strategies
///
/// The provider supports three pooling strategies:
///
/// - **Sequence** (recommended): Uses the model's built-in pooling mechanism (e.g., mean pooling).
///   This is the most accurate for sentence embeddings and falls back to last token if unavailable.
///
/// - **LastToken**: Uses only the last token's embedding. This is faster but may be less accurate
///   for sentence-level semantics unless the model is specifically trained for this.
///
/// - **Mean**: Averages all token embeddings. This provides good results but is slower than
///   sequence pooling as it requires extracting embeddings for every token.
///
/// # L2 Normalization
///
/// When `normalize` is enabled, the embeddings are L2-normalized (unit length). This is
/// recommended for similarity search tasks as it allows using simple dot product for
/// cosine similarity calculations.
///
/// # Example
///
/// ```no_run
/// use erh_llm::embedding::{LlamaCppConfig, LlamaCppEmbeddingProvider, EmbeddingProvider, PoolingStrategy};
/// use std::path::PathBuf;
///
/// #[tokio::main]
/// async fn main() -> Result<(), Box<dyn std::error::Error>> {
///     // Simple usage with defaults (sequence pooling, normalized)
///     let config = LlamaCppConfig::new(PathBuf::from("model.gguf"));
///     let provider = LlamaCppEmbeddingProvider::new(config)?;
///    
///     let embeddings = provider.generate_embeddings("Hello, world!").await?;
///     println!("Generated {} dimensional embedding", embeddings.len());
///     
///     // Advanced usage with custom settings
///     let config = LlamaCppConfig::new(PathBuf::from("model.gguf"))
///         .with_pooling(PoolingStrategy::Mean)
///         .with_normalize(false)
///         .with_n_threads(8)
///         .with_n_ctx(4096);
///     
///     let provider = LlamaCppEmbeddingProvider::new(config)?;
///     let embeddings = provider.generate_embeddings("Custom settings example").await?;
///     
///     Ok(())
/// }
/// ```
pub struct LlamaCppEmbeddingProvider {
    /// The loaded GGUF model used for generating embeddings.
    model: Arc<LlamaModel>,
    /// Configuration settings for the provider.
    config: LlamaCppConfig,
}

impl LlamaCppEmbeddingProvider {
    /// Creates a new `LlamaCppEmbeddingProvider` with the given configuration.
    ///
    /// # Arguments
    /// * `config` - The configuration for the llama-cpp provider.
    ///
    /// # Returns
    /// A new `LlamaCppEmbeddingProvider` or an `EmbeddingError` if initialization fails.
    pub fn new(config: LlamaCppConfig) -> Result<Self, EmbeddingError> {
        let backend = get_global_backend()
            .map_err(|e| EmbeddingError::ModelError(format!("Failed to get global backend: {}", e)))?;

        let mut model_params = LlamaModelParams::default();
        model_params = model_params.with_n_gpu_layers(0); // Disable GPU for now

        let model = LlamaModel::load_from_file(backend, &config.model_path, &model_params)
            .map_err(|e| EmbeddingError::LlamaModelLoadError(e.to_string()))?;

        Ok(Self {
            model: Arc::new(model),
            config,
        })
    }

    /// Tokenizes the input text for embedding generation.
    ///
    /// # Arguments
    /// * `input` - The text to tokenize.
    ///
    /// # Returns
    /// A vector of token IDs or an `EmbeddingError` if tokenization fails.
    fn tokenize(&self, input: &str) -> Result<Vec<i32>, EmbeddingError> {
        let c_string = CString::new(input)
            .map_err(|e| EmbeddingError::TokenizationError(format!("Failed to create CString: {}", e)))?;

        let tokens = self.model.str_to_token(c_string.to_str().unwrap(), llama_cpp_2::model::AddBos::Always)
            .map_err(|e| EmbeddingError::TokenizationError(format!("Failed to tokenize: {}", e)))?;

        Ok(tokens.into_iter().map(|t| t.0).collect())
    }
}

#[async_trait]
impl EmbeddingProvider for LlamaCppEmbeddingProvider {
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        if input.trim().is_empty() {
            return Err(EmbeddingError::InvalidInput("Input text cannot be empty".to_string()));
        }

        // Create a new context for this request
        let mut context_params = LlamaContextParams::default();
        context_params = context_params.with_n_ctx(Some(std::num::NonZeroU32::new(self.config.n_ctx as u32).unwrap()));
        context_params = context_params.with_embeddings(self.config.embedding);
        // Non-causal (BERT-style) embedding models must process the whole sequence in a
        // single physical micro-batch. llama.cpp defaults n_ubatch to 512, and an input
        // larger than that aborts the entire process (GGML_ASSERT), so size both batches
        // to the context window.
        context_params = context_params
            .with_n_batch(self.config.n_ctx as u32)
            .with_n_ubatch(self.config.n_ctx as u32);

        let backend = get_global_backend()
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get global backend: {}", e)))?;
        let mut context = self.model.new_context(backend, context_params)
            .map_err(|e| EmbeddingError::LlamaContextLoadError(e.to_string()))?;

        let mut tokens = self.tokenize(input)?;
        if tokens.len() > self.config.n_ctx {
            // Truncate rather than fail, matching Ollama's default `truncate=true` behaviour.
            warn!(
                "Embedding input is {} tokens, truncating to the {}-token context window",
                tokens.len(),
                self.config.n_ctx
            );
            tokens.truncate(self.config.n_ctx);
        }
        let n_tokens = tokens.len();

        // Create a batch for evaluation
        let mut batch = llama_cpp_2::llama_batch::LlamaBatch::new(n_tokens, 1);
        for (i, &token) in tokens.iter().enumerate() {
            let _ = batch.add(llama_cpp_2::token::LlamaToken(token), i as i32, &[0], false);
        }

        // Evaluate the tokens to generate embeddings
        context.decode(&mut batch)
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to evaluate tokens: {}", e)))?;

        // Get embeddings based on pooling strategy
        let mut embeddings = match self.config.pooling {
            PoolingStrategy::Sequence => {
                // Use sequence-level embeddings (model's built-in pooling)
                context.embeddings_seq_ith(0)
                    .or_else(|_| {
                        // Fallback to last token if sequence embeddings are not available
                        context.embeddings_ith(n_tokens as i32 - 1)
                    })
                    .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {}", e)))?
                    .to_vec()
            }
            PoolingStrategy::LastToken => {
                // Use the last token's embedding
                context.embeddings_ith(n_tokens as i32 - 1)
                    .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {}", e)))?
                    .to_vec()
            }
            PoolingStrategy::Mean => {
                // Calculate mean pooling across all tokens
                let n_embd = context.embeddings_ith(0)
                    .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {}", e)))?
                    .len();

                let mut sum = vec![0.0f32; n_embd];
                for i in 0..n_tokens {
                    let token_emb = context.embeddings_ith(i as i32)
                        .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get token {} embeddings: {}", i, e)))?;
                    for (j, &val) in token_emb.iter().enumerate() {
                        sum[j] += val;
                    }
                }

                // Average the embeddings
                for val in &mut sum {
                    *val /= n_tokens as f32;
                }
                sum
            }
        };

        // Apply L2 normalization if requested
        if self.config.normalize {
            let norm = embeddings.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for val in &mut embeddings {
                    *val /= norm;
                }
            }
        }

        Ok(embeddings)
    }

    fn name(&self) -> &str {
        "llama-cpp"
    }
}