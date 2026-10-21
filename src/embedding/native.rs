// Native Llama-CPP embedding provider implementation

use std::ffi::CString;
use std::path::PathBuf;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::time::Duration;
use async_trait::async_trait;
use log::{debug, error, warn};
use tokio::sync::{mpsc, oneshot};
use llama_cpp_2::{
    context::params::LlamaContextParams,
    context::LlamaContext,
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
    /// Maximum number of queued embedding requests before callers get a
    /// `QueueFull` error (back-pressure instead of unbounded growth).
    pub queue_depth: usize,
    /// How long a caller waits for a queued embed job before timing out with
    /// an `EmbeddingError::Timeout`.
    pub timeout: Duration,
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
            queue_depth: 64,
            timeout: Duration::from_secs(30),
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

    /// Sets the maximum number of queued embed requests (default 64).
    pub fn with_queue_depth(mut self, queue_depth: usize) -> Self {
        self.queue_depth = queue_depth;
        self
    }

    /// Sets how long a caller waits for an embed job before timing out
    /// (default 30 s).
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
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
    /// Sender side of the bounded job queue feeding the embed worker.
    tx: mpsc::Sender<EmbedJob>,
    /// Copy of the configuration the worker was started with (name/inspection).
    config: LlamaCppConfig,
    /// Test hook: make the next submitted job panic inside the worker.
    panic_next: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Test hook: stall the next submitted job for this many milliseconds
    /// before processing (exercises queue-full and timeout behaviour).
    stall_next_ms: std::sync::Arc<std::sync::atomic::AtomicU32>,
}

/// One embed request travelling from the async side to the embed worker.
struct EmbedJob {
    text: String,
    reply: oneshot::Sender<Result<Vec<f32>, EmbeddingError>>,
    /// Test hook: panic on this job instead of processing it.
    panic: bool,
    /// Test hook: stall this many milliseconds before processing.
    stall_ms: u32,
}

impl LlamaCppEmbeddingProvider {
    /// Creates a new `LlamaCppEmbeddingProvider` with the given configuration.
    ///
    /// Loads the model synchronously (so a bad path or corrupt GGUF fails
    /// construction instead of the first request), then spawns a dedicated
    /// embed worker thread that owns the model for the process lifetime and
    /// reuses a single llama context. The worker is isolated from the async
    /// runtime: all llama.cpp C work (tokenize/decode/pooling) happens on the
    /// worker thread, so an embed crash cannot take down the host process and
    /// runtime threads never block on embedding work.
    ///
    /// # Arguments
    /// * `config` - The configuration for the llama-cpp provider.
    ///
    /// # Returns
    /// A new `LlamaCppEmbeddingProvider` or an `EmbeddingError` if the model
    /// cannot be loaded or the worker thread cannot be spawned.
    pub fn new(config: LlamaCppConfig) -> Result<Self, EmbeddingError> {
        Self::new_inner(config, 0)
    }

    /// Shared constructor; `startup_delay_ms` (test hook) delays the worker's
    /// first action after the model is loaded.
    fn new_inner(config: LlamaCppConfig, startup_delay_ms: u32) -> Result<Self, EmbeddingError> {
        let backend = get_global_backend()
            .map_err(|e| EmbeddingError::ModelError(format!("Failed to get global backend: {e}")))?;

        let mut model_params = LlamaModelParams::default();
        model_params = model_params.with_n_gpu_layers(0); // Embedding stays CPU-only

        // Load on the calling thread: construction must fail fast on a bad
        // model. llama-cpp-2 debug-asserts the path exists (a panic, not an
        // Err), so catch it and convert to a proper error.
        let model = match catch_unwind(AssertUnwindSafe(|| {
            LlamaModel::load_from_file(backend, &config.model_path, &model_params)
        })) {
            Ok(Ok(m)) => m,
            Ok(Err(e)) => return Err(EmbeddingError::LlamaModelLoadError(e.to_string())),
            Err(p) => {
                return Err(EmbeddingError::ModelError(format!(
                    "model load panicked: {}",
                    panic_message(&p)
                )));
            }
        };

        // `LlamaContext` keeps a `&LlamaModel` for its whole life (used for
        // e.g. `n_embd` on every embedding call), so the model must live at a
        // stable address. Leaking it gives the worker a 'static reference;
        // the worker thread owns it for the process lifetime — a deliberate,
        // bounded leak of one model per provider. If the spawn fails the leak
        // is permanent but harmless (thread spawn failure means the process
        // is close to dead anyway).
        let model: &'static LlamaModel = Box::leak(Box::new(model));

        let (tx, rx) = mpsc::channel(config.queue_depth.max(1));
        let worker_config = config.clone();
        std::thread::Builder::new()
            .name("erh-embed-worker".to_string())
            .spawn(move || {
                embed_worker_loop(model, worker_config, rx, startup_delay_ms)
            })
            .map_err(|e| EmbeddingError::ModelError(format!("failed to spawn embed worker: {e}")))?;
        Ok(Self {
            tx,
            config,
            panic_next: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            stall_next_ms: std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0)),
        })
    }
}

/// State owned by the embed worker thread: the reused context and the
/// configuration. The model is passed in pre-leaked at a stable 'static
/// address (see `LlamaCppEmbeddingProvider::new_inner`).
struct EmbedWorker {
    context: LlamaContext<'static>,
    config: LlamaCppConfig,
}

/// Runs on the dedicated embed worker thread; owns the model and context for
/// the process lifetime.
fn embed_worker_loop(
    model: &'static LlamaModel,
    config: LlamaCppConfig,
    mut rx: mpsc::Receiver<EmbedJob>,
    startup_delay_ms: u32,
) {
    // Test hook set at construction (before spawn), so no race with the test.
    if startup_delay_ms > 0 {
        std::thread::sleep(Duration::from_millis(startup_delay_ms as u64));
    }

    // Fails every queued job with a stable message (EmbeddingError is not
    // Clone because of the reqwest::Error variant).
    fn drain_with(rx: &mut mpsc::Receiver<EmbedJob>, msg: String) {
        while let Ok(job) = rx.try_recv() {
            let _ = job.reply.send(Err(EmbeddingError::ModelError(msg.clone())));
        }
    }

    // Context creation can panic (llama.cpp asserts on bad params/data). The
    // worker thread must survive that: catch it, fail the queued jobs, exit.
    let mut worker = match catch_unwind(AssertUnwindSafe(|| EmbedWorker::new(model, config))) {
        Ok(Ok(w)) => w,
        Ok(Err(e)) => {
            drain_with(&mut rx, format!("embed worker failed to start: {e}"));
            error!("embed worker failed to start: {e}");
            return;
        }
        Err(p) => {
            let msg = panic_message(&p);
            drain_with(&mut rx, format!("embed worker panicked during startup: {msg}"));
            error!("embed worker panicked during startup: {msg}");
            return;
        }
    };

    while let Some(job) = rx.blocking_recv() {
        // The caller timed out or went away: nobody will read the reply, so skip
        // the work instead of burning CPU on an abandoned job.
        if job.reply.is_closed() {
            debug!("embed worker skipping abandoned job");
            continue;
        }
        if job.stall_ms > 0 {
            // Test hook: simulates a slow embed so queue/timeout behaviour can
            // be observed without a real model load.
            std::thread::sleep(Duration::from_millis(job.stall_ms as u64));
        }

        let result = catch_unwind(AssertUnwindSafe(|| {
            if job.panic {
                // Test hook: simulates a mid-job crash (e.g. an unwinding
                // assertion deeper in the stack) to exercise the catch_unwind
                // + rebuild path.
                panic!("injected test panic");
            }
            worker.embed(&job.text)
        }));
        let outcome = match result {
            Ok(inner) => inner,
            Err(panic) => {
                let msg = panic_message(&panic);
                warn!("embed worker panicked on a job, rebuilding context: {msg}");
                // The context may hold corrupted state; rebuild it so the next
                // job starts clean. Rebuild failure is fatal for the worker —
                // drain remaining queued jobs with the error and exit.
                match worker.rebuild_context() {
                    Ok(()) => Err(EmbeddingError::ProviderError(format!(
                        "embed worker panicked: {msg}"
                    ))),
                    Err(e) => {
                        error!("embed worker could not rebuild context, shutting down: {e}");
                        drain_with(&mut rx, format!("embed worker shut down: {e}"));
                        return;
                    }
                }
            }
        };
        let _ = job.reply.send(outcome);
    }
}

/// Extracts a human-readable message from a caught panic payload.
fn panic_message(panic: &Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = panic.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = panic.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

impl EmbedWorker {
    /// Creates the persistent context for the pre-loaded model.
    fn new(model: &'static LlamaModel, config: LlamaCppConfig) -> Result<Self, EmbeddingError> {
        let backend = get_global_backend()
            .map_err(|e| EmbeddingError::ModelError(format!("Failed to get global backend: {e}")))?;

        let context = model
            .new_context(
                backend,
                embedding_context_params(config.n_ctx, config.embedding, config.n_threads),
            )
            .map_err(|e| EmbeddingError::LlamaContextLoadError(e.to_string()))?;

        Ok(Self { context, config })
    }

    /// Rebuilds the context after a panic. The model lives at a stable
    /// 'static address (leaked in `EmbedWorker::new`), so the new context can
    /// borrow it through the old context's model reference.
    fn rebuild_context(&mut self) -> Result<(), EmbeddingError> {
        let backend = get_global_backend()
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get global backend: {e}")))?;
        let model: &'static LlamaModel = self.context.model;
        self.context = model
            .new_context(
                backend,
                embedding_context_params(self.config.n_ctx, self.config.embedding, self.config.n_threads),
            )
            .map_err(|e| EmbeddingError::LlamaContextLoadError(e.to_string()))?;
        Ok(())
    }

    /// Embeds one text on the worker thread, reusing the persistent context.
    ///
    /// The KV cache is cleared before every job so a previous (or panicked)
    /// job cannot leak state into the next embedding.
    fn embed(&mut self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        if input.trim().is_empty() {
            return Err(EmbeddingError::InvalidInput("Input text cannot be empty".to_string()));
        }

        self.context.clear_kv_cache();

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

        self.context
            .decode(&mut batch)
            .map_err(|e| EmbeddingError::ProviderError(format!("Failed to evaluate tokens: {e}")))?;

        // Get embeddings based on pooling strategy
        let mut embeddings = match self.config.pooling {
            PoolingStrategy::Sequence => {
                self.context
                    .embeddings_seq_ith(0)
                    .or_else(|_| {
                        // Fallback to last token if sequence embeddings are not available
                        self.context.embeddings_ith(n_tokens as i32 - 1)
                    })
                    .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {e}")))?
                    .to_vec()
            }
            PoolingStrategy::LastToken => {
                self.context
                    .embeddings_ith(n_tokens as i32 - 1)
                    .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {e}")))?
                    .to_vec()
            }
            PoolingStrategy::Mean => {
                let n_embd = self.context
                    .embeddings_ith(0)
                    .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get embeddings: {e}")))?
                    .len();

                let mut sum = vec![0.0f32; n_embd];
                for i in 0..n_tokens {
                    let token_emb = self.context
                        .embeddings_ith(i as i32)
                        .map_err(|e| EmbeddingError::ProviderError(format!("Failed to get token {i} embeddings: {e}")))?;
                    for (j, &val) in token_emb.iter().enumerate() {
                        sum[j] += val;
                    }
                }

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

    /// Tokenizes the input text using the model borrowed from the context
    /// (stable 'static address, see `EmbedWorker::new`).
    ///
    /// # Arguments
    /// * `input` - The text to tokenize.
    ///
    /// # Returns
    /// A vector of token IDs or an `EmbeddingError` if tokenization fails.
    fn tokenize(&self, input: &str) -> Result<Vec<i32>, EmbeddingError> {
        let _nul_check = CString::new(input)
            .map_err(|e| EmbeddingError::TokenizationError(format!("Failed to create CString: {e}")))?;

        let tokens = self.context.model.str_to_token(input, llama_cpp_2::model::AddBos::Always)
            .map_err(|e| EmbeddingError::TokenizationError(format!("Failed to tokenize: {e}")))?;

        Ok(tokens.into_iter().map(|t| t.0).collect())
    }
}

/// Builds context params for a single embedding pass.
///
/// Non-causal (BERT-style) embedding models must process the whole sequence in
/// one physical micro-batch. llama.cpp defaults `n_ubatch` to 512 and an input
/// larger than that aborts the entire process (`GGML_ASSERT`), so both batch
/// sizes are set to the full context window. The configured thread count is
/// applied as well; llama.cpp's own default is a fixed 4 threads.
///
/// # Arguments
/// * `n_ctx` - Context window size in tokens; must be > 0.
/// * `embeddings` - Whether the context should expose embeddings.
/// * `n_threads` - Number of CPU threads for inference.
///
/// # Returns
/// `LlamaContextParams` with `n_batch` and `n_ubatch` both equal to `n_ctx`.
fn embedding_context_params(n_ctx: usize, embeddings: bool, n_threads: usize) -> LlamaContextParams {
    let mut params = LlamaContextParams::default()
        .with_n_ctx(Some(
            std::num::NonZeroU32::new(n_ctx as u32).expect("n_ctx must be > 0"),
        ))
        .with_embeddings(embeddings);
    params = params
        .with_n_batch(n_ctx as u32)
        .with_n_ubatch(n_ctx as u32)
        .with_n_threads(n_threads as i32);
    params
}

#[async_trait]
impl EmbeddingProvider for LlamaCppEmbeddingProvider {
    /// Generates an embedding for `input` by enqueueing a job on the embed
    /// worker and awaiting its reply.
    ///
    /// Input longer than `n_ctx` tokens is truncated with a warning rather than
    /// rejected. The call blocks the async task only (never a runtime thread)
    /// and fails fast with `QueueFull` when the worker queue is full, or with
    /// `Timeout` when the worker does not finish within the configured timeout.
    ///
    /// # Arguments
    /// * `input` - The text to embed; must not be empty or whitespace-only.
    ///
    /// # Returns
    /// The (optionally L2-normalized) embedding vector, or an `EmbeddingError` on invalid input,
    /// tokenization, decode failure, queue overflow or timeout.
    async fn generate_embeddings(&self, input: &str) -> Result<Vec<f32>, EmbeddingError> {
        if input.trim().is_empty() {
            return Err(EmbeddingError::InvalidInput("Input text cannot be empty".to_string()));
        }

        let (reply_tx, reply_rx) = oneshot::channel();
        let panic = self
            .panic_next
            .swap(false, std::sync::atomic::Ordering::Relaxed);
        let stall_ms = self
            .stall_next_ms
            .swap(0, std::sync::atomic::Ordering::Relaxed);
        self.tx
            .try_send(EmbedJob {
                text: input.to_string(),
                reply: reply_tx,
                panic,
                stall_ms,
            })
            .map_err(|e| match e {
                mpsc::error::TrySendError::Full(_) => {
                    warn!("embed queue full (depth {}), rejecting request", self.config.queue_depth);
                    EmbeddingError::QueueFull
                }
                mpsc::error::TrySendError::Closed(_) => EmbeddingError::NoProviderAvailable,
            })?;

        match tokio::time::timeout(self.config.timeout, reply_rx).await {
            Ok(Ok(result)) => result,
            Ok(Err(_recv_err)) => Err(EmbeddingError::NoProviderAvailable),
            Err(_) => Err(EmbeddingError::Timeout),
        }
    }

    fn name(&self) -> &str {
        "llama-cpp"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    // The original bug: llama.cpp defaults n_ubatch to 512, and an embedding
    // input longer than that aborted the whole process with a GGML_ASSERT.
    // The fix sizes both batches to the context window; this test pins that
    // invariant without loading a model.
    #[test]
    fn context_params_size_batches_to_n_ctx() {
        for n_ctx in [2048usize, 32768] {
            let params = embedding_context_params(n_ctx, true, 4);
            assert_eq!(params.n_ctx(), Some(std::num::NonZeroU32::new(n_ctx as u32).unwrap()));
            assert_eq!(params.n_batch(), n_ctx as u32);
            assert_eq!(params.n_ubatch(), n_ctx as u32);
            assert_eq!(params.n_threads(), 4);
        }
    }

    /// Concurrent callers hit a shallow bounded queue while the worker stalls
    /// on a job: excess callers get `QueueFull` instead of blocking or growing
    /// the queue unboundedly. Uses the real model (worker must be serving).
    #[tokio::test]
    #[ignore]
    async fn queue_full_rejects_instead_of_growing() {
        let config = LlamaCppConfig::new(embedding_model_path().unwrap())
            .with_queue_depth(2)
            .with_timeout(Duration::from_secs(30));
        let provider = std::sync::Arc::new(
            LlamaCppEmbeddingProvider::new(config).expect("provider"),
        );
        // The first job stalls in the worker, so the queue fills behind it.
        provider
            .stall_next_ms
            .store(10_000, std::sync::atomic::Ordering::Relaxed);

        // Fire 8 concurrent requests against a queue of depth 2: some must be
        // rejected with QueueFull rather than queued or blocked.
        let mut handles = Vec::new();
        for i in 0..8 {
            let p = std::sync::Arc::clone(&provider);
            handles.push(tokio::spawn(async move {
                p.generate_embeddings(&format!("filler {i}")).await
            }));
        }
        let mut full = 0;
        for h in handles {
            match h.await.expect("join") {
                Err(EmbeddingError::QueueFull) => full += 1,
                Ok(_) => {}
                other => panic!("unexpected result: {other:?}"),
            }
        }
        assert!(
            full > 0,
            "the queue (depth 2) must reject excess concurrent requests with QueueFull, got none in 8 tries"
        );
    }

    /// A reply that never arrives (worker stuck) must surface as `Timeout`
    /// rather than hanging the caller forever. Uses the real model with a
    /// stalled job and a tiny timeout.
    #[tokio::test]
    #[ignore]
    async fn stuck_job_times_out() {
        let config = LlamaCppConfig::new(embedding_model_path().unwrap())
            .with_timeout(Duration::from_millis(100));
        let provider = LlamaCppEmbeddingProvider::new(config).expect("provider");
        provider
            .stall_next_ms
            .store(10_000, std::sync::atomic::Ordering::Relaxed);

        match provider.generate_embeddings("hello").await {
            Err(EmbeddingError::Timeout) => {}
            other => panic!("expected Timeout, got {other:?}"),
        }
    }

    /// A panic inside a job must not kill the worker: the panicked job returns
    /// an error, and the very next job succeeds (context rebuilt).
    #[tokio::test]
    #[ignore] // needs ERH_TEST_EMBEDDING_MODEL — the real model must re-embed after the panic
    async fn worker_survives_job_panic() {
        let provider = provider();

        provider
            .panic_next
            .store(true, std::sync::atomic::Ordering::Relaxed);
        let panicked = provider.generate_embeddings("hello").await;

        match panicked {
            Err(EmbeddingError::ProviderError(msg)) => {
                assert!(msg.contains("panicked"), "error should mention the panic: {msg}");
            }
            other => panic!("expected ProviderError about the panic, got {other:?}"),
        }

        // The worker must still serve: same quality of result as a fresh call.
        let embedding = provider
            .generate_embeddings("hello world")
            .await
            .expect("worker must serve the next job after a panic");
        assert_eq!(embedding.len(), 768);
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "embedding should be L2-normalized, |v| = {norm}");
    }

    // End-to-end regression tests against a real GGUF model. Ignored by default:
    // run with `cargo test --features embedding,native -- --ignored` and set
    // ERH_TEST_EMBEDDING_MODEL to the path of a nomic-embed-text-v1.5 GGUF.
    fn embedding_model_path() -> Option<PathBuf> {
        std::env::var("ERH_TEST_EMBEDDING_MODEL")
            .ok()
            .map(PathBuf::from)
            .filter(|p| p.exists())
    }

    fn provider() -> LlamaCppEmbeddingProvider {
        let path = embedding_model_path().expect(
            "set ERH_TEST_EMBEDDING_MODEL to a nomic-embed-text-v1.5 GGUF path to run this test",
        );
        // Debug-build CPU inference is slow (a full-context decode can take
        // tens of seconds), so give tests a generous timeout.
        LlamaCppEmbeddingProvider::new(
            LlamaCppConfig::new(path).with_timeout(Duration::from_secs(180)),
        )
        .expect("failed to load embedding model")
    }

    fn long_input(tokens: usize) -> String {
        // nomic-embed's tokenizer yields roughly one token per word for plain
        // English, so repeat words to exceed the 512-token default micro-batch
        // and the 2048-token context window with a good margin.
        "word ".repeat(tokens)
    }

    #[tokio::test]
    #[ignore]
    async fn embed_input_longer_than_default_ubatch() {
        // Previously aborted the whole process (GGML_ASSERT); must return a
        // valid embedding instead.
        let provider = provider();
        let input = long_input(1024);
        let embedding = provider
            .generate_embeddings(&input)
            .await
            .expect("embedding inputs > 512 tokens must not abort");
        assert_eq!(embedding.len(), 768);
    }

    #[tokio::test]
    #[ignore]
    async fn embed_input_over_n_ctx_truncates() {
        let provider = provider();
        let input = long_input(4096);
        let embedding = provider
            .generate_embeddings(&input)
            .await
            .expect("over-long input must truncate, not fail");
        assert_eq!(embedding.len(), 768);
    }

    #[tokio::test]
    #[ignore]
    async fn embed_short_input_still_works() {
        // Guards against the batch fix breaking the common path.
        let provider = provider();
        let embedding = provider
            .generate_embeddings("hello world")
            .await
            .expect("short input must embed");
        assert_eq!(embedding.len(), 768);

        // L2-normalized: |v| ~= 1.0
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-3, "embedding should be L2-normalized, |v| = {norm}");
    }

    /// The reused context must yield identical embeddings for the same input
    /// across sequential calls (KV cleared between jobs).
    #[tokio::test]
    #[ignore]
    async fn sequential_embeds_on_reused_context_match() {
        let provider = provider();
        let first = provider
            .generate_embeddings("the quick brown fox")
            .await
            .expect("first embed");
        let second = provider
            .generate_embeddings("the quick brown fox")
            .await
            .expect("second embed on reused context");
        assert_eq!(first.len(), 768);
        assert_eq!(second.len(), 768);
        for (i, (a, b)) in first.iter().zip(second.iter()).enumerate() {
            assert!((a - b).abs() < 1e-4, "embedding {i} differs between calls: {a} vs {b}");
        }
    }

    /// Concurrency smoke test: a burst of concurrent embed requests must all
    /// succeed (or fail cleanly with QueueFull) and must not deadlock or hang
    /// the caller. This is the embedder-hardening exit criterion.
    #[tokio::test]
    #[ignore]
    async fn concurrent_embeds_all_succeed() {
        let provider = Arc::new(provider());
        let mut handles = Vec::new();
        for i in 0..16 {
            let p = Arc::clone(&provider);
            handles.push(tokio::spawn(async move {
                p.generate_embeddings(&format!("concurrent embed number {i} with some text to embed"))
                    .await
            }));
        }
        let mut ok = 0;
        for h in handles {
            match h.await.expect("join") {
                Ok(v) => {
                    assert_eq!(v.len(), 768);
                    ok += 1;
                }
                Err(EmbeddingError::QueueFull) => {
                    // Acceptable back-pressure under a burst; the caller sees a
                    // clean error, never a hang.
                }
                Err(other) => panic!("concurrent embed failed unexpectedly: {other:?}"),
            }
        }
        assert_eq!(ok, 16, "queue depth 64 must absorb a 16-request burst without QueueFull");
    }
}