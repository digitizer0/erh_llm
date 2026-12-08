use thiserror::Error;

#[derive(Error, Debug)]
pub enum ErhLlmError {
    // ── LLM backend errors ─────────────────────────────────────────────────
    /// An error returned by the Ollama backend.
    #[error("Ollama error: {0}")]
    OllamaError(String),

    /// An error returned by the Anthropic API.
    #[error("Anthropic error: {0}")]
    AnthropicError(String),

    /// An error returned by the MistralAI API.
    #[error("MistralError error: {0}")]
    MistralError(String),

    /// An error returned by an OpenAI-compatible server.
    #[error("OpenAI error: {0}")]
    OpenAiError(String),

    // ── History / database errors ──────────────────────────────────────────
    /// A SQLite database error.
    #[cfg(feature = "sqlite_hist")]
    #[error("SQLite error: {0}")]
    SqliteError(#[from] rusqlite::Error),

    /// An r2d2 connection-pool error (SQLite).
    #[cfg(feature = "sqlite_hist")]
    #[error("SQLite pool error: {0}")]
    SqlitePoolError(#[from] r2d2::Error),

    /// A MySQL database error.
    #[cfg(feature = "mysql_hist")]
    #[error("MySQL error: {0}")]
    MySqlError(#[from] mysql::Error),

    // ── Queue errors ───────────────────────────────────────────────────────
    /// A queue is full and cannot accept more requests.
    #[error("Queue is full")]
    QueueFull,

    /// A queue operation error.
    #[error("Queue error: {0}")]
    QueueError(String),

    /// A timeout occurred during queue operation.
    #[error("Timeout error: {0}")]
    TimeoutError(String),

    /// Generation was cancelled before finishing (the caller went away or set
    /// the request's stop flag, e.g. on a client disconnect).
    #[error("Generation cancelled")]
    Cancelled,

    /// The prompt does not fit the model's context window, even after trimming
    /// older turns (facades map this to `context_length_exceeded`).
    #[error("Context exceeded: {0}")]
    ContextExceeded(String),

    /// A Tiberius (MSSQL) database error.
    #[cfg(feature = "mssql_hist")]
    #[error("MSSQL error: {0}")]
    MsSqlError(#[from] tiberius::error::Error),

    /// No history backend was compiled in or configured.
    #[error("No history backend configured")]
    NoHistoryBackend,

    // ── Validation / input errors ──────────────────────────────────────────
    /// A chat message failed validation (e.g. empty user or bot content).
    #[error("Invalid chat message: {0}")]
    InvalidMessage(String),

    /// A configuration value is missing or malformed (e.g. bad connection string).
    #[error("Configuration error: {0}")]
    ConfigError(String),

    /// The feedback value was not one of the accepted values (`"U"` / `"D"`).
    #[error("Invalid feedback value '{0}': must be 'U' or 'D'")]
    InvalidFeedback(String),

    // ── Embedding errors ───────────────────────────────────────────────────
    /// Embedding generation returned no vectors.
    #[error("Embedding error: {0}")]
    EmbeddingError(String),

    // ── I/O errors ─────────────────────────────────────────────────────────
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),

    // ── Native llama-cpp backend errors ────────────────────────────────────
    /// An error from the native llama-cpp-2 inference backend.
    #[cfg(feature = "native")]
    #[error("llama.cpp error: {0}")]
    NativeError(String),

    // ── Generic catch-all ──────────────────────────────────────────────────
    #[error("Unknown error: {0}")]
    Unknown(String),

    /// A Hugging Face Hub error.
    #[error("Hugging Face error: {0}")]
    HuggingFaceError(String),
}

pub type Result<T> = std::result::Result<T, ErhLlmError>;

#[cfg(feature = "native")]
impl From<huggingface_hub::error::HFError> for ErhLlmError {
    fn from(err: huggingface_hub::error::HFError) -> Self {
        ErhLlmError::HuggingFaceError(err.to_string())
    }
}
