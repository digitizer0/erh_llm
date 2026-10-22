# Feature: Memory Backends (erh-memory)

> **Status 2026-10-22:** the built-in chat-history backends (`HistoryConfig::
> Mysql`/`Sqlite`/`MsSql` — the `chat_history` tables) are RETIRED for new
> integration. Multi-turn context is supplied by the embedder via
> [`Query::with_history(Vec<ChatMessage>)`]: the caller reads turns from its
> own conversation store (Ullabella uses its `messages` corpus table) and the
> library persists nothing. The backends remain as optional library code for
> existing embedders but are no longer the pattern for new ones.

Task instruction for the agent implementing this feature. For durable project rules, follow `AGENTS.md` — this document is the spec for THIS feature only and can be deleted once the work lands. Document for implementing this feature is placed in `features/Memory Backends.md`.

## Goal

Provide a modular, extensible system for storing and retrieving chat history and contextual memory in LLM-powered applications. The system must support multiple storage backends (in-memory, SQLite, MySQL) and enable seamless switching between them without breaking changes. Key objectives:

- **Pluggable Backends**: Support for in-memory, SQLite, and MySQL storage backends.
- **Unified Interface**: Consistent API for storing and retrieving chat history across all backends.
- **Session Management**: Track chat sessions with metadata (e.g., timestamps, user IDs, model names).
- **Contextual Retrieval**: Retrieve relevant chat history based on session ID, time range, or semantic similarity.
- **Performance**: Optimize for low-latency operations, especially for in-memory backends.
- **Scalability**: Support large-scale deployments with MySQL for distributed systems.

## Hard Design Constraints

1. **Modular Architecture**: Each backend must be implemented as a standalone module with no direct dependencies on other backends. Shared functionality should be abstracted into common traits or utilities.
2. **Unified Interface**: All backends must implement the `MemoryBackend` trait, ensuring consistent behavior and error handling.
3. **Configuration-Driven**: Backend selection, connection parameters, and storage limits must be configurable via `config.toml` or environment variables. No hardcoded values.
4. **Error Handling**: All backends must propagate errors using the `MemoryError` enum, which should cover common failure modes (e.g., connection errors, query failures, storage limits).
5. **Thread Safety**: All backends must be thread-safe and support concurrent read/write operations.
6. **Testing**: Each backend must include unit tests for core functionality and integration tests for backend-specific edge cases.

## Core Traits and Types

### `MemoryBackend` Trait
```rust
pub trait MemoryBackend: Send + Sync {
    /// Stores a chat message in the backend.
    async fn store_message(&self, message: ChatMessage) -> Result<(), MemoryError>;

    /// Retrieves chat messages for a session, optionally filtered by time range.
    async fn retrieve_messages(
        &self,
        session_id: &str,
        limit: Option<usize>,
        time_range: Option<(DateTime<Utc>, DateTime<Utc>)>,
    ) -> Result<Vec<ChatMessage>, MemoryError>;

    /// Retrieves the most recent messages for a session, up to the specified limit.
    async fn retrieve_recent_messages(
        &self,
        session_id: &str,
        limit: usize,
    ) -> Result<Vec<ChatMessage>, MemoryError>;

    /// Deletes all messages for a session.
    async fn clear_session(&self, session_id: &str) -> Result<(), MemoryError>;

    /// Returns statistics about the backend (e.g., total messages, storage size).
    async fn stats(&self) -> Result<MemoryStats, MemoryError>;
}
```

### `ChatMessage` Struct
```rust
pub struct ChatMessage {
    /// Unique identifier for the message.
    pub id: String,
    /// Unique identifier for the session.
    pub session_id: String,
    /// The role of the message sender (e.g., "user", "assistant", "system").
    pub role: String,
    /// The content of the message.
    pub content: String,
    /// Timestamp when the message was created.
    pub created_at: DateTime<Utc>,
    /// Additional metadata (e.g., model name, user ID).
    pub metadata: HashMap<String, String>,
}
```

### `MemoryError` Enum
```rust
pub enum MemoryError {
    /// The backend is not available (e.g., database unreachable).
    BackendUnavailable(String),
    /// The session or message does not exist.
    NotFound(String),
    /// The input is invalid (e.g., empty session ID, malformed message).
    InvalidInput(String),
    /// The backend returned an error (e.g., query failure, constraint violation).
    BackendError(String),
    /// A network error occurred (e.g., timeout, connection refused).
    NetworkError(String),
    /// The storage limit has been exceeded.
    StorageLimitExceeded(String),
    /// An internal error occurred (e.g., serialization failure).
    InternalError(String),
}
```

### `MemoryStats` Struct
```rust
pub struct MemoryStats {
    /// The total number of messages stored.
    pub total_messages: usize,
    /// The total number of sessions.
    pub total_sessions: usize,
    /// The total storage size in bytes (if applicable).
    pub storage_size_bytes: Option<usize>,
    /// The average message size in bytes.
    pub avg_message_size_bytes: Option<f64>,
}
```

## Backend Implementations

### In-Memory Backend
- **Description**: A lightweight, in-memory backend for storing chat history. Ideal for development and testing.
- **Configuration**:
  ```toml
  [memory_backends.in_memory]
  enabled = true
  max_messages = 10000  # Maximum number of messages to store
  ```
- **Implementation Details**:
  - Uses a `DashMap` for thread-safe storage of messages.
  - Implements LRU eviction when `max_messages` is exceeded.
  - No persistence across restarts.
- **Error Handling**:
  - Returns `MemoryError::StorageLimitExceeded` if `max_messages` is exceeded.
  - Returns `MemoryError::InvalidInput` for malformed messages.

### SQLite Backend
- **Description**: A local, file-based backend for storing chat history. Ideal for single-user applications.
- **Configuration**:
  ```toml
  [memory_backends.sqlite]
  enabled = true
  path = "/path/to/chat_history.db"  # Path to the SQLite database file
  max_messages = 100000  # Maximum number of messages to store
  ```
- **Implementation Details**:
  - Uses `sqlx` for async SQLite operations.
  - Creates tables for sessions and messages on initialization.
  - Implements LRU eviction when `max_messages` is exceeded.
- **Error Handling**:
  - Returns `MemoryError::BackendUnavailable` if the database file is inaccessible.
  - Returns `MemoryError::StorageLimitExceeded` if `max_messages` is exceeded.
  - Returns `MemoryError::BackendError` for query failures.

### MySQL Backend
- **Description**: A distributed backend for storing chat history. Ideal for multi-user applications and large-scale deployments.
- **Configuration**:
  ```toml
  [memory_backends.mysql]
  enabled = true
  host = "localhost"
  port = 3306
  username = "user"
  password = "password"  # Loaded from environment variables
  database = "chat_history"
  max_messages = 1000000  # Maximum number of messages to store
  ```
- **Implementation Details**:
  - Uses `sqlx` for async MySQL operations.
  - Creates tables for sessions and messages on initialization.
  - Implements connection pooling for high throughput.
  - Supports TLS for secure connections.
- **Error Handling**:
  - Returns `MemoryError::BackendUnavailable` if the database is unreachable.
  - Returns `MemoryError::StorageLimitExceeded` if `max_messages` is exceeded.
  - Returns `MemoryError::BackendError` for query failures.

## Unified Memory Client

### `MemoryClient` Struct
```rust
pub struct MemoryClient {
    backend: Box<dyn MemoryBackend>,
}
```

### Key Methods
```rust
impl MemoryClient {
    /// Creates a new `MemoryClient` with the given backend.
    pub fn new(backend: Box<dyn MemoryBackend>) -> Self;

    /// Stores a chat message in the backend.
    pub async fn store_message(&self, message: ChatMessage) -> Result<(), MemoryError>;

    /// Retrieves chat messages for a session, optionally filtered by time range.
    pub async fn retrieve_messages(
        &self,
        session_id: &str,
        limit: Option<usize>,
        time_range: Option<(DateTime<Utc>, DateTime<Utc>)>,
    ) -> Result<Vec<ChatMessage>, MemoryError>;

    /// Retrieves the most recent messages for a session, up to the specified limit.
    pub async fn retrieve_recent_messages(
        &self,
        session_id: &str,
        limit: usize,
    ) -> Result<Vec<ChatMessage>, MemoryError>;

    /// Deletes all messages for a session.
    pub async fn clear_session(&self, session_id: &str) -> Result<(), MemoryError>;

    /// Returns statistics about the backend.
    pub async fn stats(&self) -> Result<MemoryStats, MemoryError>;
}
```

## Configuration

### `config.toml` Example
```toml
[memory]
default_backend = "sqlite"  # Options: "in_memory", "sqlite", "mysql"

[memory_backends.in_memory]
enabled = true
max_messages = 10000

[memory_backends.sqlite]
enabled = true
path = "/path/to/chat_history.db"
max_messages = 100000

[memory_backends.mysql]
enabled = true
host = "localhost"
port = 3306
username = "user"
password = "your-password"  # Loaded from environment variables
database = "chat_history"
max_messages = 1000000
```

## Error Handling and Retry Logic

### Retry Policy
- **Max Retries**: 3 (configurable).
- **Backoff Strategy**: Exponential backoff with jitter.
- **Retryable Errors**: `MemoryError::BackendUnavailable`, `MemoryError::NetworkError`, `MemoryError::BackendError` (transient errors).

### Example Retry Logic
```rust
pub async fn with_retry<F, Fut>(operation: F, max_retries: usize) -> Result<(), MemoryError>
where
    F: Fn() -> Fut,
    Fut: Future<Output = Result<(), MemoryError>>,
{
    let mut retries = 0;
    let mut last_error = None;

    while retries < max_retries {
        match operation().await {
            Ok(_) => return Ok(()),
            Err(e) => {
                last_error = Some(e);
                retries += 1;
                tokio::time::sleep(backoff(retries)).await;
            }
        }
    }

    Err(last_error.unwrap_or_else(|| MemoryError::InternalError("Max retries exceeded".to_string())))
}
```

## Testing

### Unit Tests
- **Backend-Specific Tests**: Test each backend's `store_message` and `retrieve_messages` methods with valid and invalid inputs.
- **Error Handling**: Test error propagation and retry logic.
- **Session Management**: Test session creation, retrieval, and deletion.
- **Configuration**: Test backend initialization with various configurations.

### Integration Tests
- **Backend Switching**: Test switching between backends at runtime.
- **Concurrency**: Test concurrent read/write operations.
- **Performance**: Benchmark message storage and retrieval latency for each backend.
- **Storage Limits**: Test LRU eviction when storage limits are exceeded.

### Example Test
```rust
#[tokio::test]
async fn test_in_memory_backend() {
    let backend = InMemoryBackend::new(100);
    let message = ChatMessage {
        id: "1".to_string(),
        session_id: "session1".to_string(),
        role: "user".to_string(),
        content: "Hello, world!".to_string(),
        created_at: Utc::now(),
        metadata: HashMap::new(),
    };

    backend.store_message(message).await.unwrap();
    let messages = backend.retrieve_recent_messages("session1", 1).await.unwrap();
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content, "Hello, world!");
}
```
```
<!-- BEGIN memory_backends (generated — do not edit by hand) -->
... rendered active rules for this context ...
<!-- END memory_backends -->
```
## MVP Scope

### In Scope
- Implementation of `InMemoryBackend`, `SQLiteBackend`, and `MySQLBackend`.
- Unified `MemoryClient` for interacting with backends.
- Basic error handling and retry logic.
- Configuration via `config.toml`.
- Unit and integration tests for core functionality.
- Session management and message storage/retrieval.

### Out of Scope (Future Work)
- **Semantic Search**: Add support for semantic search over chat history using embeddings.
- **Distributed Caching**: Add support for distributed caching (e.g., Redis) for high-throughput applications.
- **Message Compression**: Compress messages to reduce storage usage.
- **Encryption**: Encrypt messages at rest for security.
- **Advanced Querying**: Support for complex queries (e.g., full-text search, metadata filtering).
- **Backup and Restore**: Add support for backing up and restoring chat history.

## Open Decisions

1. **Message Serialization**: Should messages be serialized as JSON or a binary format? (Current decision: JSON for simplicity.)
2. **Storage Limits**: Should storage limits be enforced per-session or globally? (Current decision: globally for simplicity.)
3. **Connection Pooling**: Should connection pooling be implemented for SQLite and MySQL? (Current decision: yes for MySQL, no for SQLite.)
4. **TLS Support**: Should TLS be mandatory for MySQL connections? (Current decision: optional for MVP.)

## Definition of Done

- All backends implement the `MemoryBackend` trait.
- `MemoryClient` is fully implemented and tested.
- Configuration is fully supported via `config.toml` or environment variables.
- Error handling covers all common failure modes.
- Unit and integration tests pass for all implemented backends.
- Documentation includes usage examples and configuration guides.
- No hardcoded values for connection parameters, storage limits, or paths.
- The module is self-contained and can be extracted into a separate crate if needed.
- Session management and message storage/retrieval work as expected.
