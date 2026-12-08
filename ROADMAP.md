# Roadmap

Open items from the functional validation of the library on 2026-12-08.

Nothing here is decided: no item has an agreed fix, owner or priority, and the
order within a section is not a ranking. Any change must follow the "Rust
general design rules" in [`AGENTS.md`](./AGENTS.md).

Each item carries one of these labels:

- **Confirmed** – seen in a build or test run, or checked by reading the code.
- **Reported** – found by a code review pass that only read the code; not
  checked again and not run.
- **Open question** – needs a decision before anything can be done.

Fixed in the same round and therefore not listed: the sticky `Query` cancel
flag, feedback for the SQLite and MySQL history backends, `noemoji`
stripping non-emoji text up to U+FFFF, and the library not building without
the `native` feature.

## Emoji stripping (`demoji!`, `ChatMessage::noemoji`)

- The stripping exists so that the database query succeeds (stated by Rikard
  2026-12-08). Git history agrees: it came in with the MySQL backend, in
  commit `a580b5f` of 2025-08-11 ("byggt om lite för mysql m.m."), where only
  `MysqlHistory::store` called it. The MSSQL backend did not exist until
  `2029e07` of 2025-10-13.
- `demoji!` now removes every character above U+FFFF, and the emoji up to
  U+FFFF. This closed two gaps: emoji above U+1F251 outside three blocks (for
  example 🤔, U+1F914) were never stripped, and the earlier `noemoji` fix had
  stopped stripping non-emoji characters in U+10000–U+1F251 (for example `𝑥`).
- **Open question** – Whether a three-byte MySQL character set (`utf8mb3`) is
  really the limit. This is a conclusion from the schemas, not checked against
  any server: MSSQL uses `NVARCHAR`, SQLite has no restriction, and the MySQL
  `CREATE TABLE` sets no character set and so takes the server default. If the
  server default is `utf8mb4`, nothing needs to be stripped; if it is not
  Unicode at all, more than this fails.
- **Open question** – Setting `utf8mb4` on the table and the connection would
  make the stripping unnecessary, but existing databases would have to be
  altered.
- **Confirmed** – Characters above U+FFFF are stripped for SQLite and MSSQL as
  well, although those backends can store them. This was already so for
  U+10000–U+1F251 before this round.
- **Confirmed** – Only `user_message` and `bot_response` are stripped. `user`
  and `chatuuid` go into the same `INSERT` untouched.
- **Confirmed** – Parts of emoji sequences below U+24C2 are kept when the emoji
  itself is stripped: the zero-width joiner (U+200D) and the keycap mark
  (U+20E3). Both fit in three bytes.
- **Confirmed** – The macro compiles its regex on every call, ends in
  `.unwrap()`, and contains `use regex::Regex`, so a crate that uses the
  exported macro needs its own `regex` dependency. Its name no longer says all
  it does.

## Does not build

- **Confirmed** – The live harness (`tests/providers`, `tests/interference`)
  is skipped in a build without the `native` feature (`required-features` in
  `Cargo.toml`), because it uses `LLM::Native`, `MyLlamaCppConfig`,
  `Query::with_model_cache`, `Query::cancel` and `Query::cancel_flag` without
  feature gates. Ollama and the cloud providers can therefore not be
  live-tested without compiling llama.cpp.
- **Confirmed** – `cargo bench`: `benches/llama_cpp_benchmark.rs` is missing
  four fields in its `LlamaCppConfig` initialiser (`normalize`, `pooling`,
  `queue_depth` and one more).
- **Confirmed** – The doctest in `src/native/mod.rs` (line 12) uses `anyhow`,
  which is not a dependency, so `cargo test --doc` fails.
- **Confirmed** – The dev shell in `flake.nix` lacks sqlite, openssl and
  pkg-config: `sqlite_hist` does not link (`-lsqlite3`) and `mssql_hist` does
  not build (`openssl-sys`).
- **Confirmed** – The library builds without `tools`, but the test code does
  not.

## `Query`

- **Confirmed** – A generated answer is thrown away when history cannot be
  stored: `send` and `send_with_system` return the store error after a
  successful LLM call, while `stream_execute` only logs a warning. Shown with
  `HistoryConfig::Sqlite` and the `sqlite_hist` feature off:
  `Err(NoHistoryBackend)` after a completed generation.
- **Confirmed** – `send` stores `setup.prompt` instead of the prompt it sent.
  `classify_query` therefore writes the classification reply into the chat
  history as a normal turn, and `send` with an empty `setup.prompt` and a
  history backend fails with `InvalidMessage`.
- **Confirmed** – `UserPrompt::Model` is ignored: `send_raw` reads the model
  override into `_model` and never uses it.
- **Confirmed** – `Query::get_history` and `Query::set_chat_feedback` panic for
  `HistoryConfig::None` and `HistoryConfig::Unknown` (`History::new` in
  `src/history/mod.rs`).

## History backends

- **Confirmed** – `read` returns `id: None` for every backend, so feedback can
  only be set on a message stored through the same `Query`
  (`last_message_id`), not on one read back later.
- **Confirmed** – SQLite `read` has no `ORDER BY` and no limit; its doc comment
  says 100 rows, newest first.
- **Confirmed** – `SqliteHistory::new` and `MysqlHistory::new` panic when the
  database cannot be opened.
- **Confirmed** – MSSQL: a store error is reported as `OllamaError`, the port
  is forced to 1433, the connection string parser breaks on `@` or `:` in the
  password, and every call starts a new thread, runtime and TCP connection.
- **Confirmed** – The SQLite backend had no tests before this round; the MySQL
  and MSSQL backends have none that talk to a server.

## Queue module

- **Confirmed** – `QueueManager` has no queue for OpenAI
  (`EXTERNAL_API_PROVIDERS` in `src/queue/queue_manager.rs` is
  `["ollama", "mistral", "anthropic"]`), so OpenAI operations run directly
  with no queue or limits.
- **Confirmed** – The native path blocks the runtime:
  `LlmQueryOperation::execute` calls the synchronous `model.chat` inside an
  async task (`src/queue/operation.rs:79`), so the timeout cannot fire during
  generation and the gate and cancel flag are bypassed.
- **Confirmed** – The API queue timeout is hard-coded to 30 s
  (`src/queue/queue_manager.rs:56`) and `metadata.timeout` is never read.
- **Confirmed** – `EmbeddingOperation::execute` and
  `ToolCallOperation::execute` are stubs that return a formatted string.
- **Confirmed** – `enqueue` after `shutdown()` or before start hangs; a panic
  in an operation gives a generic error and leaks `in_flight`; the statistics
  have a race.
- **Reported** – Abandoned queued requests are still executed
  (`src/queue/rate_limited_queue.rs:228-237`, `:269`).

## Native model, cache and embeddings

- **Confirmed** – The cache expiry task holds a strong `Arc`
  (`src/native/model_cache.rs:98-121`). A private cache per `Query` therefore
  keeps the model loaded for the whole TTL (300 s) after the `Query` is gone.
- **Reported** – Dropping the caller during a cold load breaks single-flight
  (`src/native/model_cache.rs:76-87`): the load continues and is discarded, so
  the model can be loaded twice or never cached.
- **Reported** – TTL edge cases: `ttl = 0` spins, a very large TTL overflows,
  and a cache hit overwrites the expiry with the latest TTL.
- **Reported** – Embedding input is truncated to the configured `n_ctx`
  (2048), not the model's trained context
  (`src/embedding/native.rs:417-425`, `:526-535`). This may `abort()` inside
  llama.cpp for 512-token BERT models.
- **Reported** – `PoolingStrategy::Mean` and `LastToken` may read buffers that
  were never written for models with built-in pooling
  (`src/embedding/native.rs:450-476`).
- **Reported** – A literal `<tool_call>` or `<think>` in an answer is
  swallowed even when no tools are offered (`src/native/model.rs`,
  `src/native/tool.rs`, `src/native/agent.rs`).
- **Reported** – Streaming and non-streaming disagree on `</think>` without an
  opening tag (`src/native/reasoning.rs:205-212` against `:271-277`).
- **Reported** – A truncated tool call may run with partial arguments,
  contrary to its doc comment (`src/native/tool.rs:140` against `:211-241`).

## Providers

- **Confirmed** – OpenAI is missing from the live harness (`tests/providers`,
  `tests/interference`, `scripts/test-providers.sh`). It was only checked with
  a throw-away smoke test against Ollama's `/v1` endpoint.
- **Confirmed** – OpenAI: `delta.reasoning_content` is ignored, and an
  `{"error": …}` object inside a stream surfaces as a JSON error
  ("missing field `choices`").
- **Confirmed** – Anthropic: `registry_to_tool_defs` uses `ToolDef::simple`
  (one `input` string per tool) and `temperature` is never sent.
- **Confirmed** – Ollama: `MAX_HISTORY_TURNS = 5` applies to Ollama only, and
  a stream that ends without `done: true` returns the partial text as `Ok`.

## Documentation

- **Confirmed** – `README.md` refers to an `examples/` directory that does not
  exist.
- **Confirmed** – OpenAI is not mentioned in `README.md`, `TESTING.md` or the
  crate docs in `src/lib.rs`.
- **Confirmed** – Doc comments that no longer match the code: "Returns an
  empty string on send failure" and "empty vector" (an `Err` is returned), and
  `LLM::Dummy` (documented as panicking, returns `ConfigError`).
- **Confirmed** – The doc comment on `GenerationGate::acquire_with_stop` says
  that dropping the future or the waiter sets the caller's flag; the gate only
  reads that flag.

## Design rules not yet applied

- **Confirmed** – `cargo fmt --check` fails across the crate and clippy gives
  about 30 warnings for the library. Left alone on request.

## Not validated

- **Anthropic, Mistral and Native live** – no API keys and no GGUF model were
  available on the machine used.
- **Native cancellation after the fix** – only unit-tested without a model.
  `busy_native_does_not_delay_other_suppliers` in `tests/interference` is the
  live check and was skipped for the same reason.
- **MySQL** – writing the row id back in `store`, and `set_feedback`, are
  compiled but have not been run against a server.
- **MSSQL** – not run against a server.
