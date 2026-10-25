# Admission, rate limiting and queues

How `erh_llm` keeps its four suppliers (Native, Ollama, Mistral, Anthropic)
from overloading themselves, each other, or the caller. Everything here is
verified by the live harness described in `TESTING.md`.

## The rule

**Every supplier has its own limiter. Nothing is shared.** A backlog, a rate
limit or a failure on one supplier never delays another. Only Native needs a
different *kind* of limiter, because it is the only one bound to local hardware.

| Supplier | What limits it | Why |
|---|---|---|
| Native | One turn at a time (the model's own lock is behind it) | One local model, one KV cache in VRAM |
| Ollama | 2 at a time by default; no rate limit | The Ollama server queues the rest itself |
| Mistral | 8 at a time by default; no rate limit; retry on 429/503 | The API rejects over-limit calls instead of queueing |
| Anthropic | 8 at a time by default; no rate limit; retry on 429/503/529 | Same |

Defaults are deliberately permissive for the cloud suppliers (no client-side
rate limit, because the right number depends on your plan). Set real limits
with `install_provider_gate` (below).

## Layer 1: admission gates (what `Query` uses)

`erh_llm::gate` (`src/gate.rs`). Every `Query` call is admitted through the gate
of the supplier it targets before any request is sent, and the permit is held
for the whole call, including a stream.

```rust
use erh_llm::gate::{install_provider_gate, GenerationGate, GenerationGateConfig, Provider};

// At startup, before the first query:
install_provider_gate(Provider::Mistral, GenerationGate::new(GenerationGateConfig {
    capacity: 64,                       // waiting room; beyond it: QueueFull
    max_wait: std::time::Duration::from_secs(120), // then: TimeoutError
    max_concurrent: 4,                  // calls running at once
    requests_per_minute: 120,           // sustained start rate (0 = unlimited)
    burst_size: 10,                     // may start back-to-back after idle
}))?;
```

What a gate provides:

- **Bounded waiting room** - at most `capacity` requests wait; the next caller
  gets `ErhLlmError::QueueFull` immediately (Ullabella maps it to HTTP 503).
- **Priority** - `Priority::Interactive` (default) is served before
  `Priority::Batch`; first-in-first-out within a priority. Set it with
  `Query::with_priority`; it applies to every supplier.
- **Wait timeout** - `ErhLlmError::TimeoutError` after `max_wait`.
- **Concurrency cap** - `max_concurrent` turns at once.
- **Real rate limit** - a token bucket: `burst_size` calls may start together
  after an idle period, then calls start at `requests_per_minute`. A started
  call keeps its token for good; only the refill brings tokens back.
- **Cancellation** - dropping the waiting future (client went away) frees the
  slot. Native additionally honours `Query::cancel()` between tokens.
- **Independence** - gates share nothing. A saturated Mistral gate rejects only
  Mistral calls.

The gate is *passive*: it spawns no background task. Waiting futures drive the
grants themselves (including waking when the next rate token is due), so it
works across tokio runtimes and can hold calls that borrow from their caller,
which a task-based queue cannot.

`install_global_gate` / `global_gate()` are the Native-gate shortcuts and
`provider_gate(Provider::X)` fetches any gate. Install before the first query;
a gate cannot change once requests are queued.

## Layer 2: retry inside the cloud providers

`erh_llm::retry::RetryPolicy`. Mistral and Anthropic clients retry throttled
responses themselves, so one supplier's throttling is handled inside that
supplier:

- Retried: HTTP **429**, **503**, and **529** (Anthropic "overloaded").
- Never retried: 400/401/403/404/500 or transport errors.
- Default: 3 retries, waiting 1 s, 2 s, 4 s (capped at 30 s) with jitter;
  a server `Retry-After` wins (also capped).
- Retries only happen before a response or stream has started, so partial
  output is never replayed.
- `MistralProvider::with_retry` / `AnthropicProvider::with_retry`; use
  `RetryPolicy::none()` to disable.

## What `Query` does per supplier

| | Native | Ollama | Mistral | Anthropic |
|---|---|---|---|---|
| Admission gate | yes | yes | yes | yes |
| System prompt | first message | first message | system message | system block |
| Tools | yes | yes | yes | yes |
| Streaming | yes | yes | yes | yes |
| Retry on throttle | - | - | yes | yes |

Native tool calling depends on the model; the harness exercises it when `ERH_TEST_NATIVE_TOOLS=1` is set.

Streaming with tools: the streaming paths of Ollama, Mistral and Anthropic do
not run tools. When tools are registered and the model is allowed to use them
(`ModelConfig::tool`), `stream_execute` answers through the tool loop and
delivers the result as a single chunk, so a stream never silently ignores a
tool. Native streams and runs tools together.

## Layer 3: the `queue` module (operation-based callers)

For callers that submit self-contained operations instead of calling `Query`
(`QueueableOperation`, `QueueManager`). It is independent of the gates and is
not used by `Query`.

- `QueueManager` builds **one `RateLimitedQueue` per non-native supplier**
  (`ollama`, `mistral`, `anthropic`) and one `NativeQueue`; `QueryRouter`
  sends each operation to its supplier's queue (embeddings and priority-0
  operations bypass queues).
- `RateLimitedQueue`: token bucket + concurrency cap (`max_concurrent`),
  priority then arrival order, hard `capacity` (`QueueFull`), per-operation
  timeout, accurate `QueueStats`, and `shutdown()` that answers every waiting
  request with `Cancelled`.
- `NativeQueue`: a thin wrapper over the same queue with no rate limit and one
  slot - the local model's constraint.
- Configure with `ProviderQueueConfig`: `native`, `ollama`, `external_api`
  (cloud default) and per-supplier overrides in `providers`
  (`"ollama" | "mistral" | "anthropic"`; `enabled: false` bypasses that
  supplier's queue only).

## Errors

| Error | Meaning | Typical HTTP mapping |
|---|---|---|
| `QueueFull` | The supplier's waiting room is full | 503 |
| `TimeoutError` | Waited longer than `max_wait` (or an operation timed out) | 504 |
| `Cancelled` | Caller or shutdown cancelled the request | 410 |
| `MistralError` / `AnthropicError` / `OllamaError` / `NativeError` | The supplier itself failed | 502 |

## Known limitations

- Limits are per process. Several processes sharing one API key do not
  coordinate.
- `Query::cancel()` stops Native generation between tokens; for the other
  suppliers it does not interrupt a call already in flight.
- Cloud suppliers are not rate limited by default; set
  `requests_per_minute` to match your plan.
- Embeddings are not admitted through a gate.

## Tests

- Unit: `gate::tests` (20), `rate::bucket_tests`, `retry::tests`,
  `queue::tests` (per-supplier isolation, rate limit, priority, shutdown,
  capacity, stats).
- Live, no mocks: `tests/providers` (contract per supplier) and
  `tests/interference` (one supplier cannot affect another, including
  `saturating_one_providers_gate_affects_only_that_provider`). Run with
  `scripts/test-providers.sh`.
