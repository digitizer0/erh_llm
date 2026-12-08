//! Bounded, prioritized admission gate - one per provider.
//!
//! All surfaces (web UI, Ollama facade, OpenAI `/v1`) reach the same shared
//! `NativeModel` through `ModelCache`. llama.cpp generation is serialized by the
//! model's internal `generation_lock` because two concurrent generations would
//! stack two KV caches in VRAM. That lock alone leaves a second request waiting
//! with no queue position, no timeout, no priority and no back-pressure — a
//! runaway think loop (tens of seconds) wedges every surface behind it.
//!
//! [`GenerationGate`] sits above that lock:
//!
//! - **Bounded waiting room** — at most [`GenerationGateConfig::capacity`]
//!   requests may wait; the next caller gets [`ErhLlmError::QueueFull`] (which a
//!   facade maps to 503) instead of queueing forever.
//! - **Priority** — [`Priority::Interactive`] (human turns: web UI, facade
//!   chat) is served before [`Priority::Batch`] (ingestion, harvesters,
//!   teacher runs). Within one priority, FIFO order is kept.
//! - **Timeout** — a request that does not get its turn within
//!   [`GenerationGateConfig::max_wait`] fails with [`ErhLlmError::TimeoutError`].
//! - **Cancellation** — dropping the [`acquire`](GenerationGate::acquire)
//!   future (client went away while queued) or the granted
//!   [`GenerationWaiter`] (generation finished/aborted) frees the slot for the
//!   next waiter automatically. Setting the caller's flag passed to
//!   [`acquire_with_stop`](GenerationGate::acquire_with_stop) while queued
//!   returns [`ErhLlmError::Cancelled`] within ~50 ms. The gate does not stop a
//!   running generation itself: streaming generation loops poll the caller's
//!   flag (`Query::cancel`); the blocking native path polls the turn's own
//!   [`GenerationWaiter::stop_flag`], which its awaiter sets when the caller
//!   cancels or goes away. Native callers move the waiter into the blocking
//!   generation task so the slot is freed only when llama.cpp has stopped.
//!
//! The gate does not execute anything; callers acquire a turn, run the model
//! call under the model's own `generation_lock` as before, then drop the
//! waiter.
//!
//! # One gate per provider
//!
//! Every [`Query`](crate::Query) call is admitted through the gate of the
//! provider it targets ([`provider_gate`]), and gates are fully independent:
//! a saturated or rate-limited gate delays only its own provider.
//!
//! | Provider | Default limits |
//! |---|---|
//! | Native | one turn at a time, no rate limit (one local model) |
//! | Ollama | 2 at a time, no rate limit (the server also queues) |
//! | Mistral, Anthropic | 8 at a time, no rate limit (throttling is retried instead) |
//!
//! A gate can also enforce a real rate limit
//! ([`GenerationGateConfig::requests_per_minute`] with a burst allowance) and a
//! concurrency cap ([`GenerationGateConfig::max_concurrent`]). Install your own
//! limits once at startup with [`install_provider_gate`] (or
//! [`install_global_gate`] for Native).
//!
//! The gate is passive - it spawns no task - so it works across tokio
//! runtimes and can hold streaming calls that borrow from their caller.

use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::errors::{ErhLlmError, Result};
use crate::rate::TokenBucket;

/// How often a queued request re-checks its caller's cancel flag.
const CANCEL_POLL: Duration = Duration::from_millis(50);

/// Request priority: interactive traffic is served before batch work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Priority {
    /// Batch/offline work: memory ingestion, code harvesters, teacher runs.
    /// Served last; may be starved by interactive traffic by design.
    Batch,
    /// Interactive human turns: web UI chat, facade `/api/chat`, `/v1` chat.
    /// Served first.
    Interactive,
}

impl Default for Priority {
    fn default() -> Self {
        Priority::Interactive
    }
}

/// State shared between the gate's queue entry and the caller's handle.
#[derive(Debug, Default)]
struct Shared {
    /// Set when this request's turn has been granted.
    granted: AtomicBool,
    /// Gate-owned flag: set when the request is abandoned (dropped while
    /// queued, timed out, or its granted turn released). Never shared with the
    /// caller, so a finished or timed-out request cannot poison a reused
    /// caller-side cancel flag.
    stop: Arc<AtomicBool>,
    /// Caller-supplied cancel flag (e.g. a `Query`'s). Read-only for the gate:
    /// a set flag makes the queue entry count as stopped.
    external: Arc<AtomicBool>,
    /// Wakes the queued future when its turn arrives.
    notify: tokio::sync::Notify,
}

impl Shared {
    /// True when either the gate or the caller requested this request to stop.
    fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire) || self.external.load(Ordering::Acquire)
    }
}

/// One entry in the waiting heap.
#[derive(Debug)]
struct Waiter {
    priority: Priority,
    /// FIFO sequence within a priority class.
    seq: u64,
    shared: Arc<Shared>,
}

impl PartialEq for Waiter {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Waiter {}

impl PartialOrd for Waiter {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Waiter {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // BinaryHeap pops the *greatest* item first: higher priority first,
        // and within a priority the older (smaller seq) request first.
        self.priority
            .cmp(&other.priority)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

/// Configuration for a [`GenerationGate`].
#[derive(Debug, Clone)]
pub struct GenerationGateConfig {
    /// Maximum number of requests allowed to wait for a turn at once.
    /// Callers beyond this get [`ErhLlmError::QueueFull`].
    pub capacity: usize,
    /// Maximum time a request waits for its turn before
    /// [`ErhLlmError::TimeoutError`].
    pub max_wait: Duration,
    /// Maximum number of turns held at the same time (minimum 1).
    pub max_concurrent: usize,
    /// Sustained rate at which turns may be granted, per minute (`0` = unlimited).
    pub requests_per_minute: u32,
    /// How many turns may be granted back-to-back after an idle period when a
    /// rate limit is set (minimum 1).
    pub burst_size: usize,
}

impl Default for GenerationGateConfig {
    fn default() -> Self {
        Self {
            capacity: 8,
            max_wait: Duration::from_secs(120),
            max_concurrent: 1,
            requests_per_minute: 0,
            burst_size: 10,
        }
    }
}

/// State guarded by the gate's mutex.
#[derive(Debug, Default)]
struct GateState {
    /// Queued waiters, ordered by (priority, FIFO seq).
    heap: BinaryHeap<Waiter>,
    /// Turns currently held (a granted request that has not released yet).
    in_flight: usize,
    /// Monotonic FIFO counter.
    next_seq: u64,
}

/// Bounded, prioritized admission gate for model generation.
///
/// See the [module docs](self) for the design rationale.
#[derive(Debug)]
pub struct GenerationGate {
    state: Mutex<GateState>,
    config: GenerationGateConfig,
    /// Rate limiter for grants; unlimited when `requests_per_minute` is 0.
    bucket: TokenBucket,
}

impl GenerationGate {
    /// Creates a gate with the given configuration.
    ///
    /// # Parameters
    /// * `config` – capacity and max wait configuration.
    pub fn new(config: GenerationGateConfig) -> Self {
        let bucket = TokenBucket::new(config.requests_per_minute, config.burst_size);
        Self {
            state: Mutex::new(GateState::default()),
            config,
            bucket,
        }
    }

    /// The most turns that may be held at once.
    fn max_concurrent(&self) -> usize {
        self.config.max_concurrent.max(1)
    }

    /// The gate's configuration.
    pub fn config(&self) -> &GenerationGateConfig {
        &self.config
    }

    /// Drops queue entries whose callers went away, freeing their slots.
    fn reap_stopped(state: &mut GateState) {
        if !state.heap.iter().any(|w| w.shared.is_stopped()) {
            return;
        }
        let mut live: Vec<Waiter> = Vec::with_capacity(state.heap.len());
        for w in state.heap.drain() {
            if !w.shared.is_stopped() {
                live.push(w);
            }
        }
        for w in live {
            state.heap.push(w);
        }
    }

    /// Grants turns to the best live waiters, skipping stopped ones.
    ///
    /// A turn is granted only while fewer than `max_concurrent` are held (so a
    /// waiter timing out or being cancelled can never admit an extra holder)
    /// and, when a rate limit is set, only if the token bucket has a token.
    /// With no token the waiters stay queued; each waiting future re-runs this
    /// when the next token is due, so no background task is needed.
    fn grant_next(&self, state: &mut GateState) {
        while state.in_flight < self.max_concurrent() {
            while state.heap.peek().is_some_and(|top| top.shared.is_stopped()) {
                state.heap.pop();
            }
            if state.heap.is_empty() || !self.bucket.try_take().is_zero() {
                return;
            }
            let Some(w) = state.heap.pop() else { return };
            w.shared.granted.store(true, Ordering::Release);
            state.in_flight += 1;
            w.shared.notify.notify_one();
        }
    }

    /// Acquires a generation turn, waiting up to `max_wait`.
    ///
    /// Dropping the returned future while waiting cancels the request (the
    /// queue entry is marked stopped and reaped by the next gate operation).
    ///
    /// # Parameters
    /// * `priority` – the request's priority class.
    ///
    /// # Returns
    /// A granted [`GenerationWaiter`] (generation may start; drop it when
    /// done to free the turn), or [`ErhLlmError::QueueFull`] when the waiting
    /// room is full, or [`ErhLlmError::TimeoutError`] when the turn does not
    /// arrive within `max_wait`.
    pub async fn acquire(
        self: &Arc<Self>,
        priority: Priority,
    ) -> Result<GenerationWaiter> {
        self.acquire_with_stop(priority, Arc::new(AtomicBool::new(false)))
            .await
    }

    /// Like [`GenerationGate::acquire`], but the request uses a caller-supplied
    /// stop flag.
    ///
    /// The flag is shared between the queue entry, the granted turn and the
    /// caller (e.g. a `Query`'s own cancel flag), so either side can stop the
    /// request: the caller sets it explicitly, dropping the acquire future or
    /// the granted waiter sets it automatically.
    pub async fn acquire_with_stop(
        self: &Arc<Self>,
        priority: Priority,
        stop: Arc<AtomicBool>,
    ) -> Result<GenerationWaiter> {
        let shared = Arc::new(Shared {
            external: stop,
            ..Shared::default()
        });

        // Marks the queue entry stopped if this future is dropped mid-wait.
        // Created only once the request is actually queued — a fast-path grant
        // must not run with the guard alive (its Drop would set `stop`, making
        // a live generation look cancelled).
        struct QueueGuard {
            shared: Arc<Shared>,
            gate: Arc<GenerationGate>,
            /// Cleared once the turn is handed to a `GenerationWaiter`.
            armed: bool,
        }
        impl Drop for QueueGuard {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                // Mark the entry stopped (reaped by the next gate operation).
                // If the turn was granted before this future observed it, the
                // grant already counted as in flight and nobody else will
                // release it — do so here or the gate wedges forever.
                self.shared.stop.store(true, Ordering::Release);
                // Checked under the state lock: grants happen under it too, so
                // a grant cannot slip between the stop store and this check.
                let mut state = self
                    .gate
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if self.shared.granted.load(Ordering::Acquire) {
                    state.in_flight = state.in_flight.saturating_sub(1);
                }
                GenerationGate::reap_stopped(&mut state);
                self.gate.grant_next(&mut state);
            }
        }
        let mut guard = None;

        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Self::reap_stopped(&mut state);

            if state.in_flight < self.max_concurrent()
                && state.heap.is_empty()
                && self.bucket.try_take().is_zero()
            {
                // Fast path: a free slot, nobody ahead and a rate token — go now.
                shared.granted.store(true, Ordering::Release);
                state.in_flight += 1;
                return Ok(GenerationWaiter {
                    gate: Arc::clone(self),
                    shared,
                });
            }

            if state.heap.len() >= self.config.capacity {
                return Err(ErhLlmError::QueueFull);
            }

            let seq = state.next_seq;
            state.heap.push(Waiter {
                priority,
                seq,
                shared: Arc::clone(&shared),
            });
            state.next_seq = seq + 1;
            guard = Some(QueueGuard {
                shared: Arc::clone(&shared),
                gate: Arc::clone(self),
                armed: true,
            });
        }

        // Wait for the turn, bounded by max_wait. Checking `granted` under
        // the lock after each wake closes the notify/grant race.
        let deadline = Instant::now() + self.config.max_wait;
        let mut guard = guard.expect("queued request must have a guard");
        loop {
            // Whenever a waiter wakes (release, rate token due, timeout) it also
            // drives the grants, so a token becoming available needs no timer task.
            let rate_wait = {
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                Self::reap_stopped(&mut state);
                self.grant_next(&mut state);
                if !shared.granted.load(Ordering::Acquire)
                    && state.in_flight < self.max_concurrent()
                {
                    // A slot is free but no token: wake when the next is due.
                    // Zero means unlimited (or a token is ready), so no timed wake.
                    let due = self.bucket.wait_time();
                    (!due.is_zero()).then(|| due.max(Duration::from_millis(1)))
                } else {
                    None
                }
            };
            {
                let _state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if shared.granted.load(Ordering::Acquire) {
                    guard.armed = false; // granted: the waiter owns the turn now
                    return Ok(GenerationWaiter {
                        gate: Arc::clone(self),
                        shared,
                    });
                }
            }
            // The caller cancelled while queued (e.g. client disconnect): leave now
            // instead of sleeping out `max_wait`. The guard's Drop reaps the entry.
            if shared.external.load(Ordering::Acquire) {
                return Err(ErhLlmError::Cancelled);
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                // Timed out. The guard's Drop (on return) marks the entry
                // stopped; grant the turn to the next waiter if we were it.
                shared.stop.store(true, Ordering::Release);
                let mut state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                // We may have been granted between the last check and here.
                if shared.granted.load(Ordering::Acquire) {
                    // The turn arrived in the race window: honour the grant
                    // instead of leaking an in-flight slot. Clear the stop
                    // flag set above: this turn is live.
                    shared.stop.store(false, Ordering::Release);
                    guard.armed = false;
                    return Ok(GenerationWaiter {
                        gate: Arc::clone(self),
                        shared,
                    });
                }
                Self::reap_stopped(&mut state);
                self.grant_next(&mut state);
                return Err(ErhLlmError::TimeoutError(
                    "timed out waiting for a generation slot".to_string(),
                ));
            }
            let notified = shared.notify.notified();
            // The caller's cancel flag is a plain atomic with no wake-up, so poll it.
            let nap = rate_wait.map_or(remaining, |w| w.min(remaining)).min(CANCEL_POLL);
            let _ = tokio::time::timeout(nap, notified).await;
        }
    }

    /// Cheap probe: would a new request be admitted right now?
    ///
    /// Used by streaming handlers to answer 503 *before* the first chunk:
    /// once an SSE/NDJSON stream has started, errors can only be delivered
    /// in-band. Racy by nature (the queue may fill between probe and the
    /// actual `acquire`), but the gate itself always enforces the bound —
    /// the probe only picks between "503 now" and "in-band error later".
    pub fn has_capacity(&self) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Self::reap_stopped(&mut state);
        // A request is admitted if it would run immediately or fit in the
        // waiting room.
        state.in_flight < self.max_concurrent() || state.heap.len() < self.config.capacity
    }

    /// Releases a held turn and wakes the next waiter.
    fn release_turn(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.in_flight = state.in_flight.saturating_sub(1);
        Self::reap_stopped(&mut state);
        self.grant_next(&mut state);
    }
}

/// A granted generation turn.
///
/// Dropping the waiter releases the turn (waking the next queued request) and
/// sets the gate-owned stop flag ([`GenerationWaiter::stop_flag`]). Streaming
/// generation loops in this crate poll the *caller's* flag (`Query::cancel`),
/// not this one; the blocking native path hands [`GenerationWaiter::stop_flag`]
/// to its loop to get drop-to-stop, and any other caller that wants that must
/// do the same. Hold the waiter for exactly as long as generation runs.
#[derive(Debug)]
pub struct GenerationWaiter {
    gate: Arc<GenerationGate>,
    shared: Arc<Shared>,
}

impl GenerationWaiter {
    /// A clone of the per-request stop flag, checked between generated tokens.
    ///
    /// Store it next to the generation loop and set it (e.g. when the client
    /// disconnects) to make the loop abort at its next token boundary.
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shared.stop)
    }

    /// Whether the caller requested this generation to stop.
    pub fn is_stopped(&self) -> bool {
        self.shared.is_stopped()
    }
}

impl Drop for GenerationWaiter {
    fn drop(&mut self) {
        // Stop any in-flight generation still polling this request's flag.
        self.shared.stop.store(true, Ordering::Release);
        self.gate.release_turn();
    }
}

/// The providers [`Query`](crate::Query) can talk to. Each has its own gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Provider {
    /// The local llama.cpp model: one turn at a time.
    Native,
    /// An Ollama server.
    Ollama,
    /// The Mistral cloud API.
    Mistral,
    /// The Anthropic cloud API.
    Anthropic,
    /// An OpenAI-compatible server (llama-server, vLLM, the OpenAI API, ...).
    OpenAi,
}

impl Provider {
    /// Every provider, in a stable order.
    pub const ALL: [Provider; 5] = [
        Provider::Native,
        Provider::Ollama,
        Provider::Mistral,
        Provider::Anthropic,
        Provider::OpenAi,
    ];

    /// Lower-case provider name (`"native"`, `"ollama"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Provider::Native => "native",
            Provider::Ollama => "ollama",
            Provider::Mistral => "mistral",
            Provider::Anthropic => "anthropic",
            Provider::OpenAi => "openai",
        }
    }

    /// The limits a provider's gate uses unless [`install_provider_gate`] sets
    /// others: Native one turn at a time; Ollama two at a time (its server
    /// queues the rest); the cloud APIs eight at a time with no client-side
    /// rate limit (throttled calls are retried by the provider client instead).
    pub fn default_gate_config(self) -> GenerationGateConfig {
        match self {
            Provider::Native => GenerationGateConfig::default(),
            Provider::Ollama => GenerationGateConfig {
                capacity: 64,
                max_wait: Duration::from_secs(300),
                max_concurrent: 2,
                ..GenerationGateConfig::default()
            },
            Provider::Mistral | Provider::Anthropic | Provider::OpenAi => GenerationGateConfig {
                capacity: 64,
                max_wait: Duration::from_secs(120),
                max_concurrent: 8,
                ..GenerationGateConfig::default()
            },
        }
    }

    /// The process-wide slot holding this provider's gate.
    fn slot(self) -> &'static OnceLock<Arc<GenerationGate>> {
        static NATIVE: OnceLock<Arc<GenerationGate>> = OnceLock::new();
        static OLLAMA: OnceLock<Arc<GenerationGate>> = OnceLock::new();
        static MISTRAL: OnceLock<Arc<GenerationGate>> = OnceLock::new();
        static ANTHROPIC: OnceLock<Arc<GenerationGate>> = OnceLock::new();
        static OPENAI: OnceLock<Arc<GenerationGate>> = OnceLock::new();
        match self {
            Provider::Native => &NATIVE,
            Provider::Ollama => &OLLAMA,
            Provider::Mistral => &MISTRAL,
            Provider::Anthropic => &ANTHROPIC,
            Provider::OpenAi => &OPENAI,
        }
    }
}

/// Installs the process-wide gate for one provider.
///
/// Call once at startup, before the first query. If a gate is already
/// installed (or was created on first use by [`provider_gate`]), the existing
/// one is kept and an error is returned - the gate must not change mid-flight
/// because queued waiters would no longer share state with new requests.
///
/// # Parameters
/// * `provider` - the provider whose gate to set.
/// * `gate` - the gate to install.
pub fn install_provider_gate(
    provider: Provider,
    gate: GenerationGate,
) -> std::result::Result<(), ErhLlmError> {
    provider.slot().set(Arc::new(gate)).map_err(|_| {
        ErhLlmError::ConfigError(format!("{} gate already installed", provider.name()))
    })
}

/// Returns the process-wide gate of `provider`, creating one with
/// [`Provider::default_gate_config`] on first use.
pub fn provider_gate(provider: Provider) -> Arc<GenerationGate> {
    provider
        .slot()
        .get_or_init(|| Arc::new(GenerationGate::new(provider.default_gate_config())))
        .clone()
}

/// Installs the process-wide gate for the native provider.
///
/// Same as [`install_provider_gate`] with [`Provider::Native`].
///
/// # Parameters
/// * `gate` - the gate to install.
pub fn install_global_gate(gate: GenerationGate) -> std::result::Result<(), ErhLlmError> {
    install_provider_gate(Provider::Native, gate)
}

/// Returns the native provider's gate, creating a default-configured one on
/// first use if [`install_global_gate`] was never called.
pub fn global_gate() -> Arc<GenerationGate> {
    provider_gate(Provider::Native)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    fn gate(capacity: usize, max_wait: Duration) -> Arc<GenerationGate> {
        Arc::new(GenerationGate::new(GenerationGateConfig { capacity, max_wait, ..Default::default() }))
    }

    /// With no contention, acquire grants immediately.
    #[tokio::test]
    async fn fast_path_grants_immediately() {
        let g = gate(2, Duration::from_secs(1));
        let w = g.acquire(Priority::Interactive).await.expect("grant");
        assert!(!w.is_stopped());
        drop(w);
    }

    /// A second request queues behind the first and is granted on release.
    #[tokio::test]
    async fn second_request_waits_for_release() {
        let g = gate(2, Duration::from_secs(5));
        let w1 = g.acquire(Priority::Interactive).await.expect("first grant");

        let second = tokio::spawn({
            let g = Arc::clone(&g);
            async move {
                let w = g.acquire(Priority::Interactive).await.expect("second grant");
                drop(w);
            }
        });

        // Give the second request time to queue; it must not complete while
        // the first turn is held.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!second.is_finished(), "second must wait while first is held");

        drop(w1); // release the turn
        tokio::time::timeout(Duration::from_secs(5), second)
            .await
            .expect("second completes after release");
    }

    /// Beyond capacity, acquire fails fast with QueueFull.
    #[tokio::test]
    async fn queue_full_rejects() {
        let g = gate(1, Duration::from_secs(1));
        let _held = g.acquire(Priority::Interactive).await.expect("first");
        // One waiting slot.
        let queued = tokio::spawn({
            let g = Arc::clone(&g);
            async move { g.acquire(Priority::Interactive).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Waiting room now full (capacity 1).
        match g.acquire(Priority::Interactive).await {
            Err(ErhLlmError::QueueFull) => {}
            other => panic!("expected QueueFull, got {other:?}"),
        }
        drop(queued);
    }

    /// A queued request that never gets its turn times out with TimeoutError.
    #[tokio::test]
    async fn wait_times_out() {
        let g = gate(4, Duration::from_millis(100));
        let _held = g.acquire(Priority::Interactive).await.expect("first");
        match g.acquire(Priority::Interactive).await {
            Err(ErhLlmError::TimeoutError(_)) => {}
            other => panic!("expected TimeoutError, got {other:?}"),
        }
    }

    /// Interactive requests are granted before batch requests that queued
    /// earlier; FIFO holds within a priority class.
    #[tokio::test]
    async fn interactive_preempts_batch() {
        let g = gate(8, Duration::from_secs(5));
        let _held = g.acquire(Priority::Interactive).await.expect("held");

        // Record the order in which waiters are granted their turn.
        let order: Arc<StdMutex<Vec<&'static str>>> = Arc::new(StdMutex::new(Vec::new()));

        let spawn_waiter = |name: &'static str, prio: Priority| {
            let g = Arc::clone(&g);
            let order = Arc::clone(&order);
            async move {
                let w = g.acquire(prio).await.expect("grant");
                order.lock().unwrap().push(name);
                // Hold the turn briefly so the next grant happens only on drop.
                tokio::time::sleep(Duration::from_millis(20)).await;
                drop(w);
            }
        };

        let batch1 = tokio::spawn(spawn_waiter("batch1", Priority::Batch));
        let batch2 = tokio::spawn(spawn_waiter("batch2", Priority::Batch));
        tokio::time::sleep(Duration::from_millis(50)).await; // both queued
        let interactive = tokio::spawn(spawn_waiter("interactive", Priority::Interactive));
        tokio::time::sleep(Duration::from_millis(50)).await; // queued behind

        drop(_held);
        for handle in [batch1, batch2, interactive] {
            tokio::time::timeout(Duration::from_secs(5), handle)
                .await
                .expect("waiter completes")
                .expect("grant ok");
        }

        let order = order.lock().unwrap();
        assert_eq!(
            order.first().copied(),
            Some("interactive"),
            "interactive must be granted first, got {order:?}"
        );
        assert_eq!(
            order.get(1).copied(),
            Some("batch1"),
            "FIFO within batch: batch1 queued before batch2, got {order:?}"
        );
    }

    /// Dropping an acquire future mid-wait frees the queue slot for the next
    /// caller (the stopped entry is reaped instead of counting against
    /// capacity).
    #[tokio::test]
    async fn dropped_waiter_frees_slot() {
        let g = gate(1, Duration::from_millis(200));
        let _held = g.acquire(Priority::Interactive).await.expect("held");

        // Queue one and drop it mid-wait.
        let queued = tokio::spawn({
            let g = Arc::clone(&g);
            async move { g.acquire(Priority::Interactive).await }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        queued.abort(); // drops the acquire future → guard marks entry stopped
        tokio::time::sleep(Duration::from_millis(50)).await;

        // The stopped entry must not consume the capacity slot: a new request
        // is *accepted* (queued — the first turn is still held, so it will
        // time out) rather than rejected with QueueFull.
        match g.acquire(Priority::Interactive).await {
            Err(ErhLlmError::TimeoutError(_)) => {} // accepted, waited, timed out
            Err(ErhLlmError::QueueFull) => panic!("stopped entry still held the capacity slot"),
            other => panic!("expected TimeoutError (accepted then timed out), got {other:?}"),
        }
    }

    /// Setting the caller's cancel flag while queued returns `Cancelled` promptly
    /// (not after `max_wait`) and frees the waiting-room slot.
    #[tokio::test]
    async fn queued_cancel_returns_promptly() {
        let g = gate(1, Duration::from_secs(30));
        let _held = g.acquire(Priority::Interactive).await.expect("first");
        let flag = Arc::new(AtomicBool::new(false));
        let queued = tokio::spawn({
            let (g, flag) = (Arc::clone(&g), Arc::clone(&flag));
            async move { g.acquire_with_stop(Priority::Interactive, flag).await }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        flag.store(true, Ordering::Release);
        let started = Instant::now();
        let res = tokio::time::timeout(Duration::from_secs(2), queued)
            .await
            .expect("cancel must not wait for max_wait")
            .expect("join");
        assert!(matches!(res, Err(ErhLlmError::Cancelled)), "got {res:?}");
        assert!(started.elapsed() < Duration::from_secs(1));
        // The slot in the (capacity 1) waiting room is free again.
        let again = tokio::spawn({
            let g = Arc::clone(&g);
            async move { g.acquire(Priority::Interactive).await }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(!again.is_finished(), "should be queued, not rejected");
        again.abort();
    }

    /// A waiter whose generation handle is dropped releases the turn for the
    /// next waiter (drop-based release).
    #[tokio::test]
    async fn release_on_drop_wakes_next() {
        let g = gate(4, Duration::from_secs(5));
        let w1 = g.acquire(Priority::Interactive).await.expect("first");

        let second = tokio::spawn({
            let g = Arc::clone(&g);
            async move {
                let w = g.acquire(Priority::Interactive).await.expect("second");
                drop(w);
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        drop(w1);
        tokio::time::timeout(Duration::from_secs(5), second)
            .await
            .expect("next waiter granted after drop");
    }

    /// A waiter timing out while another request holds the turn must not admit a
    /// second concurrent holder.
    #[tokio::test]
    async fn timeout_does_not_double_grant() {
        let g = gate(4, Duration::from_millis(100));
        let held = g.acquire(Priority::Interactive).await.expect("held");
        let a = tokio::spawn({ let g = Arc::clone(&g); async move { g.acquire(Priority::Interactive).await } });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let b = tokio::spawn({ let g = Arc::clone(&g); async move { g.acquire(Priority::Interactive).await } });
        // `a` times out first; `b` must not be granted while `held` is alive.
        assert!(matches!(a.await.unwrap(), Err(ErhLlmError::TimeoutError(_))));
        assert!(matches!(b.await.unwrap(), Err(ErhLlmError::TimeoutError(_))));
        drop(held);
        assert!(g.acquire(Priority::Interactive).await.is_ok());
    }

    /// A grant that races with the acquire future being dropped must not leak the turn.
    #[tokio::test]
    async fn dropped_after_grant_releases_turn() {
        let g = gate(4, Duration::from_secs(5));
        let held = g.acquire(Priority::Interactive).await.expect("held");
        let queued = tokio::spawn({ let g = Arc::clone(&g); async move { g.acquire(Priority::Interactive).await } });
        tokio::time::sleep(Duration::from_millis(30)).await;
        drop(held); // grants `queued`
        queued.abort(); // dropped before (or just after) it observes the grant
        let _ = queued.await;
        let next = tokio::time::timeout(Duration::from_secs(1), g.acquire(Priority::Interactive)).await;
        assert!(matches!(next, Ok(Ok(_))), "gate wedged: {next:?}");
    }

    /// The gate never writes to the caller's cancel flag.
    #[tokio::test]
    async fn caller_flag_is_not_poisoned() {
        let g = gate(2, Duration::from_secs(1));
        let flag = Arc::new(AtomicBool::new(false));
        let w = g.acquire_with_stop(Priority::Interactive, Arc::clone(&flag)).await.expect("grant");
        drop(w);
        assert!(!flag.load(Ordering::Acquire));
    }

    // ── concurrency cap, rate limit, per-provider registry ───────────────────

    /// A gate allowing `max_concurrent` turns and `rpm` grants per minute.
    fn limited(max_concurrent: usize, rpm: u32, burst: usize) -> Arc<GenerationGate> {
        Arc::new(GenerationGate::new(GenerationGateConfig {
            capacity: 32,
            max_wait: Duration::from_secs(10),
            max_concurrent,
            requests_per_minute: rpm,
            burst_size: burst,
        }))
    }

    /// `max_concurrent` turns run together; the next one waits for a release.
    #[tokio::test]
    async fn concurrency_cap_admits_n_holders() {
        let g = limited(3, 0, 1);
        let a = g.acquire(Priority::Interactive).await.unwrap();
        let _b = g.acquire(Priority::Interactive).await.unwrap();
        let _c = g.acquire(Priority::Interactive).await.unwrap();

        let g2 = Arc::clone(&g);
        let fourth = tokio::spawn(async move { g2.acquire(Priority::Interactive).await.map(|_| ()) });
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!fourth.is_finished(), "a fourth turn must wait while three are held");

        drop(a);
        tokio::time::timeout(Duration::from_secs(2), fourth)
            .await
            .expect("fourth never granted after a release")
            .unwrap()
            .unwrap();
    }

    /// A freed slot goes to the highest-priority waiter even with several slots.
    #[tokio::test]
    async fn priority_still_orders_waiters_with_several_slots() {
        let g = limited(2, 0, 1);
        let a = g.acquire(Priority::Interactive).await.unwrap();
        let _b = g.acquire(Priority::Interactive).await.unwrap();

        let order = Arc::new(StdMutex::new(Vec::<&'static str>::new()));
        let mut tasks = Vec::new();
        for (name, prio) in [("batch", Priority::Batch), ("interactive", Priority::Interactive)] {
            let (g, order) = (Arc::clone(&g), Arc::clone(&order));
            tasks.push(tokio::spawn(async move {
                let turn = g.acquire(prio).await.unwrap();
                order.lock().unwrap().push(name);
                drop(turn);
            }));
            tokio::time::sleep(Duration::from_millis(30)).await;
        }
        drop(a); // one slot frees: interactive must take it before batch
        for t in tasks {
            tokio::time::timeout(Duration::from_secs(2), t).await.unwrap().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), ["interactive", "batch"]);
    }

    /// Past the burst, grants are spaced by the rate limit even with free slots.
    #[tokio::test]
    async fn rate_limit_spaces_out_grants() {
        // 600 rpm = one grant per 100 ms, burst 1, plenty of concurrency.
        let g = limited(10, 600, 1);
        let started = Instant::now();
        let mut times = Vec::new();
        let mut held = Vec::new();
        for _ in 0..4 {
            held.push(g.acquire(Priority::Interactive).await.unwrap());
            times.push(started.elapsed());
        }
        let total = started.elapsed();
        assert!(total >= Duration::from_millis(270), "4 grants at 600 rpm took only {total:?}");
        assert!(total < Duration::from_millis(900), "rate limit far too slow: {total:?}");
        for pair in times.windows(2) {
            assert!(pair[1] - pair[0] >= Duration::from_millis(80), "grants too close: {times:?}");
        }
    }

    /// Waiters queued together are released one token at a time - nothing but the
    /// waiting futures themselves drives the refill (the gate has no timer task).
    #[tokio::test]
    async fn rate_limit_releases_queued_waiters_one_token_at_a_time() {
        let g = limited(10, 600, 1);
        let started = Instant::now();
        let mut tasks = Vec::new();
        for _ in 0..4 {
            let g = Arc::clone(&g);
            tasks.push(tokio::spawn(async move {
                let turn = g.acquire(Priority::Interactive).await.unwrap();
                let at = started.elapsed();
                drop(turn);
                at
            }));
        }
        let mut times = Vec::new();
        for t in tasks {
            times.push(tokio::time::timeout(Duration::from_secs(5), t).await.unwrap().unwrap());
        }
        times.sort();
        assert!(times[3] >= Duration::from_millis(270), "{times:?}");
        for pair in times.windows(2).skip(1) {
            assert!(pair[1] - pair[0] >= Duration::from_millis(70), "grants too close: {times:?}");
        }
    }

    /// An idle gate allows a burst back-to-back, then limits.
    #[tokio::test]
    async fn burst_goes_through_immediately() {
        let g = limited(10, 60, 3); // 1 token per second after the burst
        let started = Instant::now();
        let mut held = Vec::new();
        for _ in 0..3 {
            held.push(g.acquire(Priority::Interactive).await.unwrap());
        }
        assert!(started.elapsed() < Duration::from_millis(100), "burst was throttled");

        let g2 = Arc::clone(&g);
        let fourth = tokio::spawn(async move { g2.acquire(Priority::Interactive).await.map(|_| ()) });
        tokio::time::sleep(Duration::from_millis(200)).await;
        assert!(!fourth.is_finished(), "the fourth must wait for a token");
        fourth.abort();
    }

    /// A rate-limited wait still honours `max_wait`.
    #[tokio::test]
    async fn rate_limited_wait_times_out() {
        let g = Arc::new(GenerationGate::new(GenerationGateConfig {
            capacity: 4,
            max_wait: Duration::from_millis(200),
            max_concurrent: 4,
            requests_per_minute: 6, // one token per 10 s
            burst_size: 1,
        }));
        let _first = g.acquire(Priority::Interactive).await.unwrap();
        let err = g.acquire(Priority::Interactive).await.err().expect("must time out");
        assert!(matches!(err, ErhLlmError::TimeoutError(_)), "{err:?}");
    }

    /// `has_capacity` reflects the concurrency cap.
    #[tokio::test]
    async fn has_capacity_follows_the_cap() {
        let g = Arc::new(GenerationGate::new(GenerationGateConfig {
            capacity: 1,
            max_wait: Duration::from_secs(5),
            max_concurrent: 2,
            ..GenerationGateConfig::default()
        }));
        let _a = g.acquire(Priority::Interactive).await.unwrap();
        assert!(g.has_capacity());
        let _b = g.acquire(Priority::Interactive).await.unwrap();
        assert!(g.has_capacity(), "one waiter still fits in the waiting room");
        let g2 = Arc::clone(&g);
        let _waiting = tokio::spawn(async move { g2.acquire(Priority::Interactive).await.map(|_| ()) });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!g.has_capacity(), "slots and waiting room are both full");
    }

    /// Every provider has its own gate; Native's is the long-standing global gate.
    #[test]
    fn each_provider_has_its_own_gate() {
        for (i, a) in Provider::ALL.iter().enumerate() {
            for (j, b) in Provider::ALL.iter().enumerate() {
                assert_eq!(
                    i == j,
                    Arc::ptr_eq(&provider_gate(*a), &provider_gate(*b)),
                    "{} vs {}",
                    a.name(),
                    b.name()
                );
            }
        }
        assert!(Arc::ptr_eq(&global_gate(), &provider_gate(Provider::Native)));
    }

    /// Defaults: Native serial; Ollama 2; cloud 8; nobody rate limited by default.
    #[test]
    fn provider_default_limits() {
        let cfg = |p: Provider| p.default_gate_config();
        assert_eq!(cfg(Provider::Native).max_concurrent, 1);
        assert_eq!(cfg(Provider::Ollama).max_concurrent, 2);
        assert_eq!(cfg(Provider::Mistral).max_concurrent, 8);
        assert_eq!(cfg(Provider::Anthropic).max_concurrent, 8);
        assert_eq!(cfg(Provider::OpenAi).max_concurrent, 8);
        for p in Provider::ALL {
            assert_eq!(cfg(p).requests_per_minute, 0, "{} must not be rate limited by default", p.name());
        }
    }

    /// A saturated gate delays only its own provider.
    #[tokio::test]
    async fn gates_are_independent() {
        let slow = limited(1, 0, 1);
        let other = limited(1, 0, 1);
        let _held = slow.acquire(Priority::Interactive).await.unwrap();

        // `slow` is occupied, `other` is untouched and grants at once.
        let started = Instant::now();
        let _turn = other.acquire(Priority::Interactive).await.unwrap();
        assert!(started.elapsed() < Duration::from_millis(50));
    }
}
