//! Bounded, prioritized admission gate for native model generation.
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
//!   next waiter automatically.
//!
//! The gate does not execute anything; callers acquire a turn, run the model
//! call under the model's own `generation_lock` as before, then drop the
//! waiter. One process-wide gate is installed via [`install_global_gate`] and
//! shared by every [`Query`](crate::Query) native arm.

use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::errors::{ErhLlmError, Result};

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
}

impl Default for GenerationGateConfig {
    fn default() -> Self {
        Self {
            capacity: 8,
            max_wait: Duration::from_secs(120),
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
}

impl GenerationGate {
    /// Creates a gate with the given configuration.
    ///
    /// # Parameters
    /// * `config` – capacity and max wait configuration.
    pub fn new(config: GenerationGateConfig) -> Self {
        Self {
            state: Mutex::new(GateState::default()),
            config,
        }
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

    /// Grants the freed turn to the next live waiter, skipping stopped ones.
    /// Only grants while no turn is held: generation is serialized, so a
    /// waiter timing out or being cancelled must not admit a second holder.
    fn grant_next(state: &mut GateState) {
        if state.in_flight > 0 {
            return;
        }
        while let Some(top) = state.heap.peek() {
            if top.shared.is_stopped() {
                state.heap.pop();
                continue;
            }
            let Some(w) = state.heap.pop() else { return };
            w.shared.granted.store(true, Ordering::Release);
            state.in_flight += 1;
            w.shared.notify.notify_one();
            return;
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
        }
        impl Drop for QueueGuard {
            fn drop(&mut self) {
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
                GenerationGate::grant_next(&mut state);
            }
        }
        let mut guard = None;

        {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            Self::reap_stopped(&mut state);

            if state.in_flight == 0 && state.heap.is_empty() {
                // Fast path: nothing running or queued — take the turn now.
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
            });
        }

        // Wait for the turn, bounded by max_wait. Checking `granted` under
        // the lock after each wake closes the notify/grant race.
        let deadline = Instant::now() + self.config.max_wait;
        let mut guard = guard.expect("queued request must have a guard");
        loop {
            {
                let _state = self
                    .state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if shared.granted.load(Ordering::Acquire) {
                    std::mem::forget(guard); // granted: guard must not stop us
                    return Ok(GenerationWaiter {
                        gate: Arc::clone(self),
                        shared,
                    });
                }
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
                    // instead of leaking an in-flight slot.
                    std::mem::forget(guard);
                    return Ok(GenerationWaiter {
                        gate: Arc::clone(self),
                        shared,
                    });
                }
                Self::reap_stopped(&mut state);
                Self::grant_next(&mut state);
                return Err(ErhLlmError::TimeoutError(
                    "timed out waiting for a generation slot".to_string(),
                ));
            }
            let notified = shared.notify.notified();
            let _ = tokio::time::timeout(remaining, notified).await;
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
        state.in_flight == 0 || state.heap.len() < self.config.capacity
    }

    /// Releases a held turn and wakes the next waiter.
    fn release_turn(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.in_flight = state.in_flight.saturating_sub(1);
        Self::reap_stopped(&mut state);
        Self::grant_next(&mut state);
    }
}

/// A granted generation turn.
///
/// Dropping the waiter releases the turn (waking the next queued request) and
/// sets the request's stop flag so an in-flight generation loop that polls it
/// aborts at its next token boundary — an abandoned request does not keep
/// burning GPU on a client that is already gone.
/// While generation runs, [`GenerationWaiter::stop_flag`] can be handed to the
/// generation loop for explicit cancellation (e.g. a client disconnect).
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

/// Process-wide gate shared by every `Query` native arm.
static GLOBAL_GATE: OnceLock<Arc<GenerationGate>> = OnceLock::new();

/// Installs the process-wide generation gate.
///
/// Call once at startup, before the first query. If a gate is already
/// installed (or was auto-created by [`global_gate`]), the existing one is
/// kept and an error is returned — the gate must not change mid-flight
/// because queued waiters would no longer share state with new requests.
///
/// # Parameters
/// * `gate` – the gate to install.
pub fn install_global_gate(gate: GenerationGate) -> std::result::Result<(), ErhLlmError> {
    GLOBAL_GATE
        .set(Arc::new(gate))
        .map_err(|_| ErhLlmError::ConfigError("generation gate already installed".to_string()))
}

/// Returns the process-wide generation gate, creating a default-configured one
/// on first use if [`install_global_gate`] was never called.
pub fn global_gate() -> Arc<GenerationGate> {
    GLOBAL_GATE
        .get_or_init(|| Arc::new(GenerationGate::new(GenerationGateConfig::default())))
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;
    use std::time::Duration;

    fn gate(capacity: usize, max_wait: Duration) -> Arc<GenerationGate> {
        Arc::new(GenerationGate::new(GenerationGateConfig { capacity, max_wait }))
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
}
