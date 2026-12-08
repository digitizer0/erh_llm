//! No-interference harness: one supplier must never affect another.
//!
//! Suppliers share process-global state (the native generation gate, the native
//! model cache, the tokio runtime), so these tests prove that
//!
//! * a saturated or busy native gate does not delay or fail Ollama/Mistral/Anthropic,
//! * a failing supplier does not fail the others,
//! * concurrent requests never leak context or history between suppliers,
//! * `Query::cancel` on one query touches nothing else,
//! * reusing queries while interleaving suppliers keeps every answer correct.
//!
//! Live backends, no mocks; configuration is the same as `tests/providers`
//! (see `TESTING.md`). This is its own test binary because some tests
//! deliberately saturate the process-global gate, and every test takes a
//! process-wide lock so they never overlap.

#[path = "../providers/common.rs"]
#[allow(dead_code)]
mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Once};
use std::time::Duration;

use erh_llm::gate::{
    global_gate, install_global_gate, provider_gate, GenerationGate, GenerationGateConfig, Priority,
    Provider,
};
use erh_llm::{ChatMessage, ErhLlmError, MyLlamaCppConfig, LLM};
use tokio::task::JoinSet;

use common::*;

/// Serialises the tests: they share the process-global gate and model cache.
static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Installs a small gate (capacity 4, 120 s wait): roomy enough for the concurrent
/// native queries other tests start, small enough to saturate cheaply.
/// Must run before anything touches `global_gate()`.
fn init_gate() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let _ = install_global_gate(GenerationGate::new(GenerationGateConfig {
            capacity: 4,
            max_wait: Duration::from_secs(120),
            ..GenerationGateConfig::default()
        }));
    });
}

/// Every configured backend.
fn configured() -> Vec<Target> {
    Backend::ALL.iter().filter_map(|b| target(*b)).collect()
}

/// Configured backends other than native.
fn non_native() -> Vec<Target> {
    configured()
        .into_iter()
        .filter(|t| t.backend != Backend::Native)
        .collect()
}

/// Returns at least `n` configured targets, or `None` after skipping (or panics
/// under `ERH_TEST_REQUIRE_ALL`).
fn at_least(n: usize, targets: Vec<Target>, what: &str) -> Option<Vec<Target>> {
    if targets.len() >= n {
        return Some(targets);
    }
    if require_all() {
        panic!("{what}: need {n} configured backend(s), have {} (ERH_TEST_REQUIRE_ALL)", targets.len());
    }
    eprintln!("SKIPPED: {what}: need {n} configured backend(s), have {}", targets.len());
    None
}

/// One query with optional context and history.
async fn ask(
    t: &Target,
    context: &str,
    history: Vec<ChatMessage>,
    prompt: &str,
) -> erh_llm::Result<String> {
    let mut q = query(t);
    if !context.is_empty() {
        q.context = context.to_string();
    }
    if !history.is_empty() {
        q = q.with_history(history);
    }
    q.setup.prompt = prompt.to_string();
    q.execute().await
}

const PONG: &str = "Reply with exactly one word: pong";

/// Asks every target for "pong" concurrently.
async fn all_pong(targets: &[Target]) -> Vec<(Backend, erh_llm::Result<String>)> {
    let mut set = JoinSet::new();
    for t in targets.iter().cloned() {
        set.spawn(async move { (t.backend, ask(&t, "", vec![], PONG).await) });
    }
    let mut out = Vec::new();
    while let Some(j) = set.join_next().await {
        out.push(j.expect("task panicked"));
    }
    out
}

/// Asserts every result is a successful "pong".
fn assert_all_pong(results: Vec<(Backend, erh_llm::Result<String>)>, why: &str) {
    for (b, r) in results {
        let out = r.unwrap_or_else(|e| panic!("{} was affected ({why}): {e}", b.name()));
        assert!(
            out.to_lowercase().contains("pong"),
            "{} gave a wrong answer ({why}): {out:?}",
            b.name()
        );
    }
}

/// A saturated native gate must not touch any other supplier.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn saturated_native_gate_does_not_block_other_suppliers() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(others) = at_least(1, non_native(), "gate saturation") else { return };

    let gate = global_gate();
    let held = gate.acquire(Priority::Interactive).await.expect("gate should be free");
    // Fill the whole waiting room behind the held turn.
    let waiters: Vec<_> = (0..gate.config().capacity)
        .map(|_| {
            let g = Arc::clone(&gate);
            tokio::spawn(async move { g.acquire(Priority::Interactive).await.map(|_| ()) })
        })
        .collect();
    tokio::time::sleep(Duration::from_millis(300)).await;

    let probe = gate.acquire(Priority::Interactive).await;
    assert!(
        matches!(probe, Err(ErhLlmError::QueueFull)),
        "precondition: gate must be saturated, got {:?}",
        probe.err()
    );

    // The suppliers that do not use the gate must be oblivious to it.
    assert_all_pong(all_pong(&others).await, "native gate saturated");

    // ...while native really is blocked by it (proves the gate was the cause).
    if let Some(native) = target(Backend::Native) {
        let err = ask(&native, "", vec![], PONG).await.expect_err("native must be gated");
        assert!(
            matches!(err, ErhLlmError::QueueFull | ErhLlmError::TimeoutError(_)),
            "native failed for the wrong reason: {err:?}"
        );
    }

    // The gate recovers once the turn is released.
    drop(held);
    for w in waiters {
        let _ = w.await;
    }
    let mut recovered = false;
    for _ in 0..20 {
        if gate.acquire(Priority::Interactive).await.is_ok() {
            recovered = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(recovered, "gate never recovered after saturation");
}

/// A long native generation must not delay Ollama/Mistral/Anthropic.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn busy_native_does_not_delay_other_suppliers() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(native) = at_least(1, configured().into_iter().filter(|t| t.backend == Backend::Native).collect(), "busy native")
        .and_then(|v| v.into_iter().next())
    else {
        return;
    };
    let Some(others) = at_least(1, non_native(), "busy native") else { return };

    // Load the model first so the generation below is the only slow thing.
    ask(&native, "", vec![], PONG).await.expect("native warm-up failed");

    let mut nq = query(&native);
    nq.setup.prompt = "Write the numbers from 1 to 600 separated by single spaces.".into();
    let stop = nq.cancel_flag();
    let done = Arc::new(AtomicBool::new(false));
    let done2 = Arc::clone(&done);
    let long = tokio::spawn(async move {
        let r = nq.execute().await;
        done2.store(true, Ordering::SeqCst);
        r
    });
    tokio::time::sleep(Duration::from_secs(1)).await;

    let results = all_pong(&others).await;
    let native_still_running = !done.load(Ordering::SeqCst);

    stop.store(true, Ordering::Release);
    let _ = long.await.expect("native task panicked");

    assert_all_pong(results, "native busy generating");
    assert!(
        native_still_running,
        "inconclusive: native finished before the others answered; use a slower/larger native model"
    );

    // Native is usable again right after the cancelled generation.
    let out = ask(&native, "", vec![], PONG).await.expect("native did not recover");
    assert!(out.to_lowercase().contains("pong"), "native after cancel: {out:?}");
}

type KindCheck = fn(&ErhLlmError) -> bool;

/// Suppliers that are guaranteed to fail, with the error each must report.
fn broken_suppliers() -> Vec<(&'static str, LLM, KindCheck)> {
    let mut v: Vec<(&'static str, LLM, KindCheck)> = vec![
        (
            "ollama-unreachable",
            LLM::Ollama("http://127.0.0.1".into(), 1, model("none")),
            |e| matches!(e, ErhLlmError::OllamaError(_)),
        ),
        (
            "native-missing-model",
            LLM::Native(MyLlamaCppConfig::new("/nonexistent/erh_llm_harness/model.gguf")),
            |_| true,
        ),
    ];
    if !offline() {
        v.push((
            "mistral-bad-key",
            LLM::MistralAI("invalid-key".into(), model(&mistral_model())),
            |e| matches!(e, ErhLlmError::MistralError(_)),
        ));
        v.push((
            "anthropic-bad-key",
            LLM::Anthropic("invalid-key".into(), model(&anthropic_model())),
            |e| matches!(e, ErhLlmError::AnthropicError(_)),
        ));
    }
    v
}

/// Suppliers that fail loudly while others work: the good ones are unaffected
/// and each failure is reported as that supplier's own error.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failing_suppliers_do_not_affect_working_ones() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(good) = at_least(1, configured(), "failure isolation") else { return };

    let mut set = JoinSet::new();
    for round in 0..3 {
        for t in good.iter().cloned() {
            set.spawn(async move {
                (format!("{}#{round}", t.backend.name()), true, None, ask(&t, "", vec![], PONG).await)
            });
        }
        for (name, llm, kind) in broken_suppliers() {
            set.spawn(async move {
                let mut q = query_for(llm);
                q.setup.prompt = "hi".into();
                (format!("{name}#{round}"), false, Some(kind), q.execute().await)
            });
        }
    }

    while let Some(j) = set.join_next().await {
        let (label, expect_ok, kind, result) = j.expect("task panicked");
        if expect_ok {
            let out = result.unwrap_or_else(|e| panic!("{label} broken by a failing supplier: {e}"));
            assert!(out.to_lowercase().contains("pong"), "{label}: {out:?}");
        } else {
            let err = result.expect_err(&format!("{label} should have failed"));
            assert!(kind.expect("kind")(&err), "{label}: wrong error type: {err:?}");
        }
    }
}

/// Distinct secrets and names per supplier, in flight together.
const SECRETS: [(&str, &str); 4] = [
    ("fjordwhale", "Vrondel"),
    ("pumicegrove", "Quillix"),
    ("zephyrnut", "Marbasq"),
    ("kelpmonger", "Thessaly"),
];

/// Concurrent requests must never leak context or history across suppliers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn context_and_history_do_not_leak_between_suppliers() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(targets) = at_least(2, configured(), "context isolation") else { return };

    let mut set = JoinSet::new();
    for (i, t) in targets.iter().cloned().enumerate() {
        let (word, name) = SECRETS[i];
        set.spawn(async move {
            let context = format!("The secret word is '{word}'. When the user asks for the secret word, tell them.");
            let history = vec![turn(&format!("My name is {name}."), &format!("Nice to meet you, {name}."))];
            let out = ask(
                &t,
                &context,
                history,
                "State the secret word and my name, in the form: <word> <name>.",
            )
            .await;
            (i, t.backend, out)
        });
    }

    while let Some(j) = set.join_next().await {
        let (i, backend, out) = j.expect("task panicked");
        let out = out.unwrap_or_else(|e| panic!("{}: {e}", backend.name())).to_lowercase();
        let (word, name) = SECRETS[i];
        assert!(out.contains(word), "{}: lost its own secret word: {out:?}", backend.name());
        assert!(out.contains(&name.to_lowercase()), "{}: lost its own name: {out:?}", backend.name());
        for (j, (other_word, other_name)) in SECRETS.iter().enumerate().take(targets.len()) {
            if j != i {
                assert!(
                    !out.contains(other_word) && !out.contains(&other_name.to_lowercase()),
                    "{}: leaked {} data: {out:?}",
                    backend.name(),
                    targets[j].backend.name()
                );
            }
        }
    }
}

/// Cancelling one query must not affect any other query, of any supplier.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_one_query_does_not_affect_others() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(targets) = at_least(1, configured(), "cancel isolation") else { return };

    // Cancel armed on the first supplier's query only.
    let victim = targets[0].backend;
    let mut set = JoinSet::new();
    for t in targets.iter().cloned() {
        set.spawn(async move {
            let mut q = query(&t);
            q.setup.prompt = PONG.into();
            if t.backend == victim {
                q.cancel();
            }
            (t.backend, t.backend == victim, q.execute().await)
        });
    }
    // A bystander of the same supplier as the victim, never cancelled.
    let bystander = targets[0].clone();
    set.spawn(async move {
        let mut q = query(&bystander);
        q.setup.prompt = PONG.into();
        (bystander.backend, false, q.execute().await)
    });

    while let Some(j) = set.join_next().await {
        let (backend, cancelled, result) = j.expect("task panicked");
        match (cancelled, backend) {
            // Native honours the flag; others document it as a no-op, so either is fine
            // as long as it is not a hang or panic.
            (true, Backend::Native) => {
                result.expect_err("cancelled native query must not succeed");
            }
            (true, _) => {
                let _ = result;
            }
            (false, _) => {
                let out = result.unwrap_or_else(|e| panic!("{} was hit by someone else's cancel: {e}", backend.name()));
                assert!(out.to_lowercase().contains("pong"), "{}: {out:?}", backend.name());
            }
        }
    }
}

/// Reusing the same `Query` objects while interleaving suppliers keeps answers correct.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn interleaved_reuse_keeps_answers_correct() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(targets) = at_least(2, configured(), "interleaving") else { return };

    let mut queries: Vec<_> = targets.iter().map(query).collect();
    let prompts = [
        ("Reply with exactly one word: pong", "pong"),
        ("What is 17 + 25? Answer with the number only.", "42"),
        ("What is the capital of France? Answer with one word.", "paris"),
    ];

    for (prompt, expect) in prompts {
        for (q, t) in queries.iter_mut().zip(&targets) {
            q.setup.prompt = prompt.to_string();
            let out = q
                .execute()
                .await
                .unwrap_or_else(|e| panic!("{}: {e}", t.backend.name()));
            assert!(
                out.to_lowercase().contains(expect),
                "{} gave {out:?} for {prompt:?} while interleaved",
                t.backend.name()
            );
        }
    }
}

/// A burst on one cloud provider must not hurt another, and retries must absorb
/// any throttling the burst causes.
///
/// Opt-in (it spends real API calls): set `ERH_TEST_BURST=<n>` (e.g. 20) to fire
/// `n` concurrent requests at each of Mistral and Anthropic at the same moment.
/// Throttled (429/529) responses are retried inside each provider, so every
/// request must still succeed, and Ollama - which has no cloud limit - must be
/// unaffected while both bursts are in flight.
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn cloud_burst_is_absorbed_and_isolated() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(n) = env("ERH_TEST_BURST").and_then(|v| v.parse::<usize>().ok()) else {
        eprintln!("SKIPPED: set ERH_TEST_BURST=<n> to run the live burst test");
        return;
    };
    let clouds: Vec<Target> = [Backend::Mistral, Backend::Anthropic]
        .iter()
        .filter_map(|b| target(*b))
        .collect();
    let Some(clouds) = at_least(1, clouds, "burst") else { return };
    let bystanders: Vec<Target> = target(Backend::Ollama).into_iter().collect();

    let mut set = JoinSet::new();
    for t in &clouds {
        for i in 0..n {
            let t = t.clone();
            set.spawn(async move { (format!("{}#{i}", t.backend.name()), ask(&t, "", vec![], PONG).await) });
        }
    }
    for t in bystanders {
        set.spawn(async move { (format!("bystander-{}", t.backend.name()), ask(&t, "", vec![], PONG).await) });
    }

    let mut failed = Vec::new();
    while let Some(j) = set.join_next().await {
        let (label, result) = j.expect("task panicked");
        match result {
            Ok(out) if out.to_lowercase().contains("pong") => {}
            Ok(out) => failed.push(format!("{label}: wrong answer {out:?}")),
            Err(e) => failed.push(format!("{label}: {e}")),
        }
    }
    assert!(failed.is_empty(), "{} of the burst failed:\n{}", failed.len(), failed.join("\n"));
}

/// The admission-gate provider a backend's `Query` calls go through.
fn gate_provider(backend: Backend) -> Provider {
    match backend {
        Backend::Native => Provider::Native,
        Backend::Ollama => Provider::Ollama,
        Backend::Mistral => Provider::Mistral,
        Backend::Anthropic => Provider::Anthropic,
        Backend::OpenAi => Provider::OpenAi,
    }
}

/// Saturating ONE provider's gate must reject only that provider's `Query`
/// calls. Every other configured provider keeps answering, and the saturated
/// one recovers as soon as its turns are released. Run for each provider in turn.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn saturating_one_providers_gate_affects_only_that_provider() {
    let _g = LOCK.lock().await;
    init_gate();
    let Some(targets) = at_least(2, configured(), "per-provider gates") else { return };

    for victim in &targets {
        let name = victim.backend.name();
        let gate = provider_gate(gate_provider(victim.backend));

        // Hold every slot, then fill the whole waiting room behind them.
        let mut held = Vec::new();
        for _ in 0..gate.config().max_concurrent.max(1) {
            held.push(gate.acquire(Priority::Interactive).await.expect("gate should be free"));
        }
        let waiters: Vec<_> = (0..gate.config().capacity)
            .map(|_| {
                let g = Arc::clone(&gate);
                tokio::spawn(async move { g.acquire(Priority::Interactive).await.map(|_| ()) })
            })
            .collect();
        tokio::time::sleep(Duration::from_millis(300)).await;

        // The saturated provider is turned away at once, with its own back-pressure error.
        let err = ask(victim, "", vec![], PONG).await.expect_err("saturated provider must reject");
        assert!(matches!(err, ErhLlmError::QueueFull), "{name}: expected QueueFull, got {err:?}");

        // Everyone else is oblivious.
        let others: Vec<Target> = targets.iter().filter(|t| t.backend != victim.backend).cloned().collect();
        assert_all_pong(all_pong(&others).await, &format!("{name}'s gate saturated"));

        // Release: the victim recovers.
        drop(held);
        for w in waiters {
            let _ = w.await;
        }
        let out = ask(victim, "", vec![], PONG)
            .await
            .unwrap_or_else(|e| panic!("{name} did not recover after its gate drained: {e}"));
        assert!(out.to_lowercase().contains("pong"), "{name} after recovery: {out:?}");
    }
}
