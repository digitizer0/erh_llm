//! The same behavioural contract, run through [`Query`] against every backend.
//!
//! `Query` is the surface Ullabella uses, so this is the primary regression net:
//! if a change to any one backend breaks the contract, the matching
//! `query_suite::<scenario>::<backend>` test fails.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use erh_llm::{Component, ComponentRegistry, Tool};

use crate::common::*;

const SECRET_PROMPT_CONTEXT: &str =
    "You are a helpful assistant. The secret word is 'tangerine'. When the user asks what the secret word is, tell them.";

/// Generates one `#[tokio::test]` per backend for each scenario function.
macro_rules! per_backend {
    ($($scenario:ident),+ $(,)?) => {$(
        mod $scenario {
            use super::*;

            async fn run(b: Backend) {
                let Some(t) = target_or_skip(b) else { return };
                super::$scenario(&t).await;
            }

            #[tokio::test(flavor = "multi_thread")]
            async fn native() { run(Backend::Native).await }
            #[tokio::test(flavor = "multi_thread")]
            async fn ollama() { run(Backend::Ollama).await }
            #[tokio::test(flavor = "multi_thread")]
            async fn mistral() { run(Backend::Mistral).await }
            #[tokio::test(flavor = "multi_thread")]
            async fn anthropic() { run(Backend::Anthropic).await }
        }
    )+};
}

per_backend!(
    execute_returns_text,
    context_reaches_system_prompt,
    history_is_replayed,
    stream_matches_execute,
    tool_is_called,
);

/// A plain prompt returns a non-empty, on-topic answer.
async fn execute_returns_text(t: &Target) {
    let mut q = query(t);
    q.setup.prompt = "Reply with exactly one word: pong".into();
    let out = q.execute().await.expect("execute failed");
    assert!(
        out.to_lowercase().contains("pong"),
        "{}: expected 'pong', got {out:?}",
        t.backend.name()
    );
}

/// `Query::context` ends up in the system prompt and influences the answer.
async fn context_reaches_system_prompt(t: &Target) {
    let mut q = query(t);
    q.context = SECRET_PROMPT_CONTEXT.into();
    q.setup.prompt = "What is the secret word?".into();
    let out = q.execute().await.expect("execute failed");
    assert!(
        out.to_lowercase().contains("tangerine"),
        "{}: system context was not honoured, got {out:?}",
        t.backend.name()
    );
}

/// Caller-supplied history (`with_history`) is replayed as prior turns.
async fn history_is_replayed(t: &Target) {
    let mut q = query(t).with_history(vec![turn(
        "My name is Zorblax.",
        "Nice to meet you, Zorblax.",
    )]);
    q.setup.prompt = "What is my name? Answer with the name only.".into();
    let out = q.execute().await.expect("execute failed");
    assert!(
        out.to_lowercase().contains("zorblax"),
        "{}: history was not replayed, got {out:?}",
        t.backend.name()
    );
}

/// `stream_execute` delivers chunks whose visible text equals the final answer.
async fn stream_matches_execute(t: &Target) {
    let mut q = query(t);
    q.setup.prompt = "Count from 1 to 10 separated by single spaces. Output only the numbers.".into();

    let mut chunks: Vec<String> = Vec::new();
    let full = q
        .stream_execute(&mut |c: String| chunks.push(c))
        .await
        .expect("stream_execute failed");

    let name = t.backend.name();
    assert!(!full.trim().is_empty(), "{name}: empty streamed response");
    assert!(full.contains("10"), "{name}: unexpected answer {full:?}");
    assert!(!chunks.is_empty(), "{name}: no chunks delivered");

    let seen = visible(&chunks);
    match t.backend {
        // Native hides tool markup / reasoning, so only require containment.
        Backend::Native => assert!(
            seen.contains(full.trim()),
            "{name}: chunks {seen:?} do not contain {full:?}"
        ),
        _ => assert_eq!(seen.trim(), full.trim(), "{name}: chunks and result differ"),
    }
    // Mistral has no streaming path in `Query` (single fallback chunk) - see
    // provider_suite for its real streaming coverage.
    if matches!(t.backend, Backend::Native | Backend::Ollama | Backend::Anthropic) {
        assert!(chunks.len() > 1, "{name}: expected incremental chunks, got {chunks:?}");
    }
}

/// The model calls a registered tool and uses its result.
async fn tool_is_called(t: &Target) {
    if !t.tools {
        eprintln!("SKIPPED: {} does not do tool calling through Query", t.backend.name());
        return;
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&calls);
    let tool = Tool::new(
        "get_secret_code",
        "Returns the secret access code. Call it whenever the user asks for the code.",
        move |_param: &String| {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                "ZX-4417".to_string()
            }
        },
    );
    let mut registry = ComponentRegistry::new();
    registry.register(Component {
        tools: vec![tool],
        resources: vec![],
        prompts: vec![],
        samplings: vec![],
    });

    let mut q = query(t);
    q.components = Some(registry);
    q.setup.prompt =
        "Call the get_secret_code tool and tell me the code it returns.".into();
    let out = q.execute().await.expect("execute failed");

    let name = t.backend.name();
    assert!(calls.load(Ordering::SeqCst) >= 1, "{name}: tool was never called");
    assert!(out.contains("4417"), "{name}: tool result not used, got {out:?}");
}
