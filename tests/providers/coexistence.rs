//! All five backends must be usable in ONE build and ONE process.
//!
//! Regression guard for the old design where `native` compiled Ollama out
//! (`LLM::Ollama`, `OllamaProvider` and the Ollama embedding provider were
//! gated on `not(feature = "native")`).

use erh_llm::{
    AnthropicConfig, AnthropicProvider, MistralConfig, MistralProvider, MyLlamaCppConfig,
    OllamaConfig, OllamaProvider, OpenAiProvider, LLM,
};

use crate::common::*;

/// Compile-time and construction guard: every backend type exists side by side.
/// Needs no configuration, so it always runs.
#[test]
fn all_five_backends_exist_in_one_build() {
    let all = [
        LLM::Native(MyLlamaCppConfig::new("/tmp/none.gguf")),
        LLM::Ollama("http://localhost".into(), 11434, model("m")),
        LLM::MistralAI("key".into(), model("m")),
        LLM::Anthropic("key".into(), model("m")),
        LLM::OpenAi("http://localhost/v1".into(), None, model("m")),
    ];
    for (i, a) in all.iter().enumerate() {
        for (j, b) in all.iter().enumerate() {
            assert_eq!(i == j, a == b, "backends {i} and {j} must be distinct variants");
        }
    }

    let _ = OllamaProvider::new(OllamaConfig::default());
    let _ = MistralProvider::new(MistralConfig::new("key".into()));
    let _ = AnthropicProvider::new(AnthropicConfig::new("key".into()));
    let _ = OpenAiProvider::with_base_url("http://localhost/v1", None);
}

/// `base_url` in the provider configs is honoured (it used to be ignored).
#[tokio::test]
async fn config_base_url_is_honoured() {
    let m = MistralProvider::new(
        MistralConfig::new("key".into()).with_base_url("http://127.0.0.1:1/v1".into()),
    );
    let err = p_chat(&m, &model("x"), vec![], "hi").await.expect_err("must fail");
    assert!(
        err.to_string().to_lowercase().contains("error"),
        "mistral should fail connecting to the override, got {err:?}"
    );
    // A 401 would mean the request still went to api.mistral.ai.
    assert!(!err.to_string().contains("401"), "base_url ignored: {err}");

    let a = AnthropicProvider::new(
        AnthropicConfig::new("key".into()).with_base_url("http://127.0.0.1:1".into()),
    );
    let err = p_chat(&a, &model("x"), vec![], "hi").await.expect_err("must fail");
    assert!(!err.to_string().contains("401"), "base_url ignored: {err}");
}

/// Every configured backend answers at the same time from the same process.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn configured_backends_run_concurrently() {
    let targets: Vec<Target> = Backend::ALL.iter().filter_map(|b| target(*b)).collect();
    if targets.len() < 2 {
        assert!(!require_all(), "ERH_TEST_REQUIRE_ALL needs every backend configured");
        eprintln!(
            "SKIPPED: need at least two configured backends, have {}",
            targets.len()
        );
        return;
    }

    let mut set = tokio::task::JoinSet::new();
    for t in targets {
        set.spawn(async move {
            let mut q = query(&t);
            q.setup.prompt = "Reply with exactly one word: pong".into();
            (t.backend, q.execute().await)
        });
    }
    while let Some(joined) = set.join_next().await {
        let (backend, result) = joined.expect("task panicked");
        let out = result.unwrap_or_else(|e| panic!("{}: {e}", backend.name()));
        assert!(
            out.to_lowercase().contains("pong"),
            "{}: got {out:?}",
            backend.name()
        );
    }
}
