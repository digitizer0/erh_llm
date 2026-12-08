//! Failure contract: each backend reports failure as its own typed error and
//! never panics. These tests need no API keys; the two cloud tests only need
//! internet access (skip them with `ERH_TEST_OFFLINE=1`).

use std::time::{Duration, Instant};

use erh_llm::{
    AnthropicProvider, ErhLlmError, MistralProvider, MyLlamaCppConfig, OllamaProvider,
    OpenAiProvider, RetryPolicy, LLM,
};

use crate::common::*;

/// Nothing listens on port 1: expect `OllamaError`, both via provider and `Query`.
#[tokio::test]
async fn ollama_unreachable() {
    let p = OllamaProvider::with_host_port("http://127.0.0.1".into(), 1);
    let err = p_chat(&p, &model("any"), vec![], "hi").await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::OllamaError(_)), "provider: {err:?}");

    let mut q = query_for(LLM::Ollama("http://127.0.0.1".into(), 1, model("any")));
    q.setup.prompt = "hi".into();
    let err = q.execute().await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::OllamaError(_)), "query: {err:?}");
}

/// Nothing listens on port 1: expect `OpenAiError`, both via provider and `Query`.
#[tokio::test]
async fn openai_unreachable() {
    let url = "http://127.0.0.1:1/v1";
    let p = OpenAiProvider::with_base_url(url, None).with_retry(RetryPolicy::none());
    let err = p_chat(&p, &model("any"), vec![], "hi").await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::OpenAiError(_)), "provider: {err:?}");

    let mut q = query_for(LLM::OpenAi(url.into(), None, model("any")));
    q.setup.prompt = "hi".into();
    let err = q.execute().await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::OpenAiError(_)), "query: {err:?}");
}

/// A bad Mistral key yields `MistralError` mentioning HTTP 401.
#[tokio::test]
async fn mistral_rejects_bad_key() {
    if offline() {
        eprintln!("SKIPPED: ERH_TEST_OFFLINE set");
        return;
    }
    let p = MistralProvider::with_api_key("invalid-key".into());
    let err = p_chat(&p, &model(&mistral_model()), vec![], "hi")
        .await
        .expect_err("must fail");
    match &err {
        ErhLlmError::MistralError(msg) => assert!(msg.contains("401"), "provider: {msg}"),
        other => panic!("provider: expected MistralError, got {other:?}"),
    }

    let mut q = query_for(LLM::MistralAI("invalid-key".into(), model(&mistral_model())));
    q.setup.prompt = "hi".into();
    let err = q.execute().await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::MistralError(_)), "query: {err:?}");
}

/// A bad Anthropic key yields `AnthropicError` mentioning HTTP 401.
#[tokio::test]
async fn anthropic_rejects_bad_key() {
    if offline() {
        eprintln!("SKIPPED: ERH_TEST_OFFLINE set");
        return;
    }
    let p = AnthropicProvider::with_api_key("invalid-key");
    let err = p_chat(&p, &model(&anthropic_model()), vec![], "hi")
        .await
        .expect_err("must fail");
    match &err {
        ErhLlmError::AnthropicError(msg) => assert!(msg.contains("401"), "provider: {msg}"),
        other => panic!("provider: expected AnthropicError, got {other:?}"),
    }

    let mut q = query_for(LLM::Anthropic("invalid-key".into(), model(&anthropic_model())));
    q.setup.prompt = "hi".into();
    let err = q.execute().await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::AnthropicError(_)), "query: {err:?}");
}

/// Auth failures are final: a 401 must come back at once, not after retry waits.
///
/// The policy is set to wait at least 5 s before any retry, so if a 401 were
/// (wrongly) retried the call would blow the time budget.
#[tokio::test]
async fn auth_errors_are_not_retried() {
    if offline() {
        eprintln!("SKIPPED: ERH_TEST_OFFLINE set");
        return;
    }
    let patient = RetryPolicy {
        max_retries: 5,
        base_delay: Duration::from_secs(10),
        max_delay: Duration::from_secs(60),
    };
    let budget = Duration::from_secs(4);

    let m = MistralProvider::with_api_key("invalid-key".into()).with_retry(patient);
    let started = Instant::now();
    let err = p_chat(&m, &model(&mistral_model()), vec![], "hi").await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::MistralError(_)), "{err:?}");
    assert!(started.elapsed() < budget, "mistral 401 was retried: {:?}", started.elapsed());

    let a = AnthropicProvider::with_api_key("invalid-key").with_retry(patient);
    let started = Instant::now();
    let err = p_chat(&a, &model(&anthropic_model()), vec![], "hi").await.expect_err("must fail");
    assert!(matches!(err, ErhLlmError::AnthropicError(_)), "{err:?}");
    assert!(started.elapsed() < budget, "anthropic 401 was retried: {:?}", started.elapsed());
}

/// A missing GGUF is an error, not a panic or abort.
#[tokio::test(flavor = "multi_thread")]
async fn native_missing_model() {
    let mut q = query_for(LLM::Native(MyLlamaCppConfig::new(
        "/nonexistent/erh_llm_harness/model.gguf",
    )));
    q.setup.prompt = "hi".into();
    q.execute().await.expect_err("loading a missing model must fail");
}
