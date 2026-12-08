//! The [`LlmProvider`] trait contract, run against the four API backends.
//!
//! Native has no `LlmProvider` implementation (it is reached through `Query`
//! and covered by `query_suite`), so it is not listed here.

use erh_llm::{
    AnthropicProvider, ErhLlmError, LlmProvider, MistralProvider, ModelConfig, OllamaProvider,
    OpenAiProvider,
};

use crate::common::*;

/// Builds the live Ollama provider, or `None` (skipped) when unconfigured.
fn ollama_fixture() -> Option<(OllamaProvider, ModelConfig)> {
    target_or_skip(Backend::Ollama)?;
    let (host, port) = split_url(&env("ERH_TEST_OLLAMA_URL")?);
    Some((
        OllamaProvider::with_host_port(host, port),
        model(&env("ERH_TEST_OLLAMA_MODEL")?),
    ))
}

/// Builds the live Mistral provider, or `None` (skipped) when unconfigured.
fn mistral_fixture() -> Option<(MistralProvider, ModelConfig)> {
    target_or_skip(Backend::Mistral)?;
    Some((
        MistralProvider::with_api_key(env("MISTRAL_API_KEY")?),
        model(&mistral_model()),
    ))
}

/// Builds the live Anthropic provider, or `None` (skipped) when unconfigured.
fn anthropic_fixture() -> Option<(AnthropicProvider, ModelConfig)> {
    target_or_skip(Backend::Anthropic)?;
    Some((
        AnthropicProvider::with_api_key(env("ANTHROPIC_API_KEY")?),
        model(&anthropic_model()),
    ))
}

/// Builds the live OpenAI-compatible provider, or `None` (skipped) when unconfigured.
fn openai_fixture() -> Option<(OpenAiProvider, ModelConfig)> {
    target_or_skip(Backend::OpenAi)?;
    Some((
        OpenAiProvider::with_base_url(env("ERH_TEST_OPENAI_URL")?, openai_key()),
        model(&env("ERH_TEST_OPENAI_MODEL")?),
    ))
}

/// Single-turn chat returns an on-topic answer.
async fn chat<P: HarnessOptions>(p: &P, m: &ModelConfig) {
    let out = p_chat(p, m, vec![], "Reply with exactly one word: pong")
        .await
        .expect("chat failed");
    assert!(out.to_lowercase().contains("pong"), "got {out:?}");
}

/// The system prompt is honoured.
async fn chat_with_system<P: HarnessOptions>(p: &P, m: &ModelConfig) {
    let out = p_chat_sys(
        p,
        m,
        vec![],
        "You are a helpful assistant. The secret word is 'tangerine'. When the user asks what the secret word is, tell them.",
        "What is the secret word?",
    )
    .await
    .expect("chat_with_system failed");
    assert!(out.to_lowercase().contains("tangerine"), "got {out:?}");
}

/// Prior turns are replayed, with and without a system prompt.
async fn history<P: HarnessOptions>(p: &P, m: &ModelConfig) {
    let past = || vec![turn("My name is Zorblax.", "Nice to meet you, Zorblax.")];

    let out = p_chat(p, m, past(), "What is my name? Answer with the name only.")
        .await
        .expect("chat with history failed");
    assert!(out.to_lowercase().contains("zorblax"), "chat: got {out:?}");

    let out = p_chat_sys(
        p,
        m,
        past(),
        "You are a terse assistant.",
        "What is my name? Answer with the name only.",
    )
    .await
    .expect("chat_with_system with history failed");
    assert!(out.to_lowercase().contains("zorblax"), "chat_with_system: got {out:?}");
}

/// Streaming delivers several chunks that add up to the returned text.
async fn stream<P: HarnessOptions>(p: &P, m: &ModelConfig) {
    let (full, chunks) = p_stream(
        p,
        m,
        "You are a terse assistant.",
        "Count from 1 to 10 separated by single spaces. Output only the numbers.",
    )
    .await
    .expect("stream failed");

    assert!(full.contains("10"), "got {full:?}");
    assert!(chunks.len() > 1, "expected incremental chunks, got {chunks:?}");
    assert_eq!(visible(&chunks).trim(), full.trim(), "chunks and result differ");
}

/// Generates the four chat-style tests for one provider fixture.
macro_rules! provider_tests {
    ($module:ident, $fixture:ident) => {
        mod $module {
            use super::*;

            #[tokio::test]
            async fn chat() {
                let Some((p, m)) = $fixture() else { return };
                super::chat(&p, &m).await;
            }

            #[tokio::test]
            async fn chat_with_system() {
                let Some((p, m)) = $fixture() else { return };
                super::chat_with_system(&p, &m).await;
            }

            #[tokio::test]
            async fn history() {
                let Some((p, m)) = $fixture() else { return };
                super::history(&p, &m).await;
            }

            #[tokio::test]
            async fn stream() {
                let Some((p, m)) = $fixture() else { return };
                super::stream(&p, &m).await;
            }
        }
    };
}

provider_tests!(ollama, ollama_fixture);
provider_tests!(mistral, mistral_fixture);
provider_tests!(anthropic, anthropic_fixture);
provider_tests!(openai, openai_fixture);

/// Checks an embedding vector is non-empty and finite.
fn assert_vector(v: &[f32]) {
    assert!(!v.is_empty(), "empty embedding");
    assert!(v.iter().all(|x| x.is_finite()), "non-finite values in embedding");
}

#[tokio::test]
async fn ollama_embed() {
    let Some((p, _)) = ollama_fixture() else { return };
    let Some(name) = env("ERH_TEST_OLLAMA_EMBED_MODEL") else {
        eprintln!("SKIPPED: ERH_TEST_OLLAMA_EMBED_MODEL not set");
        return;
    };
    let a = p.embed(&model(&name), "hello world".into()).await.expect("embed failed");
    let b = p.embed(&model(&name), "hello world".into()).await.expect("embed failed");
    assert_vector(&a);
    assert_eq!(a.len(), b.len(), "dimension must be stable");
}

#[tokio::test]
async fn mistral_embed() {
    let Some((p, _)) = mistral_fixture() else { return };
    let v = p
        .embed(&model("mistral-embed"), "hello world".into())
        .await
        .expect("embed failed");
    assert_vector(&v);
}

#[tokio::test]
async fn openai_embed() {
    let Some((p, _)) = openai_fixture() else { return };
    let Some(name) = env("ERH_TEST_OPENAI_EMBED_MODEL") else {
        eprintln!("SKIPPED: ERH_TEST_OPENAI_EMBED_MODEL not set");
        return;
    };
    let a = p.embed(&model(&name), "hello world".into()).await.expect("embed failed");
    let b = p.embed(&model(&name), "hello world".into()).await.expect("embed failed");
    assert_vector(&a);
    assert_eq!(a.len(), b.len(), "dimension must be stable");
}

/// Anthropic has no embeddings API: a clean, typed error - never a panic.
#[tokio::test]
async fn anthropic_embed_is_unsupported() {
    let p = AnthropicProvider::with_api_key("unused");
    let err = p
        .embed(&model(&anthropic_model()), "hello".into())
        .await
        .expect_err("anthropic embed must fail");
    assert!(matches!(err, ErhLlmError::AnthropicError(_)), "got {err:?}");
}
