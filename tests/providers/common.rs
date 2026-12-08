//! Shared configuration, skipping rules and helpers for the live provider harness.
//!
//! Configuration is read from the environment (see `TESTING.md`):
//!
//! | Variable | Backend | Meaning |
//! |---|---|---|
//! | `ERH_TEST_NATIVE_MODEL` | Native | Path to a GGUF chat model |
//! | `ERH_TEST_NATIVE_TOOLS` | Native | Set to `1` if that model can call tools |
//! | `ERH_TEST_OLLAMA_URL` | Ollama | e.g. `http://100.97.45.94:11434` |
//! | `ERH_TEST_OLLAMA_MODEL` | Ollama | e.g. `qwen3.5:4b` |
//! | `ERH_TEST_OLLAMA_EMBED_MODEL` | Ollama | optional, enables the embed test |
//! | `MISTRAL_API_KEY` | Mistral | API key |
//! | `ERH_TEST_MISTRAL_MODEL` | Mistral | default `mistral-small-latest` |
//! | `ANTHROPIC_API_KEY` | Anthropic | API key |
//! | `ERH_TEST_ANTHROPIC_MODEL` | Anthropic | default `claude-haiku-4-5` |
//! | `ERH_TEST_OPENAI_URL` | OpenAI | API root with version, e.g. `http://100.97.45.94:11434/v1` |
//! | `ERH_TEST_OPENAI_MODEL` | OpenAI | e.g. `qwen3.5:4b` |
//! | `ERH_TEST_OPENAI_EMBED_MODEL` | OpenAI | optional, enables the embed test |
//! | `OPENAI_API_KEY` | OpenAI | optional; local servers need none |
//! | `ERH_TEST_REQUIRE_ALL` | all | Missing configuration FAILS instead of skipping |
//! | `ERH_TEST_OFFLINE` | cloud | Skip tests that need internet but no key |

use std::sync::{Arc, OnceLock};

use erh_llm::native::model_cache::ModelCache;
use erh_llm::{ChatMessage, HistoryConfig, LlmProvider, ModelConfig, MyLlamaCppConfig, Query, LLM};

/// The five supported backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Native,
    Ollama,
    Mistral,
    Anthropic,
    /// Any server speaking the OpenAI wire format.
    OpenAi,
}

impl Backend {
    /// Every backend, in a stable order.
    pub const ALL: [Backend; 5] = [
        Backend::Native,
        Backend::Ollama,
        Backend::Mistral,
        Backend::Anthropic,
        Backend::OpenAi,
    ];

    /// Lower-case display name.
    pub fn name(self) -> &'static str {
        match self {
            Backend::Native => "native",
            Backend::Ollama => "ollama",
            Backend::Mistral => "mistral",
            Backend::Anthropic => "anthropic",
            Backend::OpenAi => "openai",
        }
    }
}

/// A fully configured, live backend.
#[derive(Clone)]
pub struct Target {
    pub backend: Backend,
    /// The connection handed to [`Query`].
    pub llm: LLM,
    /// Whether tool calling is expected to work through [`Query`].
    pub tools: bool,
}

/// Reads a non-empty environment variable.
pub fn env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

/// True when missing configuration must fail instead of skip.
pub fn require_all() -> bool {
    env("ERH_TEST_REQUIRE_ALL").is_some()
}

/// True when tests that need internet (but no key) should be skipped.
pub fn offline() -> bool {
    env("ERH_TEST_OFFLINE").is_some()
}

/// Splits `http://host:port` into `("http://host", port)` as `LLM::Ollama` expects.
pub fn split_url(url: &str) -> (String, u16) {
    let url = url.trim_end_matches('/');
    let (host, port) = url
        .rsplit_once(':')
        .unwrap_or_else(|| panic!("ERH_TEST_OLLAMA_URL must look like http://host:port, got {url}"));
    let port = port
        .parse()
        .unwrap_or_else(|_| panic!("bad port in ERH_TEST_OLLAMA_URL: {url}"));
    (host.to_string(), port)
}

/// A deterministic model configuration (temperature 0, tools enabled).
pub fn model(name: &str) -> ModelConfig {
    ModelConfig {
        model: name.to_string(),
        temperature: Some(0.0),
        tool: Some(true),
        ..Default::default()
    }
}

/// Model id used for Mistral provider-level tests.
pub fn mistral_model() -> String {
    env("ERH_TEST_MISTRAL_MODEL").unwrap_or_else(|| "mistral-small-latest".into())
}

/// Model id used for Anthropic tests.
pub fn anthropic_model() -> String {
    env("ERH_TEST_ANTHROPIC_MODEL").unwrap_or_else(|| "claude-haiku-4-5".into())
}

/// Optional API key for the OpenAI-compatible server.
pub fn openai_key() -> Option<String> {
    env("OPENAI_API_KEY")
}

/// Builds the live target for `backend`, or `None` when it is not configured.
pub fn target(backend: Backend) -> Option<Target> {
    match backend {
        Backend::Native => {
            let path = env("ERH_TEST_NATIVE_MODEL")?;
            Some(Target {
                backend,
                llm: LLM::Native(MyLlamaCppConfig::new(path)),
                tools: env("ERH_TEST_NATIVE_TOOLS").is_some(),
            })
        }
        Backend::Ollama => {
            let (host, port) = split_url(&env("ERH_TEST_OLLAMA_URL")?);
            let name = env("ERH_TEST_OLLAMA_MODEL")?;
            Some(Target {
                backend,
                llm: LLM::Ollama(host, port, model(&name)),
                tools: true,
            })
        }
        Backend::Mistral => {
            let key = env("MISTRAL_API_KEY")?;
            Some(Target {
                backend,
                llm: LLM::MistralAI(key, model(&mistral_model())),
                tools: true,
            })
        }
        Backend::Anthropic => {
            let key = env("ANTHROPIC_API_KEY")?;
            Some(Target {
                backend,
                llm: LLM::Anthropic(key, model(&anthropic_model())),
                tools: true,
            })
        }
        Backend::OpenAi => {
            let url = env("ERH_TEST_OPENAI_URL")?;
            let name = env("ERH_TEST_OPENAI_MODEL")?;
            Some(Target {
                backend,
                llm: LLM::OpenAi(url, openai_key(), model(&name)),
                tools: true,
            })
        }
    }
}

/// Like [`target`], but explains the skip - or panics under `ERH_TEST_REQUIRE_ALL`.
pub fn target_or_skip(backend: Backend) -> Option<Target> {
    let t = target(backend);
    if t.is_none() {
        if require_all() {
            panic!(
                "{} is not configured but ERH_TEST_REQUIRE_ALL is set (see TESTING.md)",
                backend.name()
            );
        }
        eprintln!("SKIPPED: {} is not configured (see TESTING.md)", backend.name());
    }
    t
}

/// The native model cache shared by every [`Query`] in this test binary, so the
/// GGUF is loaded once instead of once per test.
fn shared_cache() -> Arc<ModelCache> {
    static CACHE: OnceLock<Arc<ModelCache>> = OnceLock::new();
    Arc::clone(CACHE.get_or_init(|| Arc::new(ModelCache::new())))
}

/// Creates a history-less [`Query`] for `llm`, wired to the shared native cache.
pub fn query_for(llm: LLM) -> Query {
    Query::new(llm, HistoryConfig::None).with_model_cache(shared_cache())
}

/// Creates a [`Query`] for a configured target.
pub fn query(t: &Target) -> Query {
    query_for(t.llm.clone())
}

/// One prior conversation turn.
pub fn turn(user: &str, bot: &str) -> ChatMessage {
    ChatMessage {
        user: "tester".into(),
        user_message: user.into(),
        bot_response: bot.into(),
        chatuuid: "harness".into(),
        ..Default::default()
    }
}

/// Concatenates streamed chunks, dropping `__THINK__:` reasoning chunks.
pub fn visible(chunks: &[String]) -> String {
    chunks
        .iter()
        .filter(|c| !c.starts_with("__THINK__:"))
        .cloned()
        .collect()
}

// ── LlmProvider helpers (hide the `tools`-feature-dependent argument) ────────

/// The request options a provider-level test sends for model `m`.
///
/// The default is the provider's own default options. The OpenAI-compatible
/// provider sends the model's temperature (0 in this harness) instead: at its
/// default temperature a small thinking model served over `/v1` now and then
/// leaves the answer in its reasoning and returns empty content.
pub trait HarnessOptions: LlmProvider {
    /// Options for one request to model `m`.
    fn harness_options(_m: &ModelConfig) -> Self::Options {
        Self::Options::default()
    }
}

impl HarnessOptions for erh_llm::OllamaProvider {}
impl HarnessOptions for erh_llm::MistralProvider {}
impl HarnessOptions for erh_llm::AnthropicProvider {}
impl HarnessOptions for erh_llm::OpenAiProvider {
    fn harness_options(m: &ModelConfig) -> Self::Options {
        erh_llm::OpenAiOptions::for_model(m)
    }
}

/// `LlmProvider::chat` with no history and no components.
pub async fn p_chat<P: HarnessOptions>(
    p: &P,
    m: &ModelConfig,
    history: Vec<ChatMessage>,
    text: &str,
) -> erh_llm::Result<String> {
    p.chat(
        m,
        history,
        P::harness_options(m),
        text.to_string(),
        #[cfg(feature = "tools")]
        None,
    )
    .await
}

/// `LlmProvider::chat_with_system` with no components.
pub async fn p_chat_sys<P: HarnessOptions>(
    p: &P,
    m: &ModelConfig,
    history: Vec<ChatMessage>,
    system: &str,
    text: &str,
) -> erh_llm::Result<String> {
    p.chat_with_system(
        m,
        history,
        P::harness_options(m),
        system.to_string(),
        text.to_string(),
        #[cfg(feature = "tools")]
        None,
    )
    .await
}

/// `LlmProvider::stream_chat_with_system`; returns `(full_text, chunks)`.
pub async fn p_stream<P: HarnessOptions>(
    p: &P,
    m: &ModelConfig,
    system: &str,
    text: &str,
) -> erh_llm::Result<(String, Vec<String>)> {
    let mut chunks: Vec<String> = Vec::new();
    let full = p
        .stream_chat_with_system(
            m,
            Vec::new(),
            P::harness_options(m),
            system.to_string(),
            text.to_string(),
            &mut |c: String| chunks.push(c),
            #[cfg(feature = "tools")]
            None,
        )
        .await?;
    Ok((full, chunks))
}
