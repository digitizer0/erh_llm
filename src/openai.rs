//! OpenAI-compatible backend — REST client + [`LlmProvider`] implementation.
//!
//! Speaks the OpenAI wire format (`/chat/completions`, `/embeddings`,
//! `/models`) against any server that implements it: llama.cpp's
//! `llama-server`, vLLM, LM Studio, the OpenAI API itself, and so on.
//! `base_url` is the API root including the version segment, e.g.
//! `http://192.168.60.35:8080/v1`. The API key is optional: local servers
//! normally need none.
//! API docs: <https://platform.openai.com/docs/api-reference>

#![allow(dead_code)]

use futures::Stream;
use log::debug;
use reqwest::{Client, RequestBuilder};
use serde::{Deserialize, Serialize};
use std::pin::Pin;

use crate::errors::{ErhLlmError, Result};
use crate::provider::{LlmProvider, OpenAiConfig};
use crate::retry::{send_with_retry, RetryPolicy};
use crate::{ChatMessage as ErhChatMessage, ModelConfig};
#[cfg(feature = "tools")]
use crate::ComponentRegistry;

// ── Client error ─────────────────────────────────────────────────────────────

#[derive(Debug, thiserror::Error)]
pub enum OpenAiError {
    #[error("HTTP error {status}: {message}")]
    Api { status: u16, message: String },
    #[error("reqwest error: {0}")]
    Reqwest(#[from] reqwest::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Stream ended unexpectedly")]
    StreamEnded,
    /// The server reported an error inside an already started stream.
    #[error("server error in stream: {0}")]
    StreamError(String),
    #[error("invalid UTF-8 in stream: {0}")]
    Utf8(#[from] std::str::Utf8Error),
}

// ── Message types ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role { System, User, Assistant, Tool }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    /// Text content. `None` serializes as `null` (an assistant turn that only
    /// carries tool calls).
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tool_calls: Option<Vec<ToolCall>>,
}

impl Message {
    fn mk(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: Some(content.into()), name: None, tool_call_id: None, tool_calls: None }
    }
    pub fn system(c: impl Into<String>) -> Self { Self::mk(Role::System, c) }
    pub fn user(c: impl Into<String>) -> Self { Self::mk(Role::User, c) }
    pub fn assistant(c: impl Into<String>) -> Self { Self::mk(Role::Assistant, c) }
    pub fn tool_result(id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            name: None,
            tool_call_id: Some(id.into()),
            tool_calls: None,
        }
    }
}

// ── Tool / function calling ───────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionDef {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")] pub description: Option<String>,
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    #[serde(rename = "type")] pub tool_type: String,
    pub function: FunctionDef,
}

impl Tool {
    pub fn function(name: impl Into<String>, description: impl Into<String>, parameters: serde_json::Value) -> Self {
        Self {
            tool_type: "function".into(),
            function: FunctionDef {
                name: name.into(),
                description: Some(description.into()),
                parameters,
            },
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto, None, Required,
    #[serde(untagged)]
    Specific { #[serde(rename = "type")] tool_type: String, function: FunctionName },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionName { pub name: String }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "function_type")] pub call_type: String,
    pub function: FunctionCall,
}

fn function_type() -> String { "function".into() }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    /// JSON-encoded arguments, as a string (OpenAI wire format).
    pub arguments: String,
}

impl FunctionCall {
    pub fn parse_arguments(&self) -> std::result::Result<serde_json::Value, serde_json::Error> {
        serde_json::from_str(&self.arguments)
    }
}

// ── Response format ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: serde_json::Value },
}

// ── Chat request / response ───────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Default)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    #[serde(skip_serializing_if = "Option::is_none")] pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")] pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")] pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")] pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")] pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")] pub seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")] pub response_format: Option<ResponseFormat>,
}

impl ChatRequest {
    pub fn new(model: impl Into<String>, messages: Vec<Message>) -> Self {
        Self { model: model.into(), messages, ..Default::default() }
    }
    pub fn temperature(mut self, t: f32) -> Self { self.temperature = Some(t); self }
    pub fn max_tokens(mut self, n: u32) -> Self { self.max_tokens = Some(n); self }
    pub fn tools(mut self, tools: Vec<Tool>) -> Self { self.tools = Some(tools); self }
    pub fn tool_choice(mut self, tc: ToolChoice) -> Self { self.tool_choice = Some(tc); self }
    pub fn json_response(mut self) -> Self { self.response_format = Some(ResponseFormat::JsonObject); self }
    pub fn seed(mut self, s: u64) -> Self { self.seed = Some(s); self }
}

/// Chat completion response. Servers differ in how much they fill in
/// (llama-server omits some fields), so everything but `choices` is lenient.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatResponse {
    #[serde(default)] pub id: String,
    #[serde(default)] pub object: String,
    #[serde(default)] pub created: u64,
    #[serde(default)] pub model: String,
    pub choices: Vec<Choice>,
    #[serde(default)] pub usage: Option<Usage>,
}

impl ChatResponse {
    /// Returns the text of the first choice, if any.
    pub fn first_content(&self) -> Option<&str> {
        self.choices.first()?.message.content.as_deref()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Choice {
    #[serde(default)] pub index: u32,
    pub message: AssistantMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AssistantMessage {
    #[serde(default)] pub role: String,
    pub content: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Usage {
    #[serde(default)] pub prompt_tokens: u32,
    #[serde(default)] pub completion_tokens: u32,
    #[serde(default)] pub total_tokens: u32,
}

// ── Streaming ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct StreamChunk {
    #[serde(default)] pub id: String,
    #[serde(default)] pub model: String,
    pub choices: Vec<StreamChoice>,
    #[serde(default)] pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamChoice {
    #[serde(default)] pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

/// Incremental message fragment of one streamed choice.
#[derive(Debug, Clone, Deserialize)]
pub struct Delta {
    pub role: Option<String>,
    pub content: Option<String>,
    /// Reasoning text of a thinking model, as llama.cpp, vLLM and DeepSeek
    /// send it.
    pub reasoning_content: Option<String>,
    /// Reasoning text under the name Ollama and OpenRouter use.
    pub reasoning: Option<String>,
    /// Tool-call fragments; aggregate them with [`ToolCallAggregator`].
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// One streamed tool-call fragment. The first fragment of a call usually
/// carries `id` and `function.name`, later ones further pieces of
/// `function.arguments`.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ToolCallDelta {
    /// Position of the call this fragment belongs to.
    pub index: Option<u32>,
    pub id: Option<String>,
    #[serde(rename = "type")]
    pub call_type: Option<String>,
    pub function: Option<FunctionCallDelta>,
}

/// Function part of a [`ToolCallDelta`].
#[derive(Debug, Clone, Default, Deserialize)]
pub struct FunctionCallDelta {
    pub name: Option<String>,
    /// Usually a string fragment of the JSON arguments; some servers send a
    /// whole JSON object instead, which is appended in serialized form.
    pub arguments: Option<serde_json::Value>,
}

/// Collects streamed [`ToolCallDelta`] fragments into complete [`ToolCall`]s.
///
/// Fragments are grouped by `index` (falling back to their position in the
/// delta when no index is sent): `id`, `type` and `name` come from the first
/// fragment that carries them, `arguments` strings are concatenated.
#[derive(Debug, Default)]
pub struct ToolCallAggregator {
    calls: std::collections::BTreeMap<u32, PartialToolCall>,
}

#[derive(Debug, Default)]
struct PartialToolCall {
    id: Option<String>,
    call_type: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl ToolCallAggregator {
    /// Adds the tool-call fragments of one delta.
    pub fn push(&mut self, deltas: &[ToolCallDelta]) {
        for (pos, d) in deltas.iter().enumerate() {
            let idx = d.index.unwrap_or(pos as u32);
            let call = self.calls.entry(idx).or_default();
            if call.id.is_none() { call.id = d.id.clone().filter(|s| !s.is_empty()); }
            if call.call_type.is_none() { call.call_type = d.call_type.clone(); }
            if let Some(f) = &d.function {
                if call.name.is_none() { call.name = f.name.clone().filter(|s| !s.is_empty()); }
                match &f.arguments {
                    Some(serde_json::Value::String(s)) => call.arguments.push_str(s),
                    Some(serde_json::Value::Null) | None => {}
                    Some(other) => call.arguments.push_str(&other.to_string()),
                }
            }
        }
    }

    /// Returns true when no fragment has been pushed.
    pub fn is_empty(&self) -> bool { self.calls.is_empty() }

    /// Finishes aggregation and returns the complete calls in index order.
    ///
    /// Calls that never received a function name are dropped (with a
    /// warning); a missing id becomes `call_<index>` and empty arguments
    /// become `{}`.
    pub fn finish(self) -> Vec<ToolCall> {
        self.calls.into_iter().filter_map(|(idx, c)| {
            let Some(name) = c.name else {
                log::warn!("OpenAI stream: dropping tool call #{idx} without a function name");
                return None;
            };
            Some(ToolCall {
                id: c.id.unwrap_or_else(|| format!("call_{idx}")),
                call_type: c.call_type.unwrap_or_else(function_type),
                function: FunctionCall {
                    name,
                    arguments: if c.arguments.is_empty() { "{}".into() } else { c.arguments },
                },
            })
        }).collect()
    }
}

// ── SSE line buffering ────────────────────────────────────────────────────────

/// One parsed SSE `data:` payload of the chat stream.
#[derive(Debug)]
pub enum SseItem {
    /// A JSON stream chunk.
    Chunk(StreamChunk),
    /// The `data: [DONE]` terminator.
    Done,
}

/// Splits a byte stream into SSE lines across network-chunk boundaries, so a
/// line (or multi-byte UTF-8 character) split over two chunks is decoded only
/// once complete.
#[derive(Debug, Default)]
pub struct SseLineBuffer {
    buf: Vec<u8>,
}

impl SseLineBuffer {
    /// Feeds raw bytes and returns the items of every line completed by them.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<std::result::Result<SseItem, OpenAiError>> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        let mut start = 0;
        while let Some(rel) = self.buf[start..].iter().position(|&b| b == b'\n') {
            let end = start + rel;
            if let Some(item) = parse_sse_line(&self.buf[start..end]) {
                out.push(item);
            }
            start = end + 1;
        }
        self.buf.drain(..start);
        out
    }

    /// Flushes a final line that was not terminated by `\n`.
    pub fn finish(&mut self) -> Option<std::result::Result<SseItem, OpenAiError>> {
        let rest = std::mem::take(&mut self.buf);
        parse_sse_line(&rest)
    }
}

/// Parses one complete SSE line (without its `\n`). Blank lines, comments and
/// `event:`/`id:` fields yield `None`.
fn parse_sse_line(line: &[u8]) -> Option<std::result::Result<SseItem, OpenAiError>> {
    let line = match std::str::from_utf8(line) {
        Ok(s) => s.trim_end_matches('\r'),
        Err(e) => return Some(Err(OpenAiError::Utf8(e))),
    };
    let data = line.strip_prefix("data:")?;
    let data = data.strip_prefix(' ').unwrap_or(data);
    if data.trim().is_empty() {
        return None;
    }
    if data.trim() == "[DONE]" {
        return Some(Ok(SseItem::Done));
    }
    Some(match serde_json::from_str::<StreamChunk>(data) {
        Ok(chunk) => Ok(SseItem::Chunk(chunk)),
        // Not a chunk: a server that fails mid-stream sends an error object
        // instead. Report what it says rather than the failed chunk parse.
        Err(not_a_chunk) => Err(match stream_error_message(data) {
            Some(message) => OpenAiError::StreamError(message),
            None => OpenAiError::Json(not_a_chunk),
        }),
    })
}

/// Extracts the message of an `{"error": …}` payload sent inside a stream.
///
/// * `data` - the payload of one SSE `data:` line.
///
/// Returns `None` when `data` is not such an error object. The error may be
/// an object with a `message` (the OpenAI form) or a plain string.
fn stream_error_message(data: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(data).ok()?;
    let error = value.get("error")?;
    let message = error
        .get("message")
        .and_then(|m| m.as_str())
        .or_else(|| error.as_str());
    Some(match message {
        Some(text) => text.to_string(),
        None => error.to_string(),
    })
}

/// Turns a raw SSE byte stream into parsed [`StreamChunk`]s.
///
/// The stream ends at `data: [DONE]` or after the first error. A byte stream
/// that ends without `[DONE]` and without any `finish_reason` was cut off and
/// yields [`OpenAiError::StreamEnded`].
fn sse_chunks<S, B, E>(bytes: S) -> impl Stream<Item = std::result::Result<StreamChunk, OpenAiError>> + Send
where
    S: Stream<Item = std::result::Result<B, E>> + Send + 'static,
    B: AsRef<[u8]> + Send,
    E: Into<OpenAiError> + Send,
{
    use futures::StreamExt;
    use std::collections::VecDeque;

    struct State<S> {
        bytes: Pin<Box<S>>,
        buf: SseLineBuffer,
        queue: VecDeque<std::result::Result<SseItem, OpenAiError>>,
        saw_finish: bool,
        eof: bool,
        ended: bool,
    }

    let state = State {
        bytes: Box::pin(bytes),
        buf: SseLineBuffer::default(),
        queue: VecDeque::new(),
        saw_finish: false,
        eof: false,
        ended: false,
    };

    futures::stream::unfold(state, |mut st| async move {
        loop {
            if st.ended {
                return None;
            }
            match st.queue.pop_front() {
                Some(Ok(SseItem::Chunk(chunk))) => {
                    if chunk.choices.iter().any(|c| c.finish_reason.is_some()) {
                        st.saw_finish = true;
                    }
                    return Some((Ok(chunk), st));
                }
                Some(Ok(SseItem::Done)) => return None,
                Some(Err(e)) => {
                    st.ended = true;
                    return Some((Err(e), st));
                }
                None => {}
            }
            if st.eof {
                st.ended = true;
                if st.saw_finish {
                    return None;
                }
                return Some((Err(OpenAiError::StreamEnded), st));
            }
            match st.bytes.next().await {
                Some(Ok(b)) => st.queue.extend(st.buf.push(b.as_ref())),
                Some(Err(e)) => {
                    st.ended = true;
                    return Some((Err(e.into()), st));
                }
                None => {
                    st.eof = true;
                    st.queue.extend(st.buf.finish());
                }
            }
        }
    })
}

/// What a consumed chat stream produced.
#[derive(Debug, Default)]
pub struct StreamOutcome {
    /// Concatenated text deltas.
    pub text: String,
    /// Tool calls assembled from `delta.tool_calls` fragments.
    pub tool_calls: Vec<ToolCall>,
    /// Last `finish_reason` seen, e.g. `stop`, `length` or `tool_calls`.
    pub finish_reason: Option<String>,
}

/// Prefix of a reasoning chunk handed to `on_chunk`; the same marker the
/// Ollama and native paths use, so callers split the stream one way.
const THINK_PREFIX: &str = "__THINK__:";

/// Drains a chat stream, forwarding each non-empty text delta to `on_chunk`
/// and aggregating tool-call fragments. Reasoning deltas are forwarded with
/// [`THINK_PREFIX`] (newlines escaped as `\n`) and are not part of the
/// returned text. Returns the first stream error instead of a partial answer.
pub async fn collect_stream<S>(
    mut stream: S,
    on_chunk: &mut (dyn FnMut(String) + Send),
) -> std::result::Result<StreamOutcome, OpenAiError>
where
    S: Stream<Item = std::result::Result<StreamChunk, OpenAiError>> + Unpin,
{
    use futures::StreamExt;

    let mut out = StreamOutcome::default();
    let mut calls = ToolCallAggregator::default();
    while let Some(item) = stream.next().await {
        let chunk = item?;
        for choice in chunk.choices {
            let reasoning = choice.delta.reasoning_content.or(choice.delta.reasoning);
            if let Some(thought) = reasoning
                && !thought.is_empty()
            {
                on_chunk(format!("{THINK_PREFIX}{}", thought.replace('\n', "\\n")));
            }
            if let Some(delta) = choice.delta.content
                && !delta.is_empty()
            {
                out.text.push_str(&delta);
                on_chunk(delta);
            }
            if let Some(tc) = &choice.delta.tool_calls {
                calls.push(tc);
            }
            if choice.finish_reason.is_some() {
                out.finish_reason = choice.finish_reason;
            }
        }
    }
    out.tool_calls = calls.finish();
    Ok(out)
}

// ── Embeddings ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct EmbeddingRequest {
    pub model: String,
    pub input: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub encoding_format: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingResponse {
    #[serde(default)] pub object: String,
    pub data: Vec<EmbeddingData>,
    #[serde(default)] pub model: String,
    #[serde(default)] pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingData {
    #[serde(default)] pub object: String,
    pub embedding: Vec<f32>,
    #[serde(default)] pub index: u32,
}

// ── Models ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct ModelList {
    #[serde(default)] pub object: String,
    pub data: Vec<ModelInfo>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    #[serde(default)] pub object: String,
    pub created: Option<u64>,
    pub owned_by: Option<String>,
}

// ── REST client ───────────────────────────────────────────────────────────────

/// Default API root: the OpenAI cloud API.
const BASE_URL: &str = "https://api.openai.com/v1";

#[derive(Clone)]
pub struct OpenAiClient {
    client: Client,
    api_key: Option<String>,
    base_url: String,
    retry: RetryPolicy,
}

impl OpenAiClient {
    pub fn new(api_key: Option<String>) -> Self {
        Self {
            client: Client::new(),
            api_key,
            base_url: BASE_URL.into(),
            retry: RetryPolicy::default(),
        }
    }

    pub fn with_base_url(mut self, url: impl Into<String>) -> Self { self.base_url = url.into(); self }

    /// Sets how throttled (429) and overloaded (503) responses are retried.
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self { self.retry = retry; self }

    /// Adds the bearer token, only when a non-empty key is configured.
    fn auth(&self, rb: RequestBuilder) -> RequestBuilder {
        match self.api_key.as_deref() {
            Some(k) if !k.is_empty() => rb.bearer_auth(k),
            _ => rb,
        }
    }

    async fn check(resp: reqwest::Response) -> std::result::Result<reqwest::Response, OpenAiError> {
        let status = resp.status();
        if status.is_success() { return Ok(resp); }
        let msg = resp.text().await.unwrap_or_default();
        Err(OpenAiError::Api { status: status.as_u16(), message: msg })
    }

    pub async fn chat(&self, req: ChatRequest) -> std::result::Result<ChatResponse, OpenAiError> {
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.post(format!("{}/chat/completions", self.base_url))).json(&req)
        }).await?;
        Ok(Self::check(resp).await?.json().await?)
    }

    pub async fn chat_stream(
        &self, mut req: ChatRequest,
    ) -> std::result::Result<Pin<Box<dyn Stream<Item = std::result::Result<StreamChunk, OpenAiError>> + Send>>, OpenAiError> {
        req.stream = Some(true);
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.post(format!("{}/chat/completions", self.base_url))).json(&req)
        }).await?;
        let resp = Self::check(resp).await?;
        Ok(Box::pin(sse_chunks(resp.bytes_stream())))
    }

    pub async fn embeddings(&self, req: EmbeddingRequest) -> std::result::Result<EmbeddingResponse, OpenAiError> {
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.post(format!("{}/embeddings", self.base_url))).json(&req)
        }).await?;
        Ok(Self::check(resp).await?.json().await?)
    }

    pub async fn list_models(&self) -> std::result::Result<ModelList, OpenAiError> {
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.get(format!("{}/models", self.base_url)))
        }).await?;
        Ok(Self::check(resp).await?.json().await?)
    }
}

// ── LlmProvider ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct OpenAiProvider {
    /// Optional bearer token; local servers usually need none.
    api_key: Option<String>,
    /// Model used when the [`ModelConfig`] names none.
    default_model: String,
    /// API root override; `None` = the public OpenAI API.
    base_url: Option<String>,
    retry: RetryPolicy,
}

#[derive(Debug, Clone, Default)]
pub struct OpenAiOptions {
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

impl OpenAiOptions {
    /// Options carrying the generation settings of a [`ModelConfig`]
    /// (currently its temperature).
    pub fn for_model(model: &ModelConfig) -> Self {
        Self { temperature: model.temperature, ..Self::default() }
    }
}

/// Upper bound on model <-> tool round trips for one request.
#[cfg(feature = "tools")]
const MAX_TOOL_ROUNDS: usize = 10;

impl OpenAiProvider {
    /// Creates a provider from `config`, honouring `config.base_url`.
    pub fn new(config: OpenAiConfig) -> Self {
        Self {
            api_key: config.api_key,
            default_model: String::new(),
            base_url: Some(config.base_url),
            retry: RetryPolicy::default(),
        }
    }

    /// Creates a provider for the server at `base_url` (e.g.
    /// `http://host:8080/v1`), with an optional API key.
    pub fn with_base_url(base_url: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            api_key,
            default_model: String::new(),
            base_url: Some(base_url.into()),
            retry: RetryPolicy::default(),
        }
    }

    /// Sets how throttled (429) and overloaded (503) responses are retried.
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into();
        self
    }

    fn client(&self) -> OpenAiClient {
        let client = OpenAiClient::new(self.api_key.clone()).with_retry(self.retry);
        match &self.base_url {
            Some(url) => client.with_base_url(url.trim_end_matches('/')),
            None => client,
        }
    }

    fn model_id<'a>(&'a self, cfg: &'a ModelConfig) -> &'a str {
        if cfg.model.is_empty() { &self.default_model } else { &cfg.model }
    }

    /// Builds a chat request for `messages` with the caller's options.
    fn request(&self, model: &ModelConfig, messages: Vec<Message>, options: &OpenAiOptions) -> ChatRequest {
        let mut req = ChatRequest::new(self.model_id(model), messages);
        if let Some(t) = options.temperature { req = req.temperature(t); }
        if let Some(n) = options.max_tokens  { req = req.max_tokens(n); }
        req
    }

    /// Runs a chat request to completion.
    ///
    /// When the model is allowed tools (`model.tool`) and a registry with
    /// tools is supplied, tool calls are executed and their results fed back
    /// until the model answers in text (at most [`MAX_TOOL_ROUNDS`] rounds).
    async fn run_chat(
        &self,
        model: &ModelConfig,
        mut messages: Vec<Message>,
        options: &OpenAiOptions,
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        #[cfg(feature = "tools")]
        let tools: Vec<Tool> = match components {
            Some(c) if model.tool.unwrap_or(false) => openai_tools(c),
            _ => Vec::new(),
        };

        #[cfg(feature = "tools")]
        for _ in 0..MAX_TOOL_ROUNDS {
            let mut req = self.request(model, messages.clone(), options);
            if !tools.is_empty() {
                req = req.tools(tools.clone());
            }
            debug!("OpenAI chat → model={} ({} messages)", req.model, messages.len());
            let resp = self.client().chat(req).await
                .map_err(|e| ErhLlmError::OpenAiError(e.to_string()))?;
            let message = resp.choices.into_iter().next()
                .ok_or_else(|| ErhLlmError::OpenAiError("Empty response from OpenAI server".into()))?
                .message;

            let calls = message.tool_calls.unwrap_or_default();
            if calls.is_empty() || tools.is_empty() {
                return message.content
                    .ok_or_else(|| ErhLlmError::OpenAiError("Empty response from OpenAI server".into()));
            }

            // Echo the assistant turn that asked for the tools, then answer each call.
            let mut asked = Message::assistant(message.content.unwrap_or_default());
            asked.tool_calls = Some(calls.clone());
            messages.push(asked);
            for call in calls {
                let args = call.function.parse_arguments()
                    .unwrap_or_else(|_| serde_json::Value::String(call.function.arguments.clone()));
                let result = match components {
                    Some(c) => c.execute_tool(&call.function.name, args).await
                        .unwrap_or_else(|| format!("Tool '{}' not found", call.function.name)),
                    None => format!("Tool '{}' not found", call.function.name),
                };
                debug!("OpenAI tool '{}' -> {} bytes", call.function.name, result.len());
                messages.push(Message::tool_result(call.id.clone(), result));
            }
        }
        #[cfg(feature = "tools")]
        return Err(ErhLlmError::OpenAiError(format!(
            "model still requesting tools after {MAX_TOOL_ROUNDS} rounds"
        )));

        #[cfg(not(feature = "tools"))]
        {
            let req = self.request(model, messages, options);
            debug!("OpenAI chat → model={}", req.model);
            let resp = self.client().chat(req).await
                .map_err(|e| ErhLlmError::OpenAiError(e.to_string()))?;
            resp.first_content()
                .map(str::to_owned)
                .ok_or_else(|| ErhLlmError::OpenAiError("Empty response from OpenAI server".into()))
        }
    }
}

/// Replays stored turns as user/assistant message pairs. Turns whose
/// `bot_response` is empty are skipped: an empty assistant message is
/// rejected or misread by the API.
fn history_messages(history: &[ErhChatMessage]) -> Vec<Message> {
    let mut out = Vec::with_capacity(history.len() * 2);
    for m in history {
        if m.bot_response.trim().is_empty() {
            debug!("OpenAI: skipping history turn with empty bot_response");
            continue;
        }
        out.push(Message::user(&m.user_message));
        out.push(Message::assistant(&m.bot_response));
    }
    out
}

/// Converts a component registry into OpenAI tool definitions.
#[cfg(feature = "tools")]
fn openai_tools(components: &ComponentRegistry) -> Vec<Tool> {
    components
        .get_tool_definitions()
        .into_iter()
        .filter_map(|def| {
            let name = def.get("name")?.as_str()?.to_string();
            let description = def.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let parameters = def.get("parameters").cloned()?;
            Some(Tool::function(name, description, parameters))
        })
        .collect()
}

#[async_trait::async_trait]
impl LlmProvider for OpenAiProvider {
    type Options = OpenAiOptions;

    async fn embed(&self, model: &ModelConfig, chunk: String) -> Result<Vec<f32>> {
        let req = EmbeddingRequest {
            model: self.model_id(model).to_string(),
            input: vec![chunk],
            encoding_format: None,
        };
        let resp = self.client().embeddings(req).await
            .map_err(|e| ErhLlmError::OpenAiError(e.to_string()))?;
        resp.data.into_iter().next()
            .map(|d| d.embedding)
            .ok_or_else(|| ErhLlmError::OpenAiError("Empty embedding response".into()))
    }

    async fn chat(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        options: Self::Options,
        user_text: String,
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        let mut messages = history_messages(&history);
        messages.push(Message::user(&user_text));

        self.run_chat(
            model, messages, &options,
            #[cfg(feature = "tools")] components,
        ).await
    }

    async fn chat_with_system(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        options: Self::Options,
        system: String,
        user_query: String,
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        let mut messages = vec![Message::system(&system)];
        messages.extend(history_messages(&history));
        messages.push(Message::user(&user_query));

        self.run_chat(
            model, messages, &options,
            #[cfg(feature = "tools")] components,
        ).await
    }

    /// Streams an answer, forwarding each text delta to `on_chunk`.
    ///
    /// The streaming request carries no tool definitions (tool use is
    /// answered through the non-streaming tool loop by the caller). A stream
    /// error (transport, UTF-8, JSON, truncation) is returned as
    /// `OpenAiError`, never as a partial `Ok`.
    #[allow(clippy::too_many_arguments)]
    async fn stream_chat_with_system(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        options: Self::Options,
        system: String,
        user_query: String,
        on_chunk: &mut (dyn FnMut(String) + Send),
        #[cfg(feature = "tools")] _components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        let mut messages = vec![Message::system(&system)];
        messages.extend(history_messages(&history));
        messages.push(Message::user(&user_query));

        let req = self.request(model, messages, &options);

        debug!("OpenAI stream_chat_with_system → model={}", req.model);
        let stream = self.client().chat_stream(req).await
            .map_err(|e| ErhLlmError::OpenAiError(e.to_string()))?;

        let outcome = collect_stream(stream, on_chunk).await
            .map_err(|e| ErhLlmError::OpenAiError(format!("stream failed: {e}")))?;

        if outcome.finish_reason.as_deref() == Some("length") {
            log::warn!("OpenAI stream stopped at max_tokens; answer is truncated");
        }
        if !outcome.tool_calls.is_empty() {
            let names: Vec<&str> = outcome.tool_calls.iter().map(|c| c.function.name.as_str()).collect();
            if outcome.text.trim().is_empty() {
                return Err(ErhLlmError::OpenAiError(format!(
                    "stream ended in tool call(s) {names:?}, which the streaming path does not execute"
                )));
            }
            log::warn!("OpenAI stream: ignoring tool call(s) {names:?} after a text answer");
        }
        Ok(outcome.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    /// Builds one SSE `data:` line for a content delta.
    fn content_line(text: &str) -> String {
        format!(
            "data: {}\n\n",
            serde_json::json!({
                "id": "x", "model": "m",
                "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": null }]
            })
        )
    }

    fn texts(items: &[SseItem]) -> String {
        items.iter().filter_map(|i| match i {
            SseItem::Chunk(c) => c.choices[0].delta.content.clone(),
            SseItem::Done => None,
        }).collect()
    }

    /// A multi-byte character split across network chunks is reassembled.
    #[test]
    fn line_buffer_reassembles_split_utf8() {
        let body = format!("{}data: [DONE]\n\n", content_line("Ålö €"));
        let bytes = body.as_bytes();
        let mut buf = SseLineBuffer::default();
        let mut items = Vec::new();
        for b in bytes {
            items.extend(buf.push(std::slice::from_ref(b)).into_iter().map(|r| r.unwrap()));
        }
        assert_eq!(texts(&items), "Ålö €");
        assert!(matches!(items.last(), Some(SseItem::Done)));
    }

    /// Malformed JSON is an error, not a silently skipped line.
    #[test]
    fn line_buffer_reports_bad_json() {
        let mut buf = SseLineBuffer::default();
        let items = buf.push(b"data: {not json}\n");
        assert!(matches!(items.as_slice(), [Err(OpenAiError::Json(_))]));
    }

    /// Tool-call fragments are merged by index.
    #[test]
    fn tool_call_fragments_are_aggregated_by_index() {
        let deltas: Vec<Vec<ToolCallDelta>> = [
            r#"[{"index":0,"id":"abc","type":"function","function":{"name":"get_weather","arguments":"{\"ci"}}]"#,
            r#"[{"index":0,"function":{"arguments":"ty\":\"Lund\"}"}}]"#,
        ].iter().map(|s| serde_json::from_str(s).unwrap()).collect();

        let mut agg = ToolCallAggregator::default();
        for d in &deltas { agg.push(d); }
        let calls = agg.finish();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "abc");
        assert_eq!(calls[0].function.parse_arguments().unwrap(), serde_json::json!({"city": "Lund"}));
    }

    /// A body cut off before `[DONE]` or any finish_reason is an error.
    #[tokio::test]
    async fn truncated_stream_is_an_error() {
        let stream = sse_chunks(futures::stream::iter(
            vec![Ok::<_, OpenAiError>(content_line("half").into_bytes())],
        ));
        let items: Vec<_> = stream.collect().await;
        assert!(matches!(items.last(), Some(Err(OpenAiError::StreamEnded))));
    }

    /// History turns without an answer are not replayed.
    #[test]
    fn empty_bot_responses_are_skipped_in_history() {
        let turn = |u: &str, b: &str| ErhChatMessage {
            user_message: u.into(),
            bot_response: b.into(),
            ..Default::default()
        };
        let msgs = history_messages(&[turn("q1", "a1"), turn("q2", "  "), turn("q3", "a3")]);
        let texts: Vec<_> = msgs.iter().map(|m| m.content.clone().unwrap()).collect();
        assert_eq!(texts, ["q1", "a1", "q3", "a3"]);
    }

    fn model(name: &str) -> ModelConfig { ModelConfig::new(name) }

    /// Chat goes to `{base}/chat/completions` with the model and messages, and
    /// the first choice's text is returned. No Authorization header without a key.
    #[tokio::test]
    async fn chat_posts_to_chat_completions_without_key() {
        let mut server = mockito::Server::new_async().await;
        let m = server.mock("POST", "/v1/chat/completions")
            .match_header("authorization", mockito::Matcher::Missing)
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({
                "model": "qwen",
                "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hej"}]
            })))
            .with_status(200)
            .with_header("content-type", "application/json")
            // llama-server style: no id/usage fields
            .with_body(r#"{"choices":[{"message":{"role":"assistant","content":"svar"},"finish_reason":"stop"}]}"#)
            .create_async().await;

        let p = OpenAiProvider::with_base_url(format!("{}/v1", server.url()), None);
        let out = p.chat_with_system(
            &model("qwen"), vec![], OpenAiOptions::default(), "sys".into(), "hej".into(),
            #[cfg(feature = "tools")] None,
        ).await.unwrap();
        assert_eq!(out, "svar");
        m.assert_async().await;
    }

    /// A configured key is sent as a bearer token.
    #[tokio::test]
    async fn chat_sends_bearer_when_key_set() {
        let mut server = mockito::Server::new_async().await;
        let m = server.mock("POST", "/v1/chat/completions")
            .match_header("authorization", "Bearer sk-test")
            .with_status(200)
            .with_body(r#"{"choices":[{"message":{"content":"ok"}}]}"#)
            .create_async().await;

        let p = OpenAiProvider::with_base_url(format!("{}/v1/", server.url()), Some("sk-test".into()));
        let out = p.chat(
            &model("m"), vec![], OpenAiOptions::default(), "x".into(),
            #[cfg(feature = "tools")] None,
        ).await.unwrap();
        assert_eq!(out, "ok");
        m.assert_async().await;
    }

    /// Embeddings go to `{base}/embeddings` and return the first vector.
    #[tokio::test]
    async fn embed_returns_first_vector() {
        let mut server = mockito::Server::new_async().await;
        let m = server.mock("POST", "/v1/embeddings")
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({
                "model": "emb", "input": ["text"]
            })))
            .with_status(200)
            .with_body(r#"{"data":[{"embedding":[0.5,-1.0,2.0],"index":0}]}"#)
            .create_async().await;

        let p = OpenAiProvider::with_base_url(format!("{}/v1", server.url()), None);
        let v = p.embed(&model("emb"), "text".into()).await.unwrap();
        assert_eq!(v, vec![0.5, -1.0, 2.0]);
        m.assert_async().await;
    }

    /// Builds one SSE `data:` line whose delta holds `field: text`.
    fn delta_line(field: &str, text: &str) -> String {
        format!(
            "data: {}\n\n",
            serde_json::json!({
                "id": "x", "model": "m",
                "choices": [{ "index": 0, "delta": { field: text }, "finish_reason": null }]
            })
        )
    }

    /// Reasoning deltas, under either field name, are forwarded as
    /// `__THINK__:` chunks and kept out of the answer.
    #[tokio::test]
    async fn reasoning_deltas_are_forwarded_as_think_chunks() {
        let body = format!(
            "{}{}{}data: {}\n\ndata: [DONE]\n\n",
            delta_line("reasoning_content", "first\nthought"),
            delta_line("reasoning", "second"),
            content_line("answer"),
            serde_json::json!({"id":"x","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})
        );
        let stream = Box::pin(sse_chunks(futures::stream::iter(vec![
            Ok::<_, OpenAiError>(body.into_bytes()),
        ])));

        let mut seen = Vec::new();
        let outcome = collect_stream(stream, &mut |c| seen.push(c)).await.unwrap();

        assert_eq!(outcome.text, "answer");
        assert_eq!(seen, vec!["__THINK__:first\\nthought", "__THINK__:second", "answer"]);
    }

    /// An error object sent inside a stream is reported with the server's
    /// own message, in both forms servers use.
    #[test]
    fn stream_error_objects_carry_the_server_message() {
        let mut buf = SseLineBuffer::default();
        let items = buf.push(
            b"data: {\"error\":{\"message\":\"model overloaded\",\"type\":\"server_error\"}}\n\
              data: {\"error\":\"out of memory\"}\n\
              data: {\"unexpected\":true}\n",
        );
        assert!(matches!(&items[0], Err(OpenAiError::StreamError(m)) if m == "model overloaded"), "{:?}", items[0]);
        assert!(matches!(&items[1], Err(OpenAiError::StreamError(m)) if m == "out of memory"), "{:?}", items[1]);
        assert!(matches!(&items[2], Err(OpenAiError::Json(_))), "{:?}", items[2]);
    }

    /// Streaming forwards each delta and returns the full text.
    #[tokio::test]
    async fn stream_chat_forwards_deltas() {
        let mut server = mockito::Server::new_async().await;
        let body = format!(
            "{}{}data: {}\n\ndata: [DONE]\n\n",
            content_line("Hej "), content_line("där"),
            serde_json::json!({"id":"x","model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})
        );
        let m = server.mock("POST", "/v1/chat/completions")
            .match_body(mockito::Matcher::PartialJson(serde_json::json!({"stream": true})))
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body(body)
            .create_async().await;

        let p = OpenAiProvider::with_base_url(format!("{}/v1", server.url()), None);
        let mut seen = Vec::new();
        let out = p.stream_chat_with_system(
            &model("m"), vec![], OpenAiOptions::default(), "s".into(), "u".into(),
            &mut |c| seen.push(c),
            #[cfg(feature = "tools")] None,
        ).await.unwrap();
        assert_eq!(out, "Hej där");
        assert_eq!(seen, ["Hej ", "där"]);
        m.assert_async().await;
    }

    /// A non-2xx status is returned as `OpenAiError`, with the server's message.
    #[tokio::test]
    async fn http_error_is_reported() {
        let mut server = mockito::Server::new_async().await;
        server.mock("POST", "/v1/chat/completions")
            .with_status(404).with_body("model not found")
            .create_async().await;

        let p = OpenAiProvider::with_base_url(format!("{}/v1", server.url()), None);
        let err = p.chat(
            &model("nope"), vec![], OpenAiOptions::default(), "x".into(),
            #[cfg(feature = "tools")] None,
        ).await.unwrap_err();
        let s = err.to_string();
        assert!(matches!(err, ErhLlmError::OpenAiError(_)), "{s}");
        assert!(s.contains("404") && s.contains("model not found"), "{s}");
    }
}
