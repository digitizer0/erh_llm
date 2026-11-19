//! MistralAI backend — local REST client + [`LlmProvider`] implementation.
//! API docs: <https://docs.mistral.ai/api/>

#![allow(dead_code)]

use futures::Stream;
use log::debug;
use reqwest::{Client, RequestBuilder};
use serde::{Deserialize, Serialize};
use std::pin::Pin;

use crate::errors::{ErhLlmError, Result};
use crate::provider::{LlmProvider, MistralConfig};
use crate::retry::{send_with_retry, RetryPolicy};
use crate::{ChatMessage as ErhChatMessage, ModelConfig};
#[cfg(feature = "tools")]
use crate::ComponentRegistry;

// ── Client error ─────────────────────────────────────────────────────────────

#[derive(Debug, thiserror::Error)]
pub enum MistralError {
    #[error("HTTP error {status}: {message}")]
    Api { status: u16, message: String },
    #[error("reqwest error: {0}")]
    Reqwest(#[from] reqwest::Error),
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Stream ended unexpectedly")]
    StreamEnded,
    #[error("invalid UTF-8 in stream: {0}")]
    Utf8(#[from] std::str::Utf8Error),
}

// ── Message types ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role { System, User, Assistant, Tool }

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent { Text(String), Parts(Vec<ContentPart>) }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: MessageContent,
    #[serde(skip_serializing_if = "Option::is_none")] pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tool_call_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tool_calls: Option<Vec<ToolCall>>,
}

impl Message {
    fn mk(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: MessageContent::Text(content.into()), name: None, tool_call_id: None, tool_calls: None }
    }
    pub fn system(c: impl Into<String>) -> Self { Self::mk(Role::System, c) }
    pub fn user(c: impl Into<String>) -> Self { Self::mk(Role::User, c) }
    pub fn assistant(c: impl Into<String>) -> Self { Self::mk(Role::Assistant, c) }
    pub fn user_parts(parts: Vec<ContentPart>) -> Self {
        Self { role: Role::User, content: MessageContent::Parts(parts), name: None, tool_call_id: None, tool_calls: None }
    }
    pub fn tool_result(id: impl Into<String>, content: impl Into<String>) -> Self {
        Self { role: Role::Tool, content: MessageContent::Text(content.into()), name: None, tool_call_id: Some(id.into()), tool_calls: None }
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
        Self { tool_type: "function".into(), function: FunctionDef { name: name.into(), description: Some(description.into()), parameters } }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto, None, Any,
    #[serde(untagged)]
    Specific { #[serde(rename = "type")] tool_type: String, function: FunctionName },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionName { pub name: String }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")] pub call_type: String,
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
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
    #[serde(skip_serializing_if = "Option::is_none")] pub min_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")] pub stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")] pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")] pub random_seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tools: Option<Vec<Tool>>,
    #[serde(skip_serializing_if = "Option::is_none")] pub tool_choice: Option<ToolChoice>,
    #[serde(skip_serializing_if = "Option::is_none")] pub response_format: Option<ResponseFormat>,
    #[serde(skip_serializing_if = "Option::is_none")] pub safe_prompt: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")] pub prediction: Option<Prediction>,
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
    pub fn seed(mut self, s: u64) -> Self { self.random_seed = Some(s); self }
    pub fn safe_prompt(mut self) -> Self { self.safe_prompt = Some(true); self }
    pub fn predict(mut self, prefix: impl Into<String>) -> Self {
        self.prediction = Some(Prediction { pred_type: "content".into(), content: prefix.into() });
        self
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    #[serde(rename = "type")] pub pred_type: String,
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ChatResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

impl ChatResponse {
    /// Returns the text of the first choice, if any.
    pub fn first_content(&self) -> Option<&str> {
        self.choices.first()?.message.content.as_deref()
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Choice {
    pub index: u32,
    pub message: AssistantMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AssistantMessage {
    pub role: String,
    pub content: Option<String>,
    pub tool_calls: Option<Vec<ToolCall>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

// ── Streaming ─────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct StreamChunk {
    pub id: String,
    pub model: String,
    pub choices: Vec<StreamChoice>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamChoice {
    pub index: u32,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

/// Incremental message fragment of one streamed choice.
#[derive(Debug, Clone, Deserialize)]
pub struct Delta {
    pub role: Option<String>,
    pub content: Option<String>,
    /// Tool-call fragments; aggregate them with [`ToolCallAggregator`].
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// One streamed tool-call fragment. Every field is optional: the first
/// fragment of a call usually carries `id` and `function.name`, later ones
/// only further pieces of `function.arguments`.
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
/// delta when no index is sent): `id`, `type` and `name` are taken from the
/// first fragment that carries them, `arguments` strings are concatenated.
#[derive(Debug, Default)]
pub struct ToolCallAggregator {
    calls: std::collections::BTreeMap<u32, PartialToolCall>,
}

/// A tool call that is still being assembled from fragments.
#[derive(Debug, Default)]
struct PartialToolCall {
    id: Option<String>,
    call_type: Option<String>,
    name: Option<String>,
    arguments: String,
}

impl ToolCallAggregator {
    /// Adds the tool-call fragments of one delta.
    ///
    /// * `deltas` - the `delta.tool_calls` array of a stream chunk.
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
                log::warn!("Mistral stream: dropping tool call #{idx} without a function name");
                return None;
            };
            Some(ToolCall {
                id: c.id.unwrap_or_else(|| format!("call_{idx}")),
                call_type: c.call_type.unwrap_or_else(|| "function".into()),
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

/// Splits a byte stream into SSE lines across network-chunk boundaries.
///
/// Bytes are buffered until a `\n` arrives, so a line (or a multi-byte UTF-8
/// character) split over two network chunks is decoded only once complete.
#[derive(Debug, Default)]
pub struct SseLineBuffer {
    buf: Vec<u8>,
}

impl SseLineBuffer {
    /// Feeds raw bytes and returns the items of every line completed by them.
    ///
    /// * `bytes` - the next network chunk.
    pub fn push(&mut self, bytes: &[u8]) -> Vec<std::result::Result<SseItem, MistralError>> {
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
    pub fn finish(&mut self) -> Option<std::result::Result<SseItem, MistralError>> {
        let rest = std::mem::take(&mut self.buf);
        parse_sse_line(&rest)
    }
}

/// Parses one complete SSE line (without its `\n`).
///
/// Returns `None` for lines that carry no data (blank lines, comments,
/// `event:`/`id:` fields), `Some(Ok(SseItem::Done))` for `data: [DONE]`, and a
/// parsed chunk or the UTF-8/JSON error otherwise.
fn parse_sse_line(line: &[u8]) -> Option<std::result::Result<SseItem, MistralError>> {
    let line = match std::str::from_utf8(line) {
        Ok(s) => s.trim_end_matches('\r'),
        Err(e) => return Some(Err(MistralError::Utf8(e))),
    };
    let data = line.strip_prefix("data:")?;
    let data = data.strip_prefix(' ').unwrap_or(data);
    if data.trim().is_empty() {
        return None;
    }
    if data.trim() == "[DONE]" {
        return Some(Ok(SseItem::Done));
    }
    Some(serde_json::from_str::<StreamChunk>(data).map(SseItem::Chunk).map_err(MistralError::Json))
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

/// Drains a chat stream, forwarding each non-empty text delta to `on_chunk`
/// and aggregating tool-call fragments.
///
/// * `stream` - items from [`MistralClient::chat_stream`].
/// * `on_chunk` - receives every text delta as it arrives.
///
/// Returns the first stream error instead of a partial answer.
pub async fn collect_stream<S>(
    mut stream: S,
    on_chunk: &mut (dyn FnMut(String) + Send),
) -> std::result::Result<StreamOutcome, MistralError>
where
    S: Stream<Item = std::result::Result<StreamChunk, MistralError>> + Unpin,
{
    use futures::StreamExt;

    let mut out = StreamOutcome::default();
    let mut calls = ToolCallAggregator::default();
    while let Some(item) = stream.next().await {
        let chunk = item?;
        for choice in chunk.choices {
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
    pub id: String,
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: Usage,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingData {
    pub object: String,
    pub embedding: Vec<f32>,
    pub index: u32,
}

// ── FIM (Codestral) ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize)]
pub struct FimRequest {
    pub model: String,
    pub prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")] pub suffix: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")] pub max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")] pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")] pub stop: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")] pub stream: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FimResponse {
    pub id: String,
    pub model: String,
    pub choices: Vec<FimChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FimChoice {
    pub index: u32,
    pub message: FimMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FimMessage { pub content: String }

// ── Models ────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Deserialize)]
pub struct ModelList {
    pub object: String,
    pub data: Vec<ModelInfo>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: Option<u64>,
    pub owned_by: Option<String>,
    pub capabilities: Option<serde_json::Value>,
    pub description: Option<String>,
    pub max_context_length: Option<u32>,
}

// ── REST client ───────────────────────────────────────────────────────────────

const BASE_URL: &str = "https://api.mistral.ai/v1";

#[derive(Clone)]
pub struct MistralClient {
    client: Client,
    api_key: String,
    base_url: String,
    retry: RetryPolicy,
}

impl MistralClient {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            client: Client::new(),
            api_key: api_key.into(),
            base_url: BASE_URL.into(),
            retry: RetryPolicy::default(),
        }
    }

    pub fn with_base_url(mut self, url: impl Into<String>) -> Self { self.base_url = url.into(); self }

    /// Sets how throttled (429) and overloaded (503) responses are retried.
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self { self.retry = retry; self }

    fn auth(&self, rb: RequestBuilder) -> RequestBuilder { rb.bearer_auth(&self.api_key) }

    async fn check(resp: reqwest::Response) -> std::result::Result<reqwest::Response, MistralError> {
        let status = resp.status();
        if status.is_success() { return Ok(resp); }
        let msg = resp.text().await.unwrap_or_default();
        Err(MistralError::Api { status: status.as_u16(), message: msg })
    }

    pub async fn chat(&self, req: ChatRequest) -> std::result::Result<ChatResponse, MistralError> {
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.post(format!("{}/chat/completions", self.base_url))).json(&req)
        }).await?;
        Ok(Self::check(resp).await?.json().await?)
    }

    pub async fn chat_stream(
        &self, mut req: ChatRequest,
    ) -> std::result::Result<Pin<Box<dyn Stream<Item = std::result::Result<StreamChunk, MistralError>> + Send>>, MistralError> {
        req.stream = Some(true);
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.post(format!("{}/chat/completions", self.base_url))).json(&req)
        }).await?;
        let resp = Self::check(resp).await?;

        Ok(Box::pin(sse_chunks(resp.bytes_stream())))
    }

    pub async fn embeddings(&self, req: EmbeddingRequest) -> std::result::Result<EmbeddingResponse, MistralError> {
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.post(format!("{}/embeddings", self.base_url))).json(&req)
        }).await?;
        Ok(Self::check(resp).await?.json().await?)
    }

    pub async fn fim(&self, req: FimRequest) -> std::result::Result<FimResponse, MistralError> {
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.post(format!("{}/fim/completions", self.base_url))).json(&req)
        }).await?;
        Ok(Self::check(resp).await?.json().await?)
    }

    pub async fn list_models(&self) -> std::result::Result<ModelList, MistralError> {
        let resp = send_with_retry(&self.retry, || {
            self.auth(self.client.get(format!("{}/models", self.base_url)))
        }).await?;
        Ok(Self::check(resp).await?.json().await?)
    }
}

/// Turns a raw SSE byte stream into parsed [`StreamChunk`]s.
///
/// Lines are reassembled across network chunks by [`SseLineBuffer`]. The
/// stream ends at `data: [DONE]` or after the first error. A byte stream
/// that ends without `[DONE]` and without any `finish_reason` was cut off
/// and yields [`MistralError::StreamEnded`].
///
/// * `bytes` - the response body, e.g. `reqwest::Response::bytes_stream()`.
fn sse_chunks<S, B, E>(bytes: S) -> impl Stream<Item = std::result::Result<StreamChunk, MistralError>> + Send
where
    S: Stream<Item = std::result::Result<B, E>> + Send + 'static,
    B: AsRef<[u8]> + Send,
    E: Into<MistralError> + Send,
{
    use futures::StreamExt;
    use std::collections::VecDeque;

    struct State<S> {
        bytes: Pin<Box<S>>,
        buf: SseLineBuffer,
        queue: VecDeque<std::result::Result<SseItem, MistralError>>,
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
                // Body over, queue drained, no `[DONE]` seen.
                st.ended = true;
                if st.saw_finish {
                    return None;
                }
                return Some((Err(MistralError::StreamEnded), st));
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

// ── LlmProvider ───────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct MistralProvider {
    api_key: String,
    /// Default model ID, e.g. `"mistral-medium-latest"`.
    default_model: String,
    /// API root override (proxy, gateway, mock server); `None` = public API.
    base_url: Option<String>,
    /// Retry behaviour for throttled/overloaded responses.
    retry: RetryPolicy,
}

#[derive(Debug, Clone, Default)]
pub struct MistralOptions {
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub safe_prompt: bool,
}

impl MistralOptions {
    /// Options carrying the generation settings of a [`ModelConfig`]
    /// (currently its temperature).
    pub fn for_model(model: &ModelConfig) -> Self {
        Self {
            temperature: model.temperature,
            ..Self::default()
        }
    }
}

/// Upper bound on model <-> tool round trips for one request.
#[cfg(feature = "tools")]
const MAX_TOOL_ROUNDS: usize = 10;

impl MistralProvider {
    /// Creates a provider from `config`, honouring `config.base_url`.
    pub fn new(config: MistralConfig) -> Self {
        Self {
            api_key: config.api_key,
            default_model: "mistral-medium-latest".into(),
            base_url: config.base_url,
            retry: RetryPolicy::default(),
        }
    }

    pub fn with_api_key(api_key: String) -> Self {
        Self {
            api_key,
            default_model: "mistral-medium-latest".into(),
            base_url: None,
            retry: RetryPolicy::default(),
        }
    }

    /// Sets how throttled (429) and overloaded (503) responses are retried.
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    /// Points the provider at another API root, e.g. `http://host/v1`.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.default_model = model.into(); self
    }

    fn client(&self) -> MistralClient {
        let client = MistralClient::new(&self.api_key).with_retry(self.retry);
        match &self.base_url {
            Some(url) => client.with_base_url(url.trim_end_matches('/')),
            None => client,
        }
    }

    fn model_id<'a>(&'a self, cfg: &'a ModelConfig) -> &'a str {
        if cfg.model.is_empty() { &self.default_model } else { &cfg.model }
    }

    /// Builds a chat request for `messages` with the caller's options.
    fn request(&self, model: &ModelConfig, messages: Vec<Message>, options: &MistralOptions) -> ChatRequest {
        let mut req = ChatRequest::new(self.model_id(model), messages);
        if let Some(t) = options.temperature { req = req.temperature(t); }
        if let Some(n) = options.max_tokens  { req = req.max_tokens(n); }
        if options.safe_prompt               { req = req.safe_prompt(); }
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
        options: &MistralOptions,
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        #[cfg(feature = "tools")]
        let tools: Vec<Tool> = match components {
            Some(c) if model.tool.unwrap_or(false) => mistral_tools(c),
            _ => Vec::new(),
        };

        #[cfg(feature = "tools")]
        for _ in 0..MAX_TOOL_ROUNDS {
            let mut req = self.request(model, messages.clone(), options);
            if !tools.is_empty() {
                req = req.tools(tools.clone());
            }
            debug!("Mistral chat → model={} ({} messages)", req.model, messages.len());
            let resp = self.client().chat(req).await
                .map_err(|e| ErhLlmError::MistralError(e.to_string()))?;
            let message = resp.choices.into_iter().next()
                .ok_or_else(|| ErhLlmError::MistralError("Empty response from Mistral".into()))?
                .message;

            let calls = message.tool_calls.unwrap_or_default();
            if calls.is_empty() || tools.is_empty() {
                return message.content
                    .ok_or_else(|| ErhLlmError::MistralError("Empty response from Mistral".into()));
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
                debug!("Mistral tool '{}' -> {} bytes", call.function.name, result.len());
                messages.push(Message::tool_result(call.id.clone(), result));
            }
        }
        #[cfg(feature = "tools")]
        return Err(ErhLlmError::MistralError(format!(
            "model still requesting tools after {MAX_TOOL_ROUNDS} rounds"
        )));

        #[cfg(not(feature = "tools"))]
        {
            let req = self.request(model, messages, options);
            debug!("Mistral chat → model={}", req.model);
            let resp = self.client().chat(req).await
                .map_err(|e| ErhLlmError::MistralError(e.to_string()))?;
            resp.first_content()
                .map(str::to_owned)
                .ok_or_else(|| ErhLlmError::MistralError("Empty response from Mistral".into()))
        }
    }
}

/// Replays stored turns as user/assistant message pairs.
///
/// Turns whose `bot_response` is empty (e.g. a tool-use turn or a failed
/// answer) are skipped entirely: an empty assistant message is rejected or
/// misread by the API.
///
/// * `history` - prior turns, oldest first.
fn history_messages(history: &[ErhChatMessage]) -> Vec<Message> {
    let mut out = Vec::with_capacity(history.len() * 2);
    for m in history {
        if m.bot_response.trim().is_empty() {
            debug!("Mistral: skipping history turn with empty bot_response");
            continue;
        }
        out.push(Message::user(&m.user_message));
        out.push(Message::assistant(&m.bot_response));
    }
    out
}

/// Converts a component registry into Mistral tool definitions.
#[cfg(feature = "tools")]
fn mistral_tools(components: &ComponentRegistry) -> Vec<Tool> {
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
impl LlmProvider for MistralProvider {
    type Options = MistralOptions;

    async fn embed(&self, model: &ModelConfig, chunk: String) -> Result<Vec<f32>> {
        let req = EmbeddingRequest {
            model: self.model_id(model).to_string(),
            input: vec![chunk],
            encoding_format: None,
        };
        let resp = self.client().embeddings(req).await
            .map_err(|e| ErhLlmError::MistralError(e.to_string()))?;
        resp.data.into_iter().next()
            .map(|d| d.embedding)
            .ok_or_else(|| ErhLlmError::MistralError("Empty embedding response".into()))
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
    /// answered through the non-streaming tool loop by the caller), so tool
    /// calls are not executed here. Should the model still end the stream in
    /// tool calls, they are aggregated and reported: as an error when there is
    /// no text to return, otherwise as a warning. A stream error (transport,
    /// UTF-8, JSON, truncation) is returned as `MistralError`, never as a
    /// partial `Ok`. `finish_reason == "length"` is logged and the (truncated)
    /// text returned.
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

        debug!("Mistral stream_chat_with_system → model={}", req.model);
        let stream = self.client().chat_stream(req).await
            .map_err(|e| ErhLlmError::MistralError(e.to_string()))?;

        let outcome = collect_stream(stream, on_chunk).await
            .map_err(|e| ErhLlmError::MistralError(format!("stream failed: {e}")))?;

        if outcome.finish_reason.as_deref() == Some("length") {
            log::warn!("Mistral stream stopped at max_tokens; answer is truncated");
        }
        if !outcome.tool_calls.is_empty() {
            let names: Vec<&str> = outcome.tool_calls.iter().map(|c| c.function.name.as_str()).collect();
            if outcome.text.trim().is_empty() {
                return Err(ErhLlmError::MistralError(format!(
                    "stream ended in tool call(s) {names:?}, which the streaming path does not execute"
                )));
            }
            log::warn!("Mistral stream: ignoring tool call(s) {names:?} after a text answer");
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

    /// Feeds `body` to a fresh buffer split at every byte position given.
    fn feed_split(body: &[u8], cuts: &[usize]) -> Vec<SseItem> {
        let mut buf = SseLineBuffer::default();
        let mut out = Vec::new();
        let mut prev = 0;
        for &c in cuts.iter().chain(std::iter::once(&body.len())) {
            out.extend(buf.push(&body[prev..c]).into_iter().map(|r| r.unwrap()));
            prev = c;
        }
        out.extend(buf.finish().map(|r| r.unwrap()));
        out
    }

    /// Concatenates the content deltas of parsed items.
    fn texts(items: &[SseItem]) -> String {
        items.iter().filter_map(|i| match i {
            SseItem::Chunk(c) => c.choices[0].delta.content.clone(),
            SseItem::Done => None,
        }).collect()
    }

    /// A line and a multi-byte character split across network chunks are
    /// reassembled before decoding; `[DONE]` is recognised.
    #[test]
    fn line_buffer_reassembles_split_lines_and_utf8() {
        let body = format!("{}{}data: [DONE]\n\n", content_line("Hej "), content_line("Ålö €"));
        let bytes = body.as_bytes();
        // Cut inside the 3-byte '€' and inside the first JSON line.
        let euro = body.find('€').unwrap();
        let items = feed_split(bytes, &[10, euro + 1, euro + 2]);
        assert_eq!(texts(&items), "Hej Ålö €");
        assert!(matches!(items.last(), Some(SseItem::Done)));

        // Byte-by-byte delivery gives the same result.
        let cuts: Vec<usize> = (1..bytes.len()).collect();
        assert_eq!(texts(&feed_split(bytes, &cuts)), "Hej Ålö €");
    }

    /// CRLF line endings, comments and non-data fields are tolerated; an
    /// unterminated final line is flushed by `finish`.
    #[test]
    fn line_buffer_handles_crlf_comments_and_trailing_line() {
        let body = format!(": keep-alive\r\nevent: chunk\r\n{}", content_line("a").replace('\n', "\r\n"));
        let mut buf = SseLineBuffer::default();
        let items: Vec<_> = buf.push(body.as_bytes()).into_iter().map(|r| r.unwrap()).collect();
        assert_eq!(texts(&items), "a");
        assert!(buf.push(b"data: [DO").is_empty());
        assert!(buf.push(b"NE]").is_empty());
        assert!(matches!(buf.finish(), Some(Ok(SseItem::Done))));
    }

    /// Malformed JSON is an error, not a silently skipped line.
    #[test]
    fn line_buffer_reports_bad_json() {
        let mut buf = SseLineBuffer::default();
        let items = buf.push(b"data: {not json}\n");
        assert!(matches!(items.as_slice(), [Err(MistralError::Json(_))]));
    }

    /// Tool-call fragments are merged by index: id/name from the first
    /// fragment, arguments concatenated.
    #[test]
    fn tool_call_fragments_are_aggregated_by_index() {
        let deltas: Vec<Vec<ToolCallDelta>> = [
            r#"[{"index":0,"id":"abc","type":"function","function":{"name":"get_weather","arguments":"{\"ci"}}]"#,
            r#"[{"index":1,"id":"def","function":{"name":"get_time","arguments":""}}]"#,
            r#"[{"index":0,"function":{"arguments":"ty\":\"Lund\"}"}}]"#,
            r#"[{"index":1,"function":{"arguments":{"tz":"CET"}}}]"#,
        ].iter().map(|s| serde_json::from_str(s).unwrap()).collect();

        let mut agg = ToolCallAggregator::default();
        for d in &deltas { agg.push(d); }
        let calls = agg.finish();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id, "abc");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.parse_arguments().unwrap(), serde_json::json!({"city": "Lund"}));
        assert_eq!(calls[1].id, "def");
        assert_eq!(calls[1].call_type, "function");
        assert_eq!(calls[1].function.parse_arguments().unwrap(), serde_json::json!({"tz": "CET"}));
    }

    /// A whole stream that ends in tool calls parses and yields complete calls.
    #[tokio::test]
    async fn stream_ending_in_tool_calls_yields_complete_calls() {
        let chunk = |delta: serde_json::Value, finish: Option<&str>| format!(
            "data: {}\n\n",
            serde_json::json!({"id":"x","model":"m","choices":[{"index":0,"delta":delta,"finish_reason":finish}]})
        );
        let body = [
            chunk(serde_json::json!({"role":"assistant","content":""}), None),
            chunk(serde_json::json!({"tool_calls":[{"index":0,"id":"c1","type":"function","function":{"name":"lookup","arguments":"{\"q\":"}}]}), None),
            chunk(serde_json::json!({"tool_calls":[{"index":0,"function":{"arguments":"\"rust\"}"}}]}), Some("tool_calls")),
            "data: [DONE]\n\n".to_string(),
        ].concat();
        // Deliver in 7-byte network chunks.
        let pieces: Vec<std::result::Result<Vec<u8>, MistralError>> =
            body.as_bytes().chunks(7).map(|c| Ok(c.to_vec())).collect();
        let stream = Box::pin(sse_chunks(futures::stream::iter(pieces)));

        let mut seen = Vec::new();
        let out = collect_stream(stream, &mut |c| seen.push(c)).await.unwrap();
        assert!(out.text.is_empty() && seen.is_empty());
        assert_eq!(out.finish_reason.as_deref(), Some("tool_calls"));
        assert_eq!(out.tool_calls.len(), 1);
        assert_eq!(out.tool_calls[0].id, "c1");
        assert_eq!(out.tool_calls[0].function.arguments, r#"{"q":"rust"}"#);
    }

    /// A JSON error mid-stream surfaces as an error, not a partial answer.
    #[tokio::test]
    async fn stream_json_error_is_not_partial_ok() {
        let body = format!("{}data: {{broken\n\n", content_line("partial"));
        let stream = Box::pin(sse_chunks(futures::stream::iter(
            vec![Ok::<_, MistralError>(body.into_bytes())],
        )));
        let mut seen = Vec::new();
        let err = collect_stream(stream, &mut |c| seen.push(c)).await.unwrap_err();
        assert!(matches!(err, MistralError::Json(_)), "{err:?}");
        assert_eq!(seen, ["partial"]);
    }

    /// A body cut off before `[DONE]` or any finish_reason is an error.
    #[tokio::test]
    async fn truncated_stream_is_an_error() {
        let stream = sse_chunks(futures::stream::iter(
            vec![Ok::<_, MistralError>(content_line("half").into_bytes())],
        ));
        let items: Vec<_> = stream.collect().await;
        assert!(matches!(items.last(), Some(Err(MistralError::StreamEnded))));
    }

    /// History turns without an answer are not replayed as empty assistant
    /// messages.
    #[test]
    fn empty_bot_responses_are_skipped_in_history() {
        let turn = |u: &str, b: &str| ErhChatMessage {
            user_message: u.into(),
            bot_response: b.into(),
            ..Default::default()
        };
        let msgs = history_messages(&[turn("q1", "a1"), turn("q2", "  "), turn("q3", "a3")]);
        let texts: Vec<String> = msgs.iter().map(|m| match &m.content {
            MessageContent::Text(t) => t.clone(),
            MessageContent::Parts(_) => String::new(),
        }).collect();
        assert_eq!(texts, ["q1", "a1", "q3", "a3"]);
    }
}
