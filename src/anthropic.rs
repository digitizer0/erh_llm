//! Native Anthropic API implementation using reqwest.
//!
//! Features:
//! - Chat (Messages API)
//! - Extended Thinking (claude-3-7-sonnet+)
//! - Prompt Caching
//! - Streaming (SSE)
//! - Vision / Multimodal (base64 & URL images)
//! - Token Counting
//! - Tool Use loop

use log::debug;
use serde::{Deserialize, Serialize};

use crate::errors::{ErhLlmError, Result};
use crate::provider::{AnthropicConfig, LlmProvider};
use crate::retry::{send_with_retry, RetryPolicy};
use crate::{ChatMessage as ErhChatMessage, ModelConfig};
#[cfg(feature = "tools")]
use crate::ComponentRegistry;

// ── Constants ────────────────────────────────────────────────────────────────

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const API_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 8192;

// ── Error ────────────────────────────────────────────────────────────────────

#[derive(Debug)]
pub enum AnthropicApiError {
    Http(reqwest::Error),
    Io(std::io::Error),
    Api { status: u16, body: String },
    Json(serde_json::Error),
}

impl std::fmt::Display for AnthropicApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Http(e) => write!(f, "HTTP error: {e}"),
            Self::Io(e) => write!(f, "IO error: {e}"),
            Self::Api { status, body } => write!(f, "Anthropic API error {status}: {body}"),
            Self::Json(e) => write!(f, "JSON error: {e}"),
        }
    }
}

impl From<reqwest::Error> for AnthropicApiError {
    fn from(e: reqwest::Error) -> Self { Self::Http(e) }
}
impl From<std::io::Error> for AnthropicApiError {
    fn from(e: std::io::Error) -> Self { Self::Io(e) }
}
impl From<serde_json::Error> for AnthropicApiError {
    fn from(e: serde_json::Error) -> Self { Self::Json(e) }
}
impl From<AnthropicApiError> for ErhLlmError {
    fn from(e: AnthropicApiError) -> Self {
        ErhLlmError::AnthropicError(e.to_string())
    }
}

// ── API types ────────────────────────────────────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "lowercase")]
pub enum Role { User, Assistant }

/// `cache_control: {"type":"ephemeral"}` — enables prompt caching on this block.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct CacheControl {
    #[serde(rename = "type")]
    pub kind: String, // "ephemeral"
}

impl CacheControl {
    pub fn ephemeral() -> Self { Self { kind: "ephemeral".into() } }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ImageSource {
    /// Base64-encoded image data.
    Base64 { media_type: String, data: String },
    /// Publicly accessible image URL.
    Url { url: String },
}

/// A content block in a message.
#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    Image {
        source: ImageSource,
        #[serde(skip_serializing_if = "Option::is_none")]
        cache_control: Option<CacheControl>,
    },
    /// Returned by the model when it wants to call a tool.
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    /// Sent by the user to return a tool result.
    ToolResult {
        tool_use_id: String,
        content: String,
    },
    /// Extended thinking block (claude-3-7-sonnet+). The `signature` must be
    /// echoed back unchanged when the block is replayed in a tool loop.
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// Redacted thinking block (opaque).
    RedactedThinking { data: String },
    /// Any block type this client does not model (server tool use, search
    /// results, ...). Parsed so the rest of the response survives; dropped
    /// when the assistant turn is echoed back (see [`ContentBlock::is_known`]).
    #[serde(other)]
    Unknown,
}

impl ContentBlock {
    pub fn text(s: impl Into<String>) -> Self {
        Self::Text { text: s.into(), cache_control: None }
    }
    pub fn text_cached(s: impl Into<String>) -> Self {
        Self::Text { text: s.into(), cache_control: Some(CacheControl::ephemeral()) }
    }
    pub fn image_base64(media_type: impl Into<String>, data: impl Into<String>) -> Self {
        Self::Image {
            source: ImageSource::Base64 { media_type: media_type.into(), data: data.into() },
            cache_control: None,
        }
    }
    pub fn image_url(url: impl Into<String>) -> Self {
        Self::Image {
            source: ImageSource::Url { url: url.into() },
            cache_control: None,
        }
    }
    pub fn tool_result(tool_use_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::ToolResult { tool_use_id: tool_use_id.into(), content: content.into() }
    }
    /// Returns the text if this is a Text block.
    pub fn as_text(&self) -> Option<&str> {
        if let Self::Text { text, .. } = self { Some(text) } else { None }
    }
    /// Returns the thinking if this is a Thinking block.
    pub fn as_thinking(&self) -> Option<&str> {
        if let Self::Thinking { thinking, .. } = self { Some(thinking) } else { None }
    }
    /// Returns false for [`ContentBlock::Unknown`], which cannot be sent back.
    pub fn is_known(&self) -> bool {
        !matches!(self, Self::Unknown)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ApiMessage {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl ApiMessage {
    pub fn user(content: Vec<ContentBlock>) -> Self { Self { role: Role::User, content } }
    pub fn user_text(text: impl Into<String>) -> Self {
        Self::user(vec![ContentBlock::text(text)])
    }
    pub fn assistant(content: Vec<ContentBlock>) -> Self { Self { role: Role::Assistant, content } }
    pub fn assistant_text(text: impl Into<String>) -> Self {
        Self::assistant(vec![ContentBlock::text(text)])
    }
}

/// A system prompt block — supports prompt caching via `cache_control`.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct SystemBlock {
    #[serde(rename = "type")]
    pub kind: String, // "text"
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

impl SystemBlock {
    pub fn new(text: impl Into<String>) -> Self {
        Self { kind: "text".into(), text: text.into(), cache_control: None }
    }
    pub fn cached(text: impl Into<String>) -> Self {
        Self { kind: "text".into(), text: text.into(), cache_control: Some(CacheControl::ephemeral()) }
    }
}

/// Tool definition sent to the API.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    pub input_schema: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<CacheControl>,
}

impl ToolDef {
    /// Simple single-string-input tool definition.
    pub fn simple(name: impl Into<String>, description: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            input_schema: serde_json::json!({
                "type": "object",
                "properties": {
                    "input": { "type": "string", "description": "Input for this tool" }
                },
                "required": ["input"]
            }),
            cache_control: None,
        }
    }
}

/// Extended thinking configuration.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct ThinkingConfig {
    #[serde(rename = "type")]
    pub kind: String, // "enabled"
    pub budget_tokens: u32,
}

impl ThinkingConfig {
    pub fn enabled(budget_tokens: u32) -> Self {
        Self { kind: "enabled".into(), budget_tokens }
    }
}

#[derive(Serialize, Clone, Debug)]
pub struct ChatRequest {
    pub model: String,
    pub max_tokens: u32,
    pub messages: Vec<ApiMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<Vec<SystemBlock>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<ToolDef>>,
    /// Extended thinking; only sent when a caller sets a budget.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<ThinkingConfig>,
    /// Never sent: current Claude models reject or ignore sampling knobs
    /// (`temperature`/`top_p`/`top_k`), so this is kept only for callers that
    /// read it and is skipped on the wire.
    #[serde(skip_serializing)]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stream: Option<bool>,
}

#[derive(Deserialize, Debug)]
pub struct ChatResponse {
    pub content: Vec<ContentBlock>,
    pub stop_reason: Option<String>,
    pub usage: Option<Usage>,
}

impl ChatResponse {
    /// Concatenates all Text blocks into a single string.
    pub fn text(&self) -> String {
        self.content.iter().filter_map(|b| b.as_text()).collect::<Vec<_>>().join("")
    }
    /// Concatenates all Thinking blocks into a single string.
    pub fn thinking(&self) -> String {
        self.content.iter().filter_map(|b| b.as_thinking()).collect::<Vec<_>>().join("")
    }
    pub fn tool_uses(&self) -> Vec<(&str, &str, &serde_json::Value)> {
        self.content.iter().filter_map(|b| {
            if let ContentBlock::ToolUse { id, name, input } = b {
                Some((id.as_str(), name.as_str(), input))
            } else { None }
        }).collect()
    }
}

#[derive(Deserialize, Debug, Default)]
pub struct Usage {
    pub input_tokens: u32,
    pub output_tokens: u32,
    pub cache_creation_input_tokens: Option<u32>,
    pub cache_read_input_tokens: Option<u32>,
}

/// Returned by [`AnthropicClient::stream_chat`].
pub struct StreamResult {
    /// The full concatenated text response.
    pub text: String,
    /// Extended thinking content (if any).
    pub thinking: String,
    pub usage: Option<Usage>,
}

// ── SSE event types (internal) ───────────────────────────────────────────────

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SseEvent {
    Ping,
    MessageStart { message: SseMessageStart },
    ContentBlockStart { index: u32, content_block: SseContentBlockStart },
    ContentBlockDelta { index: u32, delta: SseDelta },
    ContentBlockStop { index: u32 },
    MessageDelta { delta: SseMessageDelta, usage: Option<SseDeltaUsage> },
    MessageStop,
    Error { error: SseError },
    /// Event types added after this client was written.
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize, Debug)]
struct SseMessageStart {
    usage: Option<Usage>,
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SseContentBlockStart {
    Text { text: String },
    Thinking { thinking: String },
    ToolUse { id: String, name: String },
    RedactedThinking { data: String },
    /// Block types this client does not model.
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize, Debug)]
#[serde(tag = "type", rename_all = "snake_case")]
enum SseDelta {
    TextDelta { text: String },
    ThinkingDelta { thinking: String },
    InputJsonDelta { partial_json: String },
    SignatureDelta { signature: String },
    /// Delta types this client does not model (e.g. citations).
    #[serde(other)]
    Unknown,
}

#[derive(Deserialize, Debug)]
struct SseMessageDelta {
    stop_reason: Option<String>,
}

#[derive(Deserialize, Debug)]
struct SseDeltaUsage {
    output_tokens: u32,
}

#[derive(Deserialize, Debug)]
struct SseError {
    #[serde(rename = "type")]
    kind: String,
    message: String,
}

/// Folds SSE lines of a Messages stream into a [`StreamResult`].
#[derive(Default)]
struct StreamAccumulator {
    text: String,
    thinking: String,
    usage: Option<Usage>,
    stop_reason: Option<String>,
    stopped: bool,
}

impl StreamAccumulator {
    /// Handles one SSE line, forwarding text deltas to `on_chunk`.
    ///
    /// * `line` - one raw line of the response body.
    /// * `on_chunk` - receives each text delta.
    ///
    /// Returns `Ok(true)` once the stream is complete (`message_stop`), an
    /// error for an `error` event or malformed JSON, `Ok(false)` otherwise.
    fn feed_line(
        &mut self,
        line: &str,
        on_chunk: &mut impl FnMut(String),
    ) -> std::result::Result<bool, AnthropicApiError> {
        let line = line.trim();
        let Some(data) = line.strip_prefix("data:") else { return Ok(false) };
        let data = data.trim_start();
        if data == "[DONE]" {
            // Not sent by Anthropic; tolerated from proxies as a terminator.
            self.stopped = true;
            return Ok(true);
        }
        match serde_json::from_str::<SseEvent>(data)? {
            SseEvent::ContentBlockDelta { delta, .. } => match delta {
                SseDelta::TextDelta { text: chunk } => {
                    self.text.push_str(&chunk);
                    on_chunk(chunk);
                }
                SseDelta::ThinkingDelta { thinking: chunk } => self.thinking.push_str(&chunk),
                _ => {}
            },
            SseEvent::MessageStart { message } => self.usage = message.usage,
            SseEvent::MessageDelta { delta, usage } => {
                if delta.stop_reason.is_some() {
                    self.stop_reason = delta.stop_reason;
                }
                if let (Some(u), Some(total)) = (usage, self.usage.as_mut()) {
                    total.output_tokens = u.output_tokens;
                }
            }
            SseEvent::Error { error } => {
                return Err(AnthropicApiError::Api {
                    status: 0,
                    body: format!("{}: {}", error.kind, error.message),
                });
            }
            SseEvent::MessageStop => {
                self.stopped = true;
                return Ok(true);
            }
            _ => {}
        }
        Ok(false)
    }

    /// Ends the stream: an error if `message_stop` never arrived, a warning
    /// (but the text) if generation hit `max_tokens`.
    fn finish(self) -> std::result::Result<StreamResult, AnthropicApiError> {
        if !self.stopped {
            return Err(AnthropicApiError::Api {
                status: 0,
                body: format!(
                    "stream ended before message_stop after {} chars (stop_reason={:?})",
                    self.text.len(),
                    self.stop_reason
                ),
            });
        }
        if self.stop_reason.as_deref() == Some("max_tokens") {
            log::warn!("Anthropic stream stopped at max_tokens; answer is truncated");
        }
        Ok(StreamResult { text: self.text, thinking: self.thinking, usage: self.usage })
    }
}

// ── AnthropicClient ──────────────────────────────────────────────────────────

pub struct AnthropicClient {
    api_key: String,
    client: reqwest::Client,
    base_url: String,
    retry: RetryPolicy,
}

impl AnthropicClient {
    /// Creates a client for the public Anthropic API.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            client: reqwest::Client::new(),
            base_url: DEFAULT_BASE_URL.to_string(),
            retry: RetryPolicy::default(),
        }
    }

    /// Sets how throttled (429), overloaded (529) and unavailable (503)
    /// responses are retried.
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    /// Points the client at another API root (proxy, gateway, mock server).
    ///
    /// `base_url` is the scheme+host root without the `/v1/...` path; a
    /// trailing slash is ignored.
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into().trim_end_matches('/').to_string();
        self
    }

    /// Full URL of the Messages endpoint.
    fn messages_url(&self) -> String {
        format!("{}/v1/messages", self.base_url)
    }

    /// Full URL of the token-counting endpoint.
    fn count_tokens_url(&self) -> String {
        format!("{}/v1/messages/count_tokens", self.base_url)
    }

    fn base_request(&self, url: &str) -> reqwest::RequestBuilder {
        self.client
            .post(url)
            .header("x-api-key", &self.api_key)
            .header("anthropic-version", API_VERSION)
            .header("anthropic-beta", "interleaved-thinking-2025-05-14")
    }

    /// Non-streaming chat request.
    pub async fn send(&self, request: &ChatRequest) -> std::result::Result<ChatResponse, AnthropicApiError> {
        let url = self.messages_url();
        let resp = send_with_retry(&self.retry, || self.base_request(&url).json(request)).await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(AnthropicApiError::Api { status, body });
        }
        Ok(resp.json::<ChatResponse>().await?)
    }

    /// Streaming chat. Calls `on_chunk` for each text delta as it arrives.
    /// Returns the complete result when the stream ends with `message_stop`.
    ///
    /// A stream that ends before `message_stop` is an error (the answer was
    /// cut off). `stop_reason == "max_tokens"` is logged as a warning and the
    /// truncated text returned, since the stream itself completed normally.
    pub async fn stream_chat(
        &self,
        request: &ChatRequest,
        mut on_chunk: impl FnMut(String) + Send,
    ) -> std::result::Result<StreamResult, AnthropicApiError> {
        use tokio::io::AsyncBufReadExt;
        use tokio_util::io::StreamReader;
        use futures::TryStreamExt;

        let mut req = request.clone();
        req.stream = Some(true);

        let url = self.messages_url();
        let resp = send_with_retry(&self.retry, || self.base_request(&url).json(&req)).await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(AnthropicApiError::Api { status, body });
        }

        let byte_stream = resp
            .bytes_stream()
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e));
        let reader = StreamReader::new(byte_stream);
        let mut lines = tokio::io::BufReader::new(reader).lines();

        let mut acc = StreamAccumulator::default();
        while let Some(line) = lines.next_line().await? {
            if acc.feed_line(&line, &mut on_chunk)? {
                break;
            }
        }
        acc.finish()
    }

    /// Count tokens for a request without sending it.
    pub async fn count_tokens(&self, request: &ChatRequest) -> std::result::Result<u32, AnthropicApiError> {
        #[derive(Deserialize)]
        struct CountResponse { input_tokens: u32 }

        let url = self.count_tokens_url();
        let resp = send_with_retry(&self.retry, || self.base_request(&url).json(request)).await?;
        if !resp.status().is_success() {
            let status = resp.status().as_u16();
            let body = resp.text().await.unwrap_or_default();
            return Err(AnthropicApiError::Api { status, body });
        }
        Ok(resp.json::<CountResponse>().await?.input_tokens)
    }
}

// ── Tool conversion helpers ──────────────────────────────────────────────────

#[cfg(feature = "tools")]
fn registry_to_tool_defs(components: &ComponentRegistry) -> Vec<ToolDef> {
    let mut tools = Vec::new();
    for component in &components.components {
        for t in &component.tools {
            tools.push(ToolDef::simple(&t.name, &t.description));
        }
        for r in &component.resources {
            tools.push(ToolDef::simple(&r.name, &r.description));
        }
    }
    tools
}

#[cfg(feature = "tools")]
async fn execute_tool_from_registry(
    components: &ComponentRegistry,
    tool_name: &str,
    input: &serde_json::Value,
) -> Result<String> {
    let param = match input {
        serde_json::Value::String(s) => s.clone(),
        serde_json::Value::Object(map) => map
            .get("input")
            .or_else(|| map.get("param"))
            .and_then(|v| v.as_str())
            .or_else(|| map.values().find_map(|v| v.as_str()))
            .unwrap_or("")
            .to_string(),
        _ => serde_json::to_string(input).unwrap_or_default(),
    };

    for component in &components.components {
        for t in &component.tools {
            if t.name == tool_name {
                return t.execute(&param).await
                    .ok_or_else(|| ErhLlmError::AnthropicError(format!("Tool '{tool_name}' returned None")));
            }
        }
        for r in &component.resources {
            if r.name == tool_name {
                return r.execute(&param).await
                    .ok_or_else(|| ErhLlmError::AnthropicError(format!("Resource '{tool_name}' returned None")));
            }
        }
    }
    Err(ErhLlmError::AnthropicError(format!("Tool '{tool_name}' not found")))
}

// ── Core chat helpers ─────────────────────────────────────────────────────────

/// Build history messages, skipping turns with empty bot responses
/// (which indicate a tool-use turn that should not be replayed as plain text).
fn build_history_messages(history: Vec<ErhChatMessage>) -> Vec<ApiMessage> {
    let mut msgs = Vec::new();
    for msg in history {
        if msg.bot_response.trim().is_empty() {
            debug!("Skipping history turn with empty bot_response");
            continue;
        }
        msgs.push(ApiMessage::user_text(msg.user_message));
        msgs.push(ApiMessage::assistant_text(msg.bot_response));
    }
    msgs
}

/// Run the tool-use agentic loop. `initial_messages` is everything up to and
/// including the first user turn; `response` is the first assistant response.
///
/// Executes requested tools and re-sends until the model answers without tool
/// use. Returns that final response, or an `AnthropicError` if the model is
/// still asking for tools after `MAX_ITER` rounds.
#[cfg(feature = "tools")]
async fn run_tool_loop(
    client: &AnthropicClient,
    base_request: &ChatRequest,
    initial_messages: Vec<ApiMessage>,
    mut response: ChatResponse,
    components: &ComponentRegistry,
) -> Result<ChatResponse> {
    const MAX_ITER: u32 = 10;
    let mut extra: Vec<ApiMessage> = Vec::new();

    for _ in 0..MAX_ITER {
        let tool_uses = owned_tool_uses(&response);
        if tool_uses.is_empty() {
            return Ok(response);
        }

        debug!("Tool loop: {} tool call(s) requested", tool_uses.len());

        // Append the assistant turn (ToolUse and signed Thinking blocks, unchanged).
        extra.push(ApiMessage::assistant(echo_content(&response.content)));

        // Execute tools and collect results.
        let mut results = Vec::new();
        for (id, name, input) in tool_uses {
            debug!("Executing tool '{}' (id={})", name, id);
            let result = match execute_tool_from_registry(components, &name, &input).await {
                Ok(r) => r,
                Err(e) => format!("Error: {e}"),
            };
            results.push(ContentBlock::tool_result(&id, result));
        }
        extra.push(ApiMessage::user(results));

        // Rebuild full message list and send.
        let mut messages = initial_messages.clone();
        messages.extend(extra.clone());

        let mut new_req = base_request.clone();
        new_req.messages = messages;

        response = client.send(&new_req).await.map_err(ErhLlmError::from)?;
    }

    if owned_tool_uses(&response).is_empty() {
        return Ok(response);
    }
    Err(ErhLlmError::AnthropicError(format!(
        "model still requesting tools after {MAX_ITER} rounds"
    )))
}

/// Clones the `(id, name, input)` of every ToolUse block in `response`.
#[cfg(feature = "tools")]
fn owned_tool_uses(response: &ChatResponse) -> Vec<(String, String, serde_json::Value)> {
    response
        .tool_uses()
        .into_iter()
        .map(|(id, name, input)| (id.to_string(), name.to_string(), input.clone()))
        .collect()
}

/// Content of an assistant turn as it must be echoed back: every block
/// unchanged (thinking signatures included) except [`ContentBlock::Unknown`],
/// which carries no data to send.
#[cfg_attr(not(feature = "tools"), allow(dead_code))]
fn echo_content(content: &[ContentBlock]) -> Vec<ContentBlock> {
    content.iter().filter(|b| b.is_known()).cloned().collect()
}

/// Returns at most the first `max_chars` characters of `s`, never splitting
/// a multi-byte character.
fn truncate_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((byte, _)) => &s[..byte],
        None => s,
    }
}

/// Warns when a non-streamed answer was cut off at `max_tokens`.
fn warn_if_truncated(response: &ChatResponse) {
    if response.stop_reason.as_deref() == Some("max_tokens") {
        log::warn!("Anthropic response stopped at max_tokens; answer is truncated");
    }
}

// ── Public chat functions ────────────────────────────────────────────────────

pub async fn anthropic_chat(
    api_key: &str,
    model: &ModelConfig,
    history: Vec<ErhChatMessage>,
    user_text: String,
    thinking_budget: Option<u32>,
    #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
) -> Result<String> {
    anthropic_chat_via(
        AnthropicClient::new(api_key), model, history, user_text, thinking_budget,
        #[cfg(feature = "tools")] components,
    ).await
}

/// [`anthropic_chat`] on a caller-supplied client (custom base URL).
pub(crate) async fn anthropic_chat_via(
    client: AnthropicClient,
    model: &ModelConfig,
    history: Vec<ErhChatMessage>,
    user_text: String,
    thinking_budget: Option<u32>,
    #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
) -> Result<String> {

    let mut messages = build_history_messages(history);
    messages.push(ApiMessage::user_text(&user_text));

    let mut request = ChatRequest {
        model: model.model.clone(),
        max_tokens: DEFAULT_MAX_TOKENS,
        messages: messages.clone(),
        system: None,
        tools: None,
        thinking: thinking_budget.map(ThinkingConfig::enabled),
        temperature: None,
        stream: None,
    };

    #[cfg(feature = "tools")]
    if model.tool.unwrap_or(false) {
        if let Some(comp) = components {
            let defs = registry_to_tool_defs(comp);
            if !defs.is_empty() {
                request.tools = Some(defs);
            }
        }
    }

    debug!("Sending to Anthropic (model={}): {user_text}", model.model);
    let response = client.send(&request).await.map_err(ErhLlmError::from)?;

    #[cfg(feature = "tools")]
    let response = if model.tool.unwrap_or(false) {
        if let Some(comp) = components {
            run_tool_loop(&client, &request, messages, response, comp).await?
        } else { response }
    } else { response };

    warn_if_truncated(&response);
    let text = response.text();
    debug!("Anthropic response: {text}");
    Ok(text)
}

pub async fn anthropic_chat_with_system(
    api_key: &str,
    model: &ModelConfig,
    history: Vec<ErhChatMessage>,
    system: String,
    user_query: String,
    thinking_budget: Option<u32>,
    cache_system: bool,
    #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
) -> Result<String> {
    anthropic_chat_with_system_via(
        AnthropicClient::new(api_key), model, history, system, user_query,
        thinking_budget, cache_system,
        #[cfg(feature = "tools")] components,
    ).await
}

/// [`anthropic_chat_with_system`] on a caller-supplied client (custom base URL).
#[allow(clippy::too_many_arguments)]
pub(crate) async fn anthropic_chat_with_system_via(
    client: AnthropicClient,
    model: &ModelConfig,
    history: Vec<ErhChatMessage>,
    system: String,
    user_query: String,
    thinking_budget: Option<u32>,
    cache_system: bool,
    #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
) -> Result<String> {

    let system_block = if cache_system {
        SystemBlock::cached(&system)
    } else {
        SystemBlock::new(&system)
    };

    let mut messages = build_history_messages(history);
    messages.push(ApiMessage::user_text(&user_query));

    let mut request = ChatRequest {
        model: model.model.clone(),
        max_tokens: DEFAULT_MAX_TOKENS,
        messages: messages.clone(),
        system: Some(vec![system_block]),
        tools: None,
        thinking: thinking_budget.map(ThinkingConfig::enabled),
        temperature: None,
        stream: None,
    };

    #[cfg(feature = "tools")]
    if model.tool.unwrap_or(false) {
        if let Some(comp) = components {
            let defs = registry_to_tool_defs(comp);
            if !defs.is_empty() {
                request.tools = Some(defs);
            }
        }
    }

    debug!("Sending to Anthropic (model={}, system={}...): {user_query}", model.model, truncate_chars(&system, 40));
    let response = client.send(&request).await.map_err(ErhLlmError::from)?;

    #[cfg(feature = "tools")]
    let response = if model.tool.unwrap_or(false) {
        if let Some(comp) = components {
            run_tool_loop(&client, &request, messages, response, comp).await?
        } else { response }
    } else { response };

    warn_if_truncated(&response);
    let text = response.text();
    debug!("Anthropic response: {text}");
    Ok(text)
}

// ── LlmProvider implementation ───────────────────────────────────────────────

/// Options specific to the Anthropic provider.
#[derive(Debug, Clone, Default)]
pub struct AnthropicOptions {
    /// Enable extended thinking. `Some(N)` sets the token budget.
    /// Requires claude-3-7-sonnet-20250219 or newer.
    pub thinking_budget: Option<u32>,
    /// Cache the system prompt using prompt caching.
    pub cache_system: bool,
}

#[derive(Debug, Clone)]
pub struct AnthropicProvider {
    api_key: String,
    base_url: Option<String>,
    retry: RetryPolicy,
}

impl AnthropicProvider {
    /// Creates a provider from `config`, honouring `config.base_url`.
    pub fn new(config: AnthropicConfig) -> Self {
        Self { api_key: config.api_key, base_url: config.base_url, retry: RetryPolicy::default() }
    }
    pub fn with_api_key(api_key: impl Into<String>) -> Self {
        Self { api_key: api_key.into(), base_url: None, retry: RetryPolicy::default() }
    }

    /// Sets how throttled (429), overloaded (529) and unavailable (503)
    /// responses are retried.
    pub fn with_retry(mut self, retry: RetryPolicy) -> Self {
        self.retry = retry;
        self
    }

    /// Points the provider at another API root (proxy, gateway, mock server).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Expose the underlying client for advanced use (streaming, token counting, etc.).
    pub fn client(&self) -> AnthropicClient {
        let client = AnthropicClient::new(&self.api_key).with_retry(self.retry);
        match &self.base_url {
            Some(url) => client.with_base_url(url.clone()),
            None => client,
        }
    }
}

#[async_trait::async_trait]
impl LlmProvider for AnthropicProvider {
    type Options = AnthropicOptions;

    async fn embed(&self, _model: &ModelConfig, _chunk: String) -> Result<Vec<f32>> {
        Err(ErhLlmError::AnthropicError(
            "Anthropic does not provide an embeddings API".to_string(),
        ))
    }

    async fn chat(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        options: Self::Options,
        user_text: String,
        #[cfg(feature = "tools")] components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        anthropic_chat_via(
            self.client(),
            model,
            history,
            user_text,
            options.thinking_budget,
            #[cfg(feature = "tools")]
            components,
        )
        .await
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
        anthropic_chat_with_system_via(
            self.client(),
            model,
            history,
            system,
            user_query,
            options.thinking_budget,
            options.cache_system,
            #[cfg(feature = "tools")]
            components,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_chat_with_system(
        &self,
        model: &ModelConfig,
        history: Vec<ErhChatMessage>,
        _options: Self::Options,
        system: String,
        user_query: String,
        on_chunk: &mut (dyn FnMut(String) + Send),
        #[cfg(feature = "tools")] _components: Option<&ComponentRegistry>,
    ) -> Result<String> {
        let client = self.client();

        let mut messages = build_history_messages(history);
        messages.push(ApiMessage::user_text(&user_query));

        let request = ChatRequest {
            model: model.model.clone(),
            max_tokens: DEFAULT_MAX_TOKENS,
            messages,
            system: Some(vec![SystemBlock::new(&system)]),
            tools: None,
            thinking: None,
            temperature: None,
            stream: Some(true),
        };

        let result = client
            .stream_chat(&request, on_chunk)
            .await
            .map_err(ErhLlmError::from)?;

        Ok(result.text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A request built the way the chat paths build it.
    fn request() -> ChatRequest {
        ChatRequest {
            model: "claude-x".into(),
            max_tokens: DEFAULT_MAX_TOKENS,
            messages: vec![ApiMessage::user_text("hi")],
            system: Some(vec![SystemBlock::new("sys")]),
            tools: None,
            thinking: None,
            temperature: Some(0.0),
            stream: None,
        }
    }

    /// Sampling parameters never reach the wire, even when set on the struct;
    /// thinking is absent unless a budget is given.
    #[test]
    fn request_never_serializes_sampling_params() {
        let v = serde_json::to_value(request()).unwrap();
        let obj = v.as_object().unwrap();
        for key in ["temperature", "top_p", "top_k", "thinking"] {
            assert!(!obj.contains_key(key), "{key} must not be sent: {v}");
        }
    }

    /// Thinking blocks keep their signature through a parse/serialize round trip.
    #[test]
    fn thinking_block_round_trips_signature() {
        let raw = serde_json::json!({"type": "thinking", "thinking": "hmm", "signature": "sig=="});
        let block: ContentBlock = serde_json::from_value(raw.clone()).unwrap();
        assert_eq!(block.as_thinking(), Some("hmm"));
        assert_eq!(serde_json::to_value(&block).unwrap(), raw);

        // No signature in -> no signature out.
        let bare = serde_json::json!({"type": "thinking", "thinking": "x"});
        let block: ContentBlock = serde_json::from_value(bare.clone()).unwrap();
        assert_eq!(serde_json::to_value(&block).unwrap(), bare);
    }

    /// Unknown block types do not fail the whole response and are dropped
    /// when the turn is echoed back.
    #[test]
    fn unknown_content_blocks_are_tolerated_and_not_echoed() {
        let resp: ChatResponse = serde_json::from_value(serde_json::json!({
            "content": [
                {"type": "thinking", "thinking": "t", "signature": "s"},
                {"type": "server_tool_use", "id": "srv", "name": "web_search", "input": {}},
                {"type": "text", "text": "answer", "citations": []},
                {"type": "tool_use", "id": "tu1", "name": "lookup", "input": {"input": "q"}}
            ],
            "stop_reason": "tool_use"
        })).unwrap();
        assert_eq!(resp.text(), "answer");
        assert_eq!(resp.tool_uses().len(), 1);

        let echoed = echo_content(&resp.content);
        assert_eq!(echoed.len(), 3);
        let json = serde_json::to_value(ApiMessage::assistant(echoed)).unwrap();
        assert_eq!(json["content"][0]["signature"], "s");
        assert!(!json.to_string().contains("unknown"));
    }

    /// Truncation for log lines never splits a multi-byte character.
    #[test]
    fn truncate_chars_is_char_boundary_safe() {
        let s = "åäö".repeat(20); // 2 bytes per char; byte 40 is fine, 41 would not be
        assert_eq!(truncate_chars(&s, 40).chars().count(), 40);
        assert_eq!(truncate_chars("€uro", 1), "€");
        assert_eq!(truncate_chars("ab", 40), "ab");
        assert_eq!(truncate_chars("", 3), "");
    }

    /// Runs SSE `lines` through the accumulator, collecting text chunks.
    fn run_stream(lines: &[&str]) -> (std::result::Result<StreamResult, AnthropicApiError>, Vec<String>) {
        let mut acc = StreamAccumulator::default();
        let mut chunks = Vec::new();
        let mut push = |c: String| chunks.push(c);
        for line in lines {
            match acc.feed_line(line, &mut push) {
                Ok(true) => break,
                Ok(false) => {}
                Err(e) => return (Err(e), chunks),
            }
        }
        (acc.finish(), chunks)
    }

    const START: &str = r#"data: {"type":"message_start","message":{"usage":{"input_tokens":3,"output_tokens":1}}}"#;
    const BLOCK: &str = r#"data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}"#;
    const DELTA: &str = r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}"#;
    const STOP: &str = r#"data: {"type":"message_stop"}"#;

    /// A complete stream returns its text.
    #[test]
    fn complete_stream_returns_text() {
        let end = r#"data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":5}}"#;
        let (res, chunks) = run_stream(&[START, "event: x", BLOCK, DELTA, "", end, STOP]);
        let res = res.unwrap();
        assert_eq!(res.text, "Hello");
        assert_eq!(chunks, ["Hello"]);
        assert_eq!(res.usage.unwrap().output_tokens, 5);
    }

    /// A stream cut off before `message_stop` is an error, not a partial Ok.
    #[test]
    fn stream_without_message_stop_is_error() {
        let (res, _) = run_stream(&[START, BLOCK, DELTA]);
        assert!(res.is_err());
    }

    /// `max_tokens` is reported as a warning; the text is still returned.
    #[test]
    fn max_tokens_stream_returns_text() {
        let end = r#"data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":5}}"#;
        let (res, _) = run_stream(&[START, DELTA, end, STOP]);
        assert_eq!(res.unwrap().text, "Hello");
    }

    /// Unknown event/delta types are skipped; an error event fails the stream.
    #[test]
    fn unknown_events_skipped_error_event_fails() {
        let odd = r#"data: {"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":{}}}"#;
        let new_event = r#"data: {"type":"brand_new_event","x":1}"#;
        let (res, _) = run_stream(&[START, odd, new_event, DELTA, STOP]);
        assert_eq!(res.unwrap().text, "Hello");

        let err = r#"data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#;
        let (res, _) = run_stream(&[START, DELTA, err, STOP]);
        assert!(res.err().unwrap().to_string().contains("overloaded_error"));
    }
}
