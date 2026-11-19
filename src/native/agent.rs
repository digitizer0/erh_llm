//! Tool-calling loop for the native (llama.cpp) back-end.
//!
//! A turn is generated; if the model answers with `<tool_call>` blocks (Qwen3.5 XML format)
//! the registered tools are executed, their results are appended as `tool` messages and the
//! model is run again, until it answers in plain text or [`MAX_TOOL_ROUNDS`] is reached.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::errors::{ErhLlmError, Result};

use super::chat::ChatMessage;
use super::model::{GenerationStats, NativeModel, SamplingOverrides};
use crate::gate::{GenerationGate, GenerationWaiter, Priority};
use super::reasoning::{ReasoningMode, ThinkStreamFilter, THINK_PREFIX};

#[cfg(feature = "tools")]
use super::tool::{Tool, ToolResult};
#[cfg(feature = "tools")]
use crate::ComponentRegistry;

/// Maximum number of tool rounds per turn. On the round after the last one no tools are
/// offered, which forces the model to produce a final text answer.
pub const MAX_TOOL_ROUNDS: usize = 10;

const TOOL_CALL_OPEN: &str = "<tool_call>";

/// Hides `<tool_call>` markup from a token stream that is forwarded to a client.
///
/// Wrap the output of [`ThinkStreamFilter`]: reasoning chunks (prefixed with
/// [`THINK_PREFIX`]) pass through unchanged, answer text passes through until the first
/// `<tool_call>`, after which everything is dropped. A tail that could still grow into the
/// tag is held back until the next chunk or [`ToolCallStreamFilter::finish`].
#[derive(Debug, Default)]
pub struct ToolCallStreamFilter {
    /// Answer text received but not yet emitted (may end in a partial tag).
    pending: String,
    /// True once a `<tool_call>` has been seen; all further answer text is dropped.
    suppressed: bool,
}

impl ToolCallStreamFilter {
    /// Creates a filter that has not yet seen a tool call.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds one chunk from the think filter and emits whatever is safe to forward.
    ///
    /// # Arguments
    /// * `chunk` – a reasoning chunk (with [`THINK_PREFIX`]) or answer text.
    /// * `emit`  – receives the text that may be shown to the client.
    pub fn accept(&mut self, chunk: String, emit: &mut dyn FnMut(String)) {
        if chunk.starts_with(THINK_PREFIX) {
            self.flush(emit);
            emit(chunk);
            return;
        }
        if self.suppressed {
            return;
        }
        self.pending.push_str(&chunk);
        if let Some(pos) = self.pending.find(TOOL_CALL_OPEN) {
            let before = self.pending[..pos].trim_end().to_string();
            self.pending.clear();
            self.suppressed = true;
            if !before.is_empty() {
                emit(before);
            }
            return;
        }

        // Hold back the longest tail that could still become `<tool_call>` (ASCII tag).
        let max_hold = (TOOL_CALL_OPEN.len() - 1).min(self.pending.len());
        let hold = (1..=max_hold)
            .rev()
            .find(|&k| self.pending.ends_with(&TOOL_CALL_OPEN[..k]))
            .unwrap_or(0);
        // Trailing whitespace is held too: it may be the blank line before a tool call.
        let split = self.pending[..self.pending.len() - hold].trim_end().len();
        let ready = self.pending[..split].to_string();
        self.pending = self.pending[split..].to_string();
        if !ready.is_empty() {
            emit(ready);
        }
    }

    /// Flushes held-back text once generation ended; a dangling partial tag is plain text.
    pub fn finish(&mut self, emit: &mut dyn FnMut(String)) {
        self.flush(emit);
    }

    /// Emits any pending text unless a tool call is being suppressed.
    fn flush(&mut self, emit: &mut dyn FnMut(String)) {
        let rest = std::mem::take(&mut self.pending);
        if !self.suppressed && !rest.is_empty() {
            emit(rest);
        }
    }
}

/// Admission for one native generation round.
///
/// Each round acquires its own turn from `gate` and holds it only while the model
/// generates: the turn is moved into the blocking generation task (so a dropped
/// caller cannot free the slot while llama.cpp is still running) and released
/// before tools execute (so a slow tool does not block other requests, and a tool
/// that calls back into the model cannot deadlock on the slot it holds).
#[derive(Clone)]
pub(crate) struct Admission {
    /// The native provider's gate.
    pub gate: Arc<GenerationGate>,
    /// Priority class of this request.
    pub priority: Priority,
}

impl Admission {
    /// Acquires one turn; the caller's `cancel` flag is shared with the queue entry,
    /// so setting it while queued returns [`ErhLlmError::Cancelled`] promptly.
    async fn turn(&self, cancel: &Arc<AtomicBool>) -> Result<GenerationWaiter> {
        self.gate.acquire_with_stop(self.priority, Arc::clone(cancel)).await
    }
}

/// How a turn treats tool calls.
pub(crate) enum ToolMode<'a> {
    /// Execute calls against a registry (server-side loop, web UI agent). `None`
    /// means no tools: one plain round.
    #[cfg(feature = "tools")]
    Registry(Option<&'a ComponentRegistry>),
    /// Offer the caller's tools and return the model's calls unexecuted after one
    /// round (the client owns the tool loop, e.g. facade traffic).
    #[cfg(feature = "tools")]
    PassThrough(Vec<Tool>),
    /// No tools at all.
    #[allow(dead_code)]
    None(std::marker::PhantomData<&'a ()>),
}

impl ToolMode<'_> {
    /// Tools offered to the model in every round but the last.
    #[cfg(feature = "tools")]
    fn tools(&self) -> Vec<Tool> {
        match self {
            ToolMode::Registry(c) => c.map(|c| c.native_tools()).unwrap_or_default(),
            ToolMode::PassThrough(t) => t.clone(),
            ToolMode::None(_) => Vec::new(),
        }
    }

    /// The registry to execute calls against, when this mode runs a loop.
    #[cfg(feature = "tools")]
    fn registry(&self) -> Option<&ComponentRegistry> {
        match self {
            ToolMode::Registry(c) => *c,
            _ => None,
        }
    }

    /// True when the model's calls are returned to the caller.
    #[cfg(feature = "tools")]
    fn passes_through(&self) -> bool {
        matches!(self, ToolMode::PassThrough(_))
    }
}

/// Result of a turn: the final assistant message plus the last round's statistics.
pub(crate) struct TurnReply {
    /// The assistant message (with `tool_calls` only in pass-through mode).
    pub message: ChatMessage,
    /// Real token counts and timings of the last generation round.
    pub stats: Option<GenerationStats>,
}

/// Runs the tools requested by `reply` and appends the results to `messages`.
///
/// # Arguments
/// * `components` – registry the tools are executed against.
/// * `reply`      – the assistant message holding the `tool_calls`.
/// * `messages`   – the conversation; receives `reply` followed by one `tool` message per call.
///
/// A tool that is unknown or fails yields an `Error: …` result so the model can recover.
#[cfg(feature = "tools")]
async fn execute_calls(
    components: &ComponentRegistry,
    reply: ChatMessage,
    messages: &mut Vec<ChatMessage>,
) {
    let calls = reply.tool_calls.clone().unwrap_or_default();
    messages.push(reply);
    for call in calls {
        log::debug!("Native tool call '{}' (id={})", call.name, call.id);
        let output = components
            .execute_tool(&call.name, call.arguments.clone())
            .await
            .unwrap_or_else(|| format!("Error: tool '{}' not found or failed", call.name));
        messages.push(ChatMessage::tool_result(&ToolResult::new(call.id, output)));
    }
}

/// Decides what happens after a round: `Some(reply)` ends the turn, `None` means the
/// calls were executed and another round follows.
///
/// # Arguments
/// * `mode`     – the turn's tool mode.
/// * `reply`    – the round's assistant message.
/// * `round`    – zero-based round index.
/// * `messages` – the conversation; receives the reply and tool results when looping.
#[allow(unused_mut, unused_variables)]
async fn after_round(
    mode: &ToolMode<'_>,
    mut reply: ChatMessage,
    round: usize,
    messages: &mut Vec<ChatMessage>,
) -> Option<ChatMessage> {
    #[cfg(feature = "tools")]
    {
        if mode.passes_through() {
            return Some(reply);
        }
        if let Some(components) = mode.registry() {
            let has_calls = reply.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
            if has_calls && round < MAX_TOOL_ROUNDS {
                execute_calls(components, reply, messages).await;
                return None;
            }
        }
        reply.tool_calls = None;
    }
    Some(reply)
}

/// Generates one assistant turn, executing tool calls until a plain-text answer arrives.
///
/// # Arguments
/// * `model`     – the loaded model (shared, generation is serialized inside it).
/// * `messages`  – the conversation up to and including the latest user turn.
/// * `mode`      – tool handling (registry loop, pass-through, or none).
/// * `reasoning` – reasoning mode for this call.
/// * `max_think` – reasoning token budget (`0` = unlimited).
/// * `cancel`    – stop flag polled between tokens and between rounds.
/// * `sampling`  – per-call sampling overrides.
/// * `admission` – gate used to acquire a turn per round.
///
/// # Returns
/// The final assistant message and the last round's statistics.
///
/// # Errors
/// Inference errors, [`ErhLlmError::Cancelled`], gate errors, or a failed blocking task.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn chat(
    model: Arc<NativeModel>,
    mut messages: Vec<ChatMessage>,
    mode: ToolMode<'_>,
    reasoning: ReasoningMode,
    max_think: u32,
    cancel: Arc<AtomicBool>,
    sampling: SamplingOverrides,
    admission: Admission,
) -> Result<TurnReply> {
    #[cfg(feature = "tools")]
    let tools: Vec<Tool> = mode.tools();

    for round in 0..=MAX_TOOL_ROUNDS {
        if cancel.load(Ordering::Acquire) {
            return Err(ErhLlmError::Cancelled);
        }
        #[cfg(feature = "tools")]
        let round_tools: Vec<Tool> = if round < MAX_TOOL_ROUNDS { tools.clone() } else { Vec::new() };

        let turn = admission.turn(&cancel).await?;
        let (m, msgs, r, c) = (Arc::clone(&model), messages.clone(), reasoning.clone(), Arc::clone(&cancel));
        // The llama.cpp call is synchronous and can take tens of seconds: keep it off the
        // runtime workers. The turn moves into the task, so it is released only when the
        // generation has really stopped, even if this future is dropped meanwhile.
        let (reply, stats) = tokio::task::spawn_blocking(move || {
            let _turn = turn;
            let reply = m.chat_with_reasoning_stoppable(
                &msgs,
                #[cfg(feature = "tools")]
                &round_tools,
                &r,
                max_think,
                Some(&c),
                Some(&sampling),
            );
            (reply, m.last_stats())
        })
        .await
        .map_err(|e| ErhLlmError::Unknown(e.to_string()))?;
        let reply = reply?;

        if let Some(message) = after_round(&mode, reply, round, &mut messages).await {
            return Ok(TurnReply { message, stats });
        }
    }
    Err(ErhLlmError::Unknown("tool loop ended without an answer".into()))
}

/// Streaming variant of [`chat`].
///
/// Reasoning and answer text are streamed to `on_chunk` as in plain streaming (reasoning
/// chunks prefixed with [`THINK_PREFIX`]); `<tool_call>` markup is never forwarded (in
/// pass-through mode the calls come back in the returned message instead). Text of every
/// round is streamed, including text the model writes before a tool call.
///
/// # Arguments
/// * `multi_thread` – run the synchronous generation via `block_in_place` (only valid on a
///   multi-thread runtime) so the runtime's other tasks keep flushing output.
/// * `on_chunk`     – receives the filtered stream.
///
/// Other arguments and the result are as for [`chat`].
///
/// # Errors
/// Inference errors, gate errors or [`ErhLlmError::Cancelled`].
#[allow(clippy::too_many_arguments)]
pub(crate) async fn chat_stream(
    model: Arc<NativeModel>,
    mut messages: Vec<ChatMessage>,
    mode: ToolMode<'_>,
    reasoning: &ReasoningMode,
    max_think: u32,
    cancel: &Arc<AtomicBool>,
    sampling: &SamplingOverrides,
    multi_thread: bool,
    admission: Admission,
    on_chunk: &mut (dyn FnMut(String) + Send),
) -> Result<TurnReply> {
    #[cfg(feature = "tools")]
    let tools: Vec<Tool> = mode.tools();

    for round in 0..=MAX_TOOL_ROUNDS {
        if cancel.load(Ordering::Acquire) {
            return Err(ErhLlmError::Cancelled);
        }
        #[cfg(feature = "tools")]
        let round_tools: Vec<Tool> = if round < MAX_TOOL_ROUNDS { tools.clone() } else { Vec::new() };

        // Held for this round's generation only; released before tools execute.
        let turn = admission.turn(cancel).await?;
        let mut think = ThinkStreamFilter::new();
        let mut hider = ToolCallStreamFilter::new();
        let mut run = || {
            model.chat_stream_message_with_reasoning_stoppable(
                &messages,
                &mut |token| think.push(&token, &mut |c| hider.accept(c, &mut *on_chunk)),
                #[cfg(feature = "tools")]
                &round_tools,
                reasoning,
                max_think,
                Some(cancel.as_ref()),
                Some(sampling),
            )
        };
        let reply = if multi_thread {
            tokio::task::block_in_place(run)?
        } else {
            run()?
        };
        let stats = model.last_stats();
        drop(turn);
        think.finish(&mut |c| hider.accept(c, &mut *on_chunk));
        hider.finish(&mut *on_chunk);

        if let Some(message) = after_round(&mode, reply, round, &mut messages).await {
            return Ok(TurnReply { message, stats });
        }
    }
    Err(ErhLlmError::Unknown("tool loop ended without an answer".into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feeds `chunks` through the filter and returns everything that was emitted.
    fn run(chunks: &[&str]) -> Vec<String> {
        let mut out = Vec::new();
        let mut f = ToolCallStreamFilter::new();
        for c in chunks {
            f.accept((*c).to_string(), &mut |s| out.push(s));
        }
        f.finish(&mut |s| out.push(s));
        out
    }

    /// Plain answer text is forwarded unchanged.
    #[test]
    fn plain_text_passes_through() {
        assert_eq!(run(&["Hello ", "world"]).concat(), "Hello world");
    }

    /// Text before a tool call is kept (trailing blank lines trimmed); the call is hidden.
    #[test]
    fn tool_call_is_suppressed() {
        let out = run(&["Let me check.\n\n", "<tool_call>\n<function=a>", "\n</function>\n</tool_call>"]);
        assert_eq!(out.concat(), "Let me check.");
    }

    /// A tag split across chunks is still recognised.
    #[test]
    fn split_tag_is_suppressed() {
        let out = run(&["ok <tool", "_call>\n<function=a>"]);
        assert_eq!(out.concat(), "ok");
    }

    /// A partial tag that never completes is emitted as text at the end.
    #[test]
    fn dangling_partial_tag_is_flushed() {
        assert_eq!(run(&["a <tool"]).concat(), "a <tool");
    }

    /// Reasoning chunks pass through even after a tool call started.
    #[test]
    fn think_chunks_pass_through() {
        let think = format!("{THINK_PREFIX}hmm");
        let out = run(&[&think, "<tool_call>x", &think]);
        assert_eq!(out, vec![think.clone(), think]);
    }
}
