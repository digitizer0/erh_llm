//! Tool-calling loop for the native (llama.cpp) back-end.
//!
//! A turn is generated; if the model answers with `<tool_call>` blocks (Qwen3.5 XML format)
//! the registered tools are executed, their results are appended as `tool` messages and the
//! model is run again, until it answers in plain text or [`MAX_TOOL_ROUNDS`] is reached.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::errors::{ErhLlmError, Result};

use super::chat::ChatMessage;
use super::model::{GeneratedTurn, GenerationStats, NativeModel, SamplingOverrides};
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
const TOOL_CALL_CLOSE: &str = "</tool_call>";

/// Tool result sent back to the model when its tool call could not be parsed.
#[cfg(feature = "tools")]
const UNREADABLE_CALL_FEEDBACK: &str = "Error: your tool call could not be read because it was malformed or cut off. Call the tool again in the exact format, with every required parameter, or answer without calling a tool.";

/// How often the awaiter of a blocking generation round re-checks the caller's cancel
/// flag (a plain atomic with no wake-up, so it is polled).
const CANCEL_POLL: Duration = Duration::from_millis(50);

/// Hides `<tool_call>` markup from a token stream that is forwarded to a client.
///
/// Wrap the output of [`ThinkStreamFilter`]: reasoning chunks (prefixed with
/// [`THINK_PREFIX`]) pass through unchanged, answer text passes through, and everything
/// from a `<tool_call>` to its `</tool_call>` (or to the end, if it is never closed) is
/// dropped. The forwarded answer text therefore adds up to the `content` that
/// `parse_tool_calls` leaves in the final message, including text after a call.
///
/// A tail that could still grow into a tag, and trailing whitespace (which the final
/// message trims), are held back until more text arrives or [`ToolCallStreamFilter::finish`].
#[derive(Debug, Default)]
pub struct ToolCallStreamFilter {
    /// Text received but not yet emitted or dropped (may end in a partial tag).
    pending: String,
    /// True while inside a `<tool_call>` block; its text is dropped.
    in_call: bool,
    /// Whitespace that preceded the current tool call; shown only if answer text
    /// follows the call.
    held_before_call: String,
}

/// Length of the longest tail of `text` that is a proper prefix of the ASCII `tag`.
fn partial_tag_len(text: &str, tag: &str) -> usize {
    let max = (tag.len() - 1).min(text.len());
    (1..=max).rev().find(|&k| text.ends_with(&tag[..k])).unwrap_or(0)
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
        self.pending.push_str(&chunk);
        loop {
            if self.in_call {
                match self.pending.find(TOOL_CALL_CLOSE) {
                    Some(pos) => {
                        self.pending.drain(..pos + TOOL_CALL_CLOSE.len());
                        self.pending.insert_str(0, &std::mem::take(&mut self.held_before_call));
                        self.in_call = false;
                    }
                    None => {
                        // Drop the call's text; keep only what may become the closing tag.
                        let hold = partial_tag_len(&self.pending, TOOL_CALL_CLOSE);
                        self.pending.drain(..self.pending.len() - hold);
                        return;
                    }
                }
            } else {
                match self.pending.find(TOOL_CALL_OPEN) {
                    Some(pos) => {
                        // Whitespace before the call stays held: it is only shown if
                        // more answer text follows the call.
                        let keep = self.pending[..pos].trim_end().len();
                        let ready: String = self.pending.drain(..keep).collect();
                        self.held_before_call = self.pending.drain(..pos - keep).collect();
                        self.pending.drain(..TOOL_CALL_OPEN.len());
                        self.in_call = true;
                        if !ready.is_empty() {
                            emit(ready);
                        }
                    }
                    None => {
                        let hold = partial_tag_len(&self.pending, TOOL_CALL_OPEN);
                        // Trailing whitespace is held too: it may be the blank line
                        // before a tool call or the end of the answer.
                        let keep = self.pending[..self.pending.len() - hold].trim_end().len();
                        let ready: String = self.pending.drain(..keep).collect();
                        if !ready.is_empty() {
                            emit(ready);
                        }
                        return;
                    }
                }
            }
        }
    }

    /// Flushes held-back text once generation ended; a dangling partial tag is plain
    /// text, trailing whitespace is dropped and an unclosed tool call stays hidden.
    pub fn finish(&mut self, emit: &mut dyn FnMut(String)) {
        let rest = std::mem::take(&mut self.pending);
        let rest = rest.trim_end();
        if !self.in_call && !rest.is_empty() {
            emit(rest.to_string());
        }
    }

    /// Emits any pending answer text before a reasoning chunk; text inside a tool call
    /// stays pending so its closing tag is still recognised.
    fn flush(&mut self, emit: &mut dyn FnMut(String)) {
        if self.in_call {
            return;
        }
        let rest = std::mem::take(&mut self.pending);
        if !rest.is_empty() {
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

/// Result of a turn: the final assistant message plus the turn's statistics.
pub(crate) struct TurnReply {
    /// The assistant message (with `tool_calls` only in pass-through mode).
    pub message: ChatMessage,
    /// Real token counts and timings, totalled over every generation round of the turn
    /// (one round without tools; one per tool round plus the final answer otherwise).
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

/// Decides what happens after a round: `Ok(Some(reply))` ends the turn, `Ok(None)` means
/// another round follows (the calls were executed, or the model was told that its call
/// could not be read).
///
/// # Arguments
/// * `mode`     – the turn's tool mode.
/// * `turn`     – the round's assistant message and its unreadable tool calls.
/// * `round`    – zero-based round index.
/// * `messages` – the conversation; receives the reply and tool results when looping.
///
/// # Errors
/// [`ErhLlmError::NativeError`] when the registry loop ends on a reply that consists only
/// of an unreadable tool call, so the caller gets a failure instead of an empty answer.
#[allow(unused_mut, unused_variables)]
async fn after_round(
    mode: &ToolMode<'_>,
    turn: GeneratedTurn,
    round: usize,
    messages: &mut Vec<ChatMessage>,
) -> Result<Option<ChatMessage>> {
    let GeneratedTurn { message: mut reply, unreadable_tool_calls: unreadable, .. } = turn;
    #[cfg(feature = "tools")]
    {
        let has_calls = reply.tool_calls.as_ref().is_some_and(|c| !c.is_empty());
        if unreadable > 0 {
            log::warn!("Dropped {unreadable} malformed or cut-off tool call(s) from the model's reply");
        }
        if mode.passes_through() {
            return Ok(Some(reply));
        }
        if let Some(components) = mode.registry() {
            if has_calls && round < MAX_TOOL_ROUNDS {
                execute_calls(components, reply, messages).await;
                return Ok(None);
            }
            if unreadable > 0 && round < MAX_TOOL_ROUNDS {
                // Nothing usable was called: tell the model so it can try again
                // instead of ending the turn on what would be an empty answer.
                messages.push(reply);
                messages.push(ChatMessage::tool_result(&ToolResult::new(
                    "call_0",
                    UNREADABLE_CALL_FEEDBACK,
                )));
                return Ok(None);
            }
            if unreadable > 0 && reply.content.trim().is_empty() {
                return Err(ErhLlmError::NativeError(
                    "the model's reply was only a malformed or cut-off tool call".into(),
                ));
            }
        }
        reply.tool_calls = None;
    }
    Ok(Some(reply))
}

/// Sets a generation round's stop flag when dropped.
///
/// Held by the future that awaits a blocking generation: if that future is dropped
/// (request timeout, client gone) the blocking thread keeps running, so the flag tells
/// its token loop to stop. The flag is the round's own, never the caller's cancel flag,
/// so an abandoned request cannot leave a reused `Query` cancelled.
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Awaits a blocking generation round and stops it when the caller cancels or goes away.
///
/// # Arguments
/// * `task`   – the blocking generation; its token loop polls `stop`.
/// * `cancel` – the caller's cancel flag; forwarded to `stop` within [`CANCEL_POLL`].
/// * `stop`   – the round's own stop flag; also set when this future is dropped.
///
/// # Returns
/// The task's output.
///
/// # Errors
/// The task's [`tokio::task::JoinError`] when it panicked.
async fn join_stoppable<T>(
    mut task: tokio::task::JoinHandle<T>,
    cancel: &AtomicBool,
    stop: Arc<AtomicBool>,
) -> std::result::Result<T, tokio::task::JoinError> {
    let stop = StopOnDrop(stop);
    loop {
        match tokio::time::timeout(CANCEL_POLL, &mut task).await {
            Ok(joined) => return joined,
            Err(_still_running) => {
                if cancel.load(Ordering::Acquire) {
                    stop.0.store(true, Ordering::Release);
                }
            }
        }
    }
}

/// Generates one assistant turn, executing tool calls until a plain-text answer arrives.
///
/// # Arguments
/// * `model`     – the loaded model (shared, generation is serialized inside it).
/// * `messages`  – the conversation up to and including the latest user turn.
/// * `mode`      – tool handling (registry loop, pass-through, or none).
/// * `reasoning` – reasoning mode for this call.
/// * `max_think` – reasoning token budget (`0` = unlimited).
/// * `cancel`    – the caller's cancel flag: checked between rounds and while queued,
///   and forwarded to the running round within [`CANCEL_POLL`]. Only read here.
/// * `sampling`  – per-call sampling overrides.
/// * `admission` – gate used to acquire a turn per round.
///
/// # Returns
/// The final assistant message and the statistics totalled over all rounds.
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
    let mut stats = GenerationStats::default();

    for round in 0..=MAX_TOOL_ROUNDS {
        if cancel.load(Ordering::Acquire) {
            return Err(ErhLlmError::Cancelled);
        }
        #[cfg(feature = "tools")]
        let round_tools: Vec<Tool> = if round < MAX_TOOL_ROUNDS { tools.clone() } else { Vec::new() };

        let turn = admission.turn(&cancel).await?;
        // The round's own stop flag, not the caller's: stopping a generation whose
        // awaiter went away must not leave the caller's (reusable) cancel flag set.
        let stop = turn.stop_flag();
        let (m, msgs, r, s) = (
            Arc::clone(&model),
            messages.clone(),
            reasoning.clone(),
            Arc::clone(&stop),
        );
        // The llama.cpp call is synchronous and can take tens of seconds: keep it off the
        // runtime workers. The turn moves into the task, so it is released only when the
        // generation has really stopped, even if this future is dropped meanwhile.
        let task = tokio::task::spawn_blocking(move || {
            let _turn = turn;
            let reply = m.chat_turn(
                &msgs,
                #[cfg(feature = "tools")]
                &round_tools,
                r.system_hint(),
                max_think,
                Some(&s),
                Some(&sampling),
            );
            reply
        });
        let reply = join_stoppable(task, &cancel, stop)
            .await
            .map_err(|e| ErhLlmError::Unknown(e.to_string()))??;
        stats += reply.stats;

        if let Some(message) = after_round(&mode, reply, round, &mut messages).await? {
            return Ok(TurnReply { message, stats: Some(stats) });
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
    let mut stats = GenerationStats::default();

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
            model.chat_stream_turn(
                &messages,
                &mut |token| think.push(&token, &mut |c| hider.accept(c, &mut *on_chunk)),
                #[cfg(feature = "tools")]
                &round_tools,
                reasoning.system_hint(),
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
        stats += reply.stats;
        drop(turn);
        think.finish(&mut |c| hider.accept(c, &mut *on_chunk));
        hider.finish(&mut *on_chunk);

        if let Some(message) = after_round(&mode, reply, round, &mut messages).await? {
            return Ok(TurnReply { message, stats: Some(stats) });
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

    /// Text after a closed tool call is forwarded, as it is kept in the final message.
    #[test]
    fn text_after_a_call_is_forwarded() {
        let out = run(&["Before\n\n<tool_call>\n<function=a>\n</function>\n</tool", "_call>\n\nAfter\n"]);
        assert_eq!(out.concat(), "Before\n\n\n\nAfter");
    }

    /// For any chunking, the forwarded text equals the content `parse_tool_calls` keeps.
    #[cfg(feature = "tools")]
    #[test]
    fn stream_matches_the_parsed_content() {
        let raws = [
            "Before\n\n<tool_call>\n<function=a>\n</function>\n</tool_call>\n\nAfter\n",
            "A <tool_call>\n<function=a>\n</function>\n</tool_call> B <tool_call>{\"name\":\"b\"}</tool_call> C",
            "Lead.\n<tool_call>\n<function=ping>\n",
            "no calls here <tool and </tool_call> stray  ",
            "<tool_call>\n<function=a>\n</function>\n</tool_call>",
        ];
        for raw in raws {
            let (content, _) = crate::native::tool::parse_tool_calls(raw, &[]);
            for size in 1..=raw.len() {
                let chunks: Vec<&str> = raw
                    .as_bytes()
                    .chunks(size)
                    .map(|c| std::str::from_utf8(c).unwrap())
                    .collect();
                assert_eq!(run(&chunks).concat().trim_start(), content, "raw {raw:?}, chunk size {size}");
            }
        }
    }

    /// Reasoning chunks pass through even after a tool call started.
    #[test]
    fn think_chunks_pass_through() {
        let think = format!("{THINK_PREFIX}hmm");
        let out = run(&[&think, "<tool_call>x", &think]);
        assert_eq!(out, vec![think.clone(), think]);
    }

    /// A round whose reply is `content` plus `unreadable` dropped tool calls.
    #[cfg(feature = "tools")]
    fn turn(content: &str, unreadable: usize) -> GeneratedTurn {
        GeneratedTurn {
            message: ChatMessage::assistant(content),
            unreadable_tool_calls: unreadable,
            stats: GenerationStats::default(),
        }
    }

    /// An unreadable tool call makes the registry loop ask the model again.
    #[cfg(feature = "tools")]
    #[tokio::test]
    async fn unreadable_call_gets_another_round() {
        let registry = ComponentRegistry::new();
        let mode = ToolMode::Registry(Some(&registry));
        let mut messages = vec![ChatMessage::user("hi")];

        let next = after_round(&mode, turn("", 1), 0, &mut messages).await.unwrap();

        assert!(next.is_none(), "the turn must continue");
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[2].role, crate::native::chat::ChatRole::Tool);
        assert_eq!(messages[2].content, UNREADABLE_CALL_FEEDBACK);
    }

    /// On the last round an unreadable call with no text is an error, not an empty answer;
    /// with text the text is the answer.
    #[cfg(feature = "tools")]
    #[tokio::test]
    async fn unreadable_call_on_the_last_round() {
        let registry = ComponentRegistry::new();
        let mode = ToolMode::Registry(Some(&registry));
        let mut messages = Vec::new();

        let empty = after_round(&mode, turn("", 1), MAX_TOOL_ROUNDS, &mut messages).await;
        assert!(matches!(empty, Err(ErhLlmError::NativeError(_))));

        let text = after_round(&mode, turn("Done.", 1), MAX_TOOL_ROUNDS, &mut messages).await.unwrap();
        assert_eq!(text.map(|m| m.content).as_deref(), Some("Done."));
        assert!(messages.is_empty());
    }

    /// Pass-through hands the reply to the client unchanged; plain replies end the turn.
    #[cfg(feature = "tools")]
    #[tokio::test]
    async fn pass_through_and_plain_replies_end_the_turn() {
        let mut messages = Vec::new();
        let pass = ToolMode::PassThrough(Vec::new());
        assert!(after_round(&pass, turn("", 1), 0, &mut messages).await.unwrap().is_some());

        let registry = ComponentRegistry::new();
        let mode = ToolMode::Registry(Some(&registry));
        assert!(after_round(&mode, turn("Answer", 0), 0, &mut messages).await.unwrap().is_some());
        assert!(messages.is_empty());
    }

    /// Stands in for a blocking generation: runs until `stop` is set, then sets `done`.
    fn generate_until_stopped(
        stop: Arc<AtomicBool>,
        done: Arc<AtomicBool>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::task::spawn_blocking(move || {
            while !stop.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(1));
            }
            done.store(true, Ordering::Release);
        })
    }

    /// Waits (bounded) until the stand-in generation has really ended.
    async fn ended(done: &AtomicBool) -> bool {
        for _ in 0..500 {
            if done.load(Ordering::Acquire) {
                return true;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        false
    }

    /// The caller's cancel flag stops the running round.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn caller_cancel_stops_the_running_round() {
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let task = generate_until_stopped(Arc::clone(&stop), Arc::clone(&done));

        let canceller = Arc::clone(&cancel);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            canceller.store(true, Ordering::Release);
        });

        tokio::time::timeout(Duration::from_secs(5), join_stoppable(task, &cancel, stop))
            .await
            .expect("a cancelled round must end")
            .expect("generation task panicked");
        assert!(done.load(Ordering::Acquire));
    }

    /// Dropping the awaiter stops the round without touching the caller's cancel flag.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn dropped_awaiter_stops_the_round_and_leaves_the_caller_flag() {
        let cancel = Arc::new(AtomicBool::new(false));
        let stop = Arc::new(AtomicBool::new(false));
        let done = Arc::new(AtomicBool::new(false));
        let task = generate_until_stopped(Arc::clone(&stop), Arc::clone(&done));

        let abandoned = tokio::time::timeout(
            Duration::from_millis(30),
            join_stoppable(task, &cancel, Arc::clone(&stop)),
        )
        .await;

        assert!(
            abandoned.is_err(),
            "the round must still be running when its awaiter is dropped"
        );
        assert!(ended(&done).await, "an abandoned round must stop");
        assert!(
            !cancel.load(Ordering::Acquire),
            "the caller's flag must stay clear for reuse"
        );
    }

    /// An undisturbed round returns its output.
    #[tokio::test]
    async fn finished_round_returns_its_output() {
        let cancel = AtomicBool::new(false);
        let task = tokio::task::spawn_blocking(|| 7);
        let out = join_stoppable(task, &cancel, Arc::new(AtomicBool::new(false))).await;
        assert_eq!(out.expect("generation task panicked"), 7);
    }
}
