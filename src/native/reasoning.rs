/// Controls whether the model uses its internal reasoning/thinking process.
///
/// Some models support a built-in reasoning mode that produces a `<think>…</think>` block
/// before the final answer. This can improve response quality at the cost of extra tokens.
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
pub enum ReasoningMode {
    /// Force reasoning on: the model MUST produce a `<think>` block.
    /// Maps to the `/think` system-level switch.
    Enabled,

    /// Force reasoning off: the model skips the thinking step entirely.
    /// Maps to the `/no_think` system-level switch.
    Disabled,

    /// Let the model decide per-turn whether to reason (default).
    #[default]
    Auto,
}

impl ReasoningMode {
    /// Returns the system-prompt snippet that activates this reasoning mode.
    pub fn system_hint(&self) -> Option<&'static str> {
        match self {
            ReasoningMode::Enabled => Some("/think"),
            ReasoningMode::Disabled => Some("/no_think"),
            ReasoningMode::Auto => None,
        }
    }
}

/// Prefix marking a streamed chunk as reasoning text rather than answer text.
///
/// Matches the sentinel used by the Ollama streaming path and stripped by the
/// web client (`client/src/api.js`). Newlines inside the chunk are escaped as `\n`.
pub const THINK_PREFIX: &str = "__THINK__:";

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Incremental splitter that separates `<think>…</think>` reasoning from the
/// visible answer while tokens are being streamed.
///
/// Tags can be split across tokens (e.g. `</thi` + `nk>`), so a trailing piece
/// that could still become a tag is held back until the next token or
/// [`ThinkStreamFilter::finish`]. Reasoning text is emitted with
/// [`THINK_PREFIX`]; answer text is emitted as-is with leading whitespace
/// removed from the first answer chunk.
#[derive(Debug, Default)]
pub struct ThinkStreamFilter {
    /// Text received but not yet emitted (may end in a partial tag).
    pending: String,
    /// True while inside a `<think>` block.
    in_think: bool,
    /// True once a non-empty answer chunk has been emitted.
    answer_started: bool,
}

impl ThinkStreamFilter {
    /// Creates a filter positioned outside any think block.
    pub fn new() -> Self {
        Self::default()
    }

    /// Feeds one streamed token and emits any text that is now safe to send.
    ///
    /// # Parameters
    /// * `token` – the newly generated text.
    /// * `emit`  – called with each answer chunk, or a [`THINK_PREFIX`]-prefixed
    ///   chunk for reasoning text.
    pub fn push(&mut self, token: &str, emit: &mut dyn FnMut(String)) {
        self.pending.push_str(token);
        loop {
            let tag = if self.in_think { THINK_CLOSE } else { THINK_OPEN };
            if let Some(pos) = self.pending.find(tag) {
                let before: String = self.pending[..pos].to_string();
                self.pending = self.pending[pos + tag.len()..].to_string();
                self.emit_text(before, emit);
                self.in_think = !self.in_think;
                continue;
            }

            // Hold back the longest tail that could still grow into `tag`.
            // The tag is ASCII, so a matching tail always starts on a char boundary.
            let max_hold = (tag.len() - 1).min(self.pending.len());
            let hold = (1..=max_hold)
                .rev()
                .find(|&k| self.pending.ends_with(&tag[..k]))
                .unwrap_or(0);
            let split = self.pending.len() - hold;
            let ready: String = self.pending[..split].to_string();
            self.pending = self.pending[split..].to_string();
            self.emit_text(ready, emit);
            break;
        }
    }

    /// Flushes any held-back text once generation has ended.
    ///
    /// A dangling partial tag is not a real tag, so it is emitted as ordinary
    /// text of the current kind (reasoning or answer).
    pub fn finish(&mut self, emit: &mut dyn FnMut(String)) {
        let rest = std::mem::take(&mut self.pending);
        self.emit_text(rest, emit);
    }

    /// Emits `text` as reasoning or answer depending on the current state.
    fn emit_text(&mut self, text: String, emit: &mut dyn FnMut(String)) {
        if text.is_empty() {
            return;
        }
        if self.in_think {
            emit(format!("{THINK_PREFIX}{}", text.replace('\n', "\\n")));
        } else {
            let text = if self.answer_started { text } else { text.trim_start().to_string() };
            if text.is_empty() {
                return;
            }
            self.answer_started = true;
            emit(text);
        }
    }
}

/// Strips the `<think>…</think>` block from a model response and returns both parts.
///
/// # Returns
/// `(thinking, answer)` where `thinking` is the reasoning content (if present)
/// and `answer` is the final response text.
pub fn split_thinking(response: &str) -> (Option<String>, String) {
    let think_start = "<think>";
    let think_end = "</think>";

    if let Some(start) = response.find(think_start)
        && let Some(end) = response.find(think_end) {
            let thinking = response[start + think_start.len()..end].trim().to_string();
            let answer = response[end + think_end.len()..].trim().to_string();
            return (Some(thinking), answer);
        }

    // No thinking block – the full response is the answer.
    (None, response.trim().to_string())
}
