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
pub(crate) const THINK_CLOSE: &str = "</think>";

/// Guards generation against runaway `<think>` loops.
///
/// Qwen3.5-style models can enter a repetition loop inside a `<think>` block and
/// burn the entire `max_new_tokens` budget (tens of seconds on consumer GPUs)
/// while holding the generation lock. [`ThinkBudget`] tracks the think state
/// across streamed tokens (tags may split across token boundaries) and signals
/// when the caller must inject [`THINK_CLOSE`] and continue with the answer.
///
/// A `limit` of `0` disables the guard (no bound).
#[derive(Debug)]
pub struct ThinkBudget {
    /// Maximum tokens allowed inside think blocks; `0` = unlimited.
    limit: u32,
    /// True while inside a `<think>` block.
    in_think: bool,
    /// Tokens generated while inside think blocks (cumulative across blocks).
    think_tokens: u32,
    /// Text not yet classified (may end in a partial tag).
    pending: String,
}

impl ThinkBudget {
    /// Creates a guard allowing at most `limit` tokens inside `<think>` blocks.
    pub fn new(limit: u32) -> Self {
        Self { limit, in_think: false, think_tokens: 0, pending: String::new() }
    }

    /// Feeds one generated token and reports whether the budget is exhausted.
    ///
    /// # Parameters
    /// * `token` – the newly generated token text.
    ///
    /// # Returns
    /// `true` when the caller must inject `</think>` into the context and
    /// continue generation as answer text. The guard leaves think mode itself,
    /// so a model that re-opens `<think>` afterwards is closed again on the
    /// next token (the cumulative count is never reset).
    pub fn push(&mut self, token: &str) -> bool {
        self.pending.push_str(token);
        loop {
            let tag = if self.in_think { THINK_CLOSE } else { THINK_OPEN };
            if let Some(pos) = self.pending.find(tag) {
                self.pending = self.pending[pos + tag.len()..].to_string();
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
            self.pending = self.pending[split..].to_string();
            break;
        }

        if self.in_think {
            self.think_tokens += 1;
        }

        if self.limit > 0 && self.in_think && self.think_tokens >= self.limit {
            self.in_think = false;
            return true;
        }
        false
    }
}

#[cfg(test)]
mod think_budget_tests {
    use super::ThinkBudget;

    /// Tokens outside think blocks never trigger the guard.
    #[test]
    fn answer_tokens_are_never_bounded() {
        let mut b = ThinkBudget::new(4);
        for t in ["The", " answer", " is", " 42", "."] {
            assert!(!b.push(t));
        }
    }

    /// A `0` limit means unlimited: think tokens accumulate without forcing close.
    #[test]
    fn zero_limit_is_unlimited() {
        let mut b = ThinkBudget::new(0);
        assert!(!b.push("<think>"));
        for _ in 0..100 {
            assert!(!b.push("loop "));
        }
    }

    /// The guard fires on the limit-th token inside a think block.
    #[test]
    fn budget_exhaustion_forces_close() {
        let mut b = ThinkBudget::new(3);
        assert!(!b.push("<think>")); // enters think, token 1
        assert!(!b.push("reasoning ")); // token 2
        assert!(b.push("more")); // token 3 -> over budget
    }

    /// Tags split across token boundaries are matched once the parts join.
    #[test]
    fn split_tags_are_matched() {
        let mut b = ThinkBudget::new(5);
        assert!(!b.push("<thi"));
        assert!(!b.push("nk>")); // now inside think
        assert!(!b.push("looping "));
        assert!(!b.push("</thi"));
        assert!(!b.push("nk>")); // naturally closed, budget not hit
        assert!(!b.push(" answer"));
        // Natural close resets nothing: a second think block keeps counting
        assert!(!b.push("<think>"));
        assert!(b.push("x")); // cumulative count already at limit
    }

    /// After a forced close, a re-opened think block is closed immediately:
    /// the cumulative count is never reset, so the re-open tag itself fires
    /// the guard and the block never accumulates content.
    #[test]
    fn reopened_block_closes_immediately() {
        let mut b = ThinkBudget::new(2);
        assert!(!b.push("<think>"));
        assert!(b.push("loop")); // budget hit, guard fires
        assert!(!b.push("Answer: ")); // answer text is fine
        assert!(b.push("<think>")); // re-open fires immediately (cumulative >= limit)
        assert!(!b.push("text")); // ...so the block never accumulates content
    }
}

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
