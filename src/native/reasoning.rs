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
            let tag_at = self.pending.find(tag);

            // A closing tag outside a think block: the model kept reasoning after its
            // block was force-closed and now closes it itself. The text before it has
            // already been sent as answer text and cannot be taken back, but the tag
            // itself is markup and is not shown.
            if !self.in_think
                && let Some(stray) = self.pending.find(THINK_CLOSE)
                && tag_at.is_none_or(|open| stray < open)
            {
                let before: String = self.pending[..stray].to_string();
                self.pending = self.pending[stray + THINK_CLOSE.len()..].to_string();
                self.emit_text(before, emit);
                continue;
            }

            if let Some(pos) = tag_at {
                let before: String = self.pending[..pos].to_string();
                self.pending = self.pending[pos + tag.len()..].to_string();
                self.emit_text(before, emit);
                self.in_think = !self.in_think;
                continue;
            }

            // Hold back the longest tail that could still grow into a tag (either tag
            // when outside a block). The tags are ASCII, so a matching tail always
            // starts on a char boundary.
            let tail_of = |tag: &str| {
                let max_hold = (tag.len() - 1).min(self.pending.len());
                (1..=max_hold)
                    .rev()
                    .find(|&k| self.pending.ends_with(&tag[..k]))
                    .unwrap_or(0)
            };
            let hold = if self.in_think {
                tail_of(THINK_CLOSE)
            } else {
                tail_of(THINK_OPEN).max(tail_of(THINK_CLOSE))
            };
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

/// Strips every `<think>…</think>` block from a model response and returns both parts.
///
/// Handles the shapes generation can produce: one block before the answer; several
/// blocks (a force-closed block that the model re-opened); a `</think>` without an
/// opening tag; and an unclosed `<think>` (generation stopped mid-reasoning: the rest is
/// reasoning).
///
/// A `</think>` without an opening tag marks the text before it, back to the previous
/// block or the start, as reasoning. That covers template-prefilled reasoning, and a
/// model that went on reasoning after its block was force-closed by the think budget
/// and then closed it itself.
///
/// # Returns
/// `(thinking, answer)` where `thinking` joins all reasoning blocks (if any) and
/// `answer` is the remaining text, trimmed.
pub fn split_thinking(response: &str) -> (Option<String>, String) {
    let mut thinking: Vec<String> = Vec::new();
    let mut answer = String::new();
    let mut rest = response;

    loop {
        let open = rest.find(THINK_OPEN);
        let close = rest.find(THINK_CLOSE);
        match (open, close) {
            // A close tag with no open tag before it: what precedes it is reasoning.
            (open, Some(end)) if open.is_none_or(|start| end < start) => {
                thinking.push(rest[..end].trim().to_string());
                rest = &rest[end + THINK_CLOSE.len()..];
            }
            (Some(start), _) => {
                answer.push_str(&rest[..start]);
                let inner = &rest[start + THINK_OPEN.len()..];
                match inner.find(THINK_CLOSE) {
                    Some(end) => {
                        thinking.push(inner[..end].trim().to_string());
                        rest = &inner[end + THINK_CLOSE.len()..];
                    }
                    None => {
                        thinking.push(inner.trim().to_string());
                        rest = "";
                    }
                }
            }
            _ => break,
        }
    }
    answer.push_str(rest);

    let thinking: Vec<String> = thinking.into_iter().filter(|t| !t.is_empty()).collect();
    let saw_block = response.contains(THINK_OPEN) || response.contains(THINK_CLOSE);
    let thinking = if saw_block { Some(thinking.join("\n\n")) } else { None };
    (thinking, answer.trim().to_string())
}

#[cfg(test)]
mod split_thinking_tests {
    use super::split_thinking;

    /// The common case: one block, then the answer.
    #[test]
    fn single_block() {
        assert_eq!(
            split_thinking("<think>\nhmm\n</think>\n\nAnswer"),
            (Some("hmm".to_string()), "Answer".to_string())
        );
    }

    /// No tags: everything is the answer.
    #[test]
    fn no_block() {
        assert_eq!(split_thinking(" plain "), (None, "plain".to_string()));
    }

    /// A close tag before any open tag (prefilled template) must not panic.
    #[test]
    fn close_before_open_does_not_panic() {
        assert_eq!(
            split_thinking("reasoning</think>Answer <think>more</think> tail"),
            (Some("reasoning\n\nmore".to_string()), "Answer  tail".to_string())
        );
    }

    /// A re-opened block is removed from the answer too.
    #[test]
    fn multiple_blocks() {
        let (t, a) = split_thinking("<think>a</think>One <think>b</think>Two");
        assert_eq!(t.as_deref(), Some("a\n\nb"));
        assert_eq!(a, "One Two");
    }

    /// Reasoning continued after a forced close, then closed by the model, is reasoning.
    #[test]
    fn reasoning_after_a_forced_close() {
        assert_eq!(
            split_thinking("<think>a</think> still thinking\n</think>\n\nAnswer"),
            (Some("a\n\nstill thinking".to_string()), "Answer".to_string())
        );
    }

    /// An unclosed block is reasoning, not answer.
    #[test]
    fn unclosed_block() {
        assert_eq!(
            split_thinking("<think>still thinking"),
            (Some("still thinking".to_string()), String::new())
        );
    }
}

#[cfg(test)]
mod think_stream_filter_tests {
    use super::{ThinkStreamFilter, THINK_PREFIX};

    /// Feeds `chunks` through the filter and returns everything that was emitted.
    fn run(chunks: &[&str]) -> Vec<String> {
        let mut out = Vec::new();
        let mut f = ThinkStreamFilter::new();
        for c in chunks {
            f.push(c, &mut |s| out.push(s));
        }
        f.finish(&mut |s| out.push(s));
        out
    }

    /// A closing tag outside a block is never shown, also when split across tokens.
    #[test]
    fn stray_close_tag_is_hidden() {
        let out = run(&["<think>a</think>", "more", " </thi", "nk>", "Answer"]);
        assert_eq!(out, vec![format!("{THINK_PREFIX}a"), "more".to_string(), " ".to_string(), "Answer".to_string()]);
    }

    /// A partial closing tag that never completes is still emitted as text.
    #[test]
    fn dangling_partial_close_tag_is_text() {
        assert_eq!(run(&["a </thi"]).concat(), "a </thi");
    }

    /// A stray close followed by a real block: the block is still reasoning.
    #[test]
    fn stray_close_then_block() {
        let out = run(&["x</think>y<think>z</think>w"]);
        assert_eq!(out, vec!["x".to_string(), "y".to_string(), format!("{THINK_PREFIX}z"), "w".to_string()]);
    }
}
