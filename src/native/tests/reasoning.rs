use crate::native::reasoning::{split_thinking, ReasoningMode, ThinkStreamFilter};

/// Feeds `tokens` through a [`ThinkStreamFilter`] and returns the emitted chunks.
fn run_filter(tokens: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    let mut filter = ThinkStreamFilter::new();
    for t in tokens {
        filter.push(t, &mut |c| out.push(c));
    }
    filter.finish(&mut |c| out.push(c));
    out
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_thinking_present() {
        let resp = "<think>Let me reason...</think>Here is the answer.";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("Let me reason...".to_string()));
        assert_eq!(answer, "Here is the answer.");
    }

    #[test]
    fn test_split_thinking_absent() {
        let resp = "Just an answer.";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, None);
        assert_eq!(answer, "Just an answer.");
    }

    #[test]
    fn test_reasoning_mode_hints() {
        assert_eq!(ReasoningMode::Enabled.system_hint(), Some("/think"));
        assert_eq!(ReasoningMode::Disabled.system_hint(), Some("/no_think"));
        assert_eq!(ReasoningMode::Auto.system_hint(), None);
    }

    #[test]
    fn test_split_thinking_with_whitespace() {
        let resp = "  <think>  Reasoning content  </think>  Final answer  ";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("Reasoning content".to_string()));
        assert_eq!(answer, "Final answer");
    }

    #[test]
    fn test_split_thinking_multiple_blocks() {
        // Every block is reasoning (a force-closed block the model re-opened must
        // not leak into the answer).
        let resp = "<think>First thought</think>Answer<think>Second thought</think>More answer";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("First thought\n\nSecond thought".to_string()));
        assert_eq!(answer, "AnswerMore answer");
    }

    #[test]
    fn test_split_thinking_empty_block() {
        let resp = "<think></think>Just answer";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("".to_string()));
        assert_eq!(answer, "Just answer");
    }

    #[test]
    fn test_split_thinking_case_sensitive() {
        // Upper-case tags are not tags: they stay in the answer text.
        let resp = "<THINK>Not found</THINK><think>Found</think>Answer";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("Found".to_string()));
        assert_eq!(answer, "<THINK>Not found</THINK>Answer");
    }

    #[test]
    fn test_split_thinking_with_newlines() {
        let resp = "<think>\nMulti-line\nreasoning\n</think>\nFinal\nanswer";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("Multi-line\nreasoning".to_string()));
        assert_eq!(answer, "Final\nanswer");
    }

    #[test]
    fn test_reasoning_mode_default() {
        let mode = ReasoningMode::default();
        assert_eq!(mode, ReasoningMode::Auto);
        assert_eq!(mode.system_hint(), None);
    }

    #[test]
    fn test_reasoning_mode_equality() {
        assert_eq!(ReasoningMode::Enabled, ReasoningMode::Enabled);
        assert_eq!(ReasoningMode::Disabled, ReasoningMode::Disabled);
        assert_eq!(ReasoningMode::Auto, ReasoningMode::Auto);

        assert_ne!(ReasoningMode::Enabled, ReasoningMode::Disabled);
        assert_ne!(ReasoningMode::Enabled, ReasoningMode::Auto);
        assert_ne!(ReasoningMode::Disabled, ReasoningMode::Auto);
    }

    #[test]
    fn test_reasoning_mode_clone() {
        let mode1 = ReasoningMode::Enabled;
        let mode2 = mode1.clone();

        assert_eq!(mode1, mode2);
    }

    #[test]
    fn test_stream_filter_splits_think_and_answer() {
        let out = run_filter(&["<think>", "\nhmm", "\n</think>", "\n\nHello", "!"]);
        assert_eq!(out, vec!["__THINK__:\\nhmm", "__THINK__:\\n", "Hello", "!"]);
    }

    #[test]
    fn test_stream_filter_tags_split_across_tokens() {
        let out = run_filter(&["<th", "ink>abc</th", "ink>Hi"]);
        assert_eq!(out, vec!["__THINK__:abc", "Hi"]);
    }

    #[test]
    fn test_stream_filter_plain_answer_passthrough() {
        let out = run_filter(&["Hello", " world"]);
        assert_eq!(out, vec!["Hello", " world"]);
    }

    #[test]
    fn test_stream_filter_false_partial_tag_is_flushed() {
        // "<" could start a tag, but is followed by text that rules it out.
        let out = run_filter(&["a <", "b"]);
        assert_eq!(out.concat(), "a <b");
        // A dangling partial tag at end of stream is emitted, not lost.
        let out = run_filter(&["x <thi"]);
        assert_eq!(out.concat(), "x <thi");
    }

    #[test]
    fn test_stream_filter_unclosed_think_stays_reasoning() {
        let out = run_filter(&["<think>", "still thinking"]);
        assert!(out.iter().all(|c| c.starts_with("__THINK__:")));
        assert_eq!(out.concat().replace("__THINK__:", ""), "still thinking");
    }

    #[test]
    fn test_stream_filter_multibyte_text() {
        let out = run_filter(&["<think>åä", "ö</think>åäö ☃"]);
        assert_eq!(out, vec!["__THINK__:åä", "__THINK__:ö", "åäö ☃"]);
    }

    #[test]
    fn test_reasoning_mode_debug() {
        let enabled = ReasoningMode::Enabled;
        let disabled = ReasoningMode::Disabled;
        let auto = ReasoningMode::Auto;

        assert_eq!(format!("{:?}", enabled), "Enabled");
        assert_eq!(format!("{:?}", disabled), "Disabled");
        assert_eq!(format!("{:?}", auto), "Auto");
    }
}
