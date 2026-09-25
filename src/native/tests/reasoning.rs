use crate::native::reasoning::{split_thinking,ReasoningMode};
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
        // Should only extract the first thinking block
        let resp = "<think>First thought</think>Answer<think>Second thought</think>More answer";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("First thought".to_string()));
        assert_eq!(answer, "Answer<think>Second thought</think>More answer");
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
        let resp = "<THINK>Not found</THINK><think>Found</think>Answer";
        let (thinking, answer) = split_thinking(resp);
        assert_eq!(thinking, Some("Found".to_string()));
        assert_eq!(answer, "Answer");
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
    fn test_reasoning_mode_debug() {
        let enabled = ReasoningMode::Enabled;
        let disabled = ReasoningMode::Disabled;
        let auto = ReasoningMode::Auto;

        assert_eq!(format!("{:?}", enabled), "Enabled");
        assert_eq!(format!("{:?}", disabled), "Disabled");
        assert_eq!(format!("{:?}", auto), "Auto");
    }
}
