#[cfg(test)]
mod tests {
    use crate::native::{NativeModel,ChatMessage,ReasoningMode,ChatRole,Tool};
    use crate::native::model::LlamaCppConfig;
    use std::path::PathBuf;
    //use crate::native::backend;

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_config_defaults() {
        let cfg = LlamaCppConfig::default();
        assert_eq!(cfg.context_size, 4096);
        assert_eq!(cfg.n_threads, 4);
        assert_eq!(cfg.max_new_tokens, 2048);
        assert_eq!(cfg.n_gpu_layers, i32::MAX);
        #[cfg(feature = "reasoning")]
        assert_eq!(cfg.max_think_tokens, 512);
    }

    /// The think-budget builder overrides the default; `0` (guard disabled) is kept.
    #[test]
    fn test_max_think_tokens_builder() {
        let cfg = LlamaCppConfig::new("/models/model.gguf")
            .with_max_think_tokens(64);
        assert_eq!(cfg.max_think_tokens, 64);
        let cfg = LlamaCppConfig::new("/models/model.gguf")
            .with_max_think_tokens(0);
        assert_eq!(cfg.max_think_tokens, 0);
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_config_new() {
        let cfg = LlamaCppConfig::new("/models/model.gguf");
        assert_eq!(cfg.model_path, PathBuf::from("/models/model.gguf"));
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_config_with_n_gpu_layers() {
        let cfg = LlamaCppConfig::new("/models/model.gguf").with_n_gpu_layers(0);
        assert_eq!(cfg.n_gpu_layers, 0);

        let cfg_all = LlamaCppConfig::new("/models/model.gguf").with_n_gpu_layers(i32::MAX);
        assert_eq!(cfg_all.n_gpu_layers, i32::MAX);
    }

    /// The KV-cache builders store exactly the values passed, and `None`
    /// restores the default (no override). Needs no model or GPU.
    #[test]
    fn test_config_with_kv_cache_types() {
        use crate::native::model::KvCacheType;

        // Default leaves both unset (llama.cpp f16 default untouched).
        let cfg = LlamaCppConfig::new("/models/model.gguf");
        assert_eq!(cfg.kv_type_k, None);
        assert_eq!(cfg.kv_type_v, None);

        // Builders store the given values.
        let cfg = LlamaCppConfig::new("/models/model.gguf")
            .with_kv_cache_type_k(Some(KvCacheType::Q8_0))
            .with_kv_cache_type_v(Some(KvCacheType::Q8_0));
        assert_eq!(cfg.kv_type_k, Some(KvCacheType::Q8_0));
        assert_eq!(cfg.kv_type_v, Some(KvCacheType::Q8_0));

        // q4_0 and mixed combinations are stored as-is too.
        let cfg = LlamaCppConfig::new("/models/model.gguf")
            .with_kv_cache_type_k(Some(KvCacheType::Q4_0))
            .with_kv_cache_type_v(Some(KvCacheType::F16));
        assert_eq!(cfg.kv_type_k, Some(KvCacheType::Q4_0));
        assert_eq!(cfg.kv_type_v, Some(KvCacheType::F16));

        // Passing None clears a previously set value.
        let cfg = cfg.with_kv_cache_type_k(None).with_kv_cache_type_v(None);
        assert_eq!(cfg.kv_type_k, None);
        assert_eq!(cfg.kv_type_v, None);
    }

    #[cfg(feature = "reasoning")]
    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_config_with_reasoning() {
        let cfg = LlamaCppConfig::new("/models/model.gguf")
            .with_reasoning(ReasoningMode::Enabled);
        assert_eq!(cfg.reasoning, ReasoningMode::Enabled);
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_config_validation() {
        // Test that all config fields are properly initialized
        let config = LlamaCppConfig::default();
        assert!(config.context_size > 0);
        assert!(config.n_threads > 0);
        assert!(config.max_new_tokens > 0);
        assert!(config.temperature >= 0.0);
        assert!(config.top_p >= 0.0);
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_config_boundary_values() {
        // Test extreme but valid values
        let config = LlamaCppConfig {
            context_size: 1, // Minimum valid
            n_threads: 1,    // Minimum valid
            max_new_tokens: 1, // Minimum valid
            temperature: 0.0, // Minimum valid
            top_p: 0.0,      // Minimum valid
            ..Default::default()
        };

        assert_eq!(config.context_size, 1);
        assert_eq!(config.n_threads, 1);
        assert_eq!(config.max_new_tokens, 1);
        assert_eq!(config.temperature, 0.0);
        assert_eq!(config.top_p, 0.0);
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_prompt_building_edge_cases() {
        // Test prompt building with various message combinations
        let config = LlamaCppConfig::default();
        let model = NativeModel { config, inner: std::sync::Arc::new(unsafe { std::mem::zeroed() }), generation_lock: std::sync::Mutex::new(()), kv_context: std::sync::Mutex::new(None), last_stats: std::sync::Mutex::new(None), think_prefill: false }; // Mock for testing

        // Empty messages
        let result = model.build_prompt(&[], &[]);
        assert!(result.is_ok());
        let prompt = result.unwrap();
        assert!(prompt.contains("<|im_start|>assistant"));

        // Single system message
        let messages = vec![ChatMessage::system("Test system")];
        let result = model.build_prompt(&messages, &[]);
        assert!(result.is_ok());
        let prompt = result.unwrap();
        assert!(prompt.contains("Test system"));
        assert!(prompt.contains("<|im_start|>assistant"));

        // Mixed roles
        let messages = vec![
            ChatMessage::system("System"),
            ChatMessage::user("User question"),
            ChatMessage::assistant("Assistant answer"),
        ];
        let result = model.build_prompt(&messages, &[]);
        assert!(result.is_ok());
        let prompt = result.unwrap();
        assert!(prompt.contains("System"));
        assert!(prompt.contains("User question"));
        assert!(prompt.contains("Assistant answer"));
        assert!(prompt.contains("<|im_start|>assistant"));
    }

    #[cfg(feature = "tools")]
    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_prompt_with_tools() {
        let config = LlamaCppConfig::default();
        let model = NativeModel { config, inner: std::sync::Arc::new(unsafe { std::mem::zeroed() }), generation_lock: std::sync::Mutex::new(()), kv_context: std::sync::Mutex::new(None), last_stats: std::sync::Mutex::new(None), think_prefill: false }; // Mock for testing

        let tool = Tool::new(
            "test_tool",
            "A test tool",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "param": { "type": "string" }
                }
            }),
        );

        let messages = vec![ChatMessage::system("System prompt")];
        let result = model.build_prompt(&messages, &[tool]);
        assert!(result.is_ok());
        let prompt = result.unwrap();

        assert!(prompt.contains("test_tool"));
        assert!(prompt.contains("A test tool"));
        assert!(prompt.contains("Tools"));
    }

    #[cfg(feature = "reasoning")]
    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_prompt_with_reasoning_modes() {
        let mut config = LlamaCppConfig::default();
        config.reasoning = ReasoningMode::Enabled;

        let model = NativeModel { config, inner: std::sync::Arc::new(unsafe { std::mem::zeroed() }), generation_lock: std::sync::Mutex::new(()), kv_context: std::sync::Mutex::new(None), last_stats: std::sync::Mutex::new(None), think_prefill: false };
        let messages = vec![ChatMessage::system("Test")];

        let result = model.build_prompt(&messages, &[]);
        assert!(result.is_ok());
        let prompt = result.unwrap();
        assert!(prompt.contains("/think"));

        // Test disabled reasoning
        let mut config = LlamaCppConfig::default();
        config.reasoning = ReasoningMode::Disabled;
        let model = NativeModel { config, inner: std::sync::Arc::new(unsafe { std::mem::zeroed() }), generation_lock: std::sync::Mutex::new(()), kv_context: std::sync::Mutex::new(None), last_stats: std::sync::Mutex::new(None), think_prefill: false };
        let result = model.build_prompt(&messages, &[]);
        assert!(result.is_ok());
        let prompt = result.unwrap();
        assert!(prompt.contains("/no_think"));
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_message_serialization() {
        // Test that ChatMessage can be serialized/deserialized
        let message = ChatMessage::user("Test content");
        let serialized = serde_json::to_string(&message).unwrap();
        let deserialized: ChatMessage = serde_json::from_str(&serialized).unwrap();

        assert_eq!(message.role, deserialized.role);
        assert_eq!(message.content, deserialized.content);
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_chat_role_display() {
        // Test Display implementation for ChatRole
        assert_eq!(format!("{}", ChatRole::System), "system");
        assert_eq!(format!("{}", ChatRole::User), "user");
        assert_eq!(format!("{}", ChatRole::Assistant), "assistant");
        assert_eq!(format!("{}", ChatRole::Tool), "tool");
    }

    #[test]
    #[ignore]
    #[cfg(feature = "native")]
    fn test_chat_role_equality() {
        // Test PartialEq and Eq for ChatRole
        assert_eq!(ChatRole::System, ChatRole::System);
        assert_ne!(ChatRole::System, ChatRole::User);
        assert_ne!(ChatRole::User, ChatRole::Assistant);
    }
}
