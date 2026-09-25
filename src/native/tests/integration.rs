// Integration tests for native module
use tempfile::tempdir;
use crate::native::{download_model_from_hf,MyLlamaCppConfig,ChatSession,ChatRole,Tool};

// Model download integration tests
#[tokio::test]
async fn test_download_integration() {
    let dir = tempdir().unwrap();

    // Test with invalid repository format
    let result = download_model_from_hf(
        "invalid-repo-format",
        "test-model.gguf",
        dir.path().to_path_buf(),
        None,
    ).await;

    assert!(result.is_err());
    let error = result.unwrap_err().to_string();
    assert!(error.contains("Repository ID must be in format"));
}

// Configuration integration tests
#[test]
fn test_config_integration() {
    let config1 = MyLlamaCppConfig::new("/test/model1.gguf");
    let config2 = MyLlamaCppConfig::new("/test/model2.gguf");

    assert_ne!(config1, config2);

    let config3 = config1.clone();
    assert_eq!(config1, config3);
}

// Chat session integration tests
#[test]
fn test_chat_session_integration() {
    let mut session = ChatSession::new();
    session.push_user("Hello");
    session.push_assistant("Hi there!");

    assert_eq!(session.len(), 2);
    assert_eq!(session.messages()[0].role, ChatRole::User);
    assert_eq!(session.messages()[1].role, ChatRole::Assistant);
}

// Tool integration tests
#[test]
fn test_tool_integration() {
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

    let json = tool.to_json();
    assert_eq!(json["type"], "function");
    assert_eq!(json["function"]["name"], "test_tool");
}
