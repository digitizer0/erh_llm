use crate::native::{ChatSession, ChatRole, ChatMessage};

#[test]
fn test_session_empty() {
    let session = ChatSession::new();
    assert!(session.is_empty());
    assert_eq!(session.len(), 0);
}

#[test]
fn test_session_mixed_messages() {
    let mut session = ChatSession::new();
    session.push_user("Hello");
    session.push_assistant("Hi!");
    session.push_user("How are you?");
    session.push_assistant("I'm fine, thanks!");

    assert_eq!(session.len(), 4);
    assert_eq!(session.messages()[0].role, ChatRole::User);
    assert_eq!(session.messages()[1].role, ChatRole::Assistant);
    assert_eq!(session.messages()[2].role, ChatRole::User);
    assert_eq!(session.messages()[3].role, ChatRole::Assistant);
}

#[test]
fn test_session_with_system_and_messages() {
    let mut session = ChatSession::with_system("You are helpful.");
    session.push_user("Question?");
    session.push_assistant("Answer.");

    assert_eq!(session.len(), 3);
    assert_eq!(session.messages()[0].role, ChatRole::System);
    assert_eq!(session.messages()[1].role, ChatRole::User);
    assert_eq!(session.messages()[2].role, ChatRole::Assistant);
}

#[test]
fn test_message_content_types() {
    // Test with different content types
    let msg1 = ChatMessage::user("Simple string");
    let msg2 = ChatMessage::user(String::from("String object"));
    let msg3 = ChatMessage::user("String slice");

    assert_eq!(msg1.content, "Simple string");
    assert_eq!(msg2.content, "String object");
    assert_eq!(msg3.content, "String slice");
}

#[test]
fn test_message_equality() {
    let msg1 = ChatMessage::user("Test");
    let msg2 = ChatMessage::user("Test");
    let msg3 = ChatMessage::user("Different");

    assert_eq!(msg1.role, msg2.role);
    assert_eq!(msg1.content, msg2.content);
    assert_ne!(msg1.content, msg3.content);
}

#[test]
fn test_chat_role_serialization() {
    let role = ChatRole::User;
    let serialized = serde_json::to_string(&role).unwrap();
    assert_eq!(serialized, "\"user\"");

    let deserialized: ChatRole = serde_json::from_str(&serialized).unwrap();
    assert_eq!(role, deserialized);
}

#[test]
fn test_chat_message_serialization() {
    let message = ChatMessage::user("Test content");
    let serialized = serde_json::to_string(&message).unwrap();
    let deserialized: ChatMessage = serde_json::from_str(&serialized).unwrap();

    assert_eq!(message.role, deserialized.role);
    assert_eq!(message.content, deserialized.content);
}

#[test]
fn test_session_push_arbitrary_message() {
    let mut session = ChatSession::new();
    let custom_message = ChatMessage {
        role: ChatRole::System,
        content: "Custom system message".to_string(),
        #[cfg(feature = "tools")]
        tool_calls: None,
        #[cfg(feature = "reasoning")]
        reasoning: None,
    };
    session.push(custom_message);

    assert_eq!(session.len(), 1);
    assert_eq!(session.messages()[0].content, "Custom system message");
}

#[test]
fn test_session_messages_immutability() {
    let mut session = ChatSession::new();
    session.push_user("Hello");

    let messages = session.messages();
    assert_eq!(messages.len(), 1);

    // Ensure we can't modify through the reference
    // This should compile but not allow mutation
    let _immutable_ref = messages;
}

#[test]
fn test_empty_content_handling() {
    let msg = ChatMessage::user("");
    assert!(msg.content.is_empty());

    let msg2 = ChatMessage::user(" ");
    assert!(!msg2.content.is_empty());
}

#[test]
fn test_chat_role_clone() {
    let role1 = ChatRole::User;
    let role2 = role1.clone();

    assert_eq!(role1, role2);
}

#[test]
fn test_chat_message_clone() {
    let msg1 = ChatMessage::user("Original");
    let msg2 = msg1.clone();

    assert_eq!(msg1.role, msg2.role);
    assert_eq!(msg1.content, msg2.content);
}

#[test]
fn test_session_clone() {
    let mut session1 = ChatSession::new();
    session1.push_user("Message 1");
    session1.push_assistant("Response 1");

    let session2 = session1.clone();

    assert_eq!(session1.len(), session2.len());
    assert_eq!(session1.messages()[0].content, session2.messages()[0].content);
    assert_eq!(session1.messages()[1].content, session2.messages()[1].content);
}

#[test]
fn test_session_large_history() {
    let mut session = ChatSession::new();

    // Add many messages to test performance characteristics
    for i in 0..100 {
        session.push_user(format!("User message {}", i));
        session.push_assistant(format!("Assistant response {}", i));
    }

    assert_eq!(session.len(), 200);
    assert_eq!(session.messages()[0].content, "User message 0");
    assert_eq!(session.messages()[199].content, "Assistant response 99");
}
