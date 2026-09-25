#[cfg(test)]
mod tests {
    use crate::native::tool::{Tool,ToolCall,ToolResult};

    #[test]
    fn test_tool_to_json() {
        let tool = Tool::new(
            "get_weather",
            "Get current weather for a city",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "location": { "type": "string" }
                },
                "required": ["location"]
            }),
        );
        let json = tool.to_json();
        assert_eq!(json["type"], "function");
        assert_eq!(json["function"]["name"], "get_weather");
    }

    #[test]
    fn test_tool_call_parse() {
        let raw = r#"{"id":"call_1","name":"get_weather","arguments":{"location":"London"}}"#;
        let call = ToolCall::from_json_str(raw).unwrap();
        assert_eq!(call.name, "get_weather");
        assert_eq!(call.arguments["location"], "London");
    }

    #[test]
    fn test_tool_call_parse_missing_fields() {
        // Test parsing with missing required fields
        let raw_no_name = r#"{"id":"call_1","arguments":{"location":"London"}}"#;
        let result = ToolCall::from_json_str(raw_no_name);
        assert!(result.is_err());

        let raw_no_arguments = r#"{"id":"call_1","name":"get_weather"}"#;
        let result = ToolCall::from_json_str(raw_no_arguments);
        assert!(result.is_ok()); // arguments can be missing
    }

    #[test]
    fn test_tool_call_parse_complex_arguments() {
        let raw = r#"{"id":"call_2","name":"complex_tool","arguments":{"param1":"value","param2":42,"param3":true,"param4":{"nested":"object"}}}"#;
        let call = ToolCall::from_json_str(raw).unwrap();
        assert_eq!(call.name, "complex_tool");
        assert_eq!(call.arguments["param1"], "value");
        assert_eq!(call.arguments["param2"], 42);
        assert_eq!(call.arguments["param3"], true);
    }

    #[test]
    fn test_tool_call_parse_empty_arguments() {
        let raw = r#"{"id":"call_3","name":"simple_tool","arguments":{}}"#;
        let call = ToolCall::from_json_str(raw).unwrap();
        assert_eq!(call.name, "simple_tool");
        assert!(call.arguments.as_object().unwrap().is_empty());
    }

    #[test]
    fn test_tool_call_parse_malformed_json() {
        let malformed_json = r#"{"id":"call_1","name":"get_weather","arguments":{"location":"London"}"#; // Missing closing brace
        let result = ToolCall::from_json_str(malformed_json);
        assert!(result.is_err());
    }

    #[test]
    fn test_tool_result_creation() {
        let result = ToolResult::new("call_123", "Weather: Sunny, 25°C");
        assert_eq!(result.call_id, "call_123");
        assert_eq!(result.content, "Weather: Sunny, 25°C");
    }

    #[test]
    fn test_tool_result_serialization() {
        let result = ToolResult::new("call_456", "{\"temperature\": 25, \"condition\": \"sunny\"}");
        let serialized = serde_json::to_string(&result).unwrap();
        let deserialized: ToolResult = serde_json::from_str(&serialized).unwrap();

        assert_eq!(result.call_id, deserialized.call_id);
        assert_eq!(result.content, deserialized.content);
    }

    #[test]
    fn test_tool_equality() {
        let tool1 = Tool::new(
            "test",
            "Test tool",
            serde_json::json!({"type": "object"}),
        );

        let tool2 = Tool::new(
            "test",
            "Test tool",
            serde_json::json!({"type": "object"}),
        );

        let tool3 = Tool::new(
            "different",
            "Test tool",
            serde_json::json!({"type": "object"}),
        );

        // Note: This tests field equality, not structural equality
        assert_eq!(tool1.name, tool2.name);
        assert_eq!(tool1.description, tool2.description);
        assert_ne!(tool1.name, tool3.name);
    }

    #[test]
    fn test_tool_clone() {
        let tool1 = Tool::new(
            "original",
            "Original tool",
            serde_json::json!({"type": "object", "properties": {"prop": {"type": "string"}}}),
        );

        let tool2 = tool1.clone();

        assert_eq!(tool1.name, tool2.name);
        assert_eq!(tool1.description, tool2.description);
        assert_eq!(tool1.parameters, tool2.parameters);
    }

    #[test]
    fn test_tool_with_empty_parameters() {
        let tool = Tool::new(
            "empty_params",
            "Tool with no parameters",
            serde_json::json!({"type": "object"}),
        );

        let json = tool.to_json();
        assert_eq!(json["function"]["name"], "empty_params");
        assert!(json["function"]["parameters"]["properties"].as_object().unwrap().is_empty());
    }

    #[test]
    fn test_tool_with_complex_schema() {
        let complex_schema = serde_json::json!({
            "type": "object",
            "properties": {
                "required_param": { "type": "string" },
                "optional_param": { "type": "number" },
                "array_param": {
                    "type": "array",
                    "items": { "type": "string" }
                },
                "object_param": {
                    "type": "object",
                    "properties": {
                        "nested": { "type": "boolean" }
                    }
                }
            },
            "required": ["required_param"]
        });

        let tool = Tool::new("complex_tool", "Complex tool", complex_schema);
        let json = tool.to_json();

        assert_eq!(json["function"]["name"], "complex_tool");
        assert!(json["function"]["parameters"]["properties"]["required_param"].is_object());
        assert!(json["function"]["parameters"]["properties"]["array_param"].is_object());
    }
}
