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

#[cfg(test)]
mod qwen35_format_tests {
    use crate::native::tool::{parse_tool_calls, render_tool_calls, render_tools_block, Tool, ToolCall};

    fn search_tool() -> Tool {
        Tool::new(
            "search",
            "Search things",
            serde_json::json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "limit": { "type": "integer" },
                    "exact": { "type": "boolean" },
                    "filters": { "type": "object" },
                    "note": { "type": ["string", "null"] }
                }
            }),
        )
    }

    #[test]
    fn tools_block_matches_template_shape() {
        let block = render_tools_block(&[search_tool()]);
        assert!(block.starts_with("# Tools\n\nYou have access to the following functions:\n\n<tools>\n{"));
        assert!(block.contains("\n</tools>\n\nIf you choose to call a function ONLY reply"));
        assert!(block.contains("<function=example_function_name>"));
        assert!(block.ends_with("</IMPORTANT>"));
        assert_eq!(block.matches("\"type\":\"function\"").count(), 1);
    }

    #[test]
    fn parses_xml_call_with_typed_arguments() {
        let raw = "Let me look.\n\n<tool_call>\n<function=search>\n<parameter=query>\nrust\nasync\n</parameter>\n\
<parameter=limit>\n5\n</parameter>\n<parameter=exact>\ntrue\n</parameter>\n\
<parameter=filters>\n{\"a\": 1}\n</parameter>\n<parameter=note>\n123\n</parameter>\n\
</function>\n</tool_call>";
        let (text, calls) = parse_tool_calls(raw, &[search_tool()]);
        assert_eq!(text, "Let me look.");
        assert_eq!(calls.len(), 1);
        let c = &calls[0];
        assert_eq!(c.id, "call_0");
        assert_eq!(c.name, "search");
        assert_eq!(c.arguments["query"], "rust\nasync");
        assert_eq!(c.arguments["limit"], 5);
        assert_eq!(c.arguments["exact"], true);
        assert_eq!(c.arguments["filters"]["a"], 1);
        assert_eq!(c.arguments["note"], "123");
    }

    #[test]
    fn parses_multiple_calls_in_order() {
        let raw = "<tool_call>\n<function=a>\n</function>\n</tool_call>\n<tool_call>\n<function=b>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>";
        let (text, calls) = parse_tool_calls(raw, &[]);
        assert!(text.is_empty());
        assert_eq!(calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(calls[1].id, "call_1");
        // No schema: plain scalars stay strings.
        assert_eq!(calls[1].arguments["x"], "1");
    }

    #[test]
    fn truncated_call_is_dropped() {
        let raw = "ok <tool_call>\n<function=search>\n<parameter=query>\nrus";
        let (text, calls) = parse_tool_calls(raw, &[search_tool()]);
        assert_eq!(text, "ok");
        assert!(calls.is_empty());
    }

    #[test]
    fn json_body_fallback_is_supported() {
        let raw = "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"query\": \"x\"}}\n</tool_call>";
        let (_, calls) = parse_tool_calls(raw, &[search_tool()]);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_0");
        assert_eq!(calls[0].arguments["query"], "x");
    }

    #[test]
    fn plain_text_has_no_calls() {
        let (text, calls) = parse_tool_calls("  just an answer ", &[search_tool()]);
        assert_eq!(text, "just an answer");
        assert!(calls.is_empty());
    }

    #[test]
    fn render_then_parse_round_trips() {
        let call = ToolCall {
            id: "call_0".into(),
            name: "search".into(),
            arguments: serde_json::json!({
                "query": "multi\nline",
                "limit": 3,
                "exact": false,
                "filters": {"k": [1, 2]}
            }),
        };
        let rendered = render_tool_calls(std::slice::from_ref(&call));
        assert!(rendered.starts_with("<tool_call>\n<function=search>\n<parameter="));
        assert!(rendered.ends_with("</function>\n</tool_call>"));
        let (text, parsed) = parse_tool_calls(&rendered, &[search_tool()]);
        assert!(text.is_empty());
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].arguments, call.arguments);
    }
}
