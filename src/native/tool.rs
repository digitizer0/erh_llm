use serde::{Deserialize, Serialize};

/// A callable tool that the model can invoke during generation.
///
/// Tools are described using a JSON Schema for their `parameters`, matching the
/// OpenAI / Qwen tool-calling format understood by llama.cpp.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tool {
    /// Unique name used to identify the tool in a `ToolCall`.
    pub name: String,

    /// Human-readable description shown to the model so it knows when to call this tool.
    pub description: String,

    /// JSON Schema describing the tool's input parameters.
    ///
    /// Example:
    /// ```json
    /// {
    ///   "type": "object",
    ///   "properties": {
    ///     "location": { "type": "string", "description": "City name" }
    ///   },
    ///   "required": ["location"]
    /// }
    /// ```
    pub parameters: serde_json::Value,
}

impl Tool {
    /// Create a new tool with the given name, description, and parameter schema.
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        parameters: serde_json::Value,
    ) -> Self {
        Tool {
            name: name.into(),
            description: description.into(),
            parameters,
        }
    }

    /// Serialize the tool into the JSON format expected by the chat template.
    ///
    /// An object schema without a `properties` key (a parameter-less tool) gets an
    /// empty `properties` map, which chat templates and OpenAI-style clients expect.
    pub fn to_json(&self) -> serde_json::Value {
        let mut parameters = self.parameters.clone();
        if let Some(obj) = parameters.as_object_mut() {
            if obj.get("type").and_then(|t| t.as_str()) == Some("object") {
                obj.entry("properties").or_insert_with(|| serde_json::json!({}));
            }
        }
        serde_json::json!({
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": parameters,
            }
        })
    }
}

/// A single tool invocation requested by the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    /// Unique identifier for this call (provided by the model).
    pub id: String,

    /// The name of the tool to call.
    pub name: String,

    /// Arguments passed to the tool, as a JSON object.
    pub arguments: serde_json::Value,
}

impl ToolCall {
    /// Try to parse a `ToolCall` from the raw JSON string emitted by the model.
    pub fn from_json_str(s: &str) -> crate::errors::Result<Self> {
        let v: serde_json::Value = serde_json::from_str(s)
            .map_err(|e| crate::errors::ErhLlmError::ConfigError(e.to_string()))?;
        let name = v["name"]
            .as_str()
            .ok_or_else(|| crate::errors::ErhLlmError::ConfigError("Missing 'name' field in tool call".into()))?
            .to_string();
        let arguments = v["arguments"].clone();
        let id = v["id"]
            .as_str()
            .unwrap_or("call_0")
            .to_string();
        Ok(ToolCall { id, name, arguments })
    }
}

/// The result returned after executing a tool.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolResult {
    /// Matches the `id` field of the originating [`ToolCall`].
    pub call_id: String,

    /// Plain-text (or JSON-encoded) output produced by the tool.
    pub content: String,
}

impl ToolResult {
    pub fn new(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        ToolResult {
            call_id: call_id.into(),
            content: content.into(),
        }
    }
}
