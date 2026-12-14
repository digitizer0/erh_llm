use serde::{Deserialize, Serialize};

const TOOL_CALL_OPEN: &str = "<tool_call>";
const TOOL_CALL_CLOSE: &str = "</tool_call>";
const FUNCTION_OPEN: &str = "<function=";
const FUNCTION_CLOSE: &str = "</function>";
const PARAMETER_OPEN: &str = "<parameter=";
const PARAMETER_CLOSE: &str = "</parameter>";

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

/// Render the Qwen3.5 tool-definition block for the system turn.
///
/// Mirrors the official Qwen3.5 chat template: one compact JSON object per tool inside
/// `<tools>`, followed by the instructions describing the XML `<tool_call>` reply format.
/// The caller places the user's own system text after this block, separated by a blank line.
///
/// # Arguments
/// * `tools` – the tools to expose; must not be empty.
///
/// # Returns
/// The text starting at `# Tools` (no leading or trailing newline).
pub fn render_tools_block(tools: &[Tool]) -> String {
    let mut out = String::from(
        "# Tools\n\nYou have access to the following functions:\n\n<tools>",
    );
    for tool in tools {
        out.push('\n');
        out.push_str(&tool.to_json().to_string());
    }
    out.push_str("\n</tools>");
    out.push_str(
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n\
<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n\
</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
</IMPORTANT>",
    );
    out
}

/// Render previously issued tool calls in the Qwen3.5 XML format.
///
/// String arguments are written verbatim; every other JSON value is written as compact JSON.
///
/// # Arguments
/// * `calls` – the calls of one assistant turn.
///
/// # Returns
/// The `<tool_call>` blocks joined by a newline (empty string for no calls).
pub fn render_tool_calls(calls: &[ToolCall]) -> String {
    let mut blocks = Vec::with_capacity(calls.len());
    for call in calls {
        let mut block = format!("{TOOL_CALL_OPEN}\n{FUNCTION_OPEN}{}>\n", call.name);
        if let Some(args) = call.arguments.as_object() {
            for (key, value) in args {
                let text = match value {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                block.push_str(&format!("{PARAMETER_OPEN}{key}>\n{text}\n{PARAMETER_CLOSE}\n"));
            }
        }
        block.push_str(&format!("{FUNCTION_CLOSE}\n{TOOL_CALL_CLOSE}"));
        blocks.push(block);
    }
    blocks.join("\n")
}

/// Extract tool calls from raw model output.
///
/// Understands the Qwen3.5 XML format (`<tool_call><function=name><parameter=key>value
/// </parameter></function></tool_call>`) and, as a fallback, the Qwen3-style JSON body
/// (`<tool_call>{"name":…,"arguments":…}</tool_call>`). Parameter values are typed using the
/// matching tool's JSON Schema.
///
/// Models sometimes leave out the closing `</function>` / `</tool_call>`, so a call without
/// them is still accepted. A call that was visibly cut off is dropped rather than executed
/// with partial arguments: one that ends inside a parameter value, or one without
/// `</function>` that lacks a parameter its tool's schema lists as `required`.
///
/// # Arguments
/// * `raw`   – the model's answer text (reasoning already removed).
/// * `tools` – the tools offered to the model, used for argument typing.
///
/// # Returns
/// `(text, calls)` – the text with all `<tool_call>` blocks removed and trimmed, and the
/// parsed calls in order with ids `call_0`, `call_1`, …
pub fn parse_tool_calls(raw: &str, tools: &[Tool]) -> (String, Vec<ToolCall>) {
    let (text, calls, _unreadable) = parse_tool_calls_counting(raw, tools);
    (text, calls)
}

/// Like [`parse_tool_calls`], but also reports the blocks that had to be dropped.
///
/// # Arguments
/// * `raw`   – the model's answer text (reasoning already removed).
/// * `tools` – the tools offered to the model, used for argument typing.
///
/// # Returns
/// `(text, calls, unreadable)` – as for [`parse_tool_calls`], plus the number of
/// `<tool_call>` blocks that were malformed or cut off and therefore yielded no call.
pub(crate) fn parse_tool_calls_counting(raw: &str, tools: &[Tool]) -> (String, Vec<ToolCall>, usize) {
    let mut text = String::new();
    let mut calls = Vec::new();
    let mut unreadable = 0;
    let mut rest = raw;
    while let Some(start) = rest.find(TOOL_CALL_OPEN) {
        text.push_str(&rest[..start]);
        let after = &rest[start + TOOL_CALL_OPEN.len()..];
        let (block, next) = match after.find(TOOL_CALL_CLOSE) {
            Some(end) => (&after[..end], &after[end + TOOL_CALL_CLOSE.len()..]),
            None => (after, ""),
        };
        match parse_tool_call_block(block, calls.len(), tools) {
            Some(call) => calls.push(call),
            None => unreadable += 1,
        }
        rest = next;
    }
    text.push_str(rest);
    (text.trim().to_string(), calls, unreadable)
}

/// Parse the body of one `<tool_call>` block (XML or JSON form).
///
/// # Arguments
/// * `block` – text between `<tool_call>` and `</tool_call>`.
/// * `index` – position of this call, used for the generated id.
/// * `tools` – tools offered to the model, for argument typing.
///
/// # Returns
/// The call, or `None` if the block is malformed or truncated.
fn parse_tool_call_block(block: &str, index: usize, tools: &[Tool]) -> Option<ToolCall> {
    let trimmed = block.trim();
    if trimmed.starts_with('{') {
        let mut call = ToolCall::from_json_str(trimmed).ok()?;
        if call.id == "call_0" {
            call.id = format!("call_{index}");
        }
        return Some(call);
    }

    // `<name>NAME</name>` with optional `<arguments>{json}</arguments>` (seen in the wild).
    if !trimmed.contains(FUNCTION_OPEN)
        && let Some(name) = between(trimmed, "<name>", "</name>")
    {
        let name = name.trim();
        if name.is_empty() {
            return None;
        }
        let arguments = between(trimmed, "<arguments>", "</arguments>")
            .map(|a| coerce_argument(a, None))
            .filter(|a| !a.is_string())
            .unwrap_or_else(|| serde_json::json!({}));
        return Some(ToolCall { id: format!("call_{index}"), name: name.to_string(), arguments });
    }

    let after = &trimmed[trimmed.find(FUNCTION_OPEN)? + FUNCTION_OPEN.len()..];
    let name_end = after.find('>')?;
    let name = after[..name_end].trim();
    if name.is_empty() {
        return None;
    }
    let body_all = &after[name_end + 1..];
    // A function without its closing tag is parsed up to the end (checked below).
    let function_end = body_all.find(FUNCTION_CLOSE);
    let body = &body_all[..function_end.unwrap_or(body_all.len())];

    let schema = tools.iter().find(|t| t.name == name).map(|t| &t.parameters);
    let properties = schema.and_then(|s| s.get("properties"));

    let mut args = serde_json::Map::new();
    let mut rest = body;
    while let Some(p) = rest.find(PARAMETER_OPEN) {
        let after = &rest[p + PARAMETER_OPEN.len()..];
        let Some(key_end) = after.find('>') else { break };
        let key = after[..key_end].trim();
        let value_all = &after[key_end + 1..];
        // A parameter cut off mid-value would hand the caller a half-written
        // argument: drop the whole call instead.
        let value_end = value_all.find(PARAMETER_CLOSE)?;
        let raw_value = &value_all[..value_end];
        let raw_value = raw_value.strip_prefix('\n').unwrap_or(raw_value);
        let raw_value = raw_value.strip_suffix('\n').unwrap_or(raw_value);
        let ty = properties.and_then(|p| p.get(key)).and_then(|p| p.get("type"));
        args.insert(key.to_string(), coerce_argument(raw_value, ty));
        rest = &value_all[value_end + PARAMETER_CLOSE.len()..];
    }

    // No closing tag and a required parameter missing: generation stopped between two
    // parameters. Running the tool with half its arguments is worse than not running it.
    if function_end.is_none() {
        let required = schema.and_then(|s| s.get("required")).and_then(|r| r.as_array());
        let complete = required
            .is_none_or(|r| r.iter().filter_map(|k| k.as_str()).all(|k| args.contains_key(k)));
        if !complete {
            return None;
        }
    }

    Some(ToolCall {
        id: format!("call_{index}"),
        name: name.to_string(),
        arguments: serde_json::Value::Object(args),
    })
}

/// Returns the text between the first `open` and the following `close`, if both exist.
fn between<'a>(s: &'a str, open: &str, close: &str) -> Option<&'a str> {
    let start = s.find(open)? + open.len();
    let end = s[start..].find(close)? + start;
    Some(&s[start..end])
}

/// Convert a raw parameter string to a JSON value according to its schema type.
///
/// # Arguments
/// * `raw` – the parameter text exactly as the model wrote it.
/// * `ty`  – the schema's `type` (string or list of strings), if known.
///
/// # Returns
/// A string for `"string"` types; otherwise the parsed JSON value, falling back to the
/// string when it does not parse. Without a schema only objects and arrays are parsed.
fn coerce_argument(raw: &str, ty: Option<&serde_json::Value>) -> serde_json::Value {
    use serde_json::Value;
    let trimmed = raw.trim();
    let structured = trimmed.starts_with('{') || trimmed.starts_with('[');
    let parse = |s: &str| serde_json::from_str::<Value>(s).ok();

    match ty {
        Some(Value::String(t)) if t == "string" => Value::String(raw.to_string()),
        Some(Value::String(_)) => parse(trimmed).unwrap_or_else(|| Value::String(raw.to_string())),
        Some(Value::Array(types)) => {
            let allows_string = types.iter().any(|t| t == "string");
            if allows_string && !(structured || trimmed == "null") {
                Value::String(raw.to_string())
            } else {
                parse(trimmed).unwrap_or_else(|| Value::String(raw.to_string()))
            }
        }
        _ if structured => parse(trimmed).unwrap_or_else(|| Value::String(raw.to_string())),
        _ => Value::String(raw.to_string()),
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
        // Accept the flat `{"name", "arguments"}` and the nested OpenAI
        // `{"function": {"name", "arguments"}}` shapes.
        let f = v.get("function").filter(|f| f.is_object()).unwrap_or(&v);
        let name = f["name"]
            .as_str()
            .ok_or_else(|| crate::errors::ErhLlmError::ConfigError("Missing 'name' field in tool call".into()))?
            .to_string();
        // Arguments may be an object or a JSON-encoded string; missing means none.
        let arguments = match f.get("arguments").or_else(|| f.get("parameters")) {
            Some(serde_json::Value::String(s)) => serde_json::from_str(s)
                .unwrap_or_else(|_| serde_json::Value::String(s.clone())),
            Some(serde_json::Value::Null) | None => serde_json::json!({}),
            Some(other) => other.clone(),
        };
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
