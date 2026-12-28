// SPDX-License-Identifier: Apache-2.0

//! Translation between the Anthropic Messages API and the OpenAI-style chat completions that
//! `/v1/chat/completions` speaks. [`chat_request`] turns a Messages request into a chat request
//! and [`message_reply`] turns a chat completion into a Messages reply; both are pure.

use konyok_core::{Error, Result};
use serde_json::{Value, json};

/// Translates an Anthropic Messages API request into the chat-completion request of
/// `/v1/chat/completions`.
///
/// `model`, `temperature`, `top_p` and `top_k` are copied when present, `stop_sequences` becomes
/// `stop`, and `max_tokens` is required and must be an integer above 0; unknown top-level fields
/// are ignored. `stream: true` is refused as unsupported. A `system` string or text blocks become
/// a leading `system` message. A `messages` array accepts the `user` and `assistant` roles and
/// copies string content: user `text` and `image` blocks become text and `image_url` parts, user
/// `tool_result` blocks become leading `tool` messages and then one user message with the other
/// parts, assistant `text` blocks become text parts (`content` is null without any), assistant
/// `thinking` blocks joined with a newline become `reasoning_content`, `redacted_thinking` blocks
/// are dropped and `tool_use` blocks become `tool_calls` entries. `tools` become function tools,
/// `tool_choice` types `auto` / `none` / `any` / `tool` become `"auto"` / `"none"` / `"required"`
/// / a function choice, `disable_parallel_tool_use` becomes `parallel_tool_calls: false`, and
/// `thinking` sets `chat_template_kwargs.enable_thinking`. Every refusal is
/// [`Error::InvalidInput`] naming the field.
pub fn chat_request(request: &Value) -> Result<Value> {
    if request.get("stream").and_then(Value::as_bool) == Some(true) {
        return Err(Error::Unsupported(
            "stream: true is not supported yet".into(),
        ));
    }
    let max_tokens = request
        .get("max_tokens")
        .and_then(Value::as_i64)
        .filter(|tokens| *tokens > 0)
        .ok_or_else(|| {
            Error::InvalidInput("max_tokens is required and must be an integer above 0".into())
        })?;
    let mut translated = json!({"max_tokens": max_tokens});
    for field in ["model", "temperature", "top_p", "top_k"] {
        if let Some(value) = request.get(field) {
            translated[field] = value.clone();
        }
    }
    if let Some(stop) = request
        .get("stop_sequences")
        .filter(|value| !value.is_null())
    {
        translated["stop"] = stop.clone();
    }
    let mut messages = Vec::new();
    if let Some(system) = request.get("system").filter(|value| !value.is_null()) {
        messages.push(system_message(system)?);
    }
    if let Some(entries) = request.get("messages").and_then(Value::as_array) {
        if entries.is_empty() {
            return Err(Error::InvalidInput("messages must not be empty".into()));
        }
        for entry in entries {
            match entry.get("role").and_then(Value::as_str) {
                Some("user") => messages.extend(user_message(entry)?),
                Some("assistant") => messages.push(assistant_message(entry)?),
                Some(other) => {
                    return Err(Error::InvalidInput(format!(
                        "message role {other:?} is not supported; only user and assistant translate"
                    )));
                }
                None => return Err(Error::InvalidInput("message without a role".into())),
            }
        }
        translated["messages"] = Value::Array(messages);
    }
    if let Some(tools) = translate_tools(request)? {
        translated["tools"] = tools;
    }
    if let Some(choice) = translate_tool_choice(request)? {
        translated["tool_choice"] = choice;
    }
    if request
        .get("tool_choice")
        .and_then(|choice| choice.get("disable_parallel_tool_use"))
        .or_else(|| request.get("disable_parallel_tool_use"))
        .and_then(Value::as_bool)
        == Some(true)
    {
        translated["parallel_tool_calls"] = json!(false);
    }
    if let Some(enable) = translate_thinking(request)? {
        translated["chat_template_kwargs"] = json!({"enable_thinking": enable});
    }
    Ok(translated)
}

/// Translates a chat-completion reply of `/v1/chat/completions` into an Anthropic Messages API
/// reply.
///
/// The `id` keeps the chat id without its `chatcmpl-` prefix (`msg_` alone when the reply has no
/// id). The content holds, in this order and each only when not empty: a `thinking` block from
/// `reasoning_content`, a `text` block and one `tool_use` block per call whose arguments are the
/// parsed JSON text; arguments that are not a JSON object are an [`Error::Internal`].
/// `stop_reason` maps `tool_calls` to `tool_use` and `length` to `max_tokens`, everything else to
/// `end_turn`. `stop_sequence` is always `null`: the chat reply does not say whether a stop
/// string matched. `usage` reports the completion tokens as `output_tokens`, the cached prompt
/// tokens as `cache_read_input_tokens`, the prompt tokens without the cached ones as
/// `input_tokens` and `0` as `cache_creation_input_tokens`.
pub fn message_reply(reply: &Value) -> Result<Value> {
    let choice = reply
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|choices| choices.first());
    let message = choice
        .and_then(|choice| choice.get("message"))
        .cloned()
        .filter(|message| message.is_object())
        .unwrap_or_default();
    let chat_id = reply.get("id").and_then(Value::as_str).unwrap_or_default();
    let message_id = format!(
        "msg_{}",
        chat_id.strip_prefix("chatcmpl-").unwrap_or(chat_id)
    );
    let mut content = Vec::new();
    let reasoning = message
        .get("reasoning_content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !reasoning.is_empty() {
        content.push(json!({"type": "thinking", "thinking": reasoning, "signature": ""}));
    }
    let text = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !text.is_empty() {
        content.push(json!({"type": "text", "text": text}));
    }
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            let arguments = call
                .get("function")
                .and_then(|function| function.get("arguments"))
                .and_then(Value::as_str)
                .ok_or_else(|| Error::Internal("tool call without arguments".into()))?;
            let input: Value = serde_json::from_str(arguments).map_err(|error| {
                Error::Internal(format!("tool call arguments are not valid JSON: {error}"))
            })?;
            if !input.is_object() {
                return Err(Error::Internal(
                    "tool call arguments are not a JSON object".into(),
                ));
            }
            content.push(json!({
                "type": "tool_use",
                "id": call.get("id").and_then(Value::as_str).unwrap_or_default(),
                "name": call
                    .get("function")
                    .and_then(|function| function.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default(),
                "input": input,
            }));
        }
    }
    let finish = choice
        .and_then(|choice| choice.get("finish_reason"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    let stop_reason = match finish {
        "tool_calls" => "tool_use",
        "length" => "max_tokens",
        _ => "end_turn",
    };
    let usage = reply.get("usage");
    let prompt_tokens = usage_number(usage, "prompt_tokens");
    let output_tokens = usage_number(usage, "completion_tokens");
    let cached_tokens = usage_number(
        usage.and_then(|usage| usage.get("prompt_tokens_details")),
        "cached_tokens",
    );
    Ok(json!({
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": reply.get("model").cloned().unwrap_or(Value::Null),
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "output_tokens": output_tokens,
            "cache_read_input_tokens": cached_tokens,
            "input_tokens": prompt_tokens.saturating_sub(cached_tokens),
            "cache_creation_input_tokens": 0,
        },
    }))
}

/// The content blocks of a message, or `None` when the content is a string (copied as-is).
fn content_blocks(entry: &Value) -> Result<Option<&Vec<Value>>> {
    let content = entry
        .get("content")
        .filter(|value| !value.is_null())
        .ok_or_else(|| Error::InvalidInput("message content is required".into()))?;
    match content {
        Value::String(_) => Ok(None),
        Value::Array(blocks) => Ok(Some(blocks)),
        _ => Err(Error::InvalidInput(
            "message content must be a string or an array of blocks".into(),
        )),
    }
}

/// The type of a content block.
fn block_type(block: &Value) -> Result<&str> {
    block
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidInput("content block without a type".into()))
}

/// A text part from a content block.
fn text_part(block: &Value) -> Value {
    json!({"type": "text", "text": block.get("text").and_then(Value::as_str).unwrap_or_default()})
}

/// The leading `system` message from a `system` string or text blocks.
fn system_message(system: &Value) -> Result<Value> {
    match system {
        Value::String(text) => Ok(json!({"role": "system", "content": text})),
        Value::Array(blocks) => {
            let mut parts = Vec::new();
            for block in blocks {
                let kind = block_type(block)?;
                if kind != "text" {
                    return Err(Error::InvalidInput(format!(
                        "system block type {kind:?} is not supported"
                    )));
                }
                parts.push(text_part(block));
            }
            Ok(json!({"role": "system", "content": parts}))
        }
        _ => Err(Error::InvalidInput(
            "system must be a string or an array of text blocks".into(),
        )),
    }
}

/// The chat messages of one user message: the `tool_result` blocks as `tool` messages first, in
/// order, then one user message with the remaining parts when there are any.
fn user_message(entry: &Value) -> Result<Vec<Value>> {
    let blocks = match content_blocks(entry)? {
        None => {
            let text = entry
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default();
            return Ok(vec![json!({"role": "user", "content": text})]);
        }
        Some(blocks) => blocks,
    };
    let mut tool_messages = Vec::new();
    let mut parts = Vec::new();
    for block in blocks {
        match block_type(block)? {
            "text" => parts.push(text_part(block)),
            "image" => parts.push(image_part(block)?),
            "tool_result" => tool_messages.push(tool_result_message(block)?),
            other => {
                return Err(Error::InvalidInput(format!(
                    "content block type {other:?} is not supported"
                )));
            }
        }
    }
    if !parts.is_empty() {
        tool_messages.push(json!({"role": "user", "content": parts}));
    }
    Ok(tool_messages)
}

/// An `image_url` part from an `image` block: a `base64` source becomes a data URL, a `url`
/// source its address.
fn image_part(block: &Value) -> Result<Value> {
    let source = block
        .get("source")
        .ok_or_else(|| Error::InvalidInput("image block without a source".into()))?;
    let url = match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let media_type = source
                .get("media_type")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    Error::InvalidInput("base64 image source without a media_type".into())
                })?;
            let data = source
                .get("data")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::InvalidInput("base64 image source without data".into()))?;
            format!("data:{media_type};base64,{data}")
        }
        Some("url") => source
            .get("url")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::InvalidInput("url image source without a url".into()))?
            .to_string(),
        Some(other) => {
            return Err(Error::InvalidInput(format!(
                "image source type {other:?} is not supported"
            )));
        }
        None => return Err(Error::InvalidInput("image source without a type".into())),
    };
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// A `tool` message from a `tool_result` block; its content (a string, text blocks joined with a
/// newline, missing as an empty string) becomes the message content.
fn tool_result_message(block: &Value) -> Result<Value> {
    let tool_use_id = block
        .get("tool_use_id")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidInput("tool_result without a tool_use_id".into()))?;
    let content = match block.get("content").filter(|value| !value.is_null()) {
        None => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(blocks)) => {
            let texts = blocks
                .iter()
                .map(|part| {
                    part.get("text").and_then(Value::as_str).ok_or_else(|| {
                        Error::InvalidInput("tool_result content block without text".into())
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            texts.join("\n")
        }
        Some(_) => {
            return Err(Error::InvalidInput(
                "tool_result content must be a string or an array of text blocks".into(),
            ));
        }
    };
    Ok(json!({"role": "tool", "tool_call_id": tool_use_id, "content": content}))
}

/// The chat message of one assistant message: text parts as `content` (null without any),
/// thinking blocks joined with a newline as `reasoning_content`, `tool_use` blocks as
/// `tool_calls`; `redacted_thinking` blocks are dropped.
fn assistant_message(entry: &Value) -> Result<Value> {
    let blocks = match content_blocks(entry)? {
        None => {
            let text = entry
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default();
            return Ok(json!({"role": "assistant", "content": text}));
        }
        Some(blocks) => blocks,
    };
    let mut parts = Vec::new();
    let mut thinking = Vec::new();
    let mut calls = Vec::new();
    for block in blocks {
        match block_type(block)? {
            "text" => parts.push(text_part(block)),
            "thinking" => thinking.push(
                block
                    .get("thinking")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            ),
            "redacted_thinking" => {}
            "tool_use" => {
                let input = block.get("input").cloned().unwrap_or(Value::Null);
                let arguments = input.to_string();
                calls.push(json!({
                    "id": block.get("id").and_then(Value::as_str)
                        .ok_or_else(|| Error::InvalidInput("tool_use without an id".into()))?,
                    "type": "function",
                    "function": {
                        "name": block.get("name").and_then(Value::as_str)
                            .ok_or_else(|| Error::InvalidInput("tool_use without a name".into()))?,
                        "arguments": arguments,
                    },
                }));
            }
            other => {
                return Err(Error::InvalidInput(format!(
                    "content block type {other:?} is not supported"
                )));
            }
        }
    }
    let mut message = json!({
        "role": "assistant",
        "content": if parts.is_empty() { Value::Null } else { Value::Array(parts) },
    });
    if !thinking.is_empty() {
        message["reasoning_content"] = json!(thinking.join("\n"));
    }
    if !calls.is_empty() {
        message["tool_calls"] = Value::Array(calls);
    }
    Ok(message)
}

/// The chat `tools` of the request, or `None` when it has none; a tool whose `type` is not
/// `custom` is refused.
fn translate_tools(request: &Value) -> Result<Option<Value>> {
    let Some(tools) = request.get("tools").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Some(entries) = tools.as_array() else {
        return Err(Error::InvalidInput("tools must be an array".into()));
    };
    let mut translated_tools = Vec::new();
    for tool in entries {
        if let Some(kind) = tool
            .get("type")
            .and_then(Value::as_str)
            .filter(|kind| *kind != "custom")
        {
            return Err(Error::InvalidInput(format!(
                "tool type {kind:?} is not supported"
            )));
        }
        let name = tool
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::InvalidInput("tool without a name".into()))?;
        let mut function = json!({"name": name});
        if let Some(description) = tool.get("description").filter(|value| !value.is_null()) {
            function["description"] = description.clone();
        }
        function["parameters"] = tool.get("input_schema").cloned().unwrap_or(Value::Null);
        translated_tools.push(json!({"type": "function", "function": function}));
    }
    Ok(Some(Value::Array(translated_tools)))
}

/// The chat `tool_choice` of the request, or `None` when it has none.
fn translate_tool_choice(request: &Value) -> Result<Option<Value>> {
    let Some(choice) = request.get("tool_choice").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let kind = choice
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidInput("tool_choice without a type".into()))?;
    let translated = match kind {
        "auto" => json!("auto"),
        "none" => json!("none"),
        "any" => json!("required"),
        "tool" => {
            let name = choice.get("name").and_then(Value::as_str).ok_or_else(|| {
                Error::InvalidInput("tool_choice of type tool without a name".into())
            })?;
            json!({"type": "function", "function": {"name": name}})
        }
        other => {
            return Err(Error::InvalidInput(format!(
                "tool_choice type {other:?} is not supported"
            )));
        }
    };
    Ok(Some(translated))
}

/// The `enable_thinking` value of the request's `thinking`, or `None` when it has none.
fn translate_thinking(request: &Value) -> Result<Option<bool>> {
    let Some(thinking) = request.get("thinking").filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let kind = thinking
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::InvalidInput("thinking without a type".into()))?;
    match kind {
        "disabled" => Ok(Some(false)),
        "enabled" | "adaptive" => Ok(Some(true)),
        other => Err(Error::InvalidInput(format!(
            "thinking type {other:?} is not supported"
        ))),
    }
}

/// A number field of the usage object (0 when missing).
fn usage_number(usage: Option<&Value>, field: &str) -> u64 {
    usage
        .and_then(|usage| usage.get(field))
        .and_then(Value::as_u64)
        .unwrap_or(0)
}
