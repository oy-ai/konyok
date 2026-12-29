// SPDX-License-Identifier: Apache-2.0

//! JSON tool calls (the Qwen3 / Qwen4 template form): [`TOOL_OPEN`], one line
//! `{"name": NAME, "arguments": {...}}`, then the closing tag. A call is one JSON value, so a
//! string value may contain any markup; a cut call keeps its name with [`CUT_ARGUMENTS`].

use super::{
    ParsedOutput, ToolCall, ToolCallParser, after_tag, function_name, one_call_block, parse_blocks,
};
use konyok_core::{Plugin, Result, register};
use konyok_decode::grammar::GrammarEnv;
use konyok_decode::tools::{TOOL_OPEN, json_calls, tool_fns};
use serde_json::Value;

/// JSON tool calls (Qwen3-0.6B and the Qwen3 / Qwen4 templates that write them).
#[derive(Debug)]
pub struct JsonCalls;

impl Plugin for JsonCalls {
    fn id(&self) -> &'static str {
        "json_calls"
    }
    fn description(&self) -> &'static str {
        "tool_call tags with a JSON line {\"name\": NAME, \"arguments\": {...}} (Qwen3 / Qwen4)"
    }
}

/// The name of a call that stopped parsing after `{"name": "`, up to the next quote.
fn cut_call_name(text: &str) -> Option<&str> {
    let text = after_tag(text.trim_start(), "{")?;
    let text = after_tag(text, "\"name\"")?;
    let text = after_tag(text, ":")?;
    let text = after_tag(text, "\"")?;
    function_name(text.split('"').next()?)
}

/// One call after its open tag: a single JSON value, then the closing tag.
fn parse_json_call(text: &str) -> Option<(ToolCall, &str)> {
    let mut stream = serde_json::Deserializer::from_str(text).into_iter::<Value>();
    let value = stream.next()?.ok()?;
    let after = after_tag(&text[stream.byte_offset()..], super::CLOSE)?;
    Some((call_of(value)?, after))
}

/// The call of a parsed value: `name` a function's name, `arguments` an object (missing or null
/// is `{}`), anything else does not parse.
fn call_of(value: Value) -> Option<ToolCall> {
    let object = value.as_object()?;
    let name = function_name(object.get("name")?.as_str()?)?;
    let arguments = match object.get("arguments") {
        None | Some(Value::Null) => Value::Object(serde_json::Map::new()),
        Some(Value::Object(args)) => Value::Object(args.clone()),
        Some(_) => return None,
    };
    Some(ToolCall {
        name: name.to_string(),
        arguments: serde_json::to_string(&arguments).ok()?,
    })
}

impl ToolCallParser for JsonCalls {
    /// The template writes the calls between quotes, so `\n` and `\"` stand for a line break and
    /// a quote; the JSON form shows up only after undoing that, never in the `<function=` form.
    fn matches_template(&self, template: &str) -> bool {
        if template.contains("<function=") {
            return false;
        }
        let text = template.replace("\\n", "\n").replace("\\\"", "\"");
        text.contains(&format!("{TOOL_OPEN}\n{{\"name\": "))
    }

    fn trigger(&self) -> &'static str {
        super::OPEN
    }

    fn grammar(
        &self,
        env: &GrammarEnv,
        tools: &Value,
        only: Option<&str>,
        parallel: bool,
    ) -> Result<String> {
        json_calls(env, tools, only, parallel)
    }

    fn parse(&self, text: &str, tools: &Value) -> Result<ParsedOutput> {
        let fns = tool_fns(tools).unwrap_or_default();
        let parse_block = |block| one_call_block(block, parse_json_call);
        let begins = |block| after_tag(block, "{").is_some();
        Ok(parse_blocks(
            text,
            super::OPEN,
            begins,
            &fns,
            parse_block,
            cut_call_name,
        ))
    }
}

register!(super::ToolCallRegistry, JsonCalls);
