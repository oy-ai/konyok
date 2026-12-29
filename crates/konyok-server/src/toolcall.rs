// SPDX-License-Identifier: Apache-2.0

//! Tool-call parsers: generated text -> OpenAI `tool_calls`.
//!
//! bonsai's GGUF chat template (checked 11-04) uses the **Qwen3-Coder XML** form, not JSON:
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=P>
//! value
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//! Parameter values are raw text; the parser types them by the tool's JSON schema (a `string`
//! stays a string; `number`/`integer`/`boolean`/`object`/`array`/`null` are parsed as JSON, with
//! Python's `True`/`False` accepted for booleans) to build OpenAI's JSON-string `arguments`, keys
//! in the order generated. Parser id: `qwen3_coder_xml`. With `tool_choice` the decoder constrains
//! the call with the matching grammar ([`ToolCallParser::grammar`], konyok-decode) so parsing cannot
//! fail; unconstrained, parsing is lenient. A call that the answer ended in the middle of is returned
//! with its name and [`CUT_ARGUMENTS`].
//!
//! The reverse direction: the template iterates `tool_call.arguments|items`, so on input the
//! chat template layer (konyok-tokenizer) parses OpenAI's string `arguments` into a mapping before
//! rendering, as llama.cpp does.

use konyok_core::{Plugin, Result, declare_registry, register};
use konyok_decode::grammar::GrammarEnv;
use konyok_decode::tools::{
    ToolFn, deepseek_dsml, dsml, hy4, hy4_xml, is_text_param, qwen3_coder_xml, tool_fns,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

mod json;
pub use json::JsonCalls;

/// A parsed call.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub name: String,
    /// JSON-encoded arguments (OpenAI sends a string).
    pub arguments: String,
}

/// Parsed assistant content.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ParsedOutput {
    /// Text before (and around) the calls, trimmed; `None` when empty.
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// A tool-call format.
pub trait ToolCallParser: Plugin {
    /// Whether this parser fits a chat template (sniffed from the template source).
    fn matches_template(&self, template: &str) -> bool;

    /// The text that opens a call (the lazy grammar's trigger, the streaming split point).
    fn trigger(&self) -> &'static str;

    /// A Lark grammar (llguidance dialect, rule `start` beginning at [`Self::trigger`]) that
    /// generates calls of `tools` (only `only` when set; several when `parallel`) with the tags as
    /// `env`'s tokenizer has them.
    fn grammar(
        &self,
        env: &GrammarEnv,
        tools: &Value,
        only: Option<&str>,
        parallel: bool,
    ) -> Result<String>;

    /// Split assistant content (reasoning already removed) into text and calls of `tools`.
    fn parse(&self, text: &str, tools: &Value) -> Result<ParsedOutput>;

    /// The tags around one call.
    fn call_tags(&self) -> (&'static str, &'static str) {
        (OPEN, CLOSE)
    }

    /// Special tokens of the call markup whose text is output (llama-server's
    /// `preserved_tokens`), besides the trigger itself.
    fn preserved(&self) -> &'static [&'static str] {
        &["</tool_call>"]
    }
}

declare_registry!(
    /// Every compiled-in tool-call parser.
    pub ToolCallRegistry => dyn ToolCallParser
);

/// The parser for a chat template: the first (by id) whose `matches_template` says so.
pub fn parser_for_template(template: &str) -> Option<&'static dyn ToolCallParser> {
    ToolCallRegistry::all()
        .into_iter()
        .find(|p| p.matches_template(template))
}

/// Qwen3-Coder XML tool calls (bonsai-2-27b, Qwen3.5/3.6 templates).
#[derive(Debug)]
pub struct Qwen3CoderXml;

impl Plugin for Qwen3CoderXml {
    fn id(&self) -> &'static str {
        "qwen3_coder_xml"
    }
    fn description(&self) -> &'static str {
        "<tool_call><function=NAME><parameter=P>value</parameter></function></tool_call> (Qwen3-Coder)"
    }
}

const OPEN: &str = "<tool_call>";
const CLOSE: &str = "</tool_call>";

fn strip_one_nl_front(s: &str) -> &str {
    s.strip_prefix("\r\n")
        .or_else(|| s.strip_prefix('\n'))
        .unwrap_or(s)
}

fn strip_one_nl_back(s: &str) -> &str {
    s.strip_suffix("\r\n")
        .or_else(|| s.strip_suffix('\n'))
        .unwrap_or(s)
}

/// Type one raw parameter value by its schema.
pub fn typed_value(raw: &str, schema: Option<&Value>) -> Value {
    if schema.is_none_or(is_text_param) {
        return Value::String(raw.to_string());
    }
    let t = raw.trim();
    if let Ok(v) = serde_json::from_str::<Value>(t) {
        return v;
    }
    match t {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => Value::String(raw.to_string()),
    }
}

/// The text after `tag`, which may follow whitespace.
fn after_tag<'a>(text: &'a str, tag: &str) -> Option<&'a str> {
    text.trim_start().strip_prefix(tag)
}

/// `name` when it can be a function's name: not empty, one line.
fn function_name(name: &str) -> Option<&str> {
    (!name.is_empty() && !name.contains('\n')).then_some(name)
}

/// The schema of the parameter `name` of the tool `function`.
fn param_schema<'a>(fns: &'a [ToolFn], function: &str, name: &str) -> Option<&'a Value> {
    let tool = fns.iter().find(|tool| tool.name == function)?;
    let (_, schema, _) = tool.params.iter().find(|param| param.0 == name)?;
    Some(schema)
}

/// Parse the arguments of the call `name` up to its `close` tag; `parse_argument` takes one
/// argument (name, value) off the front. Returns the call and the text after it.
fn parse_call<'a>(
    name: &str,
    mut rest: &'a str,
    close: &str,
    parse_argument: impl Fn(&'a str) -> Option<(String, Value, &'a str)>,
) -> Option<(ToolCall, &'a str)> {
    let mut arguments = serde_json::Map::new();
    loop {
        if let Some(after) = after_tag(rest, close) {
            let call = ToolCall {
                name: name.to_string(),
                arguments: serde_json::to_string(&Value::Object(arguments)).ok()?,
            };
            return Some((call, after));
        }
        let (argument, value, after) = parse_argument(rest)?;
        arguments.insert(argument, value);
        rest = after;
    }
}

/// The `arguments` of a call that the answer ended before it was complete. Not JSON, so no client can
/// run the call, and one that reports bad arguments to the model shows it this text.
pub const CUT_ARGUMENTS: &str = "[incomplete tool call: the answer ended before its arguments did]";

/// The calls of one block, up to where it stops parsing.
struct Block<'a> {
    calls: Vec<ToolCall>,
    /// The text after the block, or the text of the call that does not parse.
    rest: std::result::Result<&'a str, &'a str>,
}

/// One call's block: the call and the text after it, or the block as text that does not parse.
fn one_call_block<'a>(
    block: &'a str,
    parse_one: impl Fn(&'a str) -> Option<(ToolCall, &'a str)>,
) -> Block<'a> {
    match parse_one(block) {
        Some((call, after)) => Block {
            calls: vec![call],
            rest: Ok(after),
        },
        None => Block {
            calls: Vec::new(),
            rest: Err(block),
        },
    }
}

/// Parse calls with `parse_one` up to the `close` tag of their block, which an answer that ended after
/// a finished call does not have.
fn parse_calls<'a>(
    mut rest: &'a str,
    close: &str,
    parse_one: impl Fn(&'a str) -> Option<(ToolCall, &'a str)>,
) -> Block<'a> {
    let mut calls = Vec::new();
    loop {
        if let Some(after) = after_tag(rest, close) {
            let rest = Ok(after);
            return Block { calls, rest };
        }
        if !calls.is_empty() && rest.trim().is_empty() {
            let rest = Ok(rest);
            return Block { calls, rest };
        }
        let Some((call, after)) = parse_one(rest) else {
            let rest = Err(rest);
            return Block { calls, rest };
        };
        calls.push(call);
        rest = after;
    }
}

/// The text before the first `open` tag that a call follows, and the text after that tag.
fn split_at_call<'a>(
    text: &'a str,
    open: &str,
    begins: impl Fn(&'a str) -> bool,
) -> Option<(&'a str, &'a str)> {
    let mut from = 0;
    while let Some(at) = text[from..].find(open) {
        let at = from + at;
        let block = &text[at + open.len()..];
        if begins(block) {
            return Some((&text[..at], block));
        }
        from = at + open.len();
    }
    None
}

/// Split `text` into content and the calls of its blocks. An `open` tag counts as the start of a
/// call only when `begins` holds for the text after it; every other `open` is content and the
/// search goes on after it. `parse_block` gets the text after a call's `open` tag. A call that does
/// not parse was cut (by the model or by `max_tokens`): when `cut_name` finds one of `fns` in it, it
/// is a call with [`CUT_ARGUMENTS`], else its block is content. Nothing after it is parsed.
fn parse_blocks<'a>(
    text: &'a str,
    open: &str,
    begins: impl Fn(&'a str) -> bool,
    fns: &[ToolFn],
    parse_block: impl Fn(&'a str) -> Block<'a>,
    cut_name: impl Fn(&'a str) -> Option<&'a str>,
) -> ParsedOutput {
    let mut tool_calls = Vec::new();
    let mut content = String::new();
    let mut rest = text;
    while let Some((before, block)) = split_at_call(rest, open, &begins) {
        push_text(&mut content, before);
        let Block {
            mut calls,
            rest: end,
        } = parse_block(block);
        let cut = match end {
            Ok(after) => {
                tool_calls.append(&mut calls);
                rest = after;
                continue;
            }
            Err(cut) => cut_name(cut).filter(|name| fns.iter().any(|tool| tool.name == *name)),
        };
        rest = &rest[before.len()..];
        if cut.is_some() || !calls.is_empty() {
            rest = "";
        }
        tool_calls.append(&mut calls);
        tool_calls.extend(cut.map(|name| ToolCall {
            name: name.to_string(),
            arguments: CUT_ARGUMENTS.to_string(),
        }));
        break;
    }
    push_text(&mut content, rest);
    ParsedOutput {
        content: (!content.is_empty()).then_some(content),
        tool_calls,
    }
}

/// Parse the tool calls of a tag format out of `text`. A block after `open` starts a call when the
/// text after it begins with `tag`; `parse_one` parses one call of a block, up to `close`;
/// `split_name` finds the name in a block that is cut before it parses. A cut call whose name is
/// one of `fns` becomes a call with [`CUT_ARGUMENTS`]; the rest is content.
fn parse_tag_format<'a>(
    text: &'a str,
    open: &str,
    tag: &str,
    close: &str,
    fns: &[ToolFn],
    parse_one: impl Fn(&'a str) -> Option<(ToolCall, &'a str)>,
    split_name: impl Fn(&str) -> Option<(&str, &str)>,
) -> ParsedOutput {
    let parse_block = |block| parse_calls(block, close, &parse_one);
    let cut_name = |call| Some(split_name(call)?.0);
    let begins = |block| after_tag(block, tag).is_some();
    parse_blocks(text, open, begins, fns, parse_block, cut_name)
}

/// Parse one call after its `<tool_call>` (sequentially: a value may contain any markup the
/// grammar allows, e.g. `</function>`). Returns the call and the text after it.
fn parse_qwen_call<'a>(text: &'a str, fns: &[ToolFn]) -> Option<(ToolCall, &'a str)> {
    let (name, body) = split_qwen_name(text)?;
    let (call, after) = parse_call(name, body, "</function>", |rest| {
        let (argument, rest) = after_tag(rest, "<parameter=")?.split_once('>')?;
        let argument = argument.trim();
        let (raw, after) = split_qwen_value(rest)?;
        let value = typed_value(raw, param_schema(fns, name, argument));
        Some((argument.to_string(), value, after))
    })?;
    Some((call, after_tag(after, CLOSE)?))
}

/// The function's name and the text after its tag.
fn split_qwen_name(text: &str) -> Option<(&str, &str)> {
    let (name, body) = after_tag(text, "<function=")?.split_once('>')?;
    Some((function_name(name.trim())?, body))
}

/// A parameter's raw value and the text after its `</parameter>`. The template writes
/// `\nVALUE\n</parameter>`; a value without the newlines is tolerated.
fn split_qwen_value(text: &str) -> Option<(&str, &str)> {
    let on_own_lines = text
        .strip_prefix('\n')
        .and_then(|value| value.split_once("\n</parameter>"));
    on_own_lines.or_else(|| {
        let (value, after) = text.split_once("</parameter>")?;
        Some((strip_one_nl_back(strip_one_nl_front(value)), after))
    })
}

impl ToolCallParser for Qwen3CoderXml {
    fn matches_template(&self, template: &str) -> bool {
        template.contains("<function=") && template.contains("<parameter=")
    }

    fn trigger(&self) -> &'static str {
        OPEN
    }

    fn grammar(
        &self,
        env: &GrammarEnv,
        tools: &Value,
        only: Option<&str>,
        parallel: bool,
    ) -> Result<String> {
        qwen3_coder_xml(env, &tool_fns(tools)?, only, parallel, false)
    }

    fn parse(&self, text: &str, tools: &Value) -> Result<ParsedOutput> {
        let fns = tool_fns(tools).unwrap_or_default();
        let parse_block = |block| one_call_block(block, |text| parse_qwen_call(text, &fns));
        let cut_name = |call| Some(split_qwen_name(call)?.0);
        let begins = |block| after_tag(block, "<function=").is_some();
        Ok(parse_blocks(
            text,
            OPEN,
            begins,
            &fns,
            parse_block,
            cut_name,
        ))
    }
}

fn push_text(content: &mut String, t: &str) {
    let t = t.trim();
    if t.is_empty() {
        return;
    }
    if !content.is_empty() {
        content.push('\n');
    }
    content.push_str(t);
}

register!(ToolCallRegistry, Qwen3CoderXml);

/// DeepSeek-V4.1 DSML tool calls (the GGUF template's `<｜DSML｜ calls>` block; llama.cpp
/// `common_chat_params_init_deepseek_v3_2`, V4.1 tag names):
/// ```text
/// <｜DSML｜ calls>
/// <｜DSML｜ invoke name="NAME">
/// <｜DSML｜ parameter name="P" string="true">raw text</｜DSML｜ parameter>
/// <｜DSML｜ parameter name="Q" string="false">{"json": 1}</｜DSML｜ parameter>
/// </｜DSML｜ invoke>
/// </｜DSML｜ calls>
/// ```
/// `string="true"` values stay strings, `string="false"` values are JSON (kept as a string when
/// they do not parse). Whitespace between the tags is free, as llama.cpp's PEG `space()`.
#[derive(Debug)]
pub struct DeepseekDsml;

impl Plugin for DeepseekDsml {
    fn id(&self) -> &'static str {
        "deepseek_dsml"
    }
    fn description(&self) -> &'static str {
        "<｜DSML｜ calls><｜DSML｜ invoke name=..><｜DSML｜ parameter name=.. string=..>..</｜DSML｜ calls> (DeepSeek-V4.1)"
    }
}

/// The name of a DSML `invoke` element and the text after its opening tag.
fn split_invoke_name(text: &str) -> Option<(&str, &str)> {
    let (name, body) = after_tag(text, dsml::INVOKE)?.split_once("\">")?;
    Some((function_name(name)?, body))
}

/// One DSML `invoke` element: its call and the text after it.
fn parse_invoke(text: &str) -> Option<(ToolCall, &str)> {
    let (name, body) = split_invoke_name(text)?;
    parse_call(name, body, dsml::INVOKE_END, |rest| {
        let rest = after_tag(rest, dsml::PARAM)?;
        let (argument, attributes) = rest.split_at(rest.find('"')?);
        let (is_string, value) = if let Some(value) = attributes.strip_prefix("\" string=\"true\">")
        {
            (true, value)
        } else if let Some(value) = attributes.strip_prefix("\" string=\"false\">") {
            (false, value)
        } else {
            (true, attributes.strip_prefix("\">")?)
        };
        let (raw, after) = value.split_once(dsml::PARAM_END)?;
        let json = (!is_string).then(|| serde_json::from_str(raw.trim()).ok());
        let value = json.flatten().unwrap_or_else(|| Value::from(raw));
        Some((argument.to_string(), value, after))
    })
}

impl ToolCallParser for DeepseekDsml {
    fn matches_template(&self, template: &str) -> bool {
        template.contains("｜DSML｜ calls>")
    }

    fn trigger(&self) -> &'static str {
        dsml::CALLS
    }

    fn grammar(
        &self,
        env: &GrammarEnv,
        tools: &Value,
        only: Option<&str>,
        parallel: bool,
    ) -> Result<String> {
        deepseek_dsml(env, &tool_fns(tools)?, only, parallel)
    }

    fn parse(&self, text: &str, tools: &Value) -> Result<ParsedOutput> {
        let fns = tool_fns(tools).unwrap_or_default();
        Ok(parse_tag_format(
            text,
            dsml::CALLS,
            dsml::INVOKE,
            dsml::CALLS_END,
            &fns,
            parse_invoke,
            split_invoke_name,
        ))
    }

    fn call_tags(&self) -> (&'static str, &'static str) {
        (dsml::INVOKE, dsml::INVOKE_END)
    }

    fn preserved(&self) -> &'static [&'static str] {
        &["｜DSML｜"]
    }
}

register!(ToolCallRegistry, DeepseekDsml);

/// Hy4 tool calls (the `hy_v4` GGUF template; each tag is one user-defined token):
/// ```text
/// <tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>P</arg_key:opensource>
/// <arg_value:opensource>value</arg_value:opensource>...</tool_call:opensource>...</tool_calls:opensource>
/// ```
/// (one line in the template's own output). Values are typed by the tool's schema like the Qwen3-Coder
/// form: strings stay raw, the rest is JSON (the template writes non-strings with `tojson`).
/// Whitespace between tags is tolerated; a call that does not parse was cut ([`CUT_ARGUMENTS`]).
#[derive(Debug)]
pub struct Hy4Xml;

impl Plugin for Hy4Xml {
    fn id(&self) -> &'static str {
        "hy4_xml"
    }
    fn description(&self) -> &'static str {
        "<tool_calls:opensource><tool_call:opensource>NAME<arg_key:..>K</arg_key:..><arg_value:..>V</arg_value:..></tool_call:..></tool_calls:..> (Hy4)"
    }
}

/// The name of a `<tool_call:opensource>` element, which runs to the first tag, and the text from
/// there.
fn split_tagged_name(text: &str) -> Option<(&str, &str)> {
    let rest = after_tag(text, hy4::CALL)?;
    let (name, body) = rest.split_at(rest.find('<')?);
    Some((function_name(name.trim())?, body))
}

/// One `<tool_call:opensource>` element: its call and the text after it.
fn parse_tagged_call<'a>(text: &'a str, fns: &[ToolFn]) -> Option<(ToolCall, &'a str)> {
    let (name, body) = split_tagged_name(text)?;
    parse_call(name, body, hy4::CALL_END, |rest| {
        let (argument, rest) = after_tag(rest, hy4::KEY)?.split_once(hy4::KEY_END)?;
        let argument = argument.trim();
        let (raw, after) = after_tag(rest, hy4::VAL)?.split_once(hy4::VAL_END)?;
        let value = typed_value(raw, param_schema(fns, name, argument));
        Some((argument.to_string(), value, after))
    })
}

impl ToolCallParser for Hy4Xml {
    fn matches_template(&self, template: &str) -> bool {
        template.contains("<tool_calls{}>") || template.contains(hy4::CALLS)
    }

    fn trigger(&self) -> &'static str {
        hy4::CALLS
    }

    fn grammar(
        &self,
        env: &GrammarEnv,
        tools: &Value,
        only: Option<&str>,
        parallel: bool,
    ) -> Result<String> {
        hy4_xml(env, &tool_fns(tools)?, only, parallel)
    }

    fn parse(&self, text: &str, tools: &Value) -> Result<ParsedOutput> {
        let fns = tool_fns(tools).unwrap_or_default();
        Ok(parse_tag_format(
            text,
            hy4::CALLS,
            hy4::CALL,
            hy4::CALLS_END,
            &fns,
            |call| parse_tagged_call(call, &fns),
            split_tagged_name,
        ))
    }

    fn call_tags(&self) -> (&'static str, &'static str) {
        (hy4::CALL, hy4::CALL_END)
    }

    fn preserved(&self) -> &'static [&'static str] {
        &[
            hy4::CALLS_END,
            hy4::CALL,
            hy4::CALL_END,
            hy4::KEY,
            hy4::KEY_END,
            hy4::VAL,
            hy4::VAL_END,
        ]
    }
}

register!(ToolCallRegistry, Hy4Xml);

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Value {
        json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"},
                           "metric": {"type": "boolean"}, "where": {"type": "object"}},
            "required": ["city"]}}}])
    }

    fn env() -> GrammarEnv {
        GrammarEnv::new(&konyok_decode::testing::ByteTokenizer::default()).unwrap()
    }

    /// Asserts the content and the arguments of two `get_weather` calls; the second one's string
    /// argument looks like a number.
    fn assert_two_calls(parsed: &ParsedOutput, content: &str, first: &Value) {
        assert_eq!(parsed.content.as_deref(), Some(content));
        assert_eq!(parsed.tool_calls.len(), 2);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        for (call, expected) in parsed
            .tool_calls
            .iter()
            .zip([first, &json!({"city": "42"})])
        {
            let arguments: Value = serde_json::from_str(&call.arguments).unwrap();
            assert_eq!(&arguments, expected);
        }
    }

    #[test]
    fn parses_typed_calls() {
        let text = "Let me check.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nVienna\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n<parameter=where>\n{\"lat\": 49.2}\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\n42\n</parameter>\n</function>\n</tool_call>";
        let p = Qwen3CoderXml.parse(text, &tools()).unwrap();
        assert_two_calls(
            &p,
            "Let me check.",
            &json!({"city": "Vienna", "days": 3, "metric": true, "where": {"lat": 49.2}}),
        );
    }

    /// Wherever the answer stops after a call's name, the client gets the finished calls and one that it
    /// cannot run; what the model had written of its arguments is not passed off as a call.
    #[test]
    fn a_cut_call_keeps_its_name_and_no_arguments() {
        let parsers: [&dyn ToolCallParser; 3] = [&Qwen3CoderXml, &DeepseekDsml, &Hy4Xml];
        let texts = [
            (
                "ok <tool_call>\n<function=get_weather>\n<parameter=city>\nVienna\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=get_weather>",
                "\n<parameter=city>\nPrague</tool_response>\n</tool_call>\n</tool_call>",
            ),
            (
                "ok <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Vienna</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_weather\">",
                "\n<｜DSML｜ parameter name=\"city\" string=\"true\">Prague</tool_call>",
            ),
            (
                "ok <tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Vienna</arg_value:opensource></tool_call:opensource><tool_call:opensource>get_weather<",
                "arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Prague</tool_call>",
            ),
        ];
        assert!(serde_json::from_str::<Value>(CUT_ARGUMENTS).is_err());
        for (parser, (start, cut)) in parsers.into_iter().zip(texts) {
            for (end, _) in cut.char_indices().chain([(cut.len(), ' ')]) {
                let text = format!("{start}{}", &cut[..end]);
                let parsed = parser.parse(&text, &tools()).unwrap();
                assert_eq!(parsed.content.as_deref(), Some("ok"), "{text}");
                let arguments: Vec<&str> = parsed
                    .tool_calls
                    .iter()
                    .map(|call| call.arguments.as_str())
                    .collect();
                assert_eq!(
                    arguments,
                    ["{\"city\":\"Vienna\"}", CUT_ARGUMENTS],
                    "{text}"
                );
                assert_eq!(parsed.tool_calls[1].name, "get_weather");
            }
        }
    }

    #[test]
    fn lenient_on_broken_blocks() {
        let p = Qwen3CoderXml
            .parse("hi <tool_call>\n<function=x>\n", &tools())
            .unwrap();
        assert!(p.tool_calls.is_empty());
        assert_eq!(p.content.as_deref(), Some("hi\n<tool_call>\n<function=x>"));
        let p = Qwen3CoderXml.parse("  plain  ", &tools()).unwrap();
        assert_eq!(p.content.as_deref(), Some("plain"));
        let p = Qwen3CoderXml
            .parse("<tool_call>junk</tool_call>", &tools())
            .unwrap();
        assert!(p.tool_calls.is_empty());
        let p = Qwen3CoderXml
            .parse(
                "<tool_call>\n<function=get_weather>\n<parameter=city>\n</parameter>\n</function>\n</tool_call>\n</parameter>\n</function>\n</tool_call>",
                &tools(),
            )
            .unwrap();
        let a: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(a["city"], "</parameter>\n</function>\n</tool_call>");
        assert_eq!(p.content, None);
        let p = Qwen3CoderXml
            .parse("<tool_call>junk</tool_call>", &tools())
            .unwrap();
        assert!(p.tool_calls.is_empty());
        assert_eq!(p.content.as_deref(), Some("<tool_call>junk</tool_call>"));
    }

    #[test]
    fn multiline_string_values_keep_inner_newlines() {
        let p = Qwen3CoderXml
            .parse(
                "<tool_call>\n<function=get_weather>\n<parameter=city>\nline 1\nline 2\n\n</parameter>\n</function>\n</tool_call>",
                &tools(),
            )
            .unwrap();
        let a: Value = serde_json::from_str(&p.tool_calls[0].arguments).unwrap();
        assert_eq!(a["city"], "line 1\nline 2\n");
    }

    #[test]
    fn parses_dsml_calls() {
        let text = "I will check.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Vienna</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"where\" string=\"false\">{\"lat\": 49.2}</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">42</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let p = DeepseekDsml.parse(text, &tools()).unwrap();
        assert_two_calls(
            &p,
            "I will check.",
            &json!({"city": "Vienna", "days": 3, "where": {"lat": 49.2}}),
        );
        let p = DeepseekDsml
            .parse(
                "hi <｜DSML｜ calls>\n<｜DSML｜ invoke name=\"x\">",
                &tools(),
            )
            .unwrap();
        assert!(p.tool_calls.is_empty());
        assert!(p.content.unwrap().starts_with("hi\n<｜DSML｜ calls>"));
        let g = DeepseekDsml.grammar(&env(), &tools(), None, true).unwrap();
        assert!(g.contains("string=\\\"false\\\"") || g.contains("string="));
        assert!(
            parser_for_template("x <｜DSML｜ calls> y").is_some_and(|p| p.id() == "deepseek_dsml")
        );
    }

    const HY4_TEMPLATE: &str = include_str!("../tests/data/hy4-chat-template.jinja");

    #[test]
    fn hy4_template_renders_tool_turns_like_llama_cpp() {
        use konyok_tokenizer::chat::{ChatMessage, ChatOptions, ChatTemplate};
        assert!(parser_for_template(HY4_TEMPLATE).is_some_and(|p| p.id() == "hy4_xml"));
        let t = ChatTemplate::new(HY4_TEMPLATE).unwrap();
        assert!(t.caps().object_arguments);
        let conv: Value =
            serde_json::from_str(include_str!("../tests/data/hy4-tools-conv.json")).unwrap();
        let msgs: Vec<ChatMessage> = conv["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| ChatMessage {
                role: m["role"].as_str().unwrap().into(),
                content: m["content"].as_str().map(String::from),
                tool_calls: m.get("tool_calls").cloned(),
                tool_call_id: m["tool_call_id"].as_str().map(String::from),
                reasoning_content: m["reasoning_content"].as_str().map(String::from),
                name: None,
            })
            .collect();
        let opts = ChatOptions {
            add_generation_prompt: true,
            tools: Some(conv["tools"].clone()),
            ..ChatOptions::default()
        };
        assert_eq!(
            t.render(&msgs, &opts).unwrap(),
            include_str!("../tests/data/hy4-tools-render.txt")
        );
    }

    /// An answer that ends at its limit of calls has no tag that closes the list.
    #[test]
    fn finished_calls_count_without_the_end_of_the_list() {
        let key_value = "<tool_call:opensource>now</tool_call:opensource>".repeat(2);
        let invoke = format!("{}now\">\n{}\n", dsml::INVOKE, dsml::INVOKE_END).repeat(2);
        let parsers: [(&dyn ToolCallParser, String); 2] = [
            (&Hy4Xml, format!("{}{key_value}", hy4::CALLS)),
            (&DeepseekDsml, format!("{}\n{}", dsml::CALLS, invoke.trim())),
        ];
        for (parser, text) in parsers {
            let parsed = parser.parse(&text, &tools()).unwrap();
            let calls: Vec<_> = parsed
                .tool_calls
                .iter()
                .map(|call| (call.name.as_str(), call.arguments.as_str()))
                .collect();
            assert_eq!(calls, [("now", "{}"); 2], "{text}");
        }
    }

    #[test]
    fn parses_hy4_calls() {
        let text = "Checking both.<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Vienna</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource><arg_key:opensource>where</arg_key:opensource><arg_value:opensource>{\"lat\": 49.2}</arg_value:opensource></tool_call:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>42</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let p = Hy4Xml.parse(text, &tools()).unwrap();
        assert_two_calls(
            &p,
            "Checking both.",
            &json!({"city": "Vienna", "days": 3, "where": {"lat": 49.2}}),
        );
        let p = Hy4Xml
            .parse("<tool_calls:opensource>\n<tool_call:opensource>get_weather\n<arg_key:opensource>city</arg_key:opensource>\n<arg_value:opensource>Vienna\nCZ</arg_value:opensource>\n</tool_call:opensource>\n<tool_call:opensource>now</tool_call:opensource>\n</tool_calls:opensource>", &tools())
            .unwrap();
        assert_eq!(p.content, None);
        assert_eq!(p.tool_calls[0].arguments, "{\"city\":\"Vienna\\nCZ\"}");
        assert_eq!(
            (
                p.tool_calls[1].name.as_str(),
                p.tool_calls[1].arguments.as_str()
            ),
            ("now", "{}")
        );
        let p = Hy4Xml
            .parse(
                "hi<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>ci",
                &tools(),
            )
            .unwrap();
        assert_eq!(p.content.as_deref(), Some("hi"));
        assert_eq!(p.tool_calls[0].arguments, CUT_ARGUMENTS);
        let g = Hy4Xml
            .grammar(&env(), &tools(), Some("get_weather"), true)
            .unwrap();
        assert!(g.contains("\"<tool_call:opensource>get_weather\""), "{g}");
        assert!(g.contains("%json"), "{g}");
    }

    /// What a model that wants to write `script` generates under `state`: at each step the longest
    /// allowed token `script` goes on with.
    fn generate(
        tokenizer: &dyn konyok_tokenizer::Tokenizer,
        state: &mut dyn konyok_decode::ConstraintState,
        script: &str,
    ) -> Vec<konyok_tokenizer::TokenId> {
        let mut out = Vec::new();
        let mut rest = script.as_bytes();
        while !rest.is_empty() {
            let mask = state.mask().unwrap();
            let (id, len) = (0..tokenizer.vocab_size() as u32)
                .filter(|&id| mask.as_ref().is_none_or(|mask| mask.is_allowed(id)))
                .map(|id| (id, tokenizer.token_bytes(id).unwrap()))
                .filter(|(_, bytes)| rest.starts_with(bytes))
                .map(|(id, bytes)| (id, bytes.len()))
                .max_by_key(|(_, len)| *len)
                .unwrap_or_else(|| panic!("no token for {:?}", String::from_utf8_lossy(rest)));
            state.advance(id).unwrap();
            out.push(id);
            rest = &rest[len..];
        }
        out
    }

    /// The next prompt has the tokens of the turn before it, so its cached state serves up to the end
    /// of the last call.
    #[test]
    fn a_generated_tool_turn_comes_back_token_for_token() {
        use konyok_decode::testing::ByteTokenizer;
        use konyok_tokenizer::Tokenizer;
        use konyok_tokenizer::chat::{ChatMessage, ChatOptions, ChatTemplate};
        let message = |role: &str, content: &str| ChatMessage {
            role: role.into(),
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
            name: None,
        };
        let tokenizer = ByteTokenizer::default().with_special(&[OPEN, CLOSE]);
        let env = GrammarEnv::new(&tokenizer).unwrap();
        let grammar = Qwen3CoderXml.grammar(&env, &tools(), None, true).unwrap();
        for (template, think_end, between) in [
            (
                include_str!("../tests/data/qwen4-template.jinja"),
                "</think>",
                "",
            ),
            (
                include_str!("../tests/data/qwen38-chat-template.jinja"),
                "\n</think>\n\n",
                "\n",
            ),
        ] {
            let template = ChatTemplate::new(template).unwrap();
            let mut opts = ChatOptions {
                add_generation_prompt: true,
                tools: Some(tools()),
                ..ChatOptions::default()
            };
            let call = |city: &str| {
                format!(
                    "{OPEN}\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n{CLOSE}"
                )
            };
            let calls = format!("{}{between}{}", call("Vienna"), call("a </tool_cal> b"));
            for required in [true, false] {
                let mut messages = vec![message("user", "weather?")];
                let prompt = template.render(&messages, &opts).unwrap();
                let lark = grammar.clone();
                let start = move |env: &GrammarEnv| {
                    let state = env.compile_lark(&lark)?;
                    Ok(Box::new(state) as Box<dyn konyok_decode::ConstraintState>)
                };
                let trigger = (!required).then_some(OPEN);
                let mut state = konyok_decode::Lazy::new(
                    env.clone(),
                    trigger,
                    Some("</think>"),
                    Box::new(start),
                )
                .unwrap();
                let turn = generate(
                    &tokenizer,
                    &mut state,
                    &format!("Look it up.{think_end}{calls}"),
                );
                let count = |tag| {
                    let id = tokenizer.token_to_id(tag).unwrap();
                    turn.iter().filter(|&&token| token == id).count()
                };
                assert_eq!((count(OPEN), count(CLOSE)), (2, 2));
                let text = tokenizer.decode(&turn, false).unwrap();
                let (_, answer) = text.split_once("</think>").unwrap();
                let parsed = Qwen3CoderXml.parse(answer, &tools()).unwrap();
                let calls: Vec<Value> = parsed
                    .tool_calls
                    .iter()
                    .map(|call| {
                        let arguments: Value = serde_json::from_str(&call.arguments).unwrap();
                        json!({"type": "function", "function": {"name": call.name, "arguments": arguments}})
                    })
                    .collect();
                assert_eq!(calls.len(), 2);
                let mut held = tokenizer.encode(&prompt, true).unwrap();
                held.extend(&turn);
                messages.push(ChatMessage {
                    tool_calls: Some(Value::Array(calls)),
                    reasoning_content: Some("Look it up.".into()),
                    ..message("assistant", "")
                });
                messages.push(message("tool", "sunny"));
                opts.add_generation_prompt = false;
                let next = template.render(&messages, &opts).unwrap();
                opts.add_generation_prompt = true;
                let next = tokenizer.encode(&next, true).unwrap();
                let same = held.iter().zip(&next).take_while(|(a, b)| a == b).count();
                let rest = |tokens: &[u32]| tokenizer.decode(&tokens[same..], false).unwrap();
                assert_eq!(rest(&held), "", "the next prompt has {:?}", rest(&next));
            }
        }
    }
}
