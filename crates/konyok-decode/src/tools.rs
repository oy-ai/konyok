// SPDX-License-Identifier: Apache-2.0

//! Per-request tool-call grammars in bonsai's **Qwen3-Coder XML** form (the GGUF chat template's
//! own instructions):
//! ```text
//! <tool_call>
//! <function=NAME>
//! <parameter=P>
//! value
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//! [`qwen3_coder_xml`] turns OpenAI `tools` into a Lark grammar (llguidance dialect) whose
//! parameter values are typed by each parameter's JSON schema:
//! * `string` (or no type): free text up to the first `\n</parameter>\n` (a lazy `suffix` lexeme);
//!   an `enum` of strings becomes the literal alternatives;
//! * any other type (`integer`, `number`, `boolean`, `object`, `array`, `null`, unions): JSON valid
//!   under that schema (`%json {..}`), as the template prints such arguments with `tojson`.
//!
//! Parameters appear in the order the schema declares them; `required` ones are mandatory, the
//! others optional (each at most once). Function and parameter names are emitted as literals, so
//! the grammar never produces a name that is not in `tools`.
//!
//! The tags are those of the prompt ([`GrammarEnv::tag`]): where the tokenizer has a tag as a special
//! token, a call uses that token and cannot spell the tag out. Names and values are text, so no
//! special token can come from them or end them early.
//!
//! [`json_calls`] writes the JSON form of a call that the Qwen3 / Qwen2.5 / Granite 4 templates use:
//! [`TOOL_OPEN`], a line `{"name": NAME, "arguments": {...}}` whose arguments are JSON under the
//! function's `parameters` schema, [`TOOL_CLOSE`]; with `parallel`, several calls, one per line.

use crate::grammar::{GrammarEnv, Markup, json_schema_with_options, lark_text as lit};
use konyok_core::{Error, Result};
use serde_json::Value;

/// The opening tag of a JSON tool call, as the chat template writes it.
pub const TOOL_OPEN: &str = concat!("<", "tool_call", ">");
/// The closing tag of a JSON tool call, as the chat template writes it.
pub const TOOL_CLOSE: &str = concat!("<", "/tool_call", ">");

/// One function's name and parameter schemas, from an OpenAI tool definition.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolFn {
    pub name: String,
    /// `(name, schema, required)` in declaration order.
    pub params: Vec<(String, Value, bool)>,
}

/// Parse OpenAI `tools` (`[{type: "function", function: {name, parameters}}]`; a bare
/// `{name, parameters}` is accepted too).
pub fn tool_fns(tools: &Value) -> Result<Vec<ToolFn>> {
    let arr = tools
        .as_array()
        .ok_or_else(|| Error::InvalidInput("tools must be an array".into()))?;
    let mut out = Vec::with_capacity(arr.len());
    for t in arr {
        let f = t.get("function").unwrap_or(t);
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::InvalidInput("tool without a function name".into()))?;
        if name.is_empty()
            || name.len() > 128
            || !name
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | ':'))
        {
            return Err(Error::InvalidInput(format!(
                "tool name {name:?}: letters, digits, '_', '-', '.', ':' only"
            )));
        }
        let mut params = Vec::new();
        let p = f.get("parameters");
        let required: Vec<&str> = p
            .and_then(|p| p.get("required"))
            .and_then(Value::as_array)
            .map(|r| r.iter().filter_map(Value::as_str).collect())
            .unwrap_or_default();
        if let Some(props) = p
            .and_then(|p| p.get("properties"))
            .and_then(Value::as_object)
        {
            for (k, v) in props {
                if k.is_empty() || k.contains(['>', '\n', '<']) {
                    return Err(Error::InvalidInput(format!(
                        "tool {name}: parameter name {k:?} cannot appear in the XML form"
                    )));
                }
                params.push((k.clone(), v.clone(), required.contains(&k.as_str())));
            }
        }
        for r in &required {
            if !params.iter().any(|(k, _, _)| k == r) {
                return Err(Error::InvalidInput(format!(
                    "tool {name}: required parameter {r:?} has no schema in properties"
                )));
            }
        }
        out.push(ToolFn {
            name: name.to_string(),
            params,
        });
    }
    Ok(out)
}

/// The JSON `type`s a schema allows (`[]` = unknown / any).
pub fn schema_types(schema: &Value) -> Vec<String> {
    match schema.get("type") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

/// Whether a parameter's value is raw text in the XML form (`string`, or no type at all).
pub fn is_text_param(schema: &Value) -> bool {
    let t = schema_types(schema);
    t.is_empty() && schema.get("enum").is_none() && schema.get("const").is_none() || t == ["string"]
}

/// The functions a grammar may call: all of `fns`, or only the one `tool_choice` names.
fn chosen_tools<'a>(fns: &'a [ToolFn], only: Option<&str>) -> Result<Vec<&'a ToolFn>> {
    let chosen: Vec<&ToolFn> = fns
        .iter()
        .filter(|tool| only.is_none_or(|name| tool.name == name))
        .collect();
    if chosen.is_empty() {
        return Err(Error::InvalidInput(match only {
            Some(name) => format!("tool_choice names {name:?}, which is not in tools"),
            None => "no tools to call".into(),
        }));
    }
    Ok(chosen)
}

/// The rule `rule` that picks one of the function rules `f0`, `f1`, ...
fn push_function_choice(grammar: &mut String, rule: &str, count: usize) {
    let names: Vec<String> = (0..count).map(|index| format!("f{index}")).collect();
    grammar.push_str(&format!("{rule}: {}\n", names.join(" | ")));
}

/// The non-empty `enum` of a schema.
fn literal_values(schema: &Value) -> Option<&Vec<Value>> {
    schema
        .get("enum")
        .and_then(Value::as_array)
        .filter(|values| !values.is_empty())
}

/// How a parameter's value is written between its tags.
enum ValueForm<'a> {
    /// One of the strings of an `enum`.
    Literals(&'a [Value]),
    /// Raw text up to the closing tag.
    Text,
    /// JSON valid under the parameter's schema.
    Json(&'a Value),
}

/// The rule `rule` for one parameter: `open`, the value, `close`. Raw text ends where `close` begins;
/// no text matches a special token, so one in `close` ends it for certain.
fn push_param_rule(
    grammar: &mut String,
    rule: &str,
    open: &Markup,
    close: &Markup,
    value: &ValueForm<'_>,
) -> Result<()> {
    let (open, end) = (open.lark()?, close.lark()?);
    grammar.push_str(&match value {
        ValueForm::Literals(values) => {
            let literals: Vec<String> = values
                .iter()
                .filter_map(Value::as_str)
                .map(lit)
                .collect::<Result<_>>()?;
            format!("{rule}: {open} ({}) {end}\n", literals.join(" | "))
        }
        ValueForm::Text => match close.split_at_special() {
            None => format!("{rule}: {open} {rule}_v\n{rule}_v[suffix={end}]: /(?s:.*)/\n"),
            Some((before, rest)) => {
                let (terminal, before) = (format!("{}_V", rule.to_uppercase()), lit(before)?);
                format!(
                    "{rule}: {open} {terminal} {}\n{terminal}: /(?s:.*)/ {before}\n",
                    rest.lark()?
                )
            }
        },
        ValueForm::Json(schema) => {
            let schema = serde_json::to_string(&json_schema_with_options(schema)?)
                .map_err(|e| Error::Internal(e.to_string()))?;
            format!("{rule}: {open} %json {schema} {end}\n")
        }
    });
    Ok(())
}

/// The Lark grammar for tool calls. `only` restricts to one function (`tool_choice` naming it);
/// `parallel` allows several calls; `leading_ws` lets whitespace precede the first call (the
/// constraint starts right after a thinking block). Rule `start` begins at `<tool_call>`. Templates
/// differ in the line break between two calls, so the model decides on it. A line break after a call
/// does not commit it to another one: the answer may end there.
pub fn qwen3_coder_xml(
    env: &GrammarEnv,
    fns: &[ToolFn],
    only: Option<&str>,
    parallel: bool,
    leading_ws: bool,
) -> Result<String> {
    let chosen = chosen_tools(fns, only)?;
    let mut g = String::new();
    if leading_ws {
        g.push_str("start: calls | /[ \\t\\r\\n]+/ calls\n");
    } else {
        g.push_str("start: calls\n");
    }
    if parallel {
        g.push_str("calls: call (\"\\n\"? call)* \"\\n\"?\n");
    } else {
        g.push_str("calls: call\n");
    }
    let (call, call_end) = (env.tag("<tool_call>\n"), env.tag("</tool_call>"));
    g.push_str(&format!("call: {} fn {}\n", call.lark()?, call_end.lark()?));
    let (function, function_end) = (env.tag("<function="), env.tag("</function>\n"));
    let (param, close) = (env.tag("<parameter="), env.tag("\n</parameter>\n"));
    let after_name = env.tag(">\n");
    push_function_choice(&mut g, "fn", chosen.len());
    for (i, f) in chosen.iter().enumerate() {
        let open = function.clone().text(&f.name).then(&after_name);
        let mut body = vec![open.lark()?];
        for (j, (pname, schema, required)) in f.params.iter().enumerate() {
            let r = format!("f{i}_p{j}");
            body.push(if *required {
                r.clone()
            } else {
                format!("{r}?")
            });
            let open = param.clone().text(pname).then(&after_name);
            let strings =
                literal_values(schema).filter(|values| values.iter().all(Value::is_string));
            let value = match strings {
                Some(values) => ValueForm::Literals(values),
                None if is_text_param(schema) => ValueForm::Text,
                None => ValueForm::Json(schema),
            };
            push_param_rule(&mut g, &r, &open, &close, &value)?;
        }
        body.push(function_end.lark()?);
        g.push_str(&format!("f{i}: {}\n", body.join(" ")));
    }
    Ok(g)
}

/// The markup of a tool-call format whose calls sit in one outer block and whose optional
/// parameters come in any order after the required ones.
struct BlockMarkup {
    /// The tags around all calls.
    calls: (&'static str, &'static str),
    /// The text before a call's function name, after the name, and at the end of the call.
    call: (&'static str, &'static str, &'static str),
    /// The Lark literal (and a space) between two tags; empty when nothing separates them.
    separator: &'static str,
    /// The markup that opens the named parameter; the flag says that its value is a string.
    open_param: fn(&GrammarEnv, &str, bool) -> Markup,
    close_param: &'static str,
}

/// The Lark grammar for calls of `fns` in `markup` (rule `start` begins at the outer block).
fn block_grammar(
    env: &GrammarEnv,
    fns: &[ToolFn],
    only: Option<&str>,
    parallel: bool,
    markup: &BlockMarkup,
) -> Result<String> {
    let chosen = chosen_tools(fns, only)?;
    let separator = markup.separator;
    let (before_name, after_name, call_end) = markup.call;
    let mut grammar = format!(
        "start: {} {separator}calls {separator}{}\n",
        env.tag(markup.calls.0).lark()?,
        env.tag(markup.calls.1).lark()?
    );
    let calls = match (parallel, separator) {
        (false, _) => "inv".to_string(),
        (true, "") => "inv+".to_string(),
        (true, _) => format!("inv ({separator}inv)*"),
    };
    grammar.push_str(&format!("calls: {calls}\n"));
    push_function_choice(&mut grammar, "inv", chosen.len());
    let close = env.tag(markup.close_param);
    let (before_name, after_name) = (env.tag(before_name), env.tag(after_name));
    let call_end = env.tag(call_end).lark()?;
    for (index, function) in chosen.iter().enumerate() {
        let open = before_name.clone().text(&function.name).then(&after_name);
        let mut body = vec![open.lark()?];
        let mut optional = Vec::new();
        for (position, (name, schema, required)) in function.params.iter().enumerate() {
            let rule = format!("f{index}_p{position}");
            let is_string = dsml_is_string(schema);
            let open = (markup.open_param)(env, name, is_string);
            let value = match literal_values(schema) {
                _ if !is_string => ValueForm::Json(schema),
                Some(values) => ValueForm::Literals(values),
                None => ValueForm::Text,
            };
            push_param_rule(&mut grammar, &rule, &open, &close, &value)?;
            if *required {
                body.push(format!("{separator}{rule}"));
            } else {
                optional.push(rule);
            }
        }
        if !optional.is_empty() {
            grammar.push_str(&format!("f{index}_opt: {}\n", optional.join(" | ")));
            body.push(if separator.is_empty() {
                format!("f{index}_opt*")
            } else {
                format!("({separator}f{index}_opt)*")
            });
        }
        body.push(format!("{separator}{call_end}"));
        grammar.push_str(&format!("f{index}: {}\n", body.join(" ")));
    }
    Ok(grammar)
}

/// DeepSeek-V4.1's DSML markup (`<｜DSML｜ calls>`; the GGUF chat template's tool instructions and
/// llama.cpp `common_chat_params_init_deepseek_v3_2` with `is_v41`).
pub mod dsml {
    pub const CALLS: &str = "<｜DSML｜ calls>";
    pub const CALLS_END: &str = "</｜DSML｜ calls>";
    pub const INVOKE: &str = "<｜DSML｜ invoke name=\"";
    pub const INVOKE_END: &str = "</｜DSML｜ invoke>";
    pub const PARAM: &str = "<｜DSML｜ parameter name=\"";
    pub const PARAM_END: &str = "</｜DSML｜ parameter>";
}

/// Hy4's tool-call markup (`hy_v4` GGUF template; every tag is one user-defined token).
pub mod hy4 {
    pub const CALLS: &str = "<tool_calls:opensource>";
    pub const CALLS_END: &str = "</tool_calls:opensource>";
    pub const CALL: &str = "<tool_call:opensource>";
    pub const CALL_END: &str = "</tool_call:opensource>";
    pub const KEY: &str = "<arg_key:opensource>";
    pub const KEY_END: &str = "</arg_key:opensource>";
    pub const VAL: &str = "<arg_value:opensource>";
    pub const VAL_END: &str = "</arg_value:opensource>";
}

/// DSML as `block_grammar` writes it: one line per tag.
const INVOKE_MARKUP: BlockMarkup = BlockMarkup {
    calls: (dsml::CALLS, dsml::CALLS_END),
    call: (dsml::INVOKE, "\">", dsml::INVOKE_END),
    separator: "\"\\n\" ",
    open_param: |env, name, is_string| {
        let after_name = format!("\" string=\"{is_string}\">");
        env.tag(dsml::PARAM).text(name).text(&after_name)
    },
    close_param: dsml::PARAM_END,
};

/// Hy4's markup as `block_grammar` writes it: nothing between the tags.
const KEY_VALUE_MARKUP: BlockMarkup = BlockMarkup {
    calls: (hy4::CALLS, hy4::CALLS_END),
    call: (hy4::CALL, "", hy4::CALL_END),
    separator: "",
    open_param: |env, name, _| {
        let key = env.tag(hy4::KEY).text(name);
        key.then(&env.tag(hy4::KEY_END)).then(&env.tag(hy4::VAL))
    },
    close_param: hy4::VAL_END,
};

/// Whether a parameter is written raw with `string="true"` (llama.cpp: the schema may be a
/// string — `string`, no type, or a string enum / const).
pub fn dsml_is_string(schema: &Value) -> bool {
    let t = schema_types(schema);
    if t.iter().any(|x| x == "string") {
        return true;
    }
    if let Some(Value::Array(v)) = schema.get("enum") {
        return !v.is_empty() && v.iter().all(Value::is_string);
    }
    if let Some(c) = schema.get("const") {
        return c.is_string();
    }
    t.is_empty()
}

/// The Lark grammar for DSML tool calls (rule `start` begins at `<｜DSML｜ calls>`), with the
/// template's layout: one line per invoke / parameter. Required parameters come first in schema
/// order, then the optional ones in any order (llama.cpp's PEG). String parameters are raw text up
/// to `</｜DSML｜ parameter>` (or their enum literals), the others JSON under their schema.
pub fn deepseek_dsml(
    env: &GrammarEnv,
    fns: &[ToolFn],
    only: Option<&str>,
    parallel: bool,
) -> Result<String> {
    block_grammar(env, fns, only, parallel, &INVOKE_MARKUP)
}

/// The Lark grammar for Hy4 tool calls, as its template writes them (no whitespace between tags):
/// `<tool_calls:opensource>` (`<tool_call:opensource>NAME` (`<arg_key:opensource>K</arg_key:opensource>`
/// `<arg_value:opensource>V</arg_value:opensource>`)* `</tool_call:opensource>`)+ `</tool_calls:opensource>`.
/// String parameters are raw text, the others JSON (the template's `tojson`). Required
/// parameters first in schema order, then any optional ones.
pub fn hy4_xml(
    env: &GrammarEnv,
    fns: &[ToolFn],
    only: Option<&str>,
    parallel: bool,
) -> Result<String> {
    block_grammar(env, fns, only, parallel, &KEY_VALUE_MARKUP)
}

/// The `arguments` schema of one tool: its `parameters`, or an empty object. `type` is set to
/// `object` when missing, and `additionalProperties: false` is added unless the schema already
/// narrows itself with one of the JSON Schema composition keywords, so a function without
/// parameters can only be called with `{}`.
fn arguments_schema(tool: &Value) -> Value {
    let function = tool.get("function").unwrap_or(tool);
    let mut schema = function
        .get("parameters")
        .filter(|parameters| parameters.is_object())
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    if let Some(object) = schema.as_object_mut() {
        if !object.contains_key("type") {
            object.insert("type".into(), serde_json::json!("object"));
        }
        let narrowed = [
            "additionalProperties",
            "patternProperties",
            "$ref",
            "allOf",
            "anyOf",
            "oneOf",
        ]
        .iter()
        .any(|key| object.contains_key(*key));
        if !narrowed {
            object.insert("additionalProperties".into(), serde_json::json!(false));
        }
    }
    schema
}

/// The Lark grammar for JSON tool calls, as the Qwen3 / Qwen2.5 / Granite 4 templates write them:
/// [`TOOL_OPEN`], a line `{"name": NAME, "arguments": {...}}` whose arguments are JSON under the
/// function's `parameters` schema, [`TOOL_CLOSE`]. `only` restricts to one function (`tool_choice`
/// naming it); `parallel` allows several calls, each on its own line. Rule `start` begins at
/// [`TOOL_OPEN`].
pub fn json_calls(
    env: &GrammarEnv,
    tools: &Value,
    only: Option<&str>,
    parallel: bool,
) -> Result<String> {
    let fns = tool_fns(tools)?;
    let chosen = chosen_tools(&fns, only)?;
    let mut grammar = String::new();
    grammar.push_str("start: calls\n");
    if parallel {
        grammar.push_str("calls: call (\"\\n\"? call)* \"\\n\"?\n");
    } else {
        grammar.push_str("calls: call\n");
    }
    let open = env.tag(&format!("{TOOL_OPEN}\n")).lark()?;
    let close = env.tag(&format!("\n{TOOL_CLOSE}")).lark()?;
    grammar.push_str(&format!("call: {open} fn {close}\n"));
    push_function_choice(&mut grammar, "fn", chosen.len());
    let entries = tools
        .as_array()
        .ok_or_else(|| Error::InvalidInput("tools must be an array".into()))?;
    let mut index = 0usize;
    for tool in entries {
        let function = tool.get("function").unwrap_or(tool);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default();
        if only.is_some_and(|wanted| wanted != name) {
            continue;
        }
        let schema = json_schema_with_options(&arguments_schema(tool))?;
        let schema = serde_json::to_string(&schema).map_err(|e| Error::Internal(e.to_string()))?;
        let prefix = lit(&format!("{{\"name\": \"{name}\", \"arguments\": "))?;
        grammar.push_str(&format!("f{index}: {prefix} %json {schema} \"}}\"\n"));
        index += 1;
    }
    Ok(grammar)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather() -> Value {
        json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]},
                "days": {"type": "integer", "minimum": 1, "maximum": 7}
            },
            "required": ["city"]}}}])
    }

    #[test]
    fn parses_tools() {
        let f = tool_fns(&weather()).unwrap();
        assert_eq!(f[0].name, "get_weather");
        let names: Vec<_> = f[0].params.iter().map(|p| (p.0.as_str(), p.2)).collect();
        assert_eq!(names, [("city", true), ("unit", false), ("days", false)]);
        assert!(tool_fns(&json!([{"function": {"name": "a b"}}])).is_err());
        assert!(
            tool_fns(&json!([{"function": {"name": "a", "parameters": {"required": ["x"]}}}]))
                .is_err()
        );
    }

    #[test]
    fn grammar_shape() {
        let env = GrammarEnv::new(&crate::testing::ByteTokenizer::default()).unwrap();
        let f = tool_fns(&weather()).unwrap();
        let g = qwen3_coder_xml(&env, &f, None, true, false).unwrap();
        assert!(g.contains("f0_p0: \"<parameter=city>\\n\" f0_p0_v"), "{g}");
        assert!(g.contains("(\"c\" | \"f\")"), "{g}");
        assert!(g.contains("%json"), "{g}");
        assert!(g.contains("f0: \"<function=get_weather>\\n\" f0_p0 f0_p1? f0_p2?"));
        assert!(qwen3_coder_xml(&env, &f, Some("nope"), true, false).is_err());
    }
}
