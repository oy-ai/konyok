// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! The `json_calls` parser: the JSON `tool_call` form the Qwen3 / Qwen4 templates write.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::GrammarEnv;
use konyok_decode::testing::ByteTokenizer;
use konyok_decode::tools::{TOOL_CLOSE, TOOL_OPEN};
use konyok_server::generate::{
    ConstraintSpec, Delta, TextPipeline, ThinkTags, ToolMode, build_constraint,
};
use konyok_server::toolcall::{CUT_ARGUMENTS, JsonCalls, ToolCallParser, parser_for_template};
use konyok_tokenizer::TokenId;
use serde_json::{Value, json};

fn weather_tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"]}}},
        {"type": "function", "function": {"name": "ping"}}
    ])
}

/// The template text between quotes, where `\n` and `\"` are still two characters.
fn json_template() -> String {
    format!(
        r#"{{{{- "return a json object:\n{TOOL_OPEN}\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n{TOOL_CLOSE}" }}}}"#
    )
}

fn call_line(body: &str) -> String {
    format!("{TOOL_OPEN}\n{body}\n{TOOL_CLOSE}")
}

fn weather_call(city: &str) -> String {
    call_line(&format!(
        "{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"{city}\"}}}}"
    ))
}

fn ping_call() -> String {
    call_line("{\"name\": \"ping\"}")
}

fn mode(tools: Value) -> ToolMode {
    ToolMode {
        tools,
        parser: &JsonCalls,
        parse: true,
    }
}

#[test]
fn the_template_decides() {
    let parser = parser_for_template(&json_template()).unwrap();
    assert_eq!(parser.id(), "json_calls");

    let found = parser_for_template(include_str!("data/hy4-chat-template.jinja")).map(|p| p.id());
    assert_eq!(found, Some("hy4_xml"));
    let coder_templates = [
        include_str!("data/bonsai-chat-template.jinja"),
        include_str!("data/qwen38-chat-template.jinja"),
        include_str!("data/qwen4-chat-template-ggmlorg.jinja"),
        include_str!("data/qwen4-chat-template.jinja"),
        include_str!("data/qwen4-template.jinja"),
    ];
    for template in coder_templates {
        assert_eq!(
            parser_for_template(template).map(|p| p.id()),
            Some("qwen3_coder_xml")
        );
    }

    assert!(parser_for_template("You are a helpful assistant.").is_none());
}

#[test]
fn one_call_and_two_calls() {
    let tools = weather_tools();
    let weather = weather_call("Vienna");
    let ping = ping_call();
    let text = format!("Let me check.\n\n{}\n\n{}", weather, ping);
    let parsed = JsonCalls.parse(&text, &tools).unwrap();
    assert_eq!(parsed.content.as_deref(), Some("Let me check."));
    assert_eq!(parsed.tool_calls.len(), 2);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    let arguments: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(arguments, json!({"city": "Vienna"}));
    assert_eq!(parsed.tool_calls[1].name, "ping");
    let arguments: Value = serde_json::from_str(&parsed.tool_calls[1].arguments).unwrap();
    assert_eq!(arguments, json!({}));

    let swapped = call_line("{\"arguments\": {\"city\": \"Prague\"}, \"name\": \"get_weather\"}");
    let parsed = JsonCalls.parse(&swapped, &tools).unwrap();
    assert_eq!(parsed.tool_calls.len(), 1);
    let arguments: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(arguments, json!({"city": "Prague"}));
}

#[test]
fn a_value_may_contain_the_closing_tag() {
    let tools = weather_tools();
    let city = format!("near {TOOL_CLOSE} square");
    let text = format!("{}\n\n{}", weather_call(&city), ping_call());
    let parsed = JsonCalls.parse(&text, &tools).unwrap();
    assert_eq!(parsed.tool_calls.len(), 2);
    let arguments: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(arguments["city"], json!(city));
    assert_eq!(parsed.tool_calls[1].name, "ping");
}

#[test]
fn broken_json_is_handled_like_the_other_formats() {
    let tools = weather_tools();
    let junk = call_line("junk");
    let parsed = JsonCalls.parse(&junk, &tools).unwrap();
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content.as_deref(), Some(junk.as_str()));

    let cut = |text: String| {
        let parsed = JsonCalls.parse(&text, &tools).unwrap();
        assert_eq!(parsed.tool_calls.len(), 1, "{text}");
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments, CUT_ARGUMENTS);
        parsed
    };
    let broken = call_line("{\"name\": \"get_weather\", \"arguments\": {\"city\": }}");
    assert_eq!(cut(broken).content, None);
    let string_arguments = call_line("{\"name\": \"get_weather\", \"arguments\": \"Vienna\"}");
    assert_eq!(cut(string_arguments).content, None);

    let unknown = call_line("{\"name\": \"nope\", \"arguments\": }");
    let parsed = JsonCalls.parse(&unknown, &tools).unwrap();
    assert!(parsed.tool_calls.is_empty());
    assert_eq!(parsed.content.as_deref(), Some(unknown.as_str()));
}

#[test]
fn a_cut_call_keeps_its_name_and_no_arguments() {
    let tools = weather_tools();
    let head = format!("ok {}\n", weather_call("Vienna"));
    let second = call_line("{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Prague\"}}");
    let name_quote = second.find("get_weather").unwrap() + "get_weather".len() + 1;
    for end in name_quote..second.len() {
        let text = format!("{head}{}", &second[..end]);
        let parsed = JsonCalls.parse(&text, &tools).unwrap();
        assert_eq!(parsed.content.as_deref(), Some("ok"), "{text}");
        assert_eq!(
            parsed.tool_calls[0].arguments, "{\"city\":\"Vienna\"}",
            "{text}"
        );
        assert_eq!(parsed.tool_calls[1].arguments, CUT_ARGUMENTS, "{text}");
        assert_eq!(parsed.tool_calls[1].name, "get_weather");
    }
}

#[test]
fn streamed_text_gives_the_same_calls() {
    let tools = weather_tools();
    let weather = weather_call("Vienna");
    let ping = ping_call();
    let answer = format!("Let me check.\n\n{}\n\n{}", weather, ping);

    let check = |pipeline: &TextPipeline, deltas: &[Delta], at: &str| {
        let parsed = pipeline.parsed(Some(&mode(tools.clone()))).unwrap();
        assert_eq!(parsed.content.as_deref(), Some("Let me check."), "{at}");
        assert_eq!(parsed.tool_calls.len(), 2, "{at}");
        assert!(
            !deltas
                .iter()
                .any(|delta| matches!(delta, Delta::Content(text) if text.contains('<'))),
            "{at} {deltas:?}"
        );
    };

    let mut pipeline = TextPipeline::new(vec![], false, Some(TOOL_OPEN), false);
    let mut deltas = Vec::new();
    for letter in answer.chars() {
        deltas.append(&mut pipeline.push(&letter.to_string()));
    }
    deltas.append(&mut pipeline.finish());
    check(&pipeline, &deltas, "letters");

    for cut in 0..=answer.len() {
        let mut pipeline = TextPipeline::new(vec![], false, Some(TOOL_OPEN), false);
        let mut deltas = Vec::new();
        deltas.append(&mut pipeline.push(&answer[..cut]));
        deltas.append(&mut pipeline.push(&answer[cut..]));
        deltas.append(&mut pipeline.finish());
        check(&pipeline, &deltas, &cut.to_string());
    }
}

#[test]
fn a_call_after_a_thinking_block() {
    let tools = weather_tools();
    let think = ThinkTags::default();
    let answer = format!("{}\nplan\n{}\n\n{}", think.open, think.close, ping_call());
    let mut pipeline = TextPipeline::new(vec![], false, Some(TOOL_OPEN), false);
    let mut deltas = Vec::new();
    for letter in answer.chars() {
        deltas.append(&mut pipeline.push(&letter.to_string()));
    }
    deltas.append(&mut pipeline.finish());
    let parsed = pipeline.parsed(Some(&mode(tools))).unwrap();
    assert_eq!(pipeline.reasoning, "plan");
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "ping");
}

#[test]
fn required_and_auto() {
    let tools = weather_tools();
    let env = GrammarEnv::new(&ByteTokenizer::default()).unwrap();
    let grammar = JsonCalls.grammar(&env, &tools, None, false).unwrap();

    let think = ThinkTags::default();
    let build = |required: bool| {
        let spec = ConstraintSpec::Tools {
            grammar: grammar.clone(),
            required,
        };
        build_constraint(&spec, &env, false, JsonCalls.trigger(), think).unwrap()
    };
    let mut state = build(true);
    let mask = state.mask().unwrap().unwrap();
    assert!(mask.is_allowed(TokenId::from(TOOL_OPEN.as_bytes()[0])));
    assert!(!mask.is_allowed(TokenId::from(b'H')), "a call is required");

    let mut state = build(false);
    assert!(
        state.mask().unwrap().is_none(),
        "auto: free text until the trigger"
    );
    for byte in "Hello ".bytes() {
        state.advance(TokenId::from(byte)).unwrap();
    }
    assert!(!state.is_active());
    let prefix = format!("{TOOL_OPEN}\n{{\"name\": \"");
    for byte in prefix.bytes() {
        state.advance(TokenId::from(byte)).unwrap();
    }
    assert!(state.is_active());
    let mask = state.mask().unwrap().unwrap();
    assert!(
        mask.is_allowed(TokenId::from(b'g')),
        "get_weather is allowed"
    );
    assert!(
        !mask.is_allowed(TokenId::from(b'n')),
        "a call of an unknown function is not allowed"
    );
}
