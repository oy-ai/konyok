// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! A tool-call tag named in the answer's text is content, not a call: the parser looks past it
//! for an opening tag that a call follows.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::tools::{dsml, hy4};
use konyok_server::toolcall::{CUT_ARGUMENTS, ParsedOutput, ToolCallParser, ToolCallRegistry};
use serde_json::{Value, json};

fn tools() -> Value {
    json!([{
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }])
}

fn parsers() -> [&'static dyn ToolCallParser; 3] {
    [
        ToolCallRegistry::require("qwen3_coder_xml").unwrap(),
        ToolCallRegistry::require("deepseek_dsml").unwrap(),
        ToolCallRegistry::require("hy4_xml").unwrap(),
    ]
}

fn one_call(parser: &dyn ToolCallParser, city: &str) -> String {
    let (open, close) = parser.call_tags();
    match parser.id() {
        "qwen3_coder_xml" => format!(
            "{open}\n<function=get_weather>\n<parameter=city>\n{city}\n</parameter>\n</function>\n{close}"
        ),
        "deepseek_dsml" => format!(
            "{}\n{}get_weather\">\n{}city\" string=\"true\">{city}{}\n{}\n{}",
            dsml::CALLS,
            dsml::INVOKE,
            dsml::PARAM,
            dsml::PARAM_END,
            dsml::INVOKE_END,
            dsml::CALLS_END
        ),
        "hy4_xml" => format!(
            "{}{}get_weather{}city{}{}{city}{}{}{}",
            hy4::CALLS,
            hy4::CALL,
            hy4::KEY,
            hy4::KEY_END,
            hy4::VAL,
            hy4::VAL_END,
            hy4::CALL_END,
            hy4::CALLS_END
        ),
        _ => unreachable!("the registry serves only the three ids"),
    }
}

fn two_calls(parser: &dyn ToolCallParser) -> String {
    let (open, close) = parser.call_tags();
    match parser.id() {
        "qwen3_coder_xml" => format!(
            "{open}\n<function=get_weather>\n<parameter=city>\nVienna\n</parameter>\n</function>\n{close}\n{open}\n<function=get_weather>\n<parameter=city>\nPrague\n</parameter>\n</function>\n{close}"
        ),
        "deepseek_dsml" => format!(
            "{}\n{}get_weather\">\n{}city\" string=\"true\">Vienna{}\n{}\n{}get_weather\">\n{}city\" string=\"true\">Prague{}\n{}\n{}",
            dsml::CALLS,
            dsml::INVOKE,
            dsml::PARAM,
            dsml::PARAM_END,
            dsml::INVOKE_END,
            dsml::INVOKE,
            dsml::PARAM,
            dsml::PARAM_END,
            dsml::INVOKE_END,
            dsml::CALLS_END
        ),
        "hy4_xml" => format!(
            "{}{}get_weather{}city{}{}Vienna{}{}{}get_weather{}city{}{}Prague{}{}{}",
            hy4::CALLS,
            hy4::CALL,
            hy4::KEY,
            hy4::KEY_END,
            hy4::VAL,
            hy4::VAL_END,
            hy4::CALL_END,
            hy4::CALL,
            hy4::KEY,
            hy4::KEY_END,
            hy4::VAL,
            hy4::VAL_END,
            hy4::CALL_END,
            hy4::CALLS_END
        ),
        _ => unreachable!("the registry serves only the three ids"),
    }
}

fn broken_call(parser: &dyn ToolCallParser) -> String {
    let (open, _) = parser.call_tags();
    match parser.id() {
        "qwen3_coder_xml" => format!("{open}\n<function=get_weather>"),
        "deepseek_dsml" => format!("{}\n{}get_weather\">", dsml::CALLS, dsml::INVOKE),
        "hy4_xml" => format!("{}{}get_weather<", hy4::CALLS, hy4::CALL),
        _ => unreachable!("the registry serves only the three ids"),
    }
}

fn assert_content_and_one_call(parsed: &ParsedOutput, content: &str, city: &str) {
    assert_eq!(parsed.content.as_deref(), Some(content));
    assert_eq!(parsed.tool_calls.len(), 1);
    assert_eq!(parsed.tool_calls[0].name, "get_weather");
    let arguments: Value = serde_json::from_str(&parsed.tool_calls[0].arguments).unwrap();
    assert_eq!(arguments, json!({"city": city}));
}

fn assert_content_and_two_calls(parsed: &ParsedOutput, content: &str, cities: [&str; 2]) {
    assert_eq!(parsed.content.as_deref(), Some(content));
    assert_eq!(parsed.tool_calls.len(), 2);
    for (call, city) in parsed.tool_calls.iter().zip(cities) {
        assert_eq!(call.name, "get_weather");
        let arguments: Value = serde_json::from_str(&call.arguments).unwrap();
        assert_eq!(arguments, json!({"city": city}));
    }
}

#[test]
fn a_mention_and_one_call() {
    for parser in parsers() {
        let trigger = parser.trigger();
        let sentence = format!("The model writes {trigger} to call a tool.");
        let text = format!("{sentence}\n{}", one_call(parser, "Vienna"));
        let parsed = parser.parse(&text, &tools()).unwrap();
        assert_content_and_one_call(&parsed, &sentence, "Vienna");
    }
}

#[test]
fn mentions_and_two_calls() {
    for parser in parsers() {
        let trigger = parser.trigger();
        let sentence = format!("Some words about {trigger} and {trigger}.");
        let text = format!("{sentence}\n{}", two_calls(parser));
        let parsed = parser.parse(&text, &tools()).unwrap();
        assert_content_and_two_calls(&parsed, &sentence, ["Vienna", "Prague"]);
    }
}

#[test]
fn a_mention_without_a_call() {
    for parser in parsers() {
        let trigger = parser.trigger();
        let text = format!("Words about {trigger} and {trigger}, but no call at all.");
        let parsed = parser.parse(&text, &tools()).unwrap();
        assert!(parsed.tool_calls.is_empty());
        assert_eq!(parsed.content.as_deref(), Some(text.as_str()));
    }
}

#[test]
fn a_broken_call_after_a_mention() {
    for parser in parsers() {
        let trigger = parser.trigger();
        let sentence = format!("The model writes {trigger} to call a tool.");
        let text = format!("{sentence}\n{}", broken_call(parser));
        let parsed = parser.parse(&text, &tools()).unwrap();
        assert_eq!(parsed.content.as_deref(), Some(sentence.as_str()));
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "get_weather");
        assert_eq!(parsed.tool_calls[0].arguments, CUT_ARGUMENTS);
    }
}
