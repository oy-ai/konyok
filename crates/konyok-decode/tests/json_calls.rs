// SPDX-License-Identifier: Apache-2.0

//! Acceptance of the JSON tool-call grammar: each test feeds a call through the constraint and
//! checks what it allows.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::testing::ByteTokenizer;
use konyok_decode::tools::{TOOL_CLOSE, TOOL_OPEN, json_calls};
use konyok_decode::{ConstraintState, GrammarEnv, GrammarState};
use konyok_tokenizer::{TokenId, Tokenizer};
use serde_json::Value;

fn env() -> (ByteTokenizer, GrammarEnv) {
    let tokenizer = ByteTokenizer::default();
    let env = GrammarEnv::new(&tokenizer).unwrap();
    (tokenizer, env)
}

fn allowed_text(tokenizer: &ByteTokenizer, state: &mut dyn ConstraintState, text: &str) -> bool {
    for id in tokenizer.encode(text, false).unwrap() {
        let mask = state.mask().unwrap().unwrap();
        if !mask.is_allowed(id) {
            return false;
        }
        state.advance(id).unwrap();
    }
    true
}

/// A tokenizer whose call tags are special tokens, as Qwen4's are.
fn special_env(tags: &[&str]) -> (ByteTokenizer, GrammarEnv) {
    let tokenizer = ByteTokenizer::default().with_special(tags);
    let env = GrammarEnv::new(&tokenizer).unwrap();
    (tokenizer, env)
}

/// Whether the next token of `state` may be the tag `tag`, and whether it may be its first byte.
fn tag_or_text(
    tokenizer: &ByteTokenizer,
    state: &mut dyn ConstraintState,
    tag: &str,
) -> (bool, bool) {
    let mask = state.mask().unwrap().unwrap();
    let id = tokenizer.token_to_id(tag).unwrap();
    let first = TokenId::from(tag.as_bytes()[0]);
    (mask.is_allowed(id), mask.is_allowed(first))
}

/// Feeds `text` and reports whether the whole call is allowed and the grammar accepts it.
fn accepted(tokenizer: &ByteTokenizer, state: &mut GrammarState, text: &str) -> bool {
    if !allowed_text(tokenizer, state, text) {
        return false;
    }
    state.is_accepting() || state.is_done()
}

fn weather_tools() -> Value {
    serde_json::json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"]}}},
        {"type": "function", "function": {"name": "ping"}}
    ])
}

#[test]
fn one_call_and_two_calls() {
    let tools = weather_tools();
    let (tokenizer, env) = env();
    let weather = format!(
        "{TOOL_OPEN}\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Vienna\"}}}}\n{TOOL_CLOSE}"
    );
    let ping = format!("{TOOL_OPEN}\n{{\"name\": \"ping\", \"arguments\": {{}}}}\n{TOOL_CLOSE}");

    let grammar = json_calls(&env, &tools, None, true).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(accepted(&tokenizer, &mut state, &weather), "{grammar}");

    let grammar = json_calls(&env, &tools, None, true).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(
        accepted(&tokenizer, &mut state, &format!("{weather}\n{ping}")),
        "{grammar}"
    );

    let grammar = json_calls(&env, &tools, None, true).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(
        accepted(&tokenizer, &mut state, &format!("{weather}{ping}")),
        "{grammar}"
    );

    let grammar = json_calls(&env, &tools, None, true).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(accepted(&tokenizer, &mut state, &ping), "{grammar}");

    let grammar = json_calls(&env, &tools, None, false).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(allowed_text(&tokenizer, &mut state, &weather), "{grammar}");
    assert!(
        !allowed_text(&tokenizer, &mut state, TOOL_OPEN),
        "{grammar}"
    );
}

#[test]
fn only_valid_calls_are_allowed() {
    let tools = weather_tools();
    let (tokenizer, env) = env();
    let grammar = json_calls(&env, &tools, None, true).unwrap();

    let cases = [
        format!("{TOOL_OPEN}\n{{\"name\": \"nope\", \"arguments\": {{}}}}\n{TOOL_CLOSE}"),
        format!(
            "{TOOL_OPEN}\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Vienna\", \"days\": \"x\"}}}}\n{TOOL_CLOSE}"
        ),
        format!(
            "{TOOL_OPEN}\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Vienna\", \"zzz\": 1}}}}\n{TOOL_CLOSE}"
        ),
        format!(
            "{TOOL_OPEN}\n{{\"name\": \"get_weather\", \"arguments\": {{\"days\": 1}}}}\n{TOOL_CLOSE}"
        ),
        format!("{TOOL_OPEN}\n{{\"name\": \"ping\", \"arguments\": {{\"a\": 1}}}}\n{TOOL_CLOSE}"),
    ];
    for case in cases {
        let mut state = env.compile_lark(&grammar).unwrap();
        assert!(
            !allowed_text(&tokenizer, &mut state, &case),
            "{grammar} {case}"
        );
    }
}

#[test]
fn tool_choice_picks_one_function() {
    let tools = weather_tools();
    let (tokenizer, env) = env();
    let grammar = json_calls(&env, &tools, Some("ping"), true).unwrap();
    let weather = format!(
        "{TOOL_OPEN}\n{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Vienna\"}}}}\n{TOOL_CLOSE}"
    );
    let ping = format!("{TOOL_OPEN}\n{{\"name\": \"ping\", \"arguments\": {{}}}}\n{TOOL_CLOSE}");
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(!allowed_text(&tokenizer, &mut state, &weather), "{grammar}");
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(accepted(&tokenizer, &mut state, &ping), "{grammar}");
    assert!(json_calls(&env, &tools, Some("nope"), true).is_err());
}

#[test]
fn a_value_may_contain_the_closing_tag() {
    let tools = weather_tools();
    let json = format!(
        "{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"a\\n{TOOL_CLOSE}\\n\"}}}}"
    );

    let (tokenizer, env) = env();
    let grammar = json_calls(&env, &tools, None, true).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    assert!(
        accepted(
            &tokenizer,
            &mut state,
            &format!("{TOOL_OPEN}\n{json}\n{TOOL_CLOSE}")
        ),
        "{grammar}"
    );

    let (tokenizer, env) = special_env(&[TOOL_OPEN, TOOL_CLOSE]);
    let grammar = json_calls(&env, &tools, None, true).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    state
        .advance(tokenizer.token_to_id(TOOL_OPEN).unwrap())
        .unwrap();
    for byte in format!("\n{json}\n").as_bytes() {
        state.advance(TokenId::from(*byte)).unwrap();
    }
    state
        .advance(tokenizer.token_to_id(TOOL_CLOSE).unwrap())
        .unwrap();
    assert!(state.is_accepting() || state.is_done(), "{grammar}");
}

#[test]
fn special_tags_are_tokens() {
    let tools = weather_tools();
    let (tokenizer, env) = special_env(&[TOOL_OPEN, TOOL_CLOSE]);
    let grammar = json_calls(&env, &tools, None, true).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    assert_eq!(
        tag_or_text(&tokenizer, &mut state, TOOL_OPEN),
        (true, false),
        "{grammar}"
    );
    state
        .advance(tokenizer.token_to_id(TOOL_OPEN).unwrap())
        .unwrap();
    let body = "\n{\"name\": \"ping\", \"arguments\": {}}\n";
    for byte in body.as_bytes() {
        state.advance(TokenId::from(*byte)).unwrap();
    }
    assert_eq!(
        tag_or_text(&tokenizer, &mut state, TOOL_CLOSE),
        (true, false),
        "{grammar}"
    );
}
