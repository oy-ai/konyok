// SPDX-License-Identifier: Apache-2.0

//! The translation between the Anthropic Messages API and the chat completions of
//! `/v1/chat/completions`: a Messages request becomes a chat request (system and user blocks, a
//! tool round, tools, choices and thinking) and a chat reply becomes a Messages reply.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_server::messages::{chat_request, message_reply};
use serde_json::{Value, json};

/// A system array, a user text plus a base64 image, `stop_sequences` and `top_k` all reach the
/// chat request unchanged.
#[test]
fn system_blocks_and_images_become_chat_messages() {
    let request = json!({
        "model": "test-model",
        "max_tokens": 256,
        "temperature": 0.7,
        "top_k": 40,
        "stop_sequences": ["</end>"],
        "system": [{"type": "text", "text": "You are a helpful assistant."}],
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this picture?"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAECAw=="}}
            ]
        }]
    });
    let expected = json!({
        "model": "test-model",
        "max_tokens": 256,
        "temperature": 0.7,
        "top_k": 40,
        "stop": ["</end>"],
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this picture?"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAECAw=="}}
                ]
            }
        ]
    });
    assert_eq!(
        chat_request(&request).expect("a valid request translates"),
        expected
    );
}

/// A tool round keeps its order: the assistant message (thinking, text and a call) first, then
/// the `tool` message of the `tool_result`, then the user text; the call arguments parse back to
/// the tool input.
#[test]
fn a_tool_round_becomes_chat_messages() {
    let request = json!({
        "model": "test-model",
        "max_tokens": 256,
        "messages": [
            {"role": "user", "content": "What is the weather in Vienna?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "The user wants the weather in Vienna."},
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "toolu_01", "name": "get_weather", "input": {"city": "Vienna"}}
                ]
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_01", "content": [{"type": "text", "text": "Sunny, 20 degrees."}]},
                    {"type": "text", "text": "Thanks!"}
                ]
            }
        ]
    });
    let expected = json!({
        "model": "test-model",
        "max_tokens": 256,
        "messages": [
            {"role": "user", "content": "What is the weather in Vienna?"},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "Let me check."}],
                "reasoning_content": "The user wants the weather in Vienna.",
                "tool_calls": [{
                    "id": "toolu_01",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Vienna\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "toolu_01", "content": "Sunny, 20 degrees."},
            {"role": "user", "content": [{"type": "text", "text": "Thanks!"}]}
        ]
    });
    let translated = chat_request(&request).expect("a valid request translates");
    assert_eq!(translated, expected);
    let calls = translated["messages"][1]["tool_calls"]
        .as_array()
        .expect("the assistant message carries the call");
    let arguments = calls[0]["function"]["arguments"]
        .as_str()
        .expect("the call carries the arguments text");
    let parsed: Value = serde_json::from_str(arguments).expect("the arguments text is JSON");
    assert_eq!(parsed, json!({"city": "Vienna"}));
}

/// All four `tool_choice` types, the parallel switch, the tools mapping and all three thinking
/// types (plus no `thinking` at all) reach the chat request in their chat-completion form.
#[test]
fn tools_choices_and_thinking_are_mapped() {
    let tool = json!({
        "name": "get_weather",
        "description": "The current weather at a place.",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}}
    });
    for (kind, expected) in [
        ("auto", json!("auto")),
        ("none", json!("none")),
        ("any", json!("required")),
    ] {
        let request = json!({"max_tokens": 16, "tool_choice": {"type": kind}});
        let translated = chat_request(&request).expect("a valid request translates");
        assert_eq!(translated["tool_choice"], expected);
    }
    let request = json!({
        "max_tokens": 16,
        "tools": [tool],
        "tool_choice": {"type": "tool", "name": "get_weather", "disable_parallel_tool_use": true}
    });
    let translated = chat_request(&request).expect("a valid request translates");
    assert_eq!(
        translated["tools"],
        json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "The current weather at a place.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
            }
        }])
    );
    assert_eq!(
        translated["tool_choice"],
        json!({"type": "function", "function": {"name": "get_weather"}})
    );
    assert_eq!(translated["parallel_tool_calls"], json!(false));
    for (kind, expected) in [("disabled", false), ("enabled", true), ("adaptive", true)] {
        let request = json!({"max_tokens": 16, "thinking": {"type": kind}});
        let translated = chat_request(&request).expect("a valid request translates");
        assert_eq!(
            translated["chat_template_kwargs"],
            json!({"enable_thinking": expected})
        );
    }
    let request = json!({"max_tokens": 16});
    let translated = chat_request(&request).expect("a valid request translates");
    assert!(translated.get("chat_template_kwargs").is_none());
}

/// Every refusal is an invalid-input error naming the field: `max_tokens` (missing or 0), the
/// `role` of a message, the block type `document` and the tool type `web_search_20250305`.
#[test]
fn bad_requests_name_the_field() {
    let failures = [
        (json!({"model": "test-model"}), "max_tokens"),
        (
            json!({"max_tokens": 0, "messages": [{"role": "user", "content": "hi"}]}),
            "max_tokens",
        ),
        (
            json!({"max_tokens": 16, "messages": [{"role": "system", "content": "You are helpful."}]}),
            "role",
        ),
        (
            json!({"max_tokens": 16, "messages": [{"role": "user", "content": [{"type": "document"}]}]}),
            "document",
        ),
        (
            json!({"max_tokens": 16, "messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "web_search_20250305", "name": "web_search"}]}),
            "web_search_20250305",
        ),
    ];
    for (request, field) in failures {
        let error = chat_request(&request).expect_err("the request must be refused");
        assert!(
            error.to_string().contains(field),
            "the refusal names {field}: {error}"
        );
    }
}

/// A chat reply with reasoning, text, one call and 5 of 12 prompt tokens cached becomes a
/// Messages reply (`input_tokens` 7), and a `length` finish reason becomes `max_tokens`.
#[test]
fn a_chat_reply_becomes_a_message() {
    let reply = json!({
        "id": "chatcmpl-0000000000000abc",
        "model": "test-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "It is sunny in Vienna.",
                "reasoning_content": "The user asks about Vienna.",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_0000000000000001",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Vienna\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 30,
            "total_tokens": 42,
            "prompt_tokens_details": {"cached_tokens": 5}
        }
    });
    let expected = json!({
        "id": "msg_0000000000000abc",
        "type": "message",
        "role": "assistant",
        "model": "test-model",
        "content": [
            {"type": "thinking", "thinking": "The user asks about Vienna.", "signature": ""},
            {"type": "text", "text": "It is sunny in Vienna."},
            {"type": "tool_use", "id": "call_0000000000000001", "name": "get_weather", "input": {"city": "Vienna"}}
        ],
        "stop_reason": "tool_use",
        "stop_sequence": null,
        "usage": {
            "output_tokens": 30,
            "cache_read_input_tokens": 5,
            "input_tokens": 7,
            "cache_creation_input_tokens": 0
        }
    });
    assert_eq!(
        message_reply(&reply).expect("a valid reply translates"),
        expected
    );
    let reply = json!({
        "id": "chatcmpl-2",
        "model": "test-model",
        "choices": [{"message": {"content": "Once upon"}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}}
    });
    let translated = message_reply(&reply).expect("a valid reply translates");
    assert_eq!(translated["stop_reason"], json!("max_tokens"));
    assert_eq!(
        translated["content"],
        json!([{"type": "text", "text": "Once upon"}])
    );
}
