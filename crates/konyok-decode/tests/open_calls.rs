// SPDX-License-Identifier: Apache-2.0

//! Every state of a tool call, in each call format and for each kind of `tool_choice`: where the
//! answer may end, and that the call can be completed from there.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::constraint::ConstraintState;
use konyok_decode::grammar::{GrammarEnv, GrammarState};
use konyok_decode::testing::{ByteTokenizer, added_id};
use konyok_decode::tools::{ToolFn, deepseek_dsml, dsml, hy4, hy4_xml, qwen3_coder_xml, tool_fns};
use konyok_tokenizer::TokenId;

const TAGS: [&str; 11] = [
    "<tool_call>",
    "</tool_call>",
    "｜DSML｜",
    hy4::CALLS,
    hy4::CALLS_END,
    hy4::CALL,
    hy4::CALL_END,
    hy4::KEY,
    hy4::KEY_END,
    hy4::VAL,
    hy4::VAL_END,
];

/// The arguments of the call, one of each form a value can have.
const VALUES: [(&str, &str); 4] = [
    ("text", "a\n</tool_call>\n"),
    ("mode", "add"),
    ("line", "42"),
    ("names", "[\"b\", \"c\"]"),
];

/// What `tool_choice` makes of the grammar: the only function, several calls, an early end.
const CHOICES: [(Option<&str>, bool, bool); 5] = [
    (None, true, true),
    (None, false, true),
    (None, true, false),
    (Some("write"), true, false),
    (Some("write"), false, false),
];

#[derive(Debug, Clone, Copy)]
enum Format {
    Qwen,
    /// DeepSeek's markup.
    Invoke,
    /// That of Hy4.
    KeyValue,
}

/// A part of a call: markup, or the value of the named parameter.
struct Part {
    ids: Vec<TokenId>,
    value_of: Option<&'static str>,
}

impl Format {
    fn grammar(
        self,
        env: &GrammarEnv,
        fns: &[ToolFn],
        only: Option<&str>,
        parallel: bool,
    ) -> String {
        match self {
            Format::Qwen => qwen3_coder_xml(env, fns, only, parallel, false),
            Format::Invoke => deepseek_dsml(env, fns, only, parallel),
            Format::KeyValue => hy4_xml(env, fns, only, parallel),
        }
        .unwrap()
    }

    /// The markup before the first parameter and after the last one.
    fn around(self) -> (String, String) {
        match self {
            Format::Qwen => (
                "<tool_call>\n<function=write>\n".into(),
                "</function>\n</tool_call>".into(),
            ),
            Format::Invoke => (
                format!("{}\n{}write\">\n", dsml::CALLS, dsml::INVOKE),
                format!("{}\n{}", dsml::INVOKE_END, dsml::CALLS_END),
            ),
            Format::KeyValue => (
                format!("{}{}write", hy4::CALLS, hy4::CALL),
                format!("{}{}", hy4::CALL_END, hy4::CALLS_END),
            ),
        }
    }

    /// The markup around the value of the parameter `name`.
    fn param(self, name: &str) -> (String, String) {
        match self {
            Format::Qwen => (format!("<parameter={name}>\n"), "\n</parameter>\n".into()),
            Format::Invoke => {
                let is_string = matches!(name, "text" | "mode");
                (
                    format!("{}{name}\" string=\"{is_string}\">", dsml::PARAM),
                    format!("{}\n", dsml::PARAM_END),
                )
            }
            Format::KeyValue => (
                format!("{}{name}{}{}", hy4::KEY, hy4::KEY_END, hy4::VAL),
                hy4::VAL_END.into(),
            ),
        }
    }

    fn call(self, env: &GrammarEnv) -> Vec<Part> {
        let markup = |text: &str| Part {
            ids: env.tag_tokens(text),
            value_of: None,
        };
        let (head, tail) = self.around();
        let mut parts = vec![markup(&head)];
        for (name, value) in VALUES {
            let (open, close) = self.param(name);
            parts.push(markup(&open));
            parts.push(Part {
                ids: value.bytes().map(TokenId::from).collect(),
                value_of: Some(name),
            });
            parts.push(markup(&close));
        }
        parts.push(markup(&tail));
        parts
    }
}

fn fns() -> Vec<ToolFn> {
    let tools = serde_json::json!([
        {"type": "function", "function": {"name": "write", "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "mode": {"type": "string", "enum": ["new", "add"]},
                "line": {"type": "integer"},
                "names": {"type": "array", "items": {"type": "string"}}},
            "required": ["text", "mode", "line", "names"]}}},
        {"type": "function", "function": {"name": "ping"}}
    ]);
    tool_fns(&tools).unwrap()
}

/// Runs `check` for each format and `tool_choice` with a source of fresh states, the parts of a call,
/// and whether the answer may end early.
fn for_each_grammar(check: impl Fn(&dyn Fn() -> GrammarState, &[Part], bool)) {
    let env = GrammarEnv::new(&ByteTokenizer::default().with_special(&TAGS)).unwrap();
    let fns = fns();
    for format in [Format::Qwen, Format::Invoke, Format::KeyValue] {
        for (only, parallel, early_end) in CHOICES {
            let grammar = format.grammar(&env, &fns, only, parallel);
            let start = || {
                let state = env.compile_lark(&grammar).unwrap();
                if early_end {
                    state.with_break_off()
                } else {
                    state
                }
            };
            check(&start, &format.call(&env), early_end);
        }
    }
}

fn end() -> TokenId {
    added_id("<|im_end|>").unwrap()
}

fn may_end(state: &mut GrammarState) -> bool {
    state.is_done() || state.mask().unwrap().unwrap().is_allowed(end())
}

fn advance_all(state: &mut GrammarState, ids: &[TokenId]) {
    for &id in ids {
        state.advance(id).unwrap();
    }
}

/// Free text is the only place without a bound on what the model writes.
#[test]
fn an_answer_may_end_early_inside_free_text_only() {
    for_each_grammar(|start, parts, early_end| {
        let mut state = start();
        let mut open_in = Vec::new();
        for part in parts {
            for &id in &part.ids {
                if may_end(&mut state) {
                    open_in.extend(part.value_of);
                    assert!(early_end);
                }
                state.advance(id).unwrap();
            }
        }
        open_in.dedup();
        let expected: &[&str] = if early_end { &["text", "names"] } else { &[] };
        assert_eq!(open_in, expected);
        assert!(may_end(&mut state));
    });
}

/// From every position of a call its closing tags can be reached and the answer can then end, also
/// where an early end is closed. Free text can be closed at once, whatever it holds so far.
#[test]
fn a_call_can_be_completed_from_every_state() {
    for_each_grammar(|start, parts, _| {
        for (index, part) in parts.iter().enumerate() {
            for written in 0..=part.ids.len() {
                let mut state = start();
                for before in &parts[..index] {
                    advance_all(&mut state, &before.ids);
                }
                let (first, rest) = part.ids.split_at(written);
                advance_all(&mut state, first);
                if part.value_of != Some("text") {
                    advance_all(&mut state, rest);
                }
                for after in &parts[index + 1..] {
                    advance_all(&mut state, &after.ids);
                }
                assert!(may_end(&mut state));
            }
        }
    });
}

/// The end of generation inside a value ends the constraint only where an early end is allowed.
#[test]
fn an_early_end_is_an_error_where_a_call_was_promised() {
    for_each_grammar(|start, parts, early_end| {
        let mut state = start();
        advance_all(&mut state, &parts[0].ids);
        advance_all(&mut state, &parts[1].ids);
        advance_all(&mut state, &parts[2].ids[..1]);
        assert_eq!(state.advance(end()).is_ok(), early_end);
        assert_eq!(state.is_done(), early_end);
    });
}
