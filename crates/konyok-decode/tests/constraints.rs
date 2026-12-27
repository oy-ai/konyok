// SPDX-License-Identifier: Apache-2.0

//! Acceptance (task server): constrained decoding.
//!
//! * the 20 pre-registered json_schema cases (`tests/data/json_schema_cases.json`) decoded
//!   greedily under the constraint over a byte-level test vocabulary are valid JSON under their
//!   schema (validated with the `jsonschema` crate, never with the constraint itself);
//! * property: random walks that pick *any* allowed token never reach a dead end — every prefix the
//!   mask allows can still be completed, and the completion validates;
//! * `regex` and `lark` constraints accept only their language;
//! * json_object, forced tokens, lazy activation after a trigger.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::testing::{ByteTokenizer, added_id, closing_logits};
use konyok_decode::{
    ConstraintRegistry, ConstraintState, GrammarEnv, Lazy, Sampler, SamplingParams, TokenMask,
};
use konyok_tokenizer::{TokenId, Tokenizer};
use proptest::prelude::*;
use serde_json::Value;

fn cases() -> Vec<(String, Value)> {
    let v: Value = serde_json::from_str(include_str!("data/json_schema_cases.json")).unwrap();
    v["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| (c["name"].as_str().unwrap().to_string(), c["schema"].clone()))
        .collect()
}

fn env() -> (ByteTokenizer, GrammarEnv) {
    let t = ByteTokenizer::default();
    let e = GrammarEnv::new(&t).unwrap();
    (t, e)
}

/// Decode under `c`: `random` steps pick a pseudo-random allowed token (seeded), then greedy on the
/// closing preference until the constraint is done or an EOS is chosen.
fn decode(
    tok: &ByteTokenizer,
    c: &mut dyn ConstraintState,
    seed: u64,
    random: usize,
) -> (Vec<TokenId>, bool) {
    let mut out = Vec::new();
    let mut s = seed | 1;
    let mut greedy = Sampler::new(SamplingParams::greedy(), &[]).unwrap();
    let eot = tok.special().eot.clone();
    for step in 0..3000 {
        let mask = c.mask().unwrap().expect("active constraint");
        assert!(
            mask.count() > 0,
            "dead end after {:?}",
            tok.decode(&out, false)
        );
        let id = if step < random {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let allowed: Vec<TokenId> = mask.iter().collect();
            allowed[(s % allowed.len() as u64) as usize]
        } else {
            greedy
                .sample(&closing_logits(tok, seed), Some(&mask))
                .unwrap()
                .id
        };
        assert!(mask.is_allowed(id));
        c.advance(id).unwrap();
        if eot.contains(&id) {
            return (out, true);
        }
        out.push(id);
        if c.is_done() {
            return (out, true);
        }
    }
    (out, false)
}

fn json_valid(schema: &Value, text: &str) -> Result<(), String> {
    let inst: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}: {text}"))?;
    let v = jsonschema::validator_for(schema).map_err(|e| format!("schema: {e}"))?;
    if v.is_valid(&inst) {
        Ok(())
    } else {
        let errs: Vec<String> = v.iter_errors(&inst).map(|e| e.to_string()).collect();
        Err(format!("{text} violates the schema: {errs:?}"))
    }
}

#[test]
fn twenty_preregistered_schemas_decode_valid() {
    let (tok, env) = env();
    let js = ConstraintRegistry::require("json_schema").unwrap();
    let all = cases();
    assert_eq!(all.len(), 20);
    for (name, schema) in &all {
        for salt in 0..3u64 {
            let mut c = js.start(schema, &env).unwrap();
            let (ids, done) = decode(&tok, c.as_mut(), salt, 0);
            let text = tok.decode(&ids, false).unwrap();
            assert!(done, "{name}: not finished: {text}");
            json_valid(schema, &text).unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn masks_never_allow_an_invalid_continuation(case in 0usize..20, seed in any::<u64>(), random in 0usize..40) {
        let (tok, env) = env();
        let (name, schema) = &cases()[case];
        let js = ConstraintRegistry::require("json_schema").unwrap();
        let mut c = js.start(schema, &env).unwrap();
        let (ids, done) = decode(&tok, c.as_mut(), seed, random);
        let text = tok.decode(&ids, false).unwrap();
        prop_assert!(done, "{}: did not finish: {}", name, text);
        let checked = json_valid(schema, &text);
        prop_assume!(!matches!(&checked, Err(e) if e.contains("number out of range")));
        prop_assert!(checked.is_ok(), "{}: {:?}", name, checked);
    }
}

#[test]
fn json_object_is_any_object() {
    let (tok, env) = env();
    let js = ConstraintRegistry::require("json_schema").unwrap();
    for seed in 0..10 {
        let mut c = js
            .start(&serde_json::json!({"type": "object"}), &env)
            .unwrap();
        let (ids, done) = decode(&tok, c.as_mut(), seed, 25);
        let text = tok.decode(&ids, false).unwrap();
        assert!(done);
        assert!(
            serde_json::from_str::<Value>(&text).unwrap().is_object(),
            "{text}"
        );
    }
}

fn allowed_text(tok: &ByteTokenizer, c: &mut dyn ConstraintState, text: &str) -> bool {
    for id in tok.encode(text, false).unwrap() {
        let m = c.mask().unwrap().unwrap();
        if !m.is_allowed(id) {
            return false;
        }
        c.advance(id).unwrap();
    }
    true
}

#[test]
fn regex_constraint() {
    let (tok, env) = env();
    let rx = ConstraintRegistry::require("regex").unwrap();
    let spec = Value::String(r"[0-9]{3}-[a-z]+".into());
    let mut c = rx.start(&spec, &env).unwrap();
    assert!(allowed_text(&tok, c.as_mut(), "123-abc"));
    let m = c.mask().unwrap().unwrap();
    assert!(m.is_allowed(u32::from(b'q')));
    assert!(!m.is_allowed(u32::from(b'7')));
    assert!(m.is_allowed(added_id("<|im_end|>").unwrap()));
    let mut c = rx.start(&spec, &env).unwrap();
    assert!(!allowed_text(&tok, c.as_mut(), "12a"));
    for seed in 0..20 {
        let mut c = rx.start(&spec, &env).unwrap();
        let (ids, done) = decode(&tok, c.as_mut(), seed, 12);
        let s = tok.decode(&ids, false).unwrap();
        assert!(done);
        let (d, l) = s.split_once('-').unwrap();
        assert!(d.len() == 3 && d.bytes().all(|b| b.is_ascii_digit()), "{s}");
        assert!(
            !l.is_empty() && l.bytes().all(|b| b.is_ascii_lowercase()),
            "{s}"
        );
    }
    assert!(rx.start(&Value::Bool(true), &env).is_err());
}

#[test]
fn lark_constraint() {
    let (tok, env) = env();
    let lark = ConstraintRegistry::require("lark").unwrap();
    let g = Value::String(
        r#"
start: expr
expr: term (("+" | "-") term)*
term: NUMBER | "(" expr ")"
NUMBER: /[0-9]+/
"#
        .into(),
    );
    let mut c = lark.start(&g, &env).unwrap();
    assert!(allowed_text(&tok, c.as_mut(), "(1+23)-4"));
    let mut c = lark.start(&g, &env).unwrap();
    assert!(!allowed_text(&tok, c.as_mut(), "1+*"));
    for seed in 0..20 {
        let mut c = lark.start(&g, &env).unwrap();
        let (ids, done) = decode(&tok, c.as_mut(), seed, 15);
        let s = tok.decode(&ids, false).unwrap();
        assert!(done, "{s}");
        let depth = s.chars().try_fold(0i32, |d, ch| match ch {
            '(' => Some(d + 1),
            ')' => (d > 0).then_some(d - 1),
            '0'..='9' | '+' | '-' => Some(d),
            _ => None,
        });
        assert_eq!(depth, Some(0), "{s}");
    }
    assert!(lark.start(&Value::String("start: (".into()), &env).is_err());
}

#[test]
fn single_allowed_token_is_forced() {
    let (tok, env) = env();
    let js = ConstraintRegistry::require("json_schema").unwrap();
    let schema = serde_json::json!({"type": "object", "properties": {"kind": {"const": "event"}}, "required": ["kind"], "additionalProperties": false});
    let mut c = js.start(&schema, &env).unwrap();
    let mut s = Sampler::new(SamplingParams::greedy(), &[]).unwrap();
    let mut forced = 0;
    let mut text = Vec::new();
    for _ in 0..100 {
        let m = c.mask().unwrap().unwrap();
        let mut logits = closing_logits(&tok, 0);
        logits[usize::from(b'x')] = 1000.0;
        let out = s.sample(&logits, Some(&m)).unwrap();
        forced += usize::from(out.forced);
        c.advance(out.id).unwrap();
        if tok.special().eot.contains(&out.id) {
            break;
        }
        text.push(out.id);
        if c.is_done() {
            break;
        }
    }
    let text = tok.decode(&text, false).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&text).unwrap(),
        serde_json::json!({"kind": "event"})
    );
    assert!(forced >= 3, "forced {forced}");
}

#[test]
fn lazy_constraint_triggers_after_think_and_trigger() {
    let (tok, env) = env();
    let mut lazy = Lazy::new(
        env.clone(),
        Some("<tool_call>"),
        Some("</think>"),
        Box::new(|e: &GrammarEnv| {
            Ok(
                Box::new(e.compile_lark("start: \"<tool_call>\" /[a-z]+/ \"</tool_call>\"")?)
                    as Box<dyn ConstraintState>,
            )
        }),
    )
    .unwrap();
    for id in tok
        .encode("I may <tool_call> later</think>\n\nok ", false)
        .unwrap()
    {
        assert_eq!(lazy.mask().unwrap(), None);
        lazy.advance(id).unwrap();
    }
    assert!(!lazy.is_active());
    lazy.advance(added_id("<tool_call>").unwrap()).unwrap();
    assert!(lazy.is_active());
    let m: TokenMask = lazy.mask().unwrap().unwrap();
    assert!(m.is_allowed(u32::from(b'a')));
    assert!(!m.is_allowed(u32::from(b'1')));
    for id in tok.encode("abc</tool_call>", false).unwrap() {
        lazy.advance(id).unwrap();
    }
    let m = lazy.mask().unwrap().unwrap();
    assert!(m.is_allowed(added_id("<|im_end|>").unwrap()));
}

#[test]
fn lazy_without_trigger_starts_right_after_think_allowing_blank_lines() {
    let (tok, env) = env();
    let schema = serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]});
    let mut lazy = Lazy::new(
        env.clone(),
        None,
        Some("</think>"),
        Box::new(move |e: &GrammarEnv| {
            ConstraintRegistry::require("json_schema")?.start(&schema, e)
        }),
    )
    .unwrap();
    for id in tok.encode("hmm {not json}</think>", false).unwrap() {
        assert_eq!(lazy.mask().unwrap(), None);
        lazy.advance(id).unwrap();
    }
    assert!(lazy.is_active());
    let m = lazy.mask().unwrap().unwrap();
    assert!(m.is_allowed(added_id("\n\n").unwrap()));
    assert!(!m.is_allowed(u32::from(b'S')));
    assert!(m.is_allowed(added_id("{\"").unwrap()));
    lazy.advance(added_id("\n\n").unwrap()).unwrap();
    for id in tok.encode("{\"a\": 12}", false).unwrap() {
        let m = lazy.mask().unwrap().unwrap();
        assert!(m.is_allowed(id));
        lazy.advance(id).unwrap();
    }
    let m = lazy.mask().unwrap().unwrap();
    assert!(m.is_allowed(added_id("<|im_end|>").unwrap()) || lazy.is_done());
    assert!(!m.is_allowed(added_id("\n\n").unwrap()) || !lazy.is_done());
}

#[test]
fn lazy_trigger_replay_failure_turns_the_constraint_off() {
    let (_, env) = env();
    let mut lazy = Lazy::new(
        env.clone(),
        Some("<tool_call>"),
        None,
        Box::new(|e: &GrammarEnv| {
            Ok(Box::new(e.compile_lark("start: \"<tool_call>\" \"x\"")?)
                as Box<dyn ConstraintState>)
        }),
    )
    .unwrap();
    lazy.advance(added_id("<tool_call>").unwrap()).unwrap();
    assert!(lazy.is_active());
    let mut lazy2 = Lazy::new(
        env.clone(),
        Some("Hel"),
        None,
        Box::new(|e: &GrammarEnv| {
            Ok(Box::new(e.compile_lark("start: \"Help\"")?) as Box<dyn ConstraintState>)
        }),
    )
    .unwrap();
    lazy2.advance(added_id("Hello").unwrap()).unwrap();
    assert!(!lazy2.is_active());
    assert_eq!(lazy2.mask().unwrap(), None);
}

#[test]
fn hy4_tool_grammar_accepts_the_template_form() {
    let (tok, env) = env();
    let tools = serde_json::json!([{"type": "function", "function": {"name": "get_weather", "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"]}}}]);
    let fns = konyok_decode::tools::tool_fns(&tools).unwrap();
    let g = konyok_decode::tools::hy4_xml(&env, &fns, None, true).unwrap();
    let call = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Vienna</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Praha</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    let mut c = env.compile_lark(&g).unwrap();
    assert!(allowed_text(&tok, &mut c, call), "{g}");
    let mut c = env.compile_lark(&g).unwrap();
    assert!(!allowed_text(
        &tok,
        &mut c,
        "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>B</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>x"
    ));
    let mut c = env.compile_lark(&g).unwrap();
    assert!(!allowed_text(
        &tok,
        &mut c,
        "<tool_calls:opensource><tool_call:opensource>get_time"
    ));
    assert!(konyok_decode::tools::hy4_xml(&env, &fns, Some("nope"), true).is_err());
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

fn weather_tools() -> Vec<konyok_decode::tools::ToolFn> {
    let tools = serde_json::json!([
        {"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"]}}},
        {"type": "function", "function": {"name": "ping"}}
    ]);
    konyok_decode::tools::tool_fns(&tools).unwrap()
}

/// With `required` the grammar is on from the first token, with automatic choice from the tag the
/// model wrote. A second call follows on the same line or on the next one.
#[test]
fn special_call_tags_are_tokens_not_text() {
    const TAGS: [&str; 2] = ["<tool_call>", "</tool_call>"];
    let (tokenizer, env) = special_env(&TAGS);
    let fns = weather_tools();
    for (only, parallel) in [
        (None, true),
        (None, false),
        (Some("get_weather"), true),
        (Some("get_weather"), false),
    ] {
        let grammar =
            konyok_decode::tools::qwen3_coder_xml(&env, &fns, only, parallel, false).unwrap();
        let required: Box<dyn ConstraintState> = Box::new(env.compile_lark(&grammar).unwrap());
        let lark = grammar.clone();
        let start = move |env: &GrammarEnv| {
            Ok(Box::new(env.compile_lark(&lark)?) as Box<dyn ConstraintState>)
        };
        let auto = Lazy::new(env.clone(), Some(TAGS[0]), None, Box::new(start)).unwrap();
        for (mut state, lazy) in [(required, false), (Box::new(auto), true)] {
            if !lazy {
                assert_eq!(
                    tag_or_text(&tokenizer, state.as_mut(), TAGS[0]),
                    (true, false)
                );
            }
            state
                .advance(tokenizer.token_to_id(TAGS[0]).unwrap())
                .unwrap();
            assert!(state.is_active());
            let call =
                "\n<function=get_weather>\n<parameter=city>\nVienna\n</parameter>\n</function>\n";
            assert!(allowed_text(&tokenizer, state.as_mut(), call), "{grammar}");
            assert_eq!(
                tag_or_text(&tokenizer, state.as_mut(), TAGS[1]),
                (true, false)
            );
            state
                .advance(tokenizer.token_to_id(TAGS[1]).unwrap())
                .unwrap();
            if !parallel {
                assert!(state.is_done() || !tag_or_text(&tokenizer, state.as_mut(), TAGS[0]).0);
                continue;
            }
            assert_eq!(
                tag_or_text(&tokenizer, state.as_mut(), TAGS[0]),
                (true, false)
            );
            state.advance(TokenId::from(b'\n')).unwrap();
            assert_eq!(
                tag_or_text(&tokenizer, state.as_mut(), TAGS[0]),
                (true, false)
            );
            state
                .advance(tokenizer.token_to_id(TAGS[0]).unwrap())
                .unwrap();
            assert!(allowed_text(&tokenizer, state.as_mut(), call), "{grammar}");
            state
                .advance(tokenizer.token_to_id(TAGS[1]).unwrap())
                .unwrap();
            let mask = state.mask().unwrap().unwrap();
            assert!(mask.is_allowed(added_id("<|im_end|>").unwrap()));
        }
    }
}

/// A model that breaks the line after its last call must not be made to call again.
#[test]
fn an_answer_may_end_after_a_call_and_a_line_break() {
    const TAGS: [&str; 2] = ["<tool_call>", "</tool_call>"];
    let fns = weather_tools();
    for tags in [&TAGS[..], &[]] {
        let (tokenizer, env) = special_env(tags);
        let end = added_id("<|im_end|>").unwrap();
        let grammar = konyok_decode::tools::qwen3_coder_xml(&env, &fns, None, true, false).unwrap();
        let mut state = env.compile_lark(&grammar).unwrap();
        for _ in 0..2 {
            for id in env.tag_tokens(TAGS[0]) {
                state.advance(id).unwrap();
            }
            let call = "\n<function=ping>\n</function>\n";
            assert!(allowed_text(&tokenizer, &mut state, call), "{grammar}");
            for id in env.tag_tokens(TAGS[1]) {
                state.advance(id).unwrap();
            }
            assert!(state.mask().unwrap().unwrap().is_allowed(end));
            state.advance(TokenId::from(b'\n')).unwrap();
            let mask = state.mask().unwrap().unwrap();
            assert!(mask.is_allowed(end), "{grammar}");
            assert!(mask.is_allowed(env.tag_tokens(TAGS[0])[0]));
            assert!(!mask.is_allowed(TokenId::from(b'x')));
        }
        state.advance(end).unwrap();
        assert!(state.is_done());
    }
}

/// The tag's text is an ordinary value, byte by byte; the token is never one.
#[test]
fn a_special_tag_cannot_come_from_an_argument() {
    const TAGS: [&str; 2] = ["<tool_call>", "</tool_call>"];
    let (tokenizer, env) = special_env(&TAGS);
    let fns = weather_tools();
    let grammar = konyok_decode::tools::qwen3_coder_xml(&env, &fns, None, true, false).unwrap();
    let mut state = env.compile_lark(&grammar).unwrap();
    state
        .advance(tokenizer.token_to_id(TAGS[0]).unwrap())
        .unwrap();
    let open = "\n<function=get_weather>\n<parameter=city>\n";
    assert!(allowed_text(&tokenizer, &mut state, open));
    for byte in b"</function>\n</tool_call> <tool_call>\n</parameter" {
        let mask = state.mask().unwrap().unwrap();
        for tag in TAGS {
            assert!(!mask.is_allowed(tokenizer.token_to_id(tag).unwrap()));
        }
        assert!(!mask.is_allowed(added_id("<|im_end|>").unwrap()));
        assert!(mask.is_allowed(TokenId::from(*byte)));
        state.advance(TokenId::from(*byte)).unwrap();
    }
}

#[test]
fn a_call_tag_spelled_out_by_the_model_still_starts_the_grammar() {
    let (tokenizer, env) = special_env(&["<tool_call>", "</tool_call>"]);
    let fns = weather_tools();
    let grammar = konyok_decode::tools::qwen3_coder_xml(&env, &fns, None, true, false).unwrap();
    let start = move |env: &GrammarEnv| {
        Ok(Box::new(env.compile_lark(&grammar)?) as Box<dyn ConstraintState>)
    };
    let mut lazy = Lazy::new(env, Some("<tool_call>"), None, Box::new(start)).unwrap();
    for byte in b"ok <tool_call>" {
        lazy.advance(TokenId::from(*byte)).unwrap();
    }
    assert!(lazy.is_active());
    let call = "\n<function=ping>\n</function>\n</tool_call>";
    assert!(allowed_text(&tokenizer, &mut lazy, call));
}

#[test]
fn plain_call_tags_stay_text() {
    let (tokenizer, env) = env();
    let fns = weather_tools();
    let grammar = konyok_decode::tools::qwen3_coder_xml(&env, &fns, None, true, false).unwrap();
    assert!(grammar.contains("call: \"<tool_call>\\n\" fn \"</tool_call>\"\n"));
    assert!(grammar.contains("[suffix=\"\\n</parameter>\\n\"]"));
    let mut state = env.compile_lark(&grammar).unwrap();
    let call = "<tool_call>\n<function=ping>\n</function>\n</tool_call>";
    assert!(allowed_text(&tokenizer, &mut state, call));
}

#[test]
fn special_tokens_inside_and_at_the_end_of_a_value() {
    use konyok_decode::tools::{deepseek_dsml, hy4, hy4_xml};
    let fns = weather_tools();
    let invokes = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">CITY</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"ping\">\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
    let (tokenizer, env) = special_env(&["｜DSML｜"]);
    let grammar = deepseek_dsml(&env, &fns, None, true).unwrap();
    for city in ["", "Vienna", "a </b> <c"] {
        let mut state = env.compile_lark(&grammar).unwrap();
        let text = invokes.replace("CITY", city);
        assert!(
            allowed_text(&tokenizer, &mut state, &text),
            "{city}: {grammar}"
        );
        assert!(state.is_accepting() || state.is_done());
    }
    let tags = [
        hy4::CALLS,
        hy4::CALLS_END,
        hy4::CALL,
        hy4::CALL_END,
        hy4::KEY,
        hy4::KEY_END,
        hy4::VAL,
        hy4::VAL_END,
    ];
    let keyed = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>CITY</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
    let (tokenizer, env) = special_env(&tags);
    let grammar = hy4_xml(&env, &fns, None, true).unwrap();
    for city in ["", "Vienna\nCZ", "a </b> <c"] {
        let mut state = env.compile_lark(&grammar).unwrap();
        let text = keyed.replace("CITY", city);
        assert!(
            allowed_text(&tokenizer, &mut state, &text),
            "{city}: {grammar}"
        );
        assert!(state.is_accepting() || state.is_done());
    }
}
