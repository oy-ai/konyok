// SPDX-License-Identifier: Apache-2.0

//! Sampler stages, constraints, tool-call grammars (task server).
//!
//! * every `SamplerStage`: only removes / rescales candidates (never invents ids), keeps `sorted`
//!   honest, rescale-only stages keep every candidate, empty input is fine, never panics;
//! * every `Constraint`: a bad spec is an `Err`, never a panic; the built-in kinds produce masks
//!   that never dead-end on random walks;
//! * every `ToolCallParser`: its grammar compiles over a byte-level vocabulary, every output the
//!   grammar allows parses back into calls of the declared tools whose arguments validate against
//!   the tools' schemas (the round trip), and garbage never makes the parser panic.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_decode::sampler::StageCtx;
use konyok_decode::testing::{ByteTokenizer, added_id, closing_logits};
use konyok_decode::{
    Candidates, ConstraintRegistry, ConstraintState, GrammarEnv, Sampler, SamplerStageRegistry,
    SamplingParams, TokenMask,
};
use konyok_server::toolcall::ToolCallRegistry;
use konyok_tokenizer::{TokenId, Tokenizer};
use proptest::prelude::*;
use serde_json::{Value, json};

fn sorted_desc(c: &Candidates) -> bool {
    c.data.windows(2).all(|w| w[0].logit >= w[1].logit)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]
    #[test]
    fn sampler_stages_only_filter_and_rescale(
        logits in prop::collection::vec(-20.0f32..20.0, 0..300),
        top_k in -1i32..50,
        top_p in 0.0f32..1.2,
        min_p in 0.0f32..0.5,
        temp in 0.0f32..2.0,
        rep in 0.5f32..2.0,
        history in prop::collection::vec(0u32..300, 0..40),
    ) {
        let params = SamplingParams {
            temperature: temp, top_k, top_p, min_p, repeat_penalty: rep,
            presence_penalty: 0.3, frequency_penalty: 0.1, ..Default::default()
        };
        let ctx = StageCtx { params: &params, history: &history };
        for stage in SamplerStageRegistry::all() {
            let mut c = Candidates::from_logits(&logits);
            let before: std::collections::BTreeSet<u32> = c.data.iter().map(|d| d.id).collect();
            stage.apply(&ctx, &mut c).unwrap();
            prop_assert!(c.data.iter().all(|d| before.contains(&d.id)), "{} invented ids", stage.id());
            let mut ids: Vec<u32> = c.data.iter().map(|d| d.id).collect();
            ids.sort_unstable();
            ids.dedup();
            prop_assert_eq!(ids.len(), c.len(), "{} duplicated ids", stage.id());
            if c.sorted {
                prop_assert!(sorted_desc(&c), "{} claims sorted", stage.id());
            }
            if stage.rescales_only() {
                prop_assert_eq!(c.len(), logits.len(), "{} dropped candidates", stage.id());
            }
            if !logits.is_empty() {
                prop_assert!(!c.is_empty(), "{} emptied the candidates", stage.id());
            }
        }
    }
}

#[test]
fn default_chain_stages_are_registered() {
    for id in konyok_decode::sampler::DEFAULT_SAMPLERS {
        SamplerStageRegistry::require(id).unwrap();
    }
    let mut s = Sampler::new(SamplingParams::default(), &[1, 2, 3]).unwrap();
    let logits: Vec<f32> = (0..100).map(|i| (i % 13) as f32).collect();
    let out = s.sample(&logits, None).unwrap();
    assert!((out.id as usize) < logits.len());
}

fn env() -> (ByteTokenizer, GrammarEnv) {
    let t = ByteTokenizer::default();
    let e = GrammarEnv::new(&t).unwrap();
    (t, e)
}

#[test]
fn constraints_reject_bad_specs_without_panicking() {
    let (_, env) = env();
    for c in ConstraintRegistry::all() {
        for spec in [
            Value::Null,
            json!(5),
            json!([1, 2]),
            json!("("),
            json!({"type": 7}),
        ] {
            let r =
                konyok_core::guard::catch("constraint start", || c.start(&spec, &env).map(drop));
            if let Err(e) = r {
                assert_ne!(
                    e.kind(),
                    konyok_core::ErrorKind::Internal,
                    "{}: {spec}: {e}",
                    c.id()
                );
            }
        }
    }
}

/// Picks for a walk: pseudo-random allowed tokens first, then the closing preference with "end
/// the free text" moves.
fn pick(
    tok: &ByteTokenizer,
    mask: &TokenMask,
    out: &[TokenId],
    step: u64,
    random: bool,
) -> TokenId {
    let allowed: Vec<TokenId> = mask.iter().collect();
    if random {
        let h = step.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(23);
        return allowed[h as usize % allowed.len()];
    }
    if let Some(&e) = tok.special().eot.iter().find(|&&e| mask.is_allowed(e)) {
        return e;
    }
    let raw: Vec<u8> = out
        .iter()
        .flat_map(|&i| tok.token_bytes(i).unwrap_or_default())
        .collect();
    use konyok_decode::tools::{dsml, hy4};
    let open_at = |o: &str| raw.windows(o.len()).rposition(|w| w == o.as_bytes());
    let pairs = [
        (dsml::PARAM, dsml::PARAM_END),
        (hy4::VAL, hy4::VAL_END),
        (hy4::KEY, hy4::KEY_END),
    ];
    let latest = pairs
        .iter()
        .filter_map(|&(o, c)| open_at(o).map(|i| (i, c)))
        .max_by_key(|&(i, _)| i)
        .map(|(_, c)| c);
    for t in latest.into_iter().chain([hy4::CALLS_END]) {
        let tb = t.as_bytes();
        for k in (1..tb.len()).rev() {
            if raw.ends_with(&tb[..k]) && mask.is_allowed(TokenId::from(tb[k])) {
                return TokenId::from(tb[k]);
            }
        }
    }
    if let Some(t) = latest
        && raw.ends_with(b"\n")
        && mask.is_allowed(TokenId::from(t.as_bytes()[0]))
    {
        return TokenId::from(t.as_bytes()[0]);
    }
    if raw.ends_with(hy4::CALL_END.as_bytes()) && mask.is_allowed(TokenId::from(b'<')) {
        return TokenId::from(b'<');
    }
    let text = tok.decode(out, false).unwrap();
    if text.ends_with('\n') {
        for t in ["</parameter>", "</function>", "</tool_call>"] {
            let id = added_id(t).unwrap();
            if mask.is_allowed(id) {
                return id;
            }
        }
    }
    let nl = u32::from(b'\n');
    if text.rsplit('\n').next().unwrap_or_default().len() > 5 && mask.is_allowed(nl) {
        return nl;
    }
    let l = closing_logits(tok, step);
    *allowed
        .iter()
        .max_by(|a, b| l[**a as usize].total_cmp(&l[**b as usize]))
        .unwrap()
}

fn walk(
    tok: &ByteTokenizer,
    c: &mut dyn ConstraintState,
    seed: u64,
    random_steps: usize,
) -> Option<String> {
    let eot = tok.special().eot.clone();
    let mut out = Vec::new();
    for step in 0..3000u64 {
        let mask = c.mask().unwrap().unwrap();
        assert!(
            mask.count() > 0,
            "dead end after {:?}",
            tok.decode(&out, false)
        );
        let id = pick(
            tok,
            &mask,
            &out,
            seed.wrapping_mul(1000) + step,
            (step as usize) < random_steps,
        );
        c.advance(id).unwrap();
        if eot.contains(&id) {
            return Some(tok.decode(&out, false).unwrap());
        }
        out.push(id);
        if c.is_done() {
            return Some(tok.decode(&out, false).unwrap());
        }
    }
    None
}

fn sample_spec(kind: &str) -> Option<Value> {
    Some(match kind {
        "json_schema" => {
            json!({"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string", "maxLength": 4}}, "required": ["n", "s"]})
        }
        "regex" => json!("[a-c]{2,4}-[0-9]+"),
        "lark" => json!("start: item (\",\" item)*\nitem: /[xy]+/"),
        _ => return None,
    })
}

#[test]
fn built_in_constraints_never_dead_end() {
    let (tok, env) = env();
    for c in ConstraintRegistry::all() {
        let Some(spec) = sample_spec(c.id()) else {
            continue;
        };
        for seed in 0..12u64 {
            let mut st = c.start(&spec, &env).unwrap();
            let text = walk(&tok, st.as_mut(), seed, (seed % 6) as usize * 4);
            assert!(text.is_some(), "{}: no end", c.id());
        }
    }
}

fn tools() -> Value {
    json!([
        {"type": "function", "function": {"name": "set_lights", "parameters": {"type": "object",
            "properties": {
                "zone": {"type": "string", "enum": ["kitchen", "свет"]},
                "on": {"type": "boolean"},
                "level": {"type": "number", "minimum": 0, "maximum": 1},
                "note": {"type": "string"}
            }, "required": ["zone", "on"]}}},
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1, "maximum": 7},
                           "opts": {"type": "object", "properties": {"metric": {"type": "boolean"}}, "required": ["metric"]}},
            "required": ["city"]}}},
        {"type": "function", "function": {"name": "ping"}}
    ])
}

fn tool_schema(tools: &Value, name: &str) -> Value {
    tools
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["function"]["name"] == name)
        .and_then(|t| t["function"].get("parameters").cloned())
        .unwrap_or_else(|| json!({"type": "object"}))
}

#[test]
fn tool_call_grammars_round_trip_through_their_parsers() {
    let (tok, env) = env();
    let tools = tools();
    for p in ToolCallRegistry::all() {
        for only in [None, Some("set_lights"), Some("get_weather"), Some("ping")] {
            for parallel in [false, true] {
                let g = p.grammar(&env, &tools, only, parallel).unwrap();
                for seed in 0..6u64 {
                    let mut st = env.compile_lark(&g).unwrap();
                    let text = walk(&tok, &mut st, seed, (seed as usize) * 3)
                        .unwrap_or_else(|| panic!("{}: no end ({only:?})", p.id()));
                    assert!(text.starts_with(p.trigger()), "{text}");
                    let parsed = p.parse(&text, &tools).unwrap();
                    assert!(
                        !parsed.tool_calls.is_empty(),
                        "{}: nothing parsed from {text:?}",
                        p.id()
                    );
                    if !parallel {
                        assert_eq!(parsed.tool_calls.len(), 1);
                    }
                    assert_eq!(parsed.content, None, "{text:?}");
                    for call in &parsed.tool_calls {
                        if let Some(o) = only {
                            assert_eq!(call.name, o);
                        }
                        let schema = tool_schema(&tools, &call.name);
                        let args: Value = serde_json::from_str(&call.arguments).unwrap();
                        let v = jsonschema::validator_for(&schema).unwrap();
                        assert!(
                            v.is_valid(&args),
                            "{}: {args} vs {schema} from {text:?}",
                            call.name
                        );
                    }
                }
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(128))]
    #[test]
    fn tool_call_parsers_never_panic(s in "(<tool_call>|</tool_call>|<function=[a-z_]{0,8}>|</function>|<parameter=[a-z]{0,4}>|</parameter>|\n|[ -~]{0,6}|свет){0,24}") {
        for p in ToolCallRegistry::all() {
            let r = konyok_core::guard::catch("parse", || p.parse(&s, &tools()));
            prop_assert!(r.is_ok(), "{}: {:?}", p.id(), r);
        }
    }
}
