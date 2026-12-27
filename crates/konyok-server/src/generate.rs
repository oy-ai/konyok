// SPDX-License-Identifier: Apache-2.0

//! Request preparation and output processing shared by `/v1/chat/completions` and
//! `/v1/completions`.
//!
//! Preparation (on the blocking pool, inside `guard::catch`): sampling parameters (llama.cpp
//! defaults ← the GGUF's `general.sampling.*` ← variant params ← request), the chat template
//! render (`chat_template_kwargs`, tools), tokenisation, the constraint (response_format /
//! tool_choice, lazily after a thinking block), and the [`SamplerChain`] with a streaming
//! observer, packed into an engine [`Job`].
//!
//! Output: [`TextPipeline`] turns the token texts into reasoning / content deltas — stop strings
//! are cut (and held back while they could still complete), `<think>…</think>` becomes
//! `reasoning_content`, the content from the tool-call trigger on is held for the
//! [`ToolCallParser`] at the end.

use crate::engine::{Engine, Event, Job, ModelCtx, TokenEvent, tokenizer_of};
use crate::repeats::{RepeatLimits, RepeatStop};
use crate::toolcall::{ParsedOutput, ToolCallParser};
use konyok_core::{Error, Result};
use konyok_decode::{
    ConstraintRegistry, ConstraintState, Control, GrammarEnv, Lazy, Sampled, Sampler, SamplerChain,
    SamplingParams, TokenObserver,
};
use konyok_graph::Model;
use konyok_graph::adapter::AdapterHook;
use konyok_runtime::Lease;
use konyok_tokenizer::TokenId;
use konyok_tokenizer::chat::{ChatMessage, ChatOptions, ChatTemplate};
use konyok_tokenizer::stream::Detokenizer;
use serde_json::{Map, Value};
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

/// A thinking block's tags: `<think>` / `</think>`, or a template's own (Hy4:
/// `<think:opensource>` / `</think:opensource>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThinkTags {
    pub open: &'static str,
    pub close: &'static str,
}

impl Default for ThinkTags {
    fn default() -> Self {
        ThinkTags {
            open: "<think>",
            close: "</think>",
        }
    }
}

/// Hy4's tags (`'<think{}>'.format(HYTK)` with `HYTK = ':opensource'` in its GGUF template).
pub const HY4_THINK: ThinkTags = ThinkTags {
    open: "<think:opensource>",
    close: "</think:opensource>",
};

/// Whether a chat template is Hy4's (`hy_v4`: `<｜hy_start:opensource｜>` turns, `:opensource` tags).
pub fn is_hy4_template(src: &str) -> bool {
    src.contains("hy_start{}") && src.contains("':opensource'")
}

/// The thinking tags of a chat template.
pub fn think_tags_for_template(src: Option<&str>) -> ThinkTags {
    match src {
        Some(s) if is_hy4_template(s) => HY4_THINK,
        _ => ThinkTags::default(),
    }
}

/// Hy4's template knows `reasoning_effort` `high` | `no_think` only (anything else raises):
/// `enable_thinking: false` (the hh / Qwen switch) and `none` / `minimal` → `no_think`; OpenAI's
/// `low` / `medium` / `high` / `xhigh` / `max` and `enable_thinking: true` → `high`.
/// `preserve_reasoning` (llama-server's switch) sets the template's `preserved_thinking`.
fn hy4_kwargs(kwargs: &mut Map<String, Value>) -> Result<()> {
    let effort = match kwargs.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(e)) => Some(match e.as_str() {
            "no_think" | "none" | "minimal" => "no_think",
            "low" | "medium" | "high" | "xhigh" | "max" => "high",
            other => {
                return Err(bad(format!(
                    "reasoning_effort {other:?}: Hy4 knows none / minimal (no thinking) or low .. max (thinking)"
                )));
            }
        }),
        Some(_) => return Err(bad("reasoning_effort must be a string")),
    };
    let effort = match kwargs.get("enable_thinking") {
        Some(Value::Bool(false)) => Some("no_think"),
        Some(Value::Bool(true)) => Some(effort.filter(|e| *e != "no_think").unwrap_or("high")),
        _ => effort,
    };
    match effort {
        Some(e) => {
            kwargs.insert("reasoning_effort".into(), Value::String(e.into()));
        }
        None => {
            kwargs.remove("reasoning_effort");
        }
    }
    if let Some(Value::Bool(b)) = kwargs.get("preserve_reasoning").cloned() {
        kwargs.entry("preserved_thinking").or_insert(Value::Bool(b));
    }
    Ok(())
}

/// Whether a chat template is Qwen4's (an always-present `Reasoning effort is set to X.` system line).
pub fn is_qwen4_template(src: &str) -> bool {
    src.contains("'Reasoning effort is set to '") && src.contains("preserve_thinking")
}

/// Qwen4's template knows `reasoning_effort` `xhigh` | `high` | `low` | `off` and raises on a
/// conflict with `enable_thinking`. As llama-server v1.1.1: `none` / `off` (request or kwargs) turn
/// thinking off; `preserve_reasoning` sets `preserve_thinking`. hh is more lenient where llama-server
/// answers 400: OpenAI's `minimal` / `medium` / `max` map to `low` / `high` / `xhigh`, and
/// `enable_thinking: false` wins over an effort.
fn qwen4_kwargs(kwargs: &mut Map<String, Value>) -> Result<()> {
    let effort = match kwargs.get("reasoning_effort") {
        None | Some(Value::Null) => None,
        Some(Value::String(e)) => Some(match e.as_str() {
            "none" | "off" => "off",
            "minimal" | "low" => "low",
            "medium" | "high" => "high",
            "xhigh" | "max" => "xhigh",
            other => {
                return Err(bad(format!(
                    "reasoning_effort {other:?}: Qwen4 knows off / low / high / xhigh"
                )));
            }
        }),
        Some(_) => return Err(bad("reasoning_effort must be a string")),
    };
    match (kwargs.get("enable_thinking"), effort) {
        (Some(Value::Bool(false)), _) | (_, Some("off")) => {
            kwargs.insert("enable_thinking".into(), Value::Bool(false));
            kwargs.remove("reasoning_effort");
        }
        (_, Some(e)) => {
            kwargs.insert("reasoning_effort".into(), Value::String(e.into()));
        }
        (_, None) => {}
    }
    if let Some(Value::Bool(b)) = kwargs.get("preserve_reasoning").cloned() {
        kwargs.entry("preserve_thinking").or_insert(Value::Bool(b));
    }
    Ok(())
}

/// The template's keyword arguments of a chat request: `chat_template_kwargs`, the OpenAI
/// `reasoning_effort`, and the per-template adjustments (DSML, Hy4, Qwen4).
pub fn template_kwargs(
    req: &Value,
    template: Option<&str>,
    dsml: bool,
) -> Result<Map<String, Value>> {
    let mut kwargs = chat_kwargs(req)?;
    if dsml {
        dsml_kwargs(&mut kwargs, req)?;
    }
    if template.is_some_and(is_hy4_template) {
        hy4_kwargs(&mut kwargs)?;
    }
    if template.is_some_and(is_qwen4_template) {
        qwen4_kwargs(&mut kwargs)?;
    }
    Ok(kwargs)
}

/// ChatML, for models whose files carry no chat template (llama.cpp's fallback).
pub const CHATML: &str = "{%- for message in messages %}{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>' + '\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}";

fn bad(m: impl Into<String>) -> Error {
    Error::InvalidInput(m.into())
}

/// The per-request adapter `request` names, if any. A model that cannot apply per-request adapters
/// (it decodes on its own device sequence) refuses with `adapter_unsupported` instead of serving
/// the request with the base weights.
fn request_adapter(
    engine: &Engine,
    lease: &Lease,
    model: &dyn Model,
    model_id: &str,
    request: &Value,
) -> Result<Option<Arc<dyn AdapterHook>>> {
    let name = match request.get("adapter") {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::String(name)) => name,
        Some(_) => return Err(bad("adapter must be a string (a configured adapter name)")),
    };
    if !model
        .as_causal_lm()
        .is_some_and(|lm| lm.supports_adapters())
    {
        return Err(bad(format!(
            "adapter_unsupported: model {model_id} runs on the device path, which does not apply \
             per-request adapters (adapter {name:?})"
        )));
    }
    engine.adapter(lease, name).map(Some)
}

/// Merge a variant's default params under the request (request keys win; objects merge).
pub fn merge_defaults(req: &mut Value, defaults: &Value) {
    let (Some(r), Some(d)) = (req.as_object_mut(), defaults.as_object()) else {
        return;
    };
    for (k, v) in d {
        match (r.get_mut(k), v) {
            (Some(Value::Object(ro)), Value::Object(dobj)) => {
                for (dk, dv) in dobj {
                    ro.entry(dk.clone()).or_insert_with(|| dv.clone());
                }
            }
            (Some(_), _) => {}
            (None, v) => {
                r.insert(k.clone(), v.clone());
            }
        }
    }
}

fn get_f32(req: &Value, k: &str) -> Result<Option<f32>> {
    match req.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_f64()
            .map(|f| Some(f as f32))
            .ok_or_else(|| bad(format!("{k} must be a number"))),
    }
}

fn get_i64(req: &Value, k: &str) -> Result<Option<i64>> {
    match req.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_i64()
            .or_else(|| v.as_f64().filter(|f| f.fract() == 0.0).map(|f| f as i64))
            .map(Some)
            .ok_or_else(|| bad(format!("{k} must be an integer"))),
    }
}

fn get_bool(req: &Value, k: &str) -> Result<Option<bool>> {
    match req.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(bad(format!("{k} must be a boolean"))),
    }
}

/// Entries of a request's `samplers` (every one runs for every token, on the model's worker).
const MAX_SAMPLERS: usize = 32;
/// Stop strings of a request, and the bytes of one (every one is searched for after every token).
const MAX_STOPS: usize = 32;
const MAX_STOP_BYTES: usize = 1024;

/// The fields `keys` of the request, each true by default.
fn on_by_default<const N: usize>(request: &Value, keys: [&str; N]) -> Result<[bool; N]> {
    let mut on = [true; N];
    for (on, key) in on.iter_mut().zip(keys) {
        *on = get_bool(request, key)?.unwrap_or(true);
    }
    Ok(on)
}

/// Whether the request uses the prompt cache, allows rounded products, and drafts, if it says so
/// ([`crate::engine::Job`]).
fn switches(request: &Value) -> Result<(bool, bool, Option<bool>)> {
    let [cached, fast] = on_by_default(request, ["cache_prompt", "fast"])?;
    Ok((cached, fast, get_bool(request, "speculative")?))
}

/// Sampling parameters of a request over the model's defaults.
pub fn sampling_params(req: &Value, defaults: &SamplingParams) -> Result<SamplingParams> {
    let mut p = defaults.clone();
    if let Some(v) = get_f32(req, "temperature")? {
        p.temperature = v;
    }
    if let Some(v) = get_f32(req, "top_p")? {
        p.top_p = v;
    }
    if let Some(v) = get_i64(req, "top_k")? {
        p.top_k = i32::try_from(v).map_err(|_| bad("top_k out of range"))?;
    }
    if let Some(v) = get_f32(req, "min_p")? {
        p.min_p = v;
    }
    if let Some(v) = get_i64(req, "min_keep")? {
        p.min_keep = usize::try_from(v).map_err(|_| bad("min_keep must be >= 0"))?;
    }
    if let Some(v) = get_f32(req, "repeat_penalty")? {
        p.repeat_penalty = v;
    }
    if let Some(v) = get_i64(req, "repeat_last_n")? {
        p.repeat_last_n = i32::try_from(v).map_err(|_| bad("repeat_last_n out of range"))?;
    }
    if let Some(v) = get_f32(req, "presence_penalty")? {
        p.presence_penalty = v;
    }
    if let Some(v) = get_f32(req, "frequency_penalty")? {
        p.frequency_penalty = v;
    }
    match get_i64(req, "seed")? {
        Some(s) if s >= 0 => p.seed = Some((s as u64 & 0xFFFF_FFFF) as u32),
        _ => p.seed = None,
    }
    if let Some(Value::Array(a)) = req.get("samplers") {
        if a.len() > MAX_SAMPLERS {
            return Err(bad(format!("at most {MAX_SAMPLERS} samplers")));
        }
        p.samplers = a
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad("samplers must be strings"))
            })
            .collect::<Result<_>>()?;
    }
    p.validate()?;
    Ok(p)
}

/// `stop`: a string or up to [`MAX_STOPS`] strings of at most [`MAX_STOP_BYTES`] each.
pub fn stop_strings(req: &Value) -> Result<Vec<String>> {
    let v: Vec<String> = match req.get("stop") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) if a.len() > MAX_STOPS => {
            return Err(bad(format!("at most {MAX_STOPS} stop strings")));
        }
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| {
                s.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad("stop must be strings"))
            })
            .collect::<Result<_>>()?,
        Some(_) => return Err(bad("stop must be a string or an array of strings")),
    };
    if v.iter().any(|stop| stop.len() > MAX_STOP_BYTES) {
        return Err(bad(format!(
            "a stop string may hold at most {MAX_STOP_BYTES} bytes"
        )));
    }
    Ok(v.into_iter().filter(|s| !s.is_empty()).collect())
}

/// OpenAI message content: a string, null, or parts: text parts joined with `\n`, an image part
/// as the media marker with no newline before or after it (llama.cpp `concat_content_parts`).
/// With `blocks` (the DeepSeek-V4.1 template, llama.cpp `render_message_to_json_deepseek_v4_1`):
/// every part is a content block, markers included, and the template joins blocks with `\n\n`.
/// Other media are not supported.
fn message_content(v: Option<&Value>, blocks: bool) -> Result<Option<String>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            let mut last_media = false;
            let mut first = true;
            for p in parts {
                let sep = blocks && !std::mem::replace(&mut first, false);
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if sep {
                            text.push_str("\n\n");
                        } else if !blocks && !last_media && !text.is_empty() {
                            text.push('\n');
                        }
                        last_media = false;
                        text.push_str(p.get("text").and_then(Value::as_str).unwrap_or_default());
                    }
                    Some("image_url") => {
                        if sep {
                            text.push_str("\n\n");
                        }
                        text.push_str(crate::media::marker());
                        last_media = true;
                    }
                    Some(t) => {
                        return Err(Error::Unsupported(format!(
                            "content part type {t:?} (text and image_url only in this engine version)"
                        )));
                    }
                    None => return Err(bad("content part without a type")),
                }
            }
            Ok(Some(text))
        }
        Some(_) => Err(bad(
            "message content must be a string, null or an array of parts",
        )),
    }
}

/// Parse OpenAI `messages` (`blocks`: content parts are template blocks joined with `\n\n`, see
/// [`message_content`]).
pub fn chat_messages(req: &Value, blocks: bool) -> Result<Vec<ChatMessage>> {
    let arr = req
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| bad("messages must be an array"))?;
    if arr.is_empty() {
        return Err(bad("messages must not be empty"));
    }
    arr.iter()
        .map(|m| {
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .ok_or_else(|| bad("message without a role"))?;
            let s = |k: &str| m.get(k).and_then(Value::as_str).map(str::to_string);
            Ok(ChatMessage {
                role: role.to_string(),
                content: message_content(m.get("content"), blocks)?,
                tool_calls: m.get("tool_calls").filter(|v| !v.is_null()).cloned(),
                tool_call_id: s("tool_call_id"),
                reasoning_content: s("reasoning_content"),
                name: s("name"),
            })
        })
        .collect()
}

/// What the constraint should enforce.
#[derive(Debug, Clone, PartialEq)]
pub enum ConstraintSpec {
    /// A registered constraint kind and its spec.
    Kind(&'static str, Value),
    /// Tool calls, with the parser's grammar (lazy when `auto`).
    Tools { grammar: String, required: bool },
}

/// `response_format` (+ llama.cpp's top-level `json_schema`) as a constraint.
pub fn response_format(req: &Value) -> Result<Option<ConstraintSpec>> {
    if let Some(s) = req.get("json_schema").filter(|v| !v.is_null()) {
        return Ok(Some(ConstraintSpec::Kind("json_schema", s.clone())));
    }
    if req.get("grammar").is_some_and(|g| !g.is_null()) {
        return Err(Error::Unsupported(
            "GBNF `grammar` is not supported; use response_format {type: lark | regex | json_schema}".into(),
        ));
    }
    let Some(rf) = req.get("response_format").filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    let ty = rf
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| bad("response_format.type is required"))?;
    Ok(match ty {
        "text" => None,
        "json_object" => Some(ConstraintSpec::Kind(
            "json_schema",
            rf.get("schema")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type": "object"})),
        )),
        "json_schema" => {
            let js = rf
                .get("json_schema")
                .ok_or_else(|| bad("response_format.json_schema is required"))?;
            let schema = js
                .get("schema")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({}));
            Some(ConstraintSpec::Kind("json_schema", schema))
        }
        "regex" => Some(ConstraintSpec::Kind(
            "regex",
            rf.get("regex")
                .cloned()
                .ok_or_else(|| bad("response_format.regex is required"))?,
        )),
        "lark" | "grammar" => Some(ConstraintSpec::Kind(
            "lark",
            rf.get("lark")
                .or_else(|| rf.get("grammar"))
                .cloned()
                .ok_or_else(|| bad("response_format.lark is required"))?,
        )),
        other => return Err(bad(format!("unknown response_format type {other:?}"))),
    })
}

/// How tool calls are handled for one request.
#[derive(Clone)]
pub struct ToolMode {
    pub tools: Value,
    pub parser: &'static dyn ToolCallParser,
    /// `none`: tools are rendered but calls are not parsed.
    pub parse: bool,
}

impl std::fmt::Debug for ToolMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolMode")
            .field("parser", &self.parser.id())
            .field("parse", &self.parse)
            .finish()
    }
}

/// The stop for an answer whose calls repeat, for a request with tools.
fn repeat_stop(
    tools: Option<&ToolMode>,
    options: &crate::config::ServerOptions,
    model: &dyn Model,
) -> Option<RepeatStop> {
    let tags = tools?.parser.call_tags();
    let limits = RepeatLimits {
        repeated: options.max_repeated_calls,
        calls: options.max_calls,
    };
    let is_special = tokenizer_of(model).is_some_and(|tokenizer| {
        let id = tokenizer.token_to_id(tags.1);
        id.is_some_and(|id| tokenizer.is_special(id))
    });
    Some(RepeatStop::new(limits, tags, is_special))
}

/// `chat_template_kwargs` plus a top-level `reasoning_effort` (the kwarg wins), as llama-server's
/// `oaicompat_chat_params_parse` passes them to the template.
pub fn chat_kwargs(req: &Value) -> Result<Map<String, Value>> {
    let mut kwargs: Map<String, Value> = match req.get("chat_template_kwargs") {
        None | Some(Value::Null) => Map::new(),
        Some(Value::Object(m)) => m.clone(),
        Some(_) => return Err(bad("chat_template_kwargs must be an object")),
    };
    if let Some(e) = req.get("reasoning_effort").filter(|v| v.is_string()) {
        kwargs
            .entry("reasoning_effort".to_string())
            .or_insert_with(|| e.clone());
    }
    Ok(kwargs)
}

/// `tools` + `tool_choice` → (tool mode, constraint) for a request to `model`, whose context is `ctx`.
pub fn tool_choice(
    req: &Value,
    ctx: &ModelCtx,
    model: &dyn Model,
) -> Result<(Option<ToolMode>, Option<ConstraintSpec>)> {
    let tools = match req.get("tools") {
        None | Some(Value::Null) => return Ok((None, None)),
        Some(Value::Array(a)) if a.is_empty() => return Ok((None, None)),
        Some(t @ Value::Array(_)) => t.clone(),
        Some(_) => return Err(bad("tools must be an array")),
    };
    let parser = ctx.tool_parser.ok_or_else(|| {
        Error::Unsupported("this model's chat template has no known tool-call format".into())
    })?;
    let parallel = get_bool(req, "parallel_tool_calls")?.unwrap_or(true);
    let (parse, only, required) = match req.get("tool_choice") {
        None | Some(Value::Null) => (true, None, false),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => (true, None, false),
            "none" => (false, None, false),
            "required" => (true, None, true),
            o => return Err(bad(format!("unknown tool_choice {o:?}"))),
        },
        Some(o @ Value::Object(_)) => {
            let name = o
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| bad("tool_choice.function.name is required"))?;
            (true, Some(name.to_string()), true)
        }
        Some(_) => return Err(bad("tool_choice must be a string or an object")),
    };
    let constraint = if parse {
        Some(ConstraintSpec::Tools {
            grammar: parser.grammar(&ctx.grammar(model)?, &tools, only.as_deref(), parallel)?,
            required,
        })
    } else {
        None
    };
    Ok((
        Some(ToolMode {
            tools,
            parser,
            parse,
        }),
        constraint,
    ))
}

/// Build the request's constraint state (`starts_in_think`: the prompt opened a thinking block,
/// so the constraint waits for `</think>`).
pub fn build_constraint(
    spec: &ConstraintSpec,
    env: &GrammarEnv,
    starts_in_think: bool,
    trigger: &str,
    think: ThinkTags,
) -> Result<Box<dyn ConstraintState>> {
    let after = starts_in_think.then_some(think.close);
    match spec {
        ConstraintSpec::Kind(kind, value) => {
            let c = ConstraintRegistry::require(kind)?;
            let first = c.start(value, env)?;
            if !starts_in_think {
                return Ok(first);
            }
            let value = value.clone();
            let mut first = Some(first);
            Ok(Box::new(Lazy::new(
                env.clone(),
                None,
                after,
                Box::new(move |e: &GrammarEnv| match first.take() {
                    Some(f) => Ok(f),
                    None => c.start(&value, e),
                }),
            )?))
        }
        ConstraintSpec::Tools { grammar, required } => {
            let required = *required;
            let compile = move |env: &GrammarEnv, grammar: &str| {
                let state = env.compile_lark(grammar)?;
                Ok::<_, Error>(if required {
                    state
                } else {
                    state.with_break_off()
                })
            };
            let first = compile(env, grammar)?;
            if required && !starts_in_think {
                return Ok(Box::new(first));
            }
            let grammar = grammar.clone();
            let mut first = Some(first);
            let trig = if required { None } else { Some(trigger) };
            Ok(Box::new(Lazy::new(
                env.clone(),
                trig,
                after,
                Box::new(move |e: &GrammarEnv| match first.take() {
                    Some(f) => Ok(Box::new(f) as Box<dyn ConstraintState>),
                    None => Ok(Box::new(compile(e, &grammar)?)),
                }),
            )?))
        }
    }
}

/// Everything the response side needs to know about a prepared request.
#[derive(Debug)]
pub struct Meta {
    pub request_id: u64,
    /// The model name the client asked for (echoed).
    pub model: String,
    pub created: u64,
    pub prompt_tokens: usize,
    pub starts_in_think: bool,
    /// The template's thinking tags.
    pub think: ThinkTags,
    pub stops: Vec<String>,
    pub tools: Option<ToolMode>,
    pub logprobs: bool,
    pub top_logprobs: usize,
    pub seed: u32,
    /// The limit of tool calls in this answer (0 = none).
    pub max_calls: usize,
    pub submitted: Instant,
    /// The model scheduler's wait and the load this request caused (`timings.sched_wait_ms`,
    /// `timings.load_ms`).
    pub sched_wait: Option<std::time::Duration>,
    pub load: Option<std::time::Duration>,
}

/// The streaming observer: detokenises, sends token events, stops on stop strings or a gone
/// client.
struct StreamObserver {
    model: Arc<dyn Model>,
    detok: Detokenizer,
    /// Special tokens whose text is output anyway (thinking / tool-call markup), as llama-server's
    /// `preserved_tokens`.
    preserved: Vec<TokenId>,
    tx: UnboundedSender<Event>,
    stops: Vec<String>,
    tail: String,
    max_stop: usize,
    /// Set for a request with tools.
    repeats: Option<RepeatStop>,
}

impl TokenObserver for StreamObserver {
    fn on_token(&mut self, t: &Sampled, eog: bool) -> Control {
        let (piece, special, top) = match tokenizer_of(self.model.as_ref()) {
            Some(tok) => {
                let top = t
                    .top
                    .iter()
                    .map(|l| (*l, tok.token_bytes(l.id).unwrap_or_default()))
                    .collect();
                (
                    tok.token_bytes(t.id).unwrap_or_default(),
                    tok.is_special(t.id),
                    top,
                )
            }
            None => (Vec::new(), true, Vec::new()),
        };
        let text = if eog || (special && !self.preserved.contains(&t.id)) {
            String::new()
        } else {
            self.detok.push(t.id, &piece)
        };
        let repeats = match &mut self.repeats {
            Some(repeats) => repeats.push(&text, special && !eog),
            None => Ok(false),
        };
        let mut stop = false;
        if !self.stops.is_empty() && !text.is_empty() {
            self.tail.push_str(&text);
            stop = self.stops.iter().any(|s| self.tail.contains(s.as_str()));
            let keep = self.max_stop * 4 + 16;
            if self.tail.len() > 2 * keep {
                let mut cut = self.tail.len() - keep;
                while !self.tail.is_char_boundary(cut) {
                    cut += 1;
                }
                self.tail.drain(..cut);
            }
        }
        let ev = Event::Token(TokenEvent {
            id: t.id,
            text,
            piece,
            logprob: t.logprob,
            top,
            eog,
            forced: t.forced,
            at: Instant::now(),
        });
        let gone = self.tx.send(ev).is_err();
        let is_full = repeats.unwrap_or_else(|error| {
            tracing::warn!("{error}");
            let _ = self.tx.send(Event::Failed(error));
            true
        });
        if gone || stop || is_full {
            Control::Stop
        } else {
            Control::Continue
        }
    }
}

/// A prepared request: the job for the worker and the response metadata.
pub struct Prepared {
    pub job: Job,
    pub meta: Meta,
    pub events: UnboundedReceiver<Event>,
}

impl std::fmt::Debug for Prepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Prepared")
            .field("job", &self.job)
            .field("meta", &self.meta)
            .finish()
    }
}

/// Which endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endpoint {
    Chat,
    Completions,
}

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The prompt of a `/v1/completions` request: a string, one-string array, or token ids.
fn completion_prompt(req: &Value, tok: &dyn konyok_tokenizer::Tokenizer) -> Result<Vec<TokenId>> {
    match req.get("prompt") {
        Some(Value::String(s)) => tok.encode(s, true),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => {
            tok.encode(a[0].as_str().unwrap_or_default(), true)
        }
        Some(Value::Array(a)) if !a.is_empty() && a.iter().all(Value::is_u64) => a
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|i| TokenId::try_from(i).ok())
                    .filter(|&i| (i as usize) < tok.vocab_size())
                    .ok_or_else(|| bad("prompt token id out of range"))
            })
            .collect(),
        Some(Value::Array(_)) => Err(Error::Unsupported(
            "several prompts in one request (n > 1) are not supported".into(),
        )),
        _ => Err(bad("prompt must be a string or an array of token ids")),
    }
}

/// DeepSeek-V4.1 (DSML template) request adjustments, as llama.cpp
/// `common_chat_params_init_deepseek_v3_2` (V4.1): `reasoning_effort` minimal -> low,
/// xhigh -> max, medium -> the template default; the JSON schema of `response_format` goes to the
/// template as `response_format` (rendered into the system turn).
fn dsml_kwargs(kwargs: &mut Map<String, Value>, req: &Value) -> Result<()> {
    if let Some(Value::String(e)) = kwargs.get("reasoning_effort").cloned() {
        match e.as_str() {
            "minimal" => {
                kwargs.insert("reasoning_effort".into(), Value::String("low".into()));
            }
            "xhigh" => {
                kwargs.insert("reasoning_effort".into(), Value::String("max".into()));
            }
            "medium" => {
                kwargs.remove("reasoning_effort");
            }
            _ => {}
        }
    }
    let keep = match kwargs.get("preserve_reasoning") {
        Some(Value::Bool(b)) => *b,
        _ => true,
    };
    for (k, v) in [
        ("preserve_thinking", keep),
        ("clear_thinking", !keep),
        ("truncate_history_thinking", !keep),
        ("drop_thinking", !keep),
    ] {
        kwargs.entry(k.to_string()).or_insert(Value::Bool(v));
    }
    if !kwargs.contains_key("response_format")
        && let Some(ConstraintSpec::Kind("json_schema", schema)) = response_format(req)?
    {
        kwargs.insert("response_format".into(), schema);
    }
    Ok(())
}

/// The request's sampling parameters and the tokens that end its generation: with
/// `ignore_eos` the model's end-of-generation tokens are banned and none ends it.
fn request_sampling(request: &Value, ctx: &ModelCtx) -> Result<(SamplingParams, Vec<TokenId>)> {
    let mut params = sampling_params(request, &ctx.sampling)?;
    let ignore_eos = get_bool(request, "ignore_eos")?.unwrap_or(false);
    if ignore_eos {
        let mut ban = ctx.eog.clone();
        ban.sort_unstable();
        ban.dedup();
        params.ban = ban;
    }
    let end_tokens = if ignore_eos {
        Vec::new()
    } else {
        ctx.eog.clone()
    };
    Ok((params, end_tokens))
}

/// Prepare a request (blocking; call inside `guard::catch` on the blocking pool).
pub fn prepare(
    engine: &Arc<Engine>,
    lease: Lease,
    req: &Value,
    model_name: &str,
    endpoint: Endpoint,
    images: Vec<Vec<u8>>,
) -> Result<Prepared> {
    if get_i64(req, "n")?.is_some_and(|n| n != 1) {
        return Err(Error::Unsupported("n != 1 is not supported".into()));
    }
    let ctx: Arc<ModelCtx> = engine.ctx(&lease)?;
    let model = lease
        .model_arc()
        .ok_or_else(|| Error::Internal("lease without a model".into()))?;
    let tok = tokenizer_of(model.as_ref())
        .ok_or_else(|| Error::Unsupported(format!("model {} is not a causal LM", ctx.id)))?;
    let (mut params, end_tokens) = request_sampling(req, &ctx)?;
    match endpoint {
        Endpoint::Chat => {
            params.logprobs = get_bool(req, "logprobs")?.unwrap_or(false);
            let top = get_i64(req, "top_logprobs")?.unwrap_or(0);
            params.top_logprobs =
                usize::try_from(top).map_err(|_| bad("top_logprobs must be >= 0"))?;
        }
        Endpoint::Completions => match req.get("logprobs") {
            None | Some(Value::Null) | Some(Value::Bool(false)) => {}
            Some(Value::Bool(true)) => params.logprobs = true,
            Some(Value::Number(n)) => {
                params.logprobs = true;
                params.top_logprobs = n
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| bad("logprobs must be >= 0"))?;
            }
            Some(_) => return Err(bad("logprobs must be a number")),
        },
    }
    if params.top_logprobs > 0 {
        params.logprobs = true;
    }
    let stops = stop_strings(req)?;
    let think = think_tags_for_template(ctx.template.as_ref().map(|t| t.source()));
    let mut media: Vec<konyok_graph::MediaSpan> = Vec::new();
    let (prompt, starts_in_think, tools, mut constraint) = match endpoint {
        Endpoint::Chat => {
            let dsml = ctx.tool_parser.is_some_and(|p| p.id() == "deepseek_dsml");
            let v41 = ctx
                .template
                .as_ref()
                .is_some_and(|t| t.source().contains("\u{ff5c}DSML\u{ff5c} calls>"));
            let messages = chat_messages(req, v41)?;
            let (tools, tool_constraint) = tool_choice(req, &ctx, model.as_ref())?;
            let kwargs = template_kwargs(req, ctx.template.as_ref().map(|t| t.source()), dsml)?;
            let opts = ChatOptions {
                add_generation_prompt: true,
                tools: tools.as_ref().map(|t| t.tools.clone()),
                kwargs,
                bos_token: ctx.bos_text.clone(),
                eos_token: ctx.eos_text.clone(),
                add_bos: ctx.adds_bos,
                add_eos: false,
                now: None,
            };
            let text = match &ctx.template {
                Some(t) => t.render(&messages, &opts)?,
                None => ChatTemplate::new(CHATML)?.render(&messages, &opts)?,
            };
            let in_think = text.trim_end_matches(['\n', ' ']).ends_with(think.open);
            let rf = response_format(req)?;
            let c = match (&tool_constraint, rf) {
                (Some(ConstraintSpec::Tools { required: true, .. }), _) => tool_constraint,
                (_, Some(rf)) => Some(rf),
                (tc, None) => tc.clone(),
            };
            let prompt = if images.is_empty() {
                tok.encode(&text, true)?
            } else {
                media_prompt_within(model.as_ref(), tok, &text, &images, &mut media, ctx.n_ctx)?
            };
            (prompt, in_think, tools, c)
        }
        Endpoint::Completions => {
            let p = completion_prompt(req, tok)?;
            (p, false, None, response_format(req)?)
        }
    };
    if prompt.is_empty() {
        return Err(bad("the prompt is empty"));
    }
    if prompt.len() >= ctx.n_ctx {
        return Err(bad(format!(
            "the prompt has {} tokens; the context size is {}",
            prompt.len(),
            ctx.n_ctx
        )));
    }
    let room = ctx.n_ctx - prompt.len();
    let asked = get_i64(req, "max_completion_tokens")?
        .or(get_i64(req, "max_tokens")?)
        .or(get_i64(req, "n_predict")?)
        .filter(|&n| n >= 0);
    let most = engine.options.limits.max_output_tokens.unwrap_or(room);
    let max_tokens = match asked {
        Some(n) => usize::try_from(n).unwrap_or(usize::MAX),
        None => engine.options.default_max_tokens.unwrap_or(room),
    }
    .min(room)
    .min(most);
    let adapter = request_adapter(engine, &lease, model.as_ref(), &ctx.id, req)?;
    let trigger = tools.as_ref().map_or("<tool_call>", |t| t.parser.trigger());
    let state = match constraint.take() {
        Some(spec) => {
            let env = ctx.grammar(model.as_ref())?;
            Some(build_constraint(
                &spec,
                &env,
                starts_in_think,
                trigger,
                think,
            )?)
        }
        None => None,
    };
    let sampler = if media.is_empty() {
        Sampler::new(params.clone(), &prompt)?
    } else {
        let mut text = Vec::with_capacity(prompt.len());
        let mut at = 0;
        for m in &media {
            text.extend_from_slice(&prompt[at..m.at]);
            at = m.at + m.media.n_tokens;
        }
        text.extend_from_slice(&prompt[at..]);
        Sampler::new(params.clone(), &text)?
    };
    let seed = sampler.seed();
    let (tx, rx) = unbounded_channel();
    let max_stop = stops.iter().map(String::len).max().unwrap_or(0);
    let parser_preserved: &[&str] = tools
        .as_ref()
        .map_or(&["</tool_call>"], |t| t.parser.preserved());
    let preserved = [think.open, think.close, trigger]
        .iter()
        .chain(parser_preserved)
        .filter_map(|t| tok.token_to_id(t))
        .collect();
    let observer = StreamObserver {
        model: model.clone(),
        detok: Detokenizer::new(),
        preserved,
        tx: tx.clone(),
        stops: stops.clone(),
        tail: String::new(),
        max_stop,
        repeats: repeat_stop(tools.as_ref(), &engine.options, model.as_ref()),
    };
    let mut chain = SamplerChain::new(sampler, end_tokens).with_observer(Box::new(observer));
    if let Some(s) = state {
        chain = chain.with_constraint(s);
    }
    let id = engine.next_id();
    let (use_prompt_cache, fast, speculative) = switches(req)?;
    let meta = Meta {
        request_id: id,
        model: model_name.to_string(),
        created: now_unix(),
        prompt_tokens: prompt.len(),
        starts_in_think,
        think,
        stops,
        tools,
        logprobs: params.logprobs,
        top_logprobs: params.top_logprobs,
        seed,
        max_calls: engine.options.max_calls,
        submitted: Instant::now(),
        sched_wait: lease.sched_wait(),
        load: lease.loaded_in(),
    };
    Ok(Prepared {
        job: Job {
            id,
            lease,
            prompt,
            media,
            max_tokens,
            selector: Box::new(chain),
            adapter,
            use_prompt_cache,
            speculative,
            fast,
            events: tx,
        },
        meta,
        events: rx,
    })
}

/// The prompt of a rendered chat with images (llama.cpp `mtmd_tokenize`): the text between media
/// markers tokenized piece by piece (special tokens parsed; BOS only at the start), each marker
/// replaced by the image's rows (an [`konyok_media::Media`] from the model's vision encoder,
/// [`Model::as_vision`]), one [`konyok_graph::MediaSpan`] per image in `media`: per image its `lead`
/// tokens, `n_tokens` × `pad` (the span's `at` = the first of them), its `tail` tokens.
pub fn media_prompt(
    model: &dyn Model,
    tok: &dyn konyok_tokenizer::Tokenizer,
    text: &str,
    images: &[Vec<u8>],
    media: &mut Vec<konyok_graph::MediaSpan>,
) -> Result<Vec<TokenId>> {
    media_prompt_within(model, tok, text, images, media, usize::MAX)
}

/// [`media_prompt`] that stops before the next image once the prompt has `limit` tokens, so
/// images that cannot fit the context are not decoded.
fn media_prompt_within(
    model: &dyn Model,
    tokenizer: &dyn konyok_tokenizer::Tokenizer,
    text: &str,
    images: &[Vec<u8>],
    media: &mut Vec<konyok_graph::MediaSpan>,
    limit: usize,
) -> Result<Vec<TokenId>> {
    let vision = model
        .as_vision()
        .ok_or_else(|| Error::Unsupported("image input is not supported by this model".into()))?;
    let pieces: Vec<&str> = text.split(crate::media::marker()).collect();
    if pieces.len() != images.len() + 1 {
        return Err(bad(format!(
            "{} image parts but {} media markers in the rendered prompt",
            images.len(),
            pieces.len() - 1
        )));
    }
    let first = media.len();
    let mut prompt = Vec::new();
    for (i, piece) in pieces.iter().enumerate() {
        if i == 0 {
            prompt = tokenizer.encode(piece, true)?;
        } else if !piece.is_empty() {
            prompt.extend(tokenizer.encode(piece, false)?);
        }
        if let Some(bytes) = images.get(i) {
            if prompt.len() >= limit {
                return Err(bad(format!(
                    "the prompt has more tokens than the context size {limit} after {i} of {} images",
                    images.len()
                )));
            }
            let m = vision.prepare(bytes)?;
            prompt.extend_from_slice(&m.lead);
            let at = prompt.len();
            prompt.extend(std::iter::repeat_n(m.pad, m.n_tokens));
            prompt.extend_from_slice(&m.tail);
            media.push(konyok_graph::MediaSpan {
                at,
                media: std::sync::Arc::new(m),
            });
        }
    }
    let spans = &media[first..];
    let laid: usize = spans.iter().map(|s| s.media.n_tokens).sum();
    let pads = prompt
        .iter()
        .filter(|t| spans.iter().any(|s| s.media.pad == **t))
        .count();
    if pads > laid {
        return Err(typed_placeholder(tokenizer, &prompt, spans));
    }
    Ok(prompt)
}

/// Task V12-15b (H, konyok-modeldef.md "m3e rows"): the error of a prompt whose text holds
/// an image placeholder id the user typed (e.g. `<|image_pad|>` in a message), which
/// [`media_prompt`] found by count (more pad ids than its `spans` laid out).
///
///
fn typed_placeholder(
    tok: &dyn konyok_tokenizer::Tokenizer,
    prompt: &[TokenId],
    spans: &[konyok_graph::MediaSpan],
) -> Error {
    for (i, t) in prompt.iter().enumerate() {
        let holders: Vec<&konyok_graph::MediaSpan> =
            spans.iter().filter(|s| s.media.pad == *t).collect();
        let laid_out = holders
            .iter()
            .any(|s| i >= s.at && i < s.at + s.media.n_tokens);
        if holders.is_empty() || laid_out {
            continue;
        }
        let piece = tok
            .decode(std::slice::from_ref(t), false)
            .unwrap_or_else(|_| format!("<id {t}>"));
        return bad(format!(
            "the prompt text contains the image placeholder {piece:?} (token {t}) \
             at prompt position {i}; images are sent as image parts"
        ));
    }
    bad("the prompt text contains an image placeholder")
}

/// A piece of output for the client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Delta {
    Reasoning(String),
    Content(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Think,
    Content,
    Tool,
}

/// Longest suffix of `s` that is a proper prefix of `marker` (bytes to hold back).
fn partial_suffix(s: &str, marker: &str) -> usize {
    let max = marker.len().saturating_sub(1).min(s.len());
    (1..=max)
        .rev()
        .find(|&n| s.is_char_boundary(s.len() - n) && marker.starts_with(&s[s.len() - n..]))
        .unwrap_or(0)
}

fn trailing_ws(s: &str) -> usize {
    s.len() - s.trim_end().len()
}

/// Splits raw output into reasoning, content and tool-call text, incrementally.
#[derive(Debug)]
pub struct TextPipeline {
    stops: Vec<String>,
    raw: String,
    fed: usize,
    stopped: bool,
    /// Raw mode (`/v1/completions`): no reasoning / tool split.
    raw_mode: bool,
    phase: Phase,
    buf: String,
    content_started: bool,
    reasoning_started: bool,
    trigger: Option<String>,
    think: ThinkTags,
    /// The trigger also ends a thinking block (DSML, Hy4).
    pub think_ends_at_trigger: bool,
    /// Content from the tool-call trigger on.
    pub tool_text: String,
    /// Everything emitted as content (non-stream responses and the parser).
    pub content: String,
    pub reasoning: String,
}

impl TextPipeline {
    /// `starts_in_think`: output begins inside a thinking block; `trigger`: the tool-call
    /// opener when calls are parsed.
    pub fn new(
        stops: Vec<String>,
        starts_in_think: bool,
        trigger: Option<&str>,
        raw_mode: bool,
    ) -> Self {
        TextPipeline {
            stops,
            raw: String::new(),
            fed: 0,
            stopped: false,
            raw_mode,
            phase: if starts_in_think && !raw_mode {
                Phase::Think
            } else {
                Phase::Content
            },
            buf: String::new(),
            content_started: false,
            reasoning_started: false,
            trigger: trigger.map(str::to_string),
            think: ThinkTags::default(),
            think_ends_at_trigger: trigger
                .is_some_and(|t| t.contains("DSML") || t.contains(":opensource")),
            tool_text: String::new(),
            content: String::new(),
            reasoning: String::new(),
        }
    }

    /// Thinking tags other than `<think>` / `</think>` (the template's).
    pub fn with_think_tags(mut self, t: ThinkTags) -> Self {
        self.think = t;
        self
    }

    /// The raw text so far (after stop-string cuts).
    pub fn raw(&self) -> &str {
        &self.raw
    }

    /// A stop string was hit.
    pub fn stopped(&self) -> bool {
        self.stopped
    }

    /// Add generated text; returns what can be shown now.
    pub fn push(&mut self, text: &str) -> Vec<Delta> {
        if self.stopped || text.is_empty() {
            return Vec::new();
        }
        self.raw.push_str(text);
        let from = self
            .fed
            .saturating_sub(self.stops.iter().map(String::len).max().unwrap_or(0));
        let hit = self
            .stops
            .iter()
            .filter_map(|s| {
                let mut f = from;
                while !self.raw.is_char_boundary(f) {
                    f -= 1;
                }
                self.raw[f..].find(s.as_str()).map(|p| f + p)
            })
            .min();
        let safe = match hit {
            Some(p) => {
                self.raw.truncate(p);
                self.stopped = true;
                p
            }
            None => {
                let hold = self
                    .stops
                    .iter()
                    .map(|s| partial_suffix(&self.raw, s))
                    .max()
                    .unwrap_or(0);
                self.raw.len() - hold
            }
        };
        let mut out = Vec::new();
        if safe > self.fed {
            let piece = self.raw[self.fed..safe].to_string();
            self.fed = safe;
            self.feed(&piece, false, &mut out);
        }
        out
    }

    /// End of generation: flush everything held back.
    pub fn finish(&mut self) -> Vec<Delta> {
        let mut out = Vec::new();
        let rest = self.raw[self.fed..].to_string();
        self.fed = self.raw.len();
        self.feed(&rest, true, &mut out);
        out
    }

    fn emit_reasoning(&mut self, s: &str, out: &mut Vec<Delta>) {
        let s = if self.reasoning_started {
            s
        } else {
            s.trim_start()
        };
        if s.is_empty() {
            return;
        }
        self.reasoning_started = true;
        self.reasoning.push_str(s);
        out.push(Delta::Reasoning(s.to_string()));
    }

    fn emit_content(&mut self, s: &str, out: &mut Vec<Delta>) {
        let s = if self.content_started || self.raw_mode {
            s
        } else {
            s.trim_start()
        };
        if s.is_empty() {
            return;
        }
        self.content_started = true;
        self.content.push_str(s);
        out.push(Delta::Content(s.to_string()));
    }

    fn feed(&mut self, s: &str, last: bool, out: &mut Vec<Delta>) {
        if self.raw_mode {
            self.emit_content(s, out);
            return;
        }
        self.buf.push_str(s);
        let (open, close) = (self.think.open, self.think.close);
        loop {
            match self.phase {
                Phase::Think => {
                    if let Some(trig) = self.trigger.clone()
                        && self.think_ends_at_trigger
                        && let Some(i) = self.buf.find(&trig)
                        && self.buf.find(close).is_none_or(|j| i < j)
                    {
                        let r = self.buf[..i].trim_end().to_string();
                        self.emit_reasoning(&r, out);
                        self.tool_text = self.buf[i..].to_string();
                        self.buf.clear();
                        self.phase = Phase::Tool;
                        return;
                    }
                    if let Some(i) = self.buf.find(close) {
                        let r = self.buf[..i].trim_end().to_string();
                        self.emit_reasoning(&r, out);
                        self.buf.drain(..i + close.len());
                        self.phase = Phase::Content;
                        continue;
                    }
                    let n = if last {
                        self.buf.len()
                    } else {
                        let mut hold = partial_suffix(&self.buf, close);
                        if self.think_ends_at_trigger
                            && let Some(t) = self.trigger.as_deref()
                        {
                            hold = hold.max(partial_suffix(&self.buf, t));
                        }
                        let n = self.buf.len() - hold;
                        n - trailing_ws(&self.buf[..n])
                    };
                    let r: String = self.buf.drain(..n).collect();
                    let r = if last { r.trim_end().to_string() } else { r };
                    self.emit_reasoning(&r, out);
                    return;
                }
                Phase::Content => {
                    if !self.content_started {
                        let t = self.buf.trim_start();
                        if t.starts_with(open) {
                            let skip = self.buf.len() - t.len() + open.len();
                            self.buf.drain(..skip);
                            self.phase = Phase::Think;
                            continue;
                        }
                        if !last && !t.is_empty() && open.starts_with(t) {
                            return;
                        }
                    }
                    if let Some(trig) = self.trigger.clone()
                        && let Some(i) = self.buf.find(&trig)
                    {
                        let c = self.buf[..i].trim_end().to_string();
                        self.emit_content(&c, out);
                        self.tool_text = self.buf[i..].to_string();
                        self.buf.clear();
                        self.phase = Phase::Tool;
                        return;
                    }
                    let n = if last {
                        self.buf.len()
                    } else {
                        let t = self
                            .trigger
                            .as_deref()
                            .map_or(0, |t| partial_suffix(&self.buf, t));
                        let n = self.buf.len() - t;
                        n - trailing_ws(&self.buf[..n])
                    };
                    let c: String = self.buf.drain(..n).collect();
                    let c = if last { c.trim_end().to_string() } else { c };
                    self.emit_content(&c, out);
                    return;
                }
                Phase::Tool => {
                    self.tool_text.push_str(&self.buf);
                    self.buf.clear();
                    return;
                }
            }
        }
    }

    pub fn parsed(&self, tools: Option<&ToolMode>) -> Result<ParsedOutput> {
        match tools.filter(|t| t.parse) {
            Some(t) if !self.tool_text.is_empty() => {
                let p = t.parser.parse(&self.tool_text, &t.tools)?;
                let mut content = self.content.clone();
                if let Some(rest) = p.content {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&rest);
                }
                Ok(ParsedOutput {
                    content: (!content.is_empty()).then_some(content),
                    tool_calls: p.tool_calls,
                })
            }
            _ => {
                let mut content = self.content.clone();
                content.push_str(&self.tool_text);
                Ok(ParsedOutput {
                    content: Some(content),
                    tool_calls: Vec::new(),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4 (unsloth and ggml-org GGUF templates): the prompt of every request equals llama-server
    /// v1.1.1 `/apply-template` of the same request (thinking levels, preserved reasoning, tools,
    /// tool turns), through hh's request -> messages / kwargs path.
    #[test]
    fn qwen4_template_renders_like_llama_cpp() {
        let cases: Value =
            serde_json::from_str(include_str!("../tests/data/qwen4-template-cases-35b.json"))
                .unwrap();
        for src in [
            include_str!("../tests/data/qwen4-chat-template.jinja"),
            include_str!("../tests/data/qwen4-chat-template-ggmlorg.jinja"),
        ] {
            assert!(is_qwen4_template(src));
            assert!(
                crate::toolcall::parser_for_template(src)
                    .is_some_and(|p| p.id() == "qwen3_coder_xml")
            );
            let t = ChatTemplate::new(src).unwrap();
            for c in cases.as_array().unwrap() {
                let req = &c["req"];
                let msgs = chat_messages(req, false).unwrap();
                let kwargs = template_kwargs(req, Some(src), false).unwrap();
                let opts = ChatOptions {
                    add_generation_prompt: true,
                    tools: req.get("tools").cloned(),
                    kwargs,
                    ..ChatOptions::default()
                };
                let out = t.render(&msgs, &opts).unwrap();
                assert_eq!(out, c["prompt"].as_str().unwrap(), "case {}", c["id"]);
            }
        }
        let k = |r: Value| {
            template_kwargs(
                &r,
                Some(include_str!("../tests/data/qwen4-chat-template.jinja")),
                false,
            )
            .unwrap()
        };
        assert_eq!(
            k(serde_json::json!({"reasoning_effort": "medium"}))["reasoning_effort"],
            "high"
        );
        assert_eq!(
            k(serde_json::json!({"reasoning_effort": "max"}))["reasoning_effort"],
            "xhigh"
        );
        let off = k(
            serde_json::json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}}),
        );
        assert!(off.get("reasoning_effort").is_none() && off["enable_thinking"] == false);
    }

    fn run(p: &mut TextPipeline, pieces: &[&str]) -> Vec<Delta> {
        let mut out = Vec::new();
        for x in pieces {
            out.extend(p.push(x));
        }
        out.extend(p.finish());
        out
    }

    fn joined(d: &[Delta]) -> (String, String) {
        let mut r = String::new();
        let mut c = String::new();
        for x in d {
            match x {
                Delta::Reasoning(s) => r.push_str(s),
                Delta::Content(s) => c.push_str(s),
            }
        }
        (r, c)
    }

    /// Qwen3.8-27B's template (system/developer merge, `reasoning_effort` high -> xhigh, mapping
    /// `arguments`) renders each request exactly as llama-server's `/apply-template` does.
    #[test]
    fn qwen38_template_renders_like_llama_cpp() {
        let src = include_str!("../tests/data/qwen38-chat-template.jinja");
        assert!(
            crate::toolcall::parser_for_template(src).is_some_and(|p| p.id() == "qwen3_coder_xml")
        );
        let t = ChatTemplate::new(src).unwrap();
        let cases: Vec<Value> =
            serde_json::from_str(include_str!("../tests/data/qwen38-template-cases.json")).unwrap();
        let want: Map<String, Value> =
            serde_json::from_str(include_str!("../tests/data/qwen38-template-render.json"))
                .unwrap();
        assert_eq!(cases.len(), want.len());
        for req in &cases {
            let id = req["id"].as_str().unwrap();
            let opts = ChatOptions {
                add_generation_prompt: true,
                tools: req.get("tools").cloned(),
                kwargs: chat_kwargs(req).unwrap(),
                ..ChatOptions::default()
            };
            let got = t
                .render(&chat_messages(req, false).unwrap(), &opts)
                .unwrap();
            assert_eq!(got, want[id].as_str().unwrap(), "{id}");
        }
    }

    #[test]
    fn content_parts_join_as_llama_cpp() {
        let m = crate::media::marker();
        let parts = serde_json::json!([
            {"type": "text", "text": "Here are two images."},
            {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "image_url", "image_url": {"url": "y"}},
            {"type": "text", "text": "What?"},
            {"type": "text", "text": "Two sentences."}
        ]);
        assert_eq!(
            message_content(Some(&parts), false).unwrap().unwrap(),
            format!("Here are two images.{m}{m}What?\nTwo sentences.")
        );
        assert_eq!(
            message_content(Some(&parts), true).unwrap().unwrap(),
            format!("Here are two images.\n\n{m}\n\n{m}\n\nWhat?\n\nTwo sentences.")
        );
        let img_first = serde_json::json!([{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "Describe."}]);
        assert_eq!(
            message_content(Some(&img_first), true).unwrap().unwrap(),
            format!("{m}\n\nDescribe.")
        );
    }

    #[test]
    fn splits_reasoning_and_content() {
        let mut p = TextPipeline::new(vec![], true, None, false);
        let d = run(
            &mut p,
            &["Let me ", "think.\n</thi", "nk>\n\nHello", " there\n"],
        );
        assert_eq!(joined(&d), ("Let me think.".into(), "Hello there".into()));
        let mut p = TextPipeline::new(vec![], false, None, false);
        let d = run(&mut p, &["<thi", "nk>x</think>y"]);
        assert_eq!(joined(&d), ("x".into(), "y".into()));
        let mut p = TextPipeline::new(vec![], true, None, false);
        let d = run(&mut p, &["still thinking"]);
        assert_eq!(joined(&d), ("still thinking".into(), "".into()));
    }

    #[test]
    fn stop_strings_are_cut_and_held_back() {
        let mut p = TextPipeline::new(vec!["END".into()], false, None, false);
        assert_eq!(p.push("abc E"), vec![Delta::Content("abc".into())]);
        assert_eq!(p.push("N"), vec![]);
        assert_eq!(p.push("Dxyz"), vec![]);
        assert!(p.stopped());
        assert_eq!(p.finish(), vec![]);
        assert_eq!(p.content, "abc");
        let mut p = TextPipeline::new(vec!["END".into()], false, None, false);
        let d = run(&mut p, &["a EN", "x"]);
        assert_eq!(joined(&d).1, "a ENx");
    }

    #[test]
    fn tool_text_is_held_for_the_parser() {
        let mut p = TextPipeline::new(vec![], true, Some("<tool_call>"), false);
        let d = run(
            &mut p,
            &[
                "plan</think>\n\nI will call.\n\n<tool",
                "_call>\n<function=f>\n</function>\n</tool_call>",
            ],
        );
        assert_eq!(joined(&d), ("plan".into(), "I will call.".into()));
        assert!(p.tool_text.starts_with("<tool_call>\n<function=f>"));
    }

    #[test]
    fn dsml_calls_end_a_thinking_block() {
        let trig = "<｜DSML｜ calls>";
        let mut p = TextPipeline::new(vec![], true, Some(trig), false);
        let d = run(
            &mut p,
            &[
                "I need the tool.\n\n<｜DSML｜ ca",
                "lls>\n<｜DSML｜ invoke name=\"f\">",
            ],
        );
        assert_eq!(joined(&d), ("I need the tool.".into(), "".into()));
        assert!(p.tool_text.starts_with(trig));
        let mut p = TextPipeline::new(vec![], true, Some(trig), false);
        let d = run(&mut p, &["plan</think>ok\n\n<｜DSML｜ calls>\nx"]);
        assert_eq!(joined(&d), ("plan".into(), "ok".into()));
        assert!(p.tool_text.starts_with(trig));
        let mut p = TextPipeline::new(vec![], true, Some("<tool_call>"), false);
        let d = run(&mut p, &["a <tool_call> b</think>c"]);
        assert_eq!(joined(&d), ("a <tool_call> b".into(), "c".into()));
    }

    #[test]
    fn hy4_thinking_and_calls() {
        let tpl = include_str!("../tests/data/hy4-chat-template.jinja");
        assert_eq!(think_tags_for_template(Some(tpl)), HY4_THINK);
        assert_eq!(
            think_tags_for_template(Some("{{ '<think>' }}")),
            ThinkTags::default()
        );
        let trig = "<tool_calls:opensource>";
        let mut p = TextPipeline::new(vec![], true, None, false).with_think_tags(HY4_THINK);
        let d = run(
            &mut p,
            &[
                "Считаю: 17*23",
                " = 391.</think:op",
                "ensource>\n\nОтвет: 391",
            ],
        );
        assert_eq!(
            joined(&d),
            ("Считаю: 17*23 = 391.".into(), "Ответ: 391".into())
        );
        let mut p = TextPipeline::new(vec![], true, None, false).with_think_tags(HY4_THINK);
        let d = run(&mut p, &["a <think> b</think:opensource>c"]);
        assert_eq!(joined(&d), ("a <think> b".into(), "c".into()));
        let mut p = TextPipeline::new(vec![], false, Some(trig), false).with_think_tags(HY4_THINK);
        let d = run(&mut p, &["Hello", " there"]);
        assert_eq!(joined(&d), ("".into(), "Hello there".into()));
        let mut p = TextPipeline::new(vec![], true, Some(trig), false).with_think_tags(HY4_THINK);
        let d = run(
            &mut p,
            &[
                "need data</think:opensource><tool_ca",
                "lls:opensource><tool_call:opensource>f</tool_call:opensource></tool_calls:opensource>",
            ],
        );
        assert_eq!(joined(&d), ("need data".into(), "".into()));
        assert!(p.tool_text.starts_with(trig));
        let mut p = TextPipeline::new(vec![], true, Some(trig), false).with_think_tags(HY4_THINK);
        let d = run(
            &mut p,
            &["need data\n<tool_calls:opensource><tool_call:opensource>f"],
        );
        assert_eq!(joined(&d), ("need data".into(), "".into()));
        assert!(p.tool_text.starts_with(trig));
    }

    #[test]
    fn hy4_real_outputs() {
        use crate::toolcall::{Hy4Xml, ToolCallParser};
        let raw: Value =
            serde_json::from_str(include_str!("../tests/data/hy4-raw-outputs.json")).unwrap();
        let tools = serde_json::json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
        ]);
        let trig = Hy4Xml.trigger();
        let feed = |text: &str| {
            let mut p =
                TextPipeline::new(vec![], true, Some(trig), false).with_think_tags(HY4_THINK);
            let b: Vec<char> = text.chars().collect();
            let pieces: Vec<String> = b.chunks(7).map(|c| c.iter().collect()).collect();
            let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
            let d = run(&mut p, &refs);
            (joined(&d), p)
        };
        let ((r, c), _) = feed(raw["ru"].as_str().unwrap());
        assert!(
            r.starts_with("The user is asking for the product of 17 and 23")
                && r.ends_with("is perfect."),
            "{r}"
        );
        assert_eq!(c, "391.");
        let ((r, c), _) = feed(raw["en"].as_str().unwrap());
        assert!(!r.contains("think:opensource") && !c.contains("think:opensource"));
        assert!(c.starts_with("Sunlight") && c.contains("Rayleigh"), "{c}");
        let ((r, c), p) = feed(raw["tool1"].as_str().unwrap());
        assert!(r.ends_with("Let me call both."), "{r}");
        assert_eq!(
            c,
            "I'll look up both the current weather and local time in Vienna."
        );
        let tm = ToolMode {
            tools: tools.clone(),
            parser: &Hy4Xml,
            parse: true,
        };
        let out = p.parsed(Some(&tm)).unwrap();
        let calls: Vec<(String, Value)> = out
            .tool_calls
            .iter()
            .map(|t| (t.name.clone(), serde_json::from_str(&t.arguments).unwrap()))
            .collect();
        assert_eq!(
            calls,
            vec![
                (
                    "get_weather".to_string(),
                    serde_json::json!({"city": "Vienna", "unit": "celsius"})
                ),
                (
                    "get_time".to_string(),
                    serde_json::json!({"city": "Vienna"})
                ),
            ]
        );
        assert_eq!(
            out.content.as_deref(),
            Some("I'll look up both the current weather and local time in Vienna.")
        );
        let ((r, c), p) = feed(raw["tool2"].as_str().unwrap());
        assert!(r.starts_with("Now report both."), "{r}");
        assert!(c.contains("3 °C, overcast") && c.contains("07:12"), "{c}");
        assert!(p.parsed(Some(&tm)).unwrap().tool_calls.is_empty());
    }

    #[test]
    fn hy4_request_kwargs() {
        let k = |v: Value| {
            let mut m: Map<String, Value> = serde_json::from_value(v).unwrap();
            hy4_kwargs(&mut m).map(|()| m)
        };
        assert_eq!(k(serde_json::json!({})).unwrap(), Map::new());
        assert_eq!(
            k(serde_json::json!({"enable_thinking": false})).unwrap()["reasoning_effort"],
            "no_think"
        );
        assert_eq!(
            k(serde_json::json!({"enable_thinking": true})).unwrap()["reasoning_effort"],
            "high"
        );
        assert_eq!(
            k(serde_json::json!({"reasoning_effort": "low"})).unwrap()["reasoning_effort"],
            "high"
        );
        assert_eq!(
            k(serde_json::json!({"reasoning_effort": "none"})).unwrap()["reasoning_effort"],
            "no_think"
        );
        assert_eq!(
            k(serde_json::json!({"reasoning_effort": "high", "enable_thinking": false})).unwrap()["reasoning_effort"],
            "no_think"
        );
        assert!(k(serde_json::json!({"reasoning_effort": "extreme"})).is_err());
        assert_eq!(
            k(serde_json::json!({"preserve_reasoning": false})).unwrap()["preserved_thinking"],
            false
        );
        let t = ChatTemplate::new(include_str!("../tests/data/hy4-chat-template.jinja")).unwrap();
        let mut opts = ChatOptions {
            add_generation_prompt: true,
            ..ChatOptions::default()
        };
        opts.kwargs = k(serde_json::json!({"enable_thinking": false})).unwrap();
        let out = t.render(&[ChatMessage::new("user", "hi")], &opts).unwrap();
        assert!(out.ends_with("reasoning_effort:no_think<｜hy_end:opensource｜><｜hy_start:opensource｜>user<｜hy_middle:opensource｜>hi<｜hy_end:opensource｜><｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"), "{out}");
    }

    #[test]
    fn dsml_request_kwargs() {
        let mut k = Map::new();
        k.insert("reasoning_effort".into(), Value::String("medium".into()));
        dsml_kwargs(&mut k, &serde_json::json!({})).unwrap();
        assert!(!k.contains_key("reasoning_effort"));
        k.insert("reasoning_effort".into(), Value::String("xhigh".into()));
        dsml_kwargs(&mut k, &serde_json::json!({})).unwrap();
        assert_eq!(k["reasoning_effort"], "max");
        let mut k = Map::new();
        let schema = serde_json::json!({"type": "object"});
        dsml_kwargs(
            &mut k,
            &serde_json::json!({"response_format": {"type": "json_schema", "json_schema": {"schema": schema}}}),
        )
        .unwrap();
        assert_eq!(k["response_format"], schema);
        assert_eq!(k["drop_thinking"], false);
        let mut k = Map::new();
        k.insert("preserve_reasoning".into(), Value::Bool(false));
        dsml_kwargs(&mut k, &serde_json::json!({})).unwrap();
        assert_eq!(k["drop_thinking"], true);
    }

    #[test]
    fn merges_variant_defaults() {
        let mut r = serde_json::json!({"model": "m", "chat_template_kwargs": {"a": 1}});
        merge_defaults(
            &mut r,
            &serde_json::json!({"chat_template_kwargs": {"a": 2, "enable_thinking": false}, "temperature": 0.1}),
        );
        assert_eq!(r["chat_template_kwargs"]["a"], 1);
        assert_eq!(r["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(r["temperature"], 0.1);
    }

    #[test]
    fn a_request_is_fast_unless_it_or_its_variant_says_no() {
        let exact = serde_json::json!({"fast": false});
        for (request, variant, fast) in [
            (serde_json::json!({}), serde_json::json!({}), true),
            (
                serde_json::json!({"fast": null}),
                serde_json::json!({}),
                true,
            ),
            (exact.clone(), serde_json::json!({}), false),
            (serde_json::json!({}), exact.clone(), false),
            (serde_json::json!({"fast": true}), exact, true),
        ] {
            let mut merged = request.clone();
            merge_defaults(&mut merged, &variant);
            assert_eq!(
                on_by_default(&merged, ["fast"]).unwrap(),
                [fast],
                "{request} {variant}"
            );
        }
        assert!(on_by_default(&serde_json::json!({"fast": 1}), ["fast"]).is_err());
    }

    #[test]
    fn request_params() {
        let d = SamplingParams::default();
        let p = sampling_params(
            &serde_json::json!({"temperature": 0, "top_k": 5, "seed": 42, "samplers": ["top_k", "temperature"]}),
            &d,
        )
        .unwrap();
        assert_eq!((p.temperature, p.top_k, p.seed), (0.0, 5, Some(42)));
        assert_eq!(p.samplers, ["top_k", "temperature"]);
        assert!(sampling_params(&serde_json::json!({"temperature": "hot"}), &d).is_err());
        assert!(sampling_params(&serde_json::json!({"samplers": ["xtc"]}), &d).is_err());
        assert_eq!(
            stop_strings(&serde_json::json!({"stop": "x"})).unwrap(),
            ["x"]
        );
        assert!(
            response_format(&serde_json::json!({"response_format": {"type": "nope"}})).is_err()
        );
        assert!(matches!(
            response_format(&serde_json::json!({"response_format": {"type": "json_object"}}))
                .unwrap(),
            Some(ConstraintSpec::Kind("json_schema", _))
        ));
    }
}

#[cfg(test)]
mod qwen4_template_tests {
    use super::*;

    /// The Qwen4 compat template (the GGUF's `tokenizer.chat_template`, the same for Qwen4-35B-A3B and the dense
    /// Qwen4 models) rendered as `generate` renders a chat request, byte for byte against llama.cpp v1.1.1
    /// `llama-server --jinja` `/apply-template` of the same request (tests/data/qwen4-template-cases.json).
    #[test]
    fn qwen4_template_matches_llama_server() {
        let t = ChatTemplate::new(include_str!("../tests/data/qwen4-template.jinja")).unwrap();
        let cases: Value =
            serde_json::from_str(include_str!("../tests/data/qwen4-template-cases.json")).unwrap();
        for c in cases.as_array().unwrap() {
            let id = c["id"].as_str().unwrap();
            let messages = chat_messages(c, false).unwrap();
            assert!(is_qwen4_template(t.source()));
            let kwargs = template_kwargs(c, Some(t.source()), false).unwrap();
            let opts = ChatOptions {
                add_generation_prompt: true,
                tools: c.get("tools").cloned(),
                kwargs,
                ..ChatOptions::default()
            };
            let got = t.render(&messages, &opts);
            match c.get("expect").and_then(Value::as_str) {
                Some(want) => assert_eq!(got.unwrap(), want, "case {id}"),
                None => assert!(got.is_err(), "case {id}: llama-server raised"),
            }
            let think = think_tags_for_template(Some(t.source()));
            assert_eq!(think.open, "<think>", "case {id}");
        }
    }
}
