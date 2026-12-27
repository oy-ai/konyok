// SPDX-License-Identifier: Apache-2.0

//! Hostile chat templates shipped inside a GGUF (`tokenizer.chat_template`): each must end in an
//! error, quickly, never in an abort (allocation failure, stack overflow) or a runaway render. The
//! calls run on a 2 MiB-stack thread, the stack of the tokio blocking thread the server renders on.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use konyok_core::SharedBytes;
use konyok_loader::gguf::{GgufFile, GgufValue, GgufWriter};
use konyok_loader::source::WeightSource;
use konyok_tokenizer::chat::{ChatMessage, ChatOptions, ChatTemplate};
use std::path::Path;
use std::time::{Duration, Instant};

/// The template as the engine sees it: written into a GGUF, read back from its metadata.
fn template_from_gguf(src: &str) -> String {
    let mut w = GgufWriter::new();
    w.kv("general.architecture", GgufValue::Str("toy".into()))
        .kv("tokenizer.chat_template", GgufValue::Str(src.into()));
    let g = GgufFile::from_bytes(
        Path::new("hostile.gguf"),
        SharedBytes::from_vec(w.to_bytes().unwrap()),
    )
    .unwrap();
    g.metadata()
        .str("tokenizer.chat_template")
        .unwrap()
        .to_string()
}

/// Compile + probe + render on a 2 MiB stack; `Err` text if any step failed.
fn run(src: &str) -> (Result<String, String>, Duration) {
    let src = template_from_gguf(src);
    let t0 = Instant::now();
    let r = std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(move || {
            let t = ChatTemplate::new(&src).map_err(|e| e.to_string())?;
            t.render(&[ChatMessage::new("user", "hi")], &ChatOptions::default())
                .map_err(|e| e.to_string())
        })
        .unwrap()
        .join()
        .expect("render thread died");
    (r, t0.elapsed())
}

fn rejected(src: &str) {
    let (r, dt) = run(src);
    eprintln!("{dt:?} {:?}", r.as_ref().err());
    assert!(r.is_err(), "rendered: {:?}", r.map(|s| s.len()));
    assert!(dt < Duration::from_secs(60), "took {dt:?}");
}

#[test]
fn tojson_huge_indent() {
    rejected("{{ [[1]]|tojson(indent=4611686018427387904) }}");
    rejected("{{ [[1]]|tojson(indent=1000000000) }}");
}

#[test]
fn tojson_deep_nesting() {
    rejected(
        "{% set ns = namespace(x=[]) %}{% for i in range(10000) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x|tojson }}",
    );
}

#[test]
fn deep_nesting_without_tojson() {
    rejected(
        "{% set ns = namespace(x=[]) %}{% for i in range(30000) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x }}",
    );
}

#[test]
fn nested_loops_run_out_of_fuel() {
    rejected(
        "{% for a in range(100000) %}{% for b in range(100000) %}{% for c in range(100000) %}{% endfor %}{% endfor %}{% endfor %}",
    );
}

#[test]
fn string_doubling() {
    rejected(
        "{% set ns = namespace(s='aaaaaaaa') %}{% for i in range(40) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ ns.s|length }}",
    );
    rejected(
        "{% set ns = namespace(s='aaaaaaaa') %}{% for i in range(40) %}{% set ns.s = ns.s + ns.s %}{% endfor %}{{ ns.s|length }}",
    );
}

#[test]
fn many_large_strings() {
    rejected(
        "{% set ns = namespace(l=[]) %}{% set big = 'a' * 50000000 %}{% for i in range(100000) %}{% set ns.l = ns.l + [big ~ i] %}{% endfor %}{{ ns.l|length }}",
    );
}

#[test]
fn shared_subtree_blowup() {
    let build = "{% set ns = namespace(x=[1]) %}{% for i in range(40) %}{% set ns.x = [ns.x, ns.x] %}{% endfor %}";
    rejected(&format!("{build}{{{{ ns.x }}}}"));
    rejected(&format!("{build}{{{{ ns.x|tojson }}}}"));
    rejected(&format!("{build}{{{{ ns.x ~ '' }}}}"));
    rejected(&format!("{build}{{{{ ns.x|pprint }}}}"));
}

#[test]
fn namespace_cycle() {
    rejected("{% set ns = namespace() %}{% set ns.me = ns %}{{ ns }}");
    rejected("{% set ns = namespace(l=[]) %}{% set ns.l = [ns] %}{{ ns == ns }}");
    rejected("{% set ns = namespace(l=[]) %}{% set ns.l = (ns, 1) %}{{ ns }}");
    rejected("{% set ns = namespace(l=[]) %}{% set ns.l = [1]|batch(2, ns) %}{{ ns }}");
    rejected("{% set ns = namespace() %}{% set n2 = namespace(a=ns) %}{% set ns.b = n2 %}{{ ns }}");
}

#[test]
fn nesting_as_deep_as_the_fuel_allows() {
    rejected(
        "{% set ns = namespace(x=[], y=[]) %}{% for i in range(100000) %}{% for j in range(100000) %}{% set ns.x = [ns.x] %}{% endfor %}{% endfor %}",
    );
    rejected(
        "{% set ns = namespace(x=[], y=[]) %}{% for i in range(100000) %}{% for j in range(10) %}{% set ns.x = [ns.x] %}{% set ns.y = [ns.y] %}{% if ns.x == ns.y %}{% endif %}{% endfor %}{% endfor %}",
    );
}

#[test]
fn single_op_amplifiers() {
    rejected("{% set s = 'a' * 1000000 %}{{ s.replace('', s)|length }}");
    rejected("{% set s = 'a' * 1000000 %}{{ s|replace('', s)|length }}");
    rejected("{{ [1]|slice(1000000000000, 0)|length }}");
    rejected("{{ [1]|batch(1000000000000, 0)|length }}");
    rejected("{{ 'x'|indent(1000000000000) }}");
    rejected("{{ '%999999999999d'|format(1) }}");
    rejected("{% set s = 'a' * 1000000 %}{{ '{0}' * 1000 }}{{ ('{0}' * 1000).format(s)|length }}");
    rejected("{% set s = 'a' * 1000000 %}{{ range(100000)|join(s)|length }}");
    rejected("{{ ([1] * 100000000)|length }}");
}

#[test]
fn macro_recursion() {
    rejected("{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}");
}

#[test]
fn output_size_is_capped() {
    rejected("{% set s = 'a' * 60000000 %}{% for i in range(10) %}{{ s }}{% endfor %}");
}

#[test]
fn includes_cannot_read_files() {
    rejected("{% include '/etc/passwd' %}");
}

#[test]
fn ordinary_templates_still_render() {
    let (r, _) = run(
        "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{{ m|tojson(indent=2) }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}",
    );
    let out = r.unwrap();
    assert!(
        out.starts_with("<|user|>hi{\n  \"role\": \"user\""),
        "{out}"
    );
}

/// The limits leave real templates alone: each model's own template renders a long agentic
/// conversation (`KONYOK_REAL_GGUF`: colon-separated GGUF paths).
#[test]
#[ignore = "needs KONYOK_REAL_GGUF"]
fn real_templates_render_long_conversations() {
    let list = konyok_testkit::knobs::test::get()
        .real_gguf
        .clone()
        .expect("KONYOK_REAL_GGUF");
    for p in list.split(':').filter(|s| !s.is_empty()) {
        let g = GgufFile::open(Path::new(p)).unwrap();
        let Ok(src) = g.metadata().str("tokenizer.chat_template") else {
            eprintln!("{p}: no template");
            continue;
        };
        let src = src.to_string();
        let r = std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || {
                let t = ChatTemplate::new(&src).map_err(|e| e.to_string())?;
                let para = "The quick brown fox jumps over the lazy dog. ".repeat(40);
                let mut msgs = vec![ChatMessage::new("system", "You are helpful.")];
                for i in 0..1000 {
                    msgs.push(ChatMessage::new("user", &format!("{i}: {para}")));
                    msgs.push(ChatMessage::new(
                        "assistant",
                        &format!("answer {i}: {para}"),
                    ));
                }
                msgs.push(ChatMessage::new("user", "last"));
                let opts = ChatOptions {
                    add_generation_prompt: true,
                    ..ChatOptions::default()
                };
                let t0 = Instant::now();
                let out = t.render(&msgs, &opts).map_err(|e| e.to_string())?;
                Ok::<_, String>((out.len(), t0.elapsed()))
            })
            .unwrap()
            .join()
            .unwrap();
        match r {
            Ok((n, dt)) => eprintln!("ok {p}: {n} bytes in {dt:?}"),
            Err(e) => panic!("{p}: {e}"),
        }
    }
}
