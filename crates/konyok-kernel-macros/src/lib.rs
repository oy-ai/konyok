// SPDX-License-Identifier: Apache-2.0

//! `#[konyok_kernel(...)]`: one declaration over a `#[cube]` kernel that generates
//!
//! * **tests**: one `#[test]` per declared format × shape. Each opens every cube device the build
//!   has (`cpu`, `metal:0`, `vulkan:0`, `cuda:0`, see `konyok_kernel::devices`), builds seeded random
//!   inputs through the kernel family's [`Problem`](../konyok_kernel/trait.Problem.html), runs the
//!   production path (autotune) and every knob configuration, and compares each output with the
//!   f64 reference within the tolerance (and with each baseline implementation, e.g. the
//!   hand-written MSL kernel, within twice it);
//! * **bench registration**: a `konyok_kernel::Kernel` entry in an `inventory` registry that the
//!   `konyok-bench` driver (`konyok_bench::kernels::run`) turns into a criterion group with
//!   device-timestamp timers, the baselines, the ggml reference column and an optional knob sweep
//!   (`KONYOK_BENCH_SWEEP=1`), feeding the same summary table and bench-gate JSON as the hand-written
//!   benches;
//! * **the knob table**: `<KERNEL>_KNOBS: &[konyok_kernel::Knob]`, the comptime parameters the
//!   autotuner and the bench sweep both take their candidates from.
//!
//! ```ignore
//! #[konyok_kernel(
//!     problem = GemvProblem,              // impl konyok_kernel::Problem: inputs, launch, baselines
//!     reference = gemv_reference,         // fn(&GemvProblem) -> konyok_kernel::Reference (f64)
//!     tol = order(1.0),                   // 1.0 · k·2⁻²⁴ · Σ|w·x|  (or rel(1e-5): 1e-5 · Σ|w·x|)
//!     formats = [q8_0],
//!     shapes = [(1, 32, 1), (64, 4096, 1), (33, 7168, 8)],          // rows, cols, tokens
//!     knobs(nr = [1, 2, 4], lpb = [2, 4, 8], pr = [1, 2, 4, 8], ks = [1, 2, 4, 8]),
//!     bench = "gemv-kq/q8_0",
//!     bench_shapes = [("qwen3-8b.ffn_up", 12288, 4096, 1)],
//!     ggml = "mul_mv q8_0",
//! )]
//! #[cube(launch_unchecked)]
//! pub fn qgemv_q8_0(...) { ... }
//! ```
//!
//! The kernel item itself is emitted unchanged. Generated names (for kernel `foo`): `FOO_KNOBS`,
//! `FOO_KERNEL` (the registry entry) and the test module `__hh_kernel_foo`.

use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::parse::{Parse, ParseStream};
use syn::punctuated::Punctuated;
use syn::{Expr, ExprLit, Ident, Item, Lit, LitStr, Path, Token, bracketed, parenthesized};

mod knobs;

/// `#[derive(Knobs)]`: a config section of `konyok_config` ( §3.2). Generates
/// `Default`, `konyok_config::Section` (one `Field` per field: path, type, default, doc comment,
/// legacy name and rule) and, for a root, `konyok_config::register_section!`.
///
/// ```ignore
/// #[derive(Knobs)] #[knobs(section = "quant.gemv")]   // a root; a nested group has no `section`
/// pub struct Gemv {
///     /// Launch depth (0 = auto).
///     #[knob(default = 0, range = 0..=4, legacy = "KONYOK_QGEMV_DEPTH", rule = "parse")] pub depth: u32,
///     #[knob(default = "on", words = ["on", "off"], legacy = "KONYOK_X", rule = "map", map = [("0", "off")])] pub x: String,
///     #[knob(env = "KONYOK_MDF_SET")] pub set: Option<String>,   // a kept env name
///     #[knob(env_only)] pub shapes: Option<String>,             // tests, benches
///     #[knob(group)] pub tile: Tile,                             // a nested #[derive(Knobs)] group
/// }
/// ```
///
/// Rules: `not0`, `is1`, `set`, `set_not0`, `parse`, `map` (`"*"` = any other set value).
/// Types: `bool`, integers (with `range`), `f64`, `String` (with `words`: a word), `PathBuf`,
/// `Vec<String>`, and `Option` of those.
#[proc_macro_derive(Knobs, attributes(knobs, knob))]
pub fn derive_knobs(item: TokenStream) -> TokenStream {
    knobs::derive(item.into())
        .unwrap_or_else(syn::Error::into_compile_error)
        .into()
}

/// See the crate docs.
#[proc_macro_attribute]
pub fn konyok_kernel(attr: TokenStream, item: TokenStream) -> TokenStream {
    let args = syn::parse_macro_input!(attr as Args);
    let item = syn::parse_macro_input!(item as Item);
    match expand(args, item) {
        Ok(t) => t.into(),
        Err(e) => e.to_compile_error().into(),
    }
}

#[derive(Default)]
struct Args {
    problem: Option<Path>,
    reference: Option<Path>,
    tol: Option<(Ident, Expr)>,
    formats: Vec<String>,
    shapes: Vec<[Expr; 3]>,
    knobs: Vec<(Ident, Vec<Expr>)>,
    bench: Option<LitStr>,
    bench_shapes: Vec<(LitStr, [Expr; 3])>,
    ggml: Option<LitStr>,
    contender: Option<LitStr>,
}

fn triple(input: ParseStream<'_>) -> syn::Result<[Expr; 3]> {
    let inner;
    parenthesized!(inner in input);
    let v: Punctuated<Expr, Token![,]> = Punctuated::parse_terminated(&inner)?;
    let v: Vec<Expr> = v.into_iter().collect();
    match <[Expr; 3]>::try_from(v) {
        Ok(a) => Ok(a),
        Err(_) => Err(inner.error("expected (rows, cols, tokens)")),
    }
}

fn list<T>(
    input: ParseStream<'_>,
    f: fn(ParseStream<'_>) -> syn::Result<T>,
) -> syn::Result<Vec<T>> {
    let inner;
    bracketed!(inner in input);
    let mut out = Vec::new();
    while !inner.is_empty() {
        out.push(f(&inner)?);
        if inner.is_empty() {
            break;
        }
        inner.parse::<Token![,]>()?;
    }
    Ok(out)
}

impl Parse for Args {
    fn parse(input: ParseStream<'_>) -> syn::Result<Self> {
        let mut a = Args::default();
        while !input.is_empty() {
            let key: Ident = input.parse()?;
            match key.to_string().as_str() {
                "knobs" => {
                    let inner;
                    parenthesized!(inner in input);
                    while !inner.is_empty() {
                        let name: Ident = inner.parse()?;
                        inner.parse::<Token![=]>()?;
                        let values = list(&inner, |i| i.parse::<Expr>())?;
                        if values.is_empty() {
                            return Err(syn::Error::new(name.span(), "a knob needs values"));
                        }
                        a.knobs.push((name, values));
                        if inner.is_empty() {
                            break;
                        }
                        inner.parse::<Token![,]>()?;
                    }
                }
                k => {
                    input.parse::<Token![=]>()?;
                    match k {
                        "problem" => a.problem = Some(input.parse()?),
                        "reference" => a.reference = Some(input.parse()?),
                        "tol" => {
                            let kind: Ident = input.parse()?;
                            let inner;
                            parenthesized!(inner in input);
                            let v: Expr = inner.parse()?;
                            match kind.to_string().as_str() {
                                "rel" | "order" => a.tol = Some((kind, v)),
                                _ => {
                                    return Err(syn::Error::new(
                                        kind.span(),
                                        "tol = rel(x) (x·Σ|w·x|) or order(c) (c·k·2⁻²⁴·Σ|w·x|)",
                                    ));
                                }
                            }
                        }
                        "formats" => {
                            a.formats = list(input, |i| {
                                if i.peek(LitStr) {
                                    Ok(i.parse::<LitStr>()?.value())
                                } else {
                                    Ok(i.parse::<Ident>()?.to_string())
                                }
                            })?
                        }
                        "shapes" => a.shapes = list(input, triple)?,
                        "bench" => a.bench = Some(input.parse()?),
                        "bench_shapes" => {
                            a.bench_shapes = list(input, |i| {
                                let inner;
                                parenthesized!(inner in i);
                                let label: LitStr = inner.parse()?;
                                let mut e = Vec::new();
                                while !inner.is_empty() {
                                    inner.parse::<Token![,]>()?;
                                    if inner.is_empty() {
                                        break;
                                    }
                                    e.push(inner.parse::<Expr>()?);
                                }
                                let e = <[Expr; 3]>::try_from(e).map_err(|_| {
                                    inner.error("expected (\"label\", rows, cols, tokens)")
                                })?;
                                Ok((label, e))
                            })?
                        }
                        "ggml" => a.ggml = Some(input.parse()?),
                        "contender" => a.contender = Some(input.parse()?),
                        other => {
                            return Err(syn::Error::new(
                                key.span(),
                                format!(
                                    "unknown key `{other}` (problem, reference, tol, formats, shapes, knobs, bench, bench_shapes, ggml, contender)"
                                ),
                            ));
                        }
                    }
                }
            }
            if input.is_empty() {
                break;
            }
            input.parse::<Token![,]>()?;
        }
        Ok(a)
    }
}

/// `expr` as an integer literal, if it is one (for test names).
fn int(e: &Expr) -> Option<String> {
    match e {
        Expr::Lit(ExprLit {
            lit: Lit::Int(i), ..
        }) => Some(i.base10_digits().to_string()),
        _ => None,
    }
}

fn expand(a: Args, item: Item) -> syn::Result<Tokens> {
    let Item::Fn(f) = &item else {
        return Err(syn::Error::new(
            Span::call_site(),
            "#[konyok_kernel] goes on a kernel fn (above its #[cube])",
        ));
    };
    let name = f.sig.ident.to_string();
    let upper = name.to_uppercase();
    let knobs_id = format_ident!("{upper}_KNOBS");
    let kernel_id = format_ident!("{upper}_KERNEL");
    let prep_id = format_ident!("__hh_kernel_prepare_{name}");
    let tests_id = format_ident!("__hh_kernel_{name}");
    let need = |o: bool, what: &str| {
        if o {
            Ok(())
        } else {
            Err(syn::Error::new(
                Span::call_site(),
                format!("#[konyok_kernel]: `{what}` is required"),
            ))
        }
    };
    need(a.problem.is_some(), "problem")?;
    need(a.reference.is_some(), "reference")?;
    need(a.tol.is_some(), "tol")?;
    need(!a.formats.is_empty(), "formats")?;
    let (Some(problem), Some(reference), Some((tol_kind, tol_v))) =
        (&a.problem, &a.reference, &a.tol)
    else {
        return Err(syn::Error::new(
            Span::call_site(),
            "#[konyok_kernel]: incomplete",
        ));
    };
    let tol = if tol_kind == "rel" {
        quote!(::konyok_kernel::Tol::Rel(#tol_v))
    } else {
        quote!(::konyok_kernel::Tol::Order(#tol_v))
    };
    let knobs = a.knobs.iter().map(|(n, v)| {
        let n = n.to_string();
        quote!(::konyok_kernel::Knob { name: #n, values: &[#(#v),*] })
    });
    let formats = &a.formats;
    let shapes = a.shapes.iter().map(|[r, c, t]| quote!((#r, #c, #t)));
    let bench = match &a.bench {
        Some(b) => quote!(::core::option::Option::Some(#b)),
        None => quote!(::core::option::Option::None),
    };
    let bench_shapes = a.bench_shapes.iter().map(|(l, [r, c, t])| {
        quote!(::konyok_kernel::BenchShape { label: #l, rows: #r, cols: #c, tokens: #t })
    });
    let ggml = match &a.ggml {
        Some(g) => quote!(::core::option::Option::Some(#g)),
        None => quote!(::core::option::Option::None),
    };
    let contender = a
        .contender
        .as_ref()
        .map(|c| c.value())
        .unwrap_or_else(|| "konyok-cube".into());
    let mut tests = Vec::new();
    for fmt in &a.formats {
        for (i, [r, c, t]) in a.shapes.iter().enumerate() {
            let tag = match (int(r), int(c), int(t)) {
                (Some(r), Some(c), Some(t)) => format!("{r}x{c}_t{t}"),
                _ => format!("shape{i}"),
            };
            let fn_id = Ident::new(
                &format!(
                    "{}_{}",
                    fmt.to_lowercase()
                        .replace(|ch: char| !ch.is_alphanumeric(), "_"),
                    tag
                ),
                Span::call_site(),
            );
            tests.push(quote! {
                #[test]
                fn #fn_id() {
                    ::konyok_kernel::check(&super::#kernel_id, #fmt, (#r, #c, #t));
                }
            });
        }
    }
    let vis = &f.vis;
    Ok(quote! {
        #item

        /// The comptime knobs of
        #[doc = concat!("[`", #name, "`]")]
        /// declared in its `#[konyok_kernel]`: the autotune and bench-sweep candidates.
        #vis const #knobs_id: &[::konyok_kernel::Knob] = &[#(#knobs),*];

        #[doc(hidden)]
        fn #prep_id(
            dev: &::konyok_kernel::Device,
            case: &::konyok_kernel::Case,
            rng: &mut ::konyok_kernel::Rng,
        ) -> ::konyok_kernel::Result<::std::boxed::Box<dyn ::konyok_kernel::DynProblem>> {
            ::konyok_kernel::bind::<#problem>(dev, case, rng, #reference, #knobs_id)
        }

        /// The registry entry of
        #[doc = concat!("[`", #name, "`]")]
        /// (tests, `konyok-bench`), from its `#[konyok_kernel]`.
        #vis static #kernel_id: ::konyok_kernel::Kernel = ::konyok_kernel::Kernel {
            name: #name,
            module: ::core::module_path!(),
            formats: &[#(#formats),*],
            shapes: &[#(#shapes),*],
            knobs: #knobs_id,
            tol: #tol,
            bench: #bench,
            bench_shapes: &[#(#bench_shapes),*],
            ggml: #ggml,
            contender: #contender,
            prepare: #prep_id,
        };

        ::konyok_kernel::inventory::submit! { ::konyok_kernel::Registered(&#kernel_id) }

        #[cfg(test)]
        #[allow(non_snake_case)]
        mod #tests_id {
            #(#tests)*
        }
    })
}
