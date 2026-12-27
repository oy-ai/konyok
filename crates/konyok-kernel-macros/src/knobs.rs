// SPDX-License-Identifier: Apache-2.0

//! `#[derive(Knobs)]` (task 6K06): `Default`, `konyok_config::Section` (fields with doc, type,
//! default and legacy rule; nested groups; `from_table`) and, for a root, `register_section!`.

use proc_macro2::TokenStream as Tokens;
use quote::quote;
use std::collections::HashMap;
use syn::{Data, DataStruct, DeriveInput, Error, Expr, Fields, GenericArgument, Lit, LitStr};
use syn::{Meta, PathArguments, Token, Type};

fn last(t: &Type) -> Option<(String, &syn::PathSegment)> {
    match t {
        Type::Path(p) => p.path.segments.last().map(|s| (s.ident.to_string(), s)),
        _ => None,
    }
}

fn text(e: &Expr) -> String {
    match e {
        Expr::Lit(l) if matches!(l.lit, Lit::Str(_)) => {
            quote!(#l).to_string().trim_matches('"').to_string()
        }
        _ => quote!(#e).to_string().replace(' ', ""),
    }
}

/// `(Ty variant, conversion of `v: &toml::Value` to the field type; `bad()` is the error)`.
fn kind(ty: &Type, k: &HashMap<String, Expr>) -> syn::Result<(Tokens, Tokens)> {
    let (name, seg) = last(ty).ok_or_else(|| Error::new_spanned(ty, "knob type"))?;
    let strs = quote! { v.as_str().ok_or_else(bad)? };
    Ok(match name.as_str() {
        "bool" => (quote!(Bool), quote! { v.as_bool().ok_or_else(bad)? }),
        "f64" => (quote!(Float), quote! { v.as_float().ok_or_else(bad)? }),
        "PathBuf" => (quote!(Path), quote! { ::std::path::PathBuf::from(#strs) }),
        "String" => {
            let w = k.get("words");
            let check = w.map(
                |w| quote! { if !#w.contains(&s) { return ::std::result::Result::Err(bad()); } },
            );
            (
                w.map_or(quote!(Text), |w| quote!(Word(&#w))),
                quote! { { let s = #strs; #check s.to_string() } },
            )
        }
        "Vec" => (
            quote!(List),
            quote! { v.as_array().ok_or_else(bad)?.iter()
            .map(|x| x.as_str().map(str::to_string).ok_or_else(bad))
            .collect::<::std::result::Result<::std::vec::Vec<_>, _>>()? },
        ),
        "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize" => {
            let t = &seg.ident;
            let (lo, hi) = match k.get("range") {
                Some(Expr::Range(r)) => (r.start.as_ref(), r.end.as_ref()),
                _ => (None, None),
            };
            let b = |e: Option<&Box<Expr>>, d: Tokens| e.map_or(d, |e| quote!((#e) as i64));
            let max =
                quote!(::std::primitive::#t::MAX.min(i64::MAX as ::std::primitive::#t) as i64);
            let (lo, hi) = (b(lo, quote!(::std::primitive::#t::MIN as i64)), b(hi, max));
            (
                quote!(Int { lo: #lo, hi: #hi }),
                quote! { {
                let i = v.as_integer().ok_or_else(bad)?;
                if i < #lo || i > #hi { return ::std::result::Result::Err(bad()); }
                i as ::std::primitive::#t } },
            )
        }
        _ => return Err(Error::new_spanned(ty, "knob type")),
    })
}

pub(crate) fn derive(item: Tokens) -> syn::Result<Tokens> {
    let input: DeriveInput = syn::parse2(item)?;
    let mut root = None;
    for a in input.attrs.iter().filter(|a| a.path().is_ident("knobs")) {
        a.parse_nested_meta(|m| {
            root = Some(m.value()?.parse::<LitStr>()?.value());
            Ok(())
        })?;
    }
    let name = &input.ident;
    let Data::Struct(DataStruct {
        fields: Fields::Named(named),
        ..
    }) = &input.data
    else {
        return Err(Error::new_spanned(name, "Knobs: named struct"));
    };
    let path = root.clone().unwrap_or_default();
    let (mut defaults, mut pushes, mut reads) = (vec![], vec![], vec![]);
    for f in &named.named {
        let Some(id) = &f.ident else { continue };
        let (key, ty) = (id.to_string(), &f.ty);
        let (mut k, mut doc) = (HashMap::new(), vec![]);
        for a in &f.attrs {
            match &a.meta {
                Meta::NameValue(nv) if a.path().is_ident("doc") => {
                    doc.push(text(&nv.value).trim().to_string())
                }
                Meta::List(_) if a.path().is_ident("knob") => a.parse_nested_meta(|m| {
                    let v = match m.input.peek(Token![=]) {
                        true => m.value()?.parse()?,
                        false => syn::parse_quote!(true),
                    };
                    k.insert(m.path.require_ident()?.to_string(), v);
                    Ok(())
                })?,
                _ => {}
            }
        }
        let g = k.contains_key("group");
        let read = |conv: Tokens| {
            quote! { #id: match t.get(#key) {
                ::std::option::Option::None => d.#id,
                ::std::option::Option::Some(v) => {
                    let bad = || ::konyok_config::Error::InvalidInput(::std::format!("{}.{}: invalid value {v}", <Self as ::konyok_config::Section>::PATH, #key));
                    #conv
                }
            } }
        };
        if g {
            defaults.push(quote! { #id: <#ty as ::std::default::Default>::default() });
            pushes.push(quote! {
                let g = join(<Self as ::konyok_config::Section>::PATH, #key);
                for f in <#ty as ::konyok_config::Section>::fields() {
                    let mut f = f.clone();
                    f.path = ::std::boxed::Box::leak(join(&g, f.path).into_boxed_str());
                    v.push(leak(f));
                }
            });
            reads.push(read(quote! { <#ty as ::konyok_config::Section>::from_table(v.as_table().ok_or_else(bad)?)? }));
            continue;
        }
        let opt = last(ty).filter(|(n, _)| n == "Option");
        let inner = match opt.as_ref().map(|(_, s)| &s.arguments) {
            Some(PathArguments::AngleBracketed(a)) => a.args.iter().find_map(|g| match g {
                GenericArgument::Type(t) => Some(t),
                _ => None,
            }),
            _ => None,
        }
        .unwrap_or(ty);
        let (kty, conv) = kind(inner, &k)?;
        let dflt = match (k.get("default"), opt.is_some()) {
            (Some(e), false) if matches!(last(inner), Some((n, _)) if n == "String" || n == "PathBuf") =>
            {
                quote!((#e).into())
            }
            (Some(e), false) => quote!(#e),
            _ => quote!(::std::default::Default::default()),
        };
        defaults.push(quote! { #id: #dflt });
        let dtext = k.get("default").map(text).unwrap_or_default();
        let rule = k
            .get("legacy")
            .map_or(quote!(::std::option::Option::None), |l| {
                let r = k.get("rule").map_or("parse".into(), text);
                let r = match (r.as_str(), k.get("map")) {
                    ("not0", _) => quote!(Not0),
                    ("is1", _) => quote!(Is1),
                    ("set", _) => quote!(Set),
                    ("set_not0", _) => quote!(SetNot0),
                    ("parse", _) => quote!(Parse),
                    ("map", Some(m)) => quote!(Map(&#m)),
                    _ => quote!(compile_error!(
                        "rule: not0, is1, set, set_not0, parse, map (with map = [..])"
                    )),
                };
                quote!(::std::option::Option::Some((#l, ::konyok_config::Rule::#r)))
            });
        let env = k.get("env").map_or(
            quote!(::std::option::Option::None),
            |e| quote!(::std::option::Option::Some(#e)),
        );
        let (doc, env_only) = (doc.join(" "), k.contains_key("env_only"));
        pushes.push(quote! {
            let path = ::std::boxed::Box::leak(join(<Self as ::konyok_config::Section>::PATH, #key).into_boxed_str());
            v.push(leak(::konyok_config::Field { path, ty: ::konyok_config::Ty::#kty, default: #dtext, doc: #doc, legacy: #rule, env: #env, env_only: #env_only }));
        });
        reads.push(read(if opt.is_some() {
            quote!(::std::option::Option::Some(#conv))
        } else {
            conv
        }));
    }
    let register = root
        .is_some()
        .then(|| quote! { ::konyok_config::register_section!(#name); });
    Ok(quote! {
        impl ::std::default::Default for #name {
            fn default() -> Self { Self { #(#defaults,)* } }
        }
        #[allow(clippy::cast_possible_wrap, clippy::cast_possible_truncation, clippy::cast_lossless)]
        impl ::konyok_config::Section for #name {
            const PATH: &'static str = #path;
            fn fields() -> ::std::vec::Vec<&'static ::konyok_config::Field> {
                fn join(a: &str, b: &str) -> ::std::string::String {
                    [a, b].iter().filter(|s| !s.is_empty()).copied().collect::<::std::vec::Vec<_>>().join(".")
                }
                fn leak<T>(x: T) -> &'static T { ::std::boxed::Box::leak(::std::boxed::Box::new(x)) }
                static FIELDS: ::std::sync::OnceLock<::std::vec::Vec<&'static ::konyok_config::Field>> = ::std::sync::OnceLock::new();
                FIELDS.get_or_init(|| {
                    let mut v = ::std::vec::Vec::new();
                    #(#pushes)*
                    v
                }).clone()
            }
            fn from_table(t: &::konyok_config::toml::Table) -> ::konyok_config::R<Self> {
                let d = <Self as ::std::default::Default>::default();
                ::std::result::Result::Ok(Self { #(#reads,)* })
            }
        }
        #register
    })
}
