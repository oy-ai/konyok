// SPDX-License-Identifier: Apache-2.0

//! The plugin mechanism (ARCHITECTURE.md §3).
//!
//! * Every plugin trait extends [`Plugin`] (an id plus a description).
//! * A layer declares one registry per plugin trait with [`declare_registry!`]. This generates a
//!   newtype around `&'static dyn Trait`, wires it into `inventory`, and gives it `all()`, `get(id)`,
//!   `require(id)`, `ids()` and `validate()`.
//! * A plugin crate registers a value with [`register!`]. The value must be a constant expression
//!   (usually a unit struct or a `const` struct literal): registration is static, link-time, zero-cost.
//! * Exactly one registration serves an id, whatever the link order: lookups read a table built
//!   once from every registration ([`__resolve`]). Precedence: a registration declared with
//!   `register!(Registry, Value, replaces = "id")` > a built-in one (registered by the crate that
//!   declares the registry) > the rest, ties broken by provider crate name. A conflict (two
//!   registrations of an id without one `replaces` over them, two `replaces`, or a `replaces` that
//!   is not the registration's own id) never stops a release build: one `warning:` line on stderr
//!   names the providers and the winner serves. `validate()` (the CI gate) always fails on it, and
//!   so does `require` in debug-assertion builds (tests, dev).
//! * A plugin crate calls [`plugin_anchor!`] once; the composition root (`konyok`) lists plugin
//!   crates in [`link_plugins!`] so the linker keeps them. Adding a plugin = a dependency + one entry
//!   there; no core crate changes.
//!
//! ```
//! use konyok_core::{Plugin, declare_registry, register};
//!
//! pub trait Greeter: Plugin {
//!     fn greet(&self) -> String;
//! }
//! declare_registry!(
//!     /// All greeters.
//!     pub GreeterRegistry => dyn Greeter
//! );
//!
//! struct Hello;
//! impl Plugin for Hello {
//!     fn id(&self) -> &'static str { "hello" }
//! }
//! impl Greeter for Hello {
//!     fn greet(&self) -> String { "hi".into() }
//! }
//! register!(GreeterRegistry, Hello);
//!
//! # fn main() -> konyok_core::Result<()> {
//! assert_eq!(GreeterRegistry::require("hello")?.greet(), "hi");
//! GreeterRegistry::validate()?;
//! # Ok(()) }
//! ```

/// Static description of a plugin, for `/status`, `konyok plugins` and logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PluginInfo {
    /// The registry-unique id (`"arch_a"`, `"q2_0"`, `"cuda"`, ...).
    pub id: &'static str,
    /// One line: what it is.
    pub description: &'static str,
    /// The crate that provides it (`env!("CARGO_PKG_NAME")` at the registration site).
    pub provider: &'static str,
}

/// Supertrait of every plugin trait.
pub trait Plugin: Send + Sync + 'static {
    /// Registry-unique, stable id. Lower snake case. Used in configs, logs and on the wire.
    fn id(&self) -> &'static str;

    /// One-line description.
    fn description(&self) -> &'static str {
        ""
    }
}

/// Declare a registry for a plugin trait. See the module docs.
#[macro_export]
macro_rules! declare_registry {
    ($(#[$meta:meta])* $vis:vis $name:ident => dyn $tr:path) => {
        $(#[$meta])*
        #[derive(Clone, Copy)]
        $vis struct $name {
            /// The registered plugin.
            pub plugin: &'static dyn $tr,
            /// The crate that registered it.
            pub provider: &'static str,
            /// `Some(id)`: an override of the plain registration of `id` (its own id).
            pub replaces: ::core::option::Option<&'static str>,
        }

        impl ::core::fmt::Debug for $name {
            fn fmt(&self, f: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("id", &$crate::registry::Plugin::id(self.plugin))
                    .field("provider", &self.provider)
                    .field("replaces", &self.replaces)
                    .finish()
            }
        }

        $crate::__inventory::collect!($name);

        #[allow(dead_code)]
        impl $name {
            /// Used by [`register!`]; not meant to be called directly.
            #[doc(hidden)]
            pub const fn __new(plugin: &'static dyn $tr, provider: &'static str) -> Self {
                Self { plugin, provider, replaces: ::core::option::Option::None }
            }

            /// Used by [`register!`] with `replaces = "id"`; not meant to be called directly.
            #[doc(hidden)]
            pub const fn __new_replacing(
                plugin: &'static dyn $tr,
                provider: &'static str,
                replaces: &'static str,
            ) -> Self {
                Self { plugin, provider, replaces: ::core::option::Option::Some(replaces) }
            }

            /// The lookup table: built once from every registration, independent of link order;
            /// id → (winner, its provider, its description, the conflict if any).
            #[allow(clippy::type_complexity)]
            fn __table() -> &'static ::std::collections::BTreeMap<
                &'static str,
                (&'static dyn $tr, &'static str, &'static str, ::core::option::Option<::std::string::String>),
            > {
                static TABLE: ::std::sync::OnceLock<
                    ::std::collections::BTreeMap<
                        &'static str,
                        (
                            &'static dyn $tr,
                            &'static str,
                            &'static str,
                            ::core::option::Option<::std::string::String>,
                        ),
                    >,
                > = ::std::sync::OnceLock::new();
                TABLE.get_or_init(|| {
                    let t = $crate::registry::__resolve(
                        stringify!($name),
                        env!("CARGO_PKG_NAME"),
                        $crate::__inventory::iter::<$name>()
                            .map(|r| {
                                (
                                    $crate::registry::Plugin::id(r.plugin),
                                    r.provider,
                                    $crate::registry::Plugin::description(r.plugin),
                                    r.replaces,
                                    r.plugin,
                                )
                            })
                            .collect(),
                    );
                    for (_, _, _, c) in t.values() {
                        if let ::core::option::Option::Some(c) = c {
                            ::std::eprintln!("warning: {c}");
                        }
                    }
                    t
                })
            }

            /// The plugin serving each id, sorted by id (deterministic across builds).
            pub fn all() -> ::std::vec::Vec<&'static dyn $tr> {
                Self::__table().values().map(|w| w.0).collect()
            }

            /// Every served id, sorted.
            pub fn ids() -> ::std::vec::Vec<&'static str> {
                Self::__table().keys().copied().collect()
            }

            /// Static info for the plugin serving each id, sorted by id.
            pub fn infos() -> ::std::vec::Vec<$crate::registry::PluginInfo> {
                Self::__table()
                    .iter()
                    .map(|(id, w)| $crate::registry::PluginInfo {
                        id: *id,
                        description: w.2,
                        provider: w.1,
                    })
                    .collect()
            }

            /// The plugin serving this id, if registered.
            pub fn get(id: &str) -> ::core::option::Option<&'static dyn $tr> {
                Self::__table().get(id).map(|w| w.0)
            }

            /// The plugin serving this id, or [`Error::NotFound`]($crate::Error::NotFound) naming
            /// the registry and the ids that do exist. In debug-assertion builds a conflict on the
            /// id is [`Error::Internal`]($crate::Error::Internal) naming the providers.
            pub fn require(id: &str) -> $crate::Result<&'static dyn $tr> {
                match Self::__table().get(id) {
                    ::core::option::Option::Some((_, _, _, ::core::option::Option::Some(c)))
                        if cfg!(debug_assertions) =>
                    {
                        ::core::result::Result::Err($crate::Error::Internal(c.clone()))
                    }
                    ::core::option::Option::Some(w) => ::core::result::Result::Ok(w.0),
                    ::core::option::Option::None => {
                        ::core::result::Result::Err($crate::Error::NotFound(format!(
                            "{} has no plugin {:?} (registered: {:?})",
                            stringify!($name),
                            id,
                            Self::ids()
                        )))
                    }
                }
            }

            /// Fails on any conflicting registration (two plugins with one id and no `replaces`
            /// over them, two `replaces` of one id, a `replaces` that is not the own id). Run at
            /// startup and in the conformance tests (the CI gate).
            pub fn validate() -> $crate::Result<()> {
                match Self::__table().values().find_map(|w| w.3.as_ref()) {
                    ::core::option::Option::Some(c) => {
                        ::core::result::Result::Err($crate::Error::Internal(c.clone()))
                    }
                    ::core::option::Option::None => ::core::result::Result::Ok(()),
                }
            }
        }
    };
}

/// Register a plugin value (a constant expression) into a registry declared with
/// [`declare_registry!`].
#[macro_export]
macro_rules! register {
    ($registry:ty, $plugin:expr, replaces = $id:literal) => {
        $crate::__inventory::submit! {
            <$registry>::__new_replacing(&$plugin, env!("CARGO_PKG_NAME"), $id)
        }
    };
    ($registry:ty, $plugin:expr) => {
        $crate::__inventory::submit! {
            <$registry>::__new(&$plugin, env!("CARGO_PKG_NAME"))
        }
    };
}

/// Emit the anchor function a plugin crate exposes so the composition root can force-link it.
/// Call once at the plugin crate root.
#[macro_export]
macro_rules! plugin_anchor {
    () => {
        /// Link anchor for `konyok_core::link_plugins!`. Does nothing.
        #[doc(hidden)]
        #[inline(never)]
        pub fn __konyok_plugin_anchor() -> &'static str {
            env!("CARGO_PKG_NAME")
        }
    };
}

/// In the composition root: force-link the listed plugin crates and return their names.
///
/// ```ignore
/// let linked = konyok_core::link_plugins!(konyok_model_qwen35, konyok_model_laya);
/// ```
#[macro_export]
macro_rules! link_plugins {
    ($($krate:ident),* $(,)?) => {
        [$( ::std::hint::black_box($krate::__konyok_plugin_anchor()) ),*]
    };
}

/// Build a registry's lookup table (used by [`declare_registry!`]): per id the winning
/// registration `(value, provider, description)` and the conflict message, if any. Registrations
/// are `(id, provider, description, replaces, value)`, in any order: the result does not depend on
/// it. Precedence: `replaces` (own id) > built-in (`provider == home`, the declaring crate) > the
/// rest; ties by provider, then description. A conflict is two registrations of an id with no single
/// `replaces` above the rest, or a `replaces` that is not the registration's own id (ranked as a
/// plain registration).
///
/// `KONYOK_NO_REPLACES=1`: every `replaces` override steps back where the id has another
/// registration, so the provider it replaced serves (reference launch traces are recorded so).
#[doc(hidden)]
#[allow(clippy::type_complexity)]
pub fn __resolve<T: Copy>(
    registry: &str,
    home: &str,
    mut regs: Vec<(
        &'static str,
        &'static str,
        &'static str,
        Option<&'static str>,
        T,
    )>,
) -> std::collections::BTreeMap<&'static str, (T, &'static str, &'static str, Option<String>)> {
    let rank = |r: &(
        &'static str,
        &'static str,
        &'static str,
        Option<&'static str>,
        T,
    )| {
        let class = if r.3 == Some(r.0) {
            0
        } else if r.1 == home {
            1
        } else {
            2
        };
        (r.0, class, r.1, r.2)
    };
    if std::env::var_os("KONYOK_NO_REPLACES").is_some_and(|v| v != "0") {
        let ids: Vec<&'static str> = regs
            .iter()
            .filter(|r| r.3 != Some(r.0))
            .map(|r| r.0)
            .collect();
        regs.retain(|r| r.3 != Some(r.0) || !ids.contains(&r.0));
    }
    regs.sort_by(|a, b| rank(a).cmp(&rank(b)));
    let mut table = std::collections::BTreeMap::new();
    for group in regs.chunk_by(|a, b| a.0 == b.0) {
        let (id, win) = (group[0].0, &group[0]);
        let who = |r: &(
            &'static str,
            &'static str,
            &'static str,
            Option<&'static str>,
            T,
        )| { format!("{} ({:?})", r.1, r.2) };
        let bad = group.iter().find(|r| r.3.is_some_and(|x| x != r.0));
        let overrides = group.iter().filter(|r| r.3 == Some(r.0)).count();
        let conflict = if let Some(r) = bad {
            Some(format!(
                "{registry}: {} registers {id:?} with `replaces = {:?}` (an override replaces its own id)",
                who(r),
                r.3.unwrap_or_default()
            ))
        } else if overrides > 1 {
            Some(format!(
                "{registry}: {id:?} is replaced twice: by {} and by {}; {} serves",
                who(&group[0]),
                who(&group[1]),
                win.1
            ))
        } else if overrides == 0 && group.len() > 1 {
            Some(format!(
                "{registry}: duplicate plugin id {id:?}: {} and {}; {} serves (declare the intended one \
                 with `register!(..., replaces = {id:?})`)",
                who(&group[0]),
                who(&group[1]),
                win.1
            ))
        } else {
            None
        };
        table.insert(id, (win.4, win.1, win.2, conflict));
    }
    table
}

#[cfg(test)]
mod tests {
    use super::Plugin;

    trait Thing: Plugin {
        fn n(&self) -> u32;
    }
    declare_registry!(ThingRegistry => dyn Thing);

    struct A;
    impl Plugin for A {
        fn id(&self) -> &'static str {
            "a"
        }
    }
    impl Thing for A {
        fn n(&self) -> u32 {
            1
        }
    }
    struct B {
        n: u32,
    }
    impl Plugin for B {
        fn id(&self) -> &'static str {
            "b"
        }
        fn description(&self) -> &'static str {
            "the b thing"
        }
    }
    impl Thing for B {
        fn n(&self) -> u32 {
            self.n
        }
    }
    register!(ThingRegistry, A);
    register!(ThingRegistry, B { n: 7 });

    #[test]
    fn registry_collects_and_sorts() {
        assert_eq!(ThingRegistry::ids(), vec!["a", "b"]);
        assert_eq!(ThingRegistry::require("b").unwrap().n(), 7);
        assert!(ThingRegistry::get("c").is_none());
        let err = ThingRegistry::require("c").err().unwrap();
        assert_eq!(err.kind(), crate::ErrorKind::NotFound);
        ThingRegistry::validate().unwrap();
        let infos = ThingRegistry::infos();
        assert_eq!(infos[1].description, "the b thing");
        assert_eq!(infos[1].provider, "konyok-core");
    }

    declare_registry!(OverRegistry => dyn Thing);
    register!(OverRegistry, B { n: 7 });
    register!(OverRegistry, B { n: 9 }, replaces = "b");
    register!(OverRegistry, A);

    /// An override declared on the registration wins over the plain one, whatever the link order.
    #[test]
    fn an_override_serves_its_id() {
        assert_eq!(OverRegistry::ids(), vec!["a", "b"]);
        assert_eq!(OverRegistry::require("b").unwrap().n(), 9);
        assert_eq!(OverRegistry::get("b").unwrap().n(), 9);
        assert_eq!(OverRegistry::all().len(), 2);
        OverRegistry::validate().unwrap();
    }

    declare_registry!(DupRegistry => dyn Thing);
    register!(DupRegistry, B { n: 1 });
    register!(DupRegistry, B { n: 2 });
    register!(DupRegistry, A);

    /// Two plain registrations of one id: under test (debug assertions) an error naming both; the
    /// winner is still deterministic (by provider crate name, then description).
    #[test]
    fn a_duplicate_id_is_an_error_under_test() {
        let e = DupRegistry::require("b").err().unwrap();
        assert_eq!(e.kind(), crate::ErrorKind::Internal);
        assert!(e.to_string().contains("duplicate plugin id \"b\""), "{e}");
        assert!(DupRegistry::validate().is_err());
        assert_eq!(
            DupRegistry::require("a").unwrap().n(),
            1,
            "other ids unaffected"
        );
        assert_eq!(DupRegistry::ids(), vec!["a", "b"]);
        assert!(
            DupRegistry::get("b").is_some(),
            "release behaviour: the winner serves"
        );
    }

    type Reg = (
        &'static str,
        &'static str,
        &'static str,
        Option<&'static str>,
        u32,
    );

    fn reg(provider: &'static str, replaces: Option<&'static str>, v: u32) -> Reg {
        ("x", provider, "", replaces, v)
    }

    /// The resolver (release behaviour: never fails) in both registration orders: `replaces`, then
    /// built-in, then the rest. Two plain plugins and two `replaces` go by crate name, with a
    /// conflict; a `replaces` of another id is a conflict and ranks as plain; an override alone (the
    /// plugin it replaced is gone) serves cleanly.
    #[test]
    fn resolution_does_not_depend_on_registration_order() {
        let both = |a: Reg, b: Reg| {
            let x = super::__resolve("R", "konyok-graph", vec![a, b])
                .remove("x")
                .unwrap();
            let y = super::__resolve("R", "konyok-graph", vec![b, a])
                .remove("x")
                .unwrap();
            assert_eq!((x.0, x.1, &x.3), (y.0, y.1, &y.3));
            (x.0, x.3)
        };
        let (plugin, home, over) = (
            reg("konyok-model-x", None, 1),
            reg("konyok-graph", None, 2),
            reg("konyok-exec", Some("x"), 3),
        );
        assert_eq!(both(plugin, over), (3, None));
        assert_eq!(both(home, over), (3, None));
        let (w, c) = both(plugin, home);
        assert_eq!(w, 2);
        assert!(c.unwrap().contains("duplicate plugin id \"x\""));
        let (w, c) = both(reg("konyok-b", None, 1), reg("konyok-a", None, 2));
        assert_eq!(w, 2);
        assert!(
            c.unwrap()
                .contains("konyok-a (\"\") and konyok-b (\"\"); konyok-a serves")
        );
        let (w, c) = both(reg("konyok-q", Some("x"), 1), reg("konyok-p", Some("x"), 2));
        assert_eq!(w, 2);
        assert!(c.unwrap().contains("replaced twice"));
        let (w, c) = both(reg("konyok-a", Some("y"), 1), reg("konyok-b", None, 2));
        assert_eq!(w, 1);
        assert!(c.unwrap().contains("replaces = \"y\""));
        let t = super::__resolve("R", "konyok-graph", vec![over]);
        assert_eq!((t["x"].0, &t["x"].3), (3, &None));
    }
}
