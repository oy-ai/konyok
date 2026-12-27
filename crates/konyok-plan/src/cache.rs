// SPDX-License-Identifier: Apache-2.0

//! Task P03 (H): tilings per call class, with the kernels that declined excluded. M6 6P03: a
//! class pinned by a `plan.lock` replays the lock's steps instead of tiling (selection order:
//! lock, then the tiler's own order).

use crate::lock::Lock;
use crate::{Step, fuse};
use konyok_core::{Error, Result};
use konyok_ir::graph::readers;
use konyok_ir::{CallClass, Graph, Kernel, SelectCx};
use std::collections::{BTreeMap, BTreeSet};

/// The tiling of each call class seen so far.
pub struct Plans {
    ks: Vec<&'static dyn Kernel>,
    /// `fusion.disable`: kernel ids off for every class.
    off: BTreeSet<&'static str>,
    /// Per class: kernel ids that declined in that class.
    excluded: BTreeMap<CallClass, BTreeSet<&'static str>>,
    built: BTreeMap<CallClass, Vec<Step>>,
    /// 6P03. Pinned classes, keyed by the class as a lock step line writes it (`{:?}`): the
    /// (kernel id, root node name) of each step, in plan order.
    pins: BTreeMap<String, Vec<(String, String)>>,
    /// Bumped whenever a built tiling is dropped ([`Plans::pin`], [`Plans::exclude`]): a decode
    /// recording keys on it, so a re-tiled class records again.
    generation: u64,
}

impl std::fmt::Debug for Plans {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Plans")
            .field("off", &self.off)
            .field("excluded", &self.excluded)
            .field("built", &self.built.keys().collect::<Vec<_>>())
            .field("pins", &self.pins.keys().collect::<Vec<_>>())
            .finish()
    }
}

impl Plans {
    pub fn new(ks: Vec<&'static dyn Kernel>, off: BTreeSet<&'static str>) -> Plans {
        Plans {
            ks,
            off,
            excluded: BTreeMap::new(),
            built: BTreeMap::new(),
            pins: BTreeMap::new(),
            generation: 0,
        }
    }

    /// How many times built tilings were dropped so far (a recording of a plan's launches is
    /// valid only while this holds).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// 6P03. Pin every class whose step lines `lock` holds (`lock::text`: `<kernel id> <root node
    /// name> <class>`; the class is the `CallClass` the line names, not the `class` label). A
    /// malformed line is an error; built classes are dropped.
    pub fn pin(&mut self, lock: &Lock) -> Result<()> {
        let mut pins: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for c in &lock.classes {
            for line in c.steps.lines() {
                let bad =
                    || Error::InvalidInput(format!("plan.lock class {}: line {line:?}", c.class));
                let (id, rest) = line.split_once(' ').ok_or_else(bad)?;
                let (root, class) = rest.split_once(' ').ok_or_else(bad)?;
                pins.entry(class.to_string())
                    .or_default()
                    .push((id.to_string(), root.to_string()));
            }
        }
        self.pins.extend(pins);
        self.built.clear();
        self.generation += 1;
        Ok(())
    }

    /// 6P03. Whether `class` is pinned by a lock.
    pub fn locked(&self, class: CallClass) -> bool {
        self.pins.contains_key(&format!("{class:?}"))
    }

    /// P03. The steps of `cx.class`: built once by `crate::fuse::tile(g, ks, cx, off ∪
    /// excluded[cx.class])` and kept until [`Plans::exclude`] drops them; a tile error is
    /// returned and nothing is kept. 6P03: a pinned class is built by [`replay`] instead.
    pub fn get_or_build(&mut self, g: &Graph, cx: &SelectCx<'_>) -> Result<&[Step]> {
        if !self.built.contains_key(&cx.class) {
            let steps = match self.pins.get(&format!("{:?}", cx.class)) {
                Some(pin) => replay(g, &self.ks, cx, pin)?,
                None => {
                    let mut off = self.off.clone();
                    off.extend(self.excluded.get(&cx.class).into_iter().flatten().copied());
                    fuse::tile(g, &self.ks, cx, &off)?
                }
            };
            self.built.insert(cx.class, steps);
        }
        Ok(self.built[&cx.class].as_slice())
    }

    /// P03. Kernel `id` declined in `class`: add it to that class's excluded set and drop the
    /// class's steps (other classes keep theirs). 6P03: a pin of `class` that names `id` goes
    /// (the class is tiled again, unlocked).
    pub fn exclude(&mut self, class: CallClass, id: &'static str) {
        self.excluded.entry(class).or_default().insert(id);
        self.built.remove(&class);
        self.generation += 1;
        let key = format!("{class:?}");
        if self
            .pins
            .get(&key)
            .is_some_and(|p| p.iter().any(|(k, _)| k == id))
        {
            self.pins.remove(&key);
        }
    }
}

/// 6P03. The steps of a pinned class: per pin, last first (as `fuse::tile` visits), the kernel
/// `id` of `ks` matched (`konyok_ir::pat::find`, closed, `guard`) at the last uncovered node named
/// `root` it matches; then every node must be covered. Steps keep the lock's order. Any miss is
/// `InvalidInput` naming `plan.lock`, the kernel and the node.
fn replay(
    g: &Graph,
    ks: &[&'static dyn Kernel],
    cx: &SelectCx<'_>,
    pin: &[(String, String)],
) -> Result<Vec<Step>> {
    let rd = readers(g);
    let mut used = vec![false; g.nodes.len()];
    let mut steps = Vec::with_capacity(pin.len());
    for (id, root) in pin.iter().rev() {
        let miss = |why: &str| {
            Error::InvalidInput(format!(
                "plan.lock: kernel {id} at node {root}: {why} ({:?})",
                cx.class
            ))
        };
        let k = *ks
            .iter()
            .find(|k| k.id() == id)
            .ok_or_else(|| miss("no such kernel"))?;
        let m = (0..g.nodes.len())
            .rev()
            .filter(|&n| !used[n] && g.nodes[n].name == *root)
            .filter_map(|n| konyok_ir::pat::find(g, k.decl().pat, n as u32, &used))
            .find(|m| fuse::closed(g, &rd, m) && k.guard(m, cx))
            .ok_or_else(|| miss("does not match"))?;
        for mn in &m.nodes {
            used[mn.id as usize] = true;
        }
        steps.push(Step { kernel: k, m });
    }
    if let Some(n) = used.iter().position(|u| !u) {
        return Err(Error::InvalidInput(format!(
            "plan.lock: node {} ({}) is not covered ({:?})",
            g.nodes[n].name, g.nodes[n].op, cx.class
        )));
    }
    steps.reverse();
    Ok(steps)
}
