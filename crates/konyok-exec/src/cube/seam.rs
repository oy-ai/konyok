// SPDX-License-Identifier: Apache-2.0

//! CONTRACT (O), M4-C0: the seams konyok-m4.md §1 assumed, mapped onto what landed on an earlier branch
//! (M2a, M2b, M3 N01–N08, 3v NV1). Aliases only; the decisions are konyok-m4.md §1.1.
//!
//! | m4.md §1 sketch | on an earlier branch | M4 reading |
//! |---|---|---|
//! | `konyok_plan::Plan { items, bufs, slots }` | [`Plan`] `{ class, steps, preps, arena, decl, bytes }` | a Cube plan is an [`konyok_plan`] plan whose steps are Cube rules; `run` / `dry` replay `Kernel::emit` of each step into a Cube [`Encoder`] (as the Metal executor does), there is no item list |
//! | `Buf::{Val, Weight, State, Tmp, Table}`, `BufId = u32` | [`BufId`] `{ Val(v, part), W(w), State(s, part), Scratch(i), Io(..) }` + [`BufRef`] | `Tmp` = `Scratch`; `Table` = a `W` id past the graph's weights, handed out by `CubeLoader::table` |
//! | `Launch { kernel, bufs, params: Vec<u32>, grid }` | [`Launch`] `{ name, pso, bufs, writes, params: [u64], grid, threads }` | Cube: `name` = launcher id, `pso` = its index from `Encoder::pso(id)`, `params` = the launcher args `a` (each < 2^32), `grid = [1, 1, 1]`, `threads = 0`; the launcher's `describe` gives the dispatches |
//! | `Encoder { launch, barrier, host, t, seqs, val, tmp }` | [`Encoder`] (M3 N01: `step`, `pso`, `launch`, `write`, `barrier`, `host`, `regs`, `tap`, `seqs`, `focus`) | the Cube executor implements it; `pso_src` (hand source) answers `Unsupported` (hand MSL reaches a Cube plan as a launcher), `wait` / `signal` are no-ops |
//! | plan arena slots | [`Layout`] (`konyok_plan::arena::Arena`: slot per value part, bytes per slot) | the device arena of M4-E02 is built from `Layout::bytes` |
//! | `SelectCx { .., r, caps, off }` | [`SelectCx`] `{ g, class, numerics, backend, caps }`; `off` is `tile`'s argument | M4-C0r: `caps: Option<&DevCaps>` is a field (the Cube planner sets it, a Cube rule's `guard` reads `cx.caps`; `None` elsewhere); the thread-local bridge `cube::sel` is gone |
//! | seam 1: `kv_append` yields a version | `kv_append` has no output; `attend` takes `version ids[1]` (B12x) | M4-C0b adds the optional output and threads it |
//! | seam 2: step variables | [`step`] (`konyok_ops::step`: `[LO, HI, POS]` device words on CUDA, scalars elsewhere) | unchanged |
//! | seam 3: state protocol | [`SequenceCache`] `{ kv, state, advance, truncate }`, [`KvLayer`] `{ reserve, pages, commit_replayed }`, [`StateLayer`] `{ get, set }` | unchanged (`SlotState` is `StateLayer`) |
//! | seam 4: back-end-neutral executor | [`DeviceDecode`] (konyok-graph); Metal's `plan::device::CallDev` is Apple-only | the Cube executor drives `GraphModel` (M4-E08), not `PlanModel` |
//! | seam 6: `tile` filters by `decl().backend` | callers filter (`model.rs`, `plan/run.rs`) | the Cube planner passes `Cube` kernels (and `Cuda` ones on a CUDA plan) |

pub use konyok_graph::{DeviceDecode, KvLayer, SequenceCache, StateLayer};
pub use konyok_ir::kernel::{Backend, BufId, BufRef, Encoder, Launch, Numerics, SelectCx, StepCx};
pub use konyok_ops::step;
pub use konyok_plan::arena::Arena as Layout;
pub use konyok_plan::plan::{Decls, Plan};
