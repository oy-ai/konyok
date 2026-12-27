// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Andrei Iashchak and oy-ai contributors

//! Eager kernels over the shared device launchers (`konyok_kernel::launch::LaunchRegistry`): how a
//! `src/k/<brick>.rs` file runs the same `#[cube]` kernel a Cube rule runs, on Burn tensors, with
//! no planner between them.
//!
//! A kernel file has three short parts:
//! * `guard` decides on attributes and types only ([`is_form`]); the eager planner gives a guard
//!   no device facts;
//! * `prepare` calls [`prepare`] with a sample of every launch it will make, so a device that
//!   cannot run one is refused at load, and with a function that loads what the launch needs
//!   (`Data`: sizes, device weights);
//! * `run` calls [`run`] with a function that fills the buffers and calls [`Site::launch`].
//!
//! Where the node runs is decided here and not in the kernel: on a CubeCL device the launcher,
//! on any other device the reference brick (`Brick::eval`) on the host. `Data` is loaded and the
//! function given to [`run`] is called on a CubeCL device only.
//!
//! Buffers ([`DevBuf`]) keep the shape of the tensor they are made of. A launcher that reads
//! `stride(0..2)` needs a tensor of that rank: a flat one has no such strides and the kernel would
//! read the wrong cells, so reshape before [`DevBuf::of`]. Nothing here waits for the device or
//! reads a value back.

use crate::eager::cx::{Loader, Parts, Recurrent, cache_slot, loader, node, parts};
use crate::eager::vals::Dyn;
use burn::tensor::{Device, Tensor, TensorData};
use konyok_core::{Error, GgmlType, Result};
use konyok_ir::kernel::{LoadCx, Prep, Ran, RunCx};
use konyok_ir::ty::{Graph, HostState, HostVal, HostW, Node, SeqRows};
use konyok_ir::{BrickRegistry, Dim, Match};
use konyok_mdf::resolved::{AttrVal, StateTy};
use std::sync::Arc;

pub(crate) use device::{DevBuf, Site};

/// A launch a kernel will make: the launcher's id and its arguments for one row.
pub(crate) type Sample<'a> = (&'static str, &'a [u32]);

/// Where a node runs, with what it needs there.
enum Place<Data> {
    Device(Arc<Site>, Data),
    Host(Device, Vec<Option<HostWeight>>),
}

/// A weight of a node that runs on the host, as `F32` bytes.
struct HostWeight {
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

/// Whether the root of `found` has `kind: <kind>` and no attribute outside `known`.
pub(crate) fn is_form(graph: &Graph, found: &Match, kind: &str, known: &[&str]) -> bool {
    node(graph, found.root).is_ok_and(|root| {
        matches!(root.attrs.get("kind"), Some(AttrVal::Lit(word)) if word == kind)
            && root
                .attrs
                .0
                .iter()
                .all(|(name, _)| known.contains(&name.as_str()))
    })
}

/// The sizes of input `index` of `root` after its rows (`[L, E]` of an `a[T, L, E]`).
pub(crate) fn row_dims<const RANK: usize>(
    graph: &Graph,
    root: &Node,
    index: usize,
) -> Result<[usize; RANK]> {
    root.ins
        .get(index)
        .and_then(|&value| row_shape(graph, value))
        .and_then(|dims| dims.try_into().ok())
        .ok_or_else(|| {
            Error::Internal(format!(
                "node {:?}: input {index} has not {RANK} fixed sizes per row",
                root.name
            ))
        })
}

/// The fixed sizes of `value` after its rows; `None` when one is not fixed.
fn row_shape(graph: &Graph, value: u32) -> Option<Vec<usize>> {
    let (rows, rest) = graph.vals.get(value as usize)?.ty.dims.split_first()?;
    let fixed = |dim: &Dim| match dim {
        Dim::C(size) => Some(*size as usize),
        _ => None,
    };
    (*rows == Dim::T).then(|| rest.iter().map(fixed).collect())?
}

/// Sizes as launcher arguments.
pub(crate) fn words<const LEN: usize>(sizes: [usize; LEN]) -> Result<[u32; LEN]> {
    let mut out = [0; LEN];
    for (word, size) in out.iter_mut().zip(sizes) {
        *word = u32::try_from(size)
            .map_err(|_| Error::InvalidInput(format!("launch argument {size} exceeds u32")))?;
    }
    Ok(out)
}

/// The load-time state of a kernel over launchers. On a CubeCL device every launch of `samples`
/// must be one its launcher runs there, and `data` loads what [`run`] hands back; on any other
/// device the node's weights are kept for the reference brick.
pub(crate) fn prepare<Data: Send + Sync + 'static>(
    found: &Match,
    load: &mut LoadCx<'_>,
    samples: &[Sample<'_>],
    data: impl FnOnce(&Node, &mut Loader) -> Result<Data>,
) -> Result<Prep> {
    let root = node(load.g, found.root)?;
    let loader = loader(load)?;
    let place = match Site::open(&loader.device, &loader.kctx.caps) {
        Some(site) => {
            for (id, args) in samples {
                site.accepts(id, args)?;
            }
            Place::Device(site, data(root, loader)?)
        }
        None => Place::Host(loader.device.clone(), host_weights(root, loader)?),
    };
    Ok(Prep(Box::new(place)))
}

/// Runs the node [`prepare`] made `prep` for: `on_device` on a CubeCL device (it writes the node's
/// outputs), else the reference brick.
pub(crate) fn run<Data: Send + Sync + 'static>(
    found: &Match,
    prep: &Prep,
    context: &mut RunCx<'_, '_>,
    on_device: impl FnOnce(&Site, &Data, &mut Parts<'_, '_>, &Node) -> Result<()>,
) -> Result<Ran> {
    let mut parts = parts(context)?;
    let root = node(parts.g, found.root)?;
    let place = prep.0.downcast_ref::<Place<Data>>().ok_or_else(|| {
        Error::Internal(format!("{}: the load state of another kernel", root.name))
    })?;
    match place {
        Place::Device(site, data) => on_device(site, data, &mut parts, root)?,
        Place::Host(device, weights) => on_host(device, weights, &mut parts, root)?,
    }
    Ok(Ran::Done)
}

/// Every weight of `root`, decoded.
fn host_weights(root: &Node, loader: &mut Loader) -> Result<Vec<Option<HostWeight>>> {
    let mut out = Vec::with_capacity(root.sig.weights.len());
    for (slot, index) in root.sig.weights.iter().zip(&root.w) {
        let Some(index) = *index else {
            out.push(None);
            continue;
        };
        let count = slot.shape.iter().product::<u64>() as usize;
        let values = loader.dense(index, count)?;
        out.push(Some(HostWeight {
            shape: slot.shape.clone(),
            bytes: values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect(),
        }));
    }
    Ok(out)
}

/// `Brick::eval` of `root` on the values of this call.
fn on_host(
    device: &Device,
    weights: &[Option<HostWeight>],
    parts: &mut Parts<'_, '_>,
    root: &Node,
) -> Result<()> {
    let inputs = (0..root.ins.len())
        .map(|index| host_input(parts, root, index))
        .collect::<Result<Vec<_>>>()?;
    let weights: Vec<Option<HostW<'_>>> = weights
        .iter()
        .map(|weight| {
            weight.as_ref().map(|weight| HostW {
                shape: &weight.shape,
                ggml: GgmlType::F32,
                bytes: &weight.bytes,
            })
        })
        .collect();
    let brick = BrickRegistry::require(root.op)?;
    let reference = |state: Option<&mut HostState>, seqs: &[SeqRows]| {
        brick.eval(&root.attrs, &inputs, &weights, state, seqs)
    };
    let outputs = match root.state {
        None => reference(None, parts.pass.seqs)?,
        Some(_) => run_sequences(device, parts, root, reference)?,
    };
    if outputs.len() != root.outs.len() {
        return Err(Error::Internal(format!(
            "{}: {} outputs, the node has {}",
            root.name,
            outputs.len(),
            root.outs.len()
        )));
    }
    for (index, output) in outputs.iter().enumerate() {
        parts.output(root, index, Dyn::from_host(output, device)?)?;
    }
    Ok(())
}

/// The recurrent state of `root` for sequence `index` of the call, its window in `shape`; zeros for
/// a fresh sequence. Store the new one with `Pass::set_recurrent`.
pub(crate) fn recurrent(
    parts: &mut Parts<'_, '_>,
    root: &Node,
    index: usize,
    shape: [usize; 2],
    device: &Device,
) -> Result<Recurrent> {
    let [window, cells] = recurrent_sizes(parts.g, root)?;
    if window != shape.iter().product::<usize>() {
        return Err(Error::Internal(format!(
            "{}: a state window of {window} values, the node needs {shape:?}",
            root.name
        )));
    }
    let slot = cache_slot(parts.g, root)?;
    match parts.pass.recurrent(index, slot)? {
        Some((held, _)) if held.shape().num_elements() != window => Err(Error::Internal(format!(
            "{}: the cache holds a window {:?}, want {shape:?}",
            root.name,
            held.dims()
        ))),
        Some((held, cells)) => Ok((held.reshape(shape), cells)),
        None => Ok((
            Tensor::zeros(shape, device),
            Tensor::zeros([1, 1, cells], device),
        )),
    }
}

/// The values of the window and of the cells of `root`'s recurrent state.
fn recurrent_sizes(graph: &Graph, root: &Node) -> Result<[usize; 2]> {
    let state = root
        .state
        .and_then(|state| graph.states.get(state as usize));
    match state.map(|state| &state.ty) {
        Some(StateTy::Recurrent { window, cells }) => Ok([*window as usize, *cells as usize]),
        _ => Err(Error::Unsupported(format!(
            "{}: a launched kernel keeps recurrent state only",
            root.name
        ))),
    }
}

/// `reference` of a node with recurrent state: one sequence after the other, each on the state its
/// cache holds (a verify runs the positions of one sequence this way, every state recorded).
fn run_sequences(
    device: &Device,
    parts: &mut Parts<'_, '_>,
    root: &Node,
    reference: impl Fn(Option<&mut HostState>, &[SeqRows]) -> Result<Vec<HostVal>>,
) -> Result<Vec<HostVal>> {
    let [size, _] = recurrent_sizes(parts.g, root)?;
    let slot = cache_slot(parts.g, root)?;
    let mut outputs: Vec<HostVal> = Vec::new();
    for (index, seq) in parts.pass.seqs.iter().enumerate() {
        let (window, cells) = recurrent(parts, root, index, [1, size], device)?;
        let shape = cells.dims();
        let mut values = konyok_ops::tensor::to_host(window)?;
        values.extend(konyok_ops::tensor::to_host(cells)?);
        let mut state = HostState {
            per_seq: vec![values],
        };
        let alone = SeqRows {
            slot: 0,
            ..seq.clone()
        };
        let results = reference(Some(&mut state), std::slice::from_ref(&alone))?;
        let mut window = state.per_seq.swap_remove(0);
        let cells = window.split_off(size);
        let state = (
            Tensor::from_data(TensorData::new(window, [1, size]), device),
            Tensor::from_data(TensorData::new(cells, shape), device),
        );
        parts.pass.set_recurrent(index, slot, state)?;
        if outputs.is_empty() {
            outputs = results;
        } else {
            for (whole, result) in outputs.iter_mut().zip(&results) {
                copy_rows(whole, result, &seq.rows)?;
            }
        }
    }
    Ok(outputs)
}

/// Copies `rows` of `from` into `into`, two activations of one shape.
fn copy_rows(into: &mut HostVal, from: &HostVal, rows: &std::ops::Range<usize>) -> Result<()> {
    match (into, from) {
        (HostVal::F32 { shape, data }, HostVal::F32 { data: new, .. })
            if data.len() == new.len() =>
        {
            let width: usize = shape.iter().skip(1).product();
            let span = rows.start * width..rows.end * width;
            data[span.clone()].copy_from_slice(&new[span]);
            Ok(())
        }
        _ => Err(Error::Internal(
            "a node with recurrent state has an output that is no activation".into(),
        )),
    }
}

/// Input `index` of `root` on the host, in the shape of its type (activations may arrive with
/// their trailing sizes flattened). A tensor that records gradients is refused: the host form
/// would drop them.
fn host_input(parts: &Parts<'_, '_>, root: &Node, index: usize) -> Result<HostVal> {
    let value = parts.input(root, index)?;
    let records = match value {
        Dyn::A2(tensor) => tensor.device().is_autodiff(),
        Dyn::A3(tensor) => tensor.device().is_autodiff(),
        Dyn::Sel(picks) => picks.w.device().is_autodiff(),
        Dyn::Ids(_) | Dyn::Idx(_) => false,
    };
    if records {
        return Err(Error::Unsupported(format!(
            "{}: no gradient through a launched kernel",
            root.name
        )));
    }
    let mut host = value.to_host()?;
    if let HostVal::F32 { shape, data } = &mut host
        && let Some(dims) = row_shape(parts.g, root.ins[index])
        && value.rows() * dims.iter().product::<usize>() == data.len()
    {
        *shape = std::iter::once(value.rows()).chain(dims).collect();
    }
    Ok(host)
}

konyok_backend::with_cube! {
    /// Launches on a CubeCL device.
    mod device {
        use burn::backend::DispatchDevice;
        use burn::tensor::kind::Basic;
        use burn::tensor::{BackendPrimitive, DType, Device, Shape, Tensor};
        use konyok_backend::BackendCaps;
        use konyok_backend::burn_cubecl::kernel::into_contiguous;
        use konyok_backend::burn_cubecl::tensor::CubeTensor;
        use konyok_backend::burn_cubecl::{CubeBackend, CubeDevice};
        use konyok_backend::cubecl::client::Client;
        use konyok_backend::devcaps::{self, DevCaps};
        use konyok_core::{Error, Result};
        use konyok_kernel::launch::{LaunchCx, LaunchRegistry, Launcher};
        use std::sync::{Arc, Mutex, PoisonError};

        /// A CubeCL device as launchers see it. One per device and process ([`Site::open`]): the
        /// capabilities are read when the first model on the device loads.
        pub(crate) struct Site {
            client: Client,
            device: Device,
            cube: CubeDevice,
            caps: DevCaps,
        }

        static SITES: Mutex<Vec<Arc<Site>>> = Mutex::new(Vec::new());

        /// A device buffer a launcher binds: a dense, row-major tensor that keeps the shape it was
        /// made with.
        #[derive(Clone)]
        pub(crate) struct DevBuf(CubeTensor);

        impl DevBuf {
            /// The buffer of `tensor` (float or int, any rank). A tensor whose rows are not dense
            /// is copied on the device first; a dense one is bound as it is.
            pub(crate) fn of<const RANK: usize, Kind>(tensor: Tensor<RANK, Kind>) -> Result<DevBuf>
            where
                Kind: Basic + BackendPrimitive<CubeBackend, Primitive = CubeTensor>,
            {
                let tensor = tensor.try_into_primitive::<CubeBackend>().map_err(|error| {
                    Error::Unsupported(format!("launch: not a plain CubeCL tensor: {error:?}"))
                })?;
                Ok(DevBuf(into_contiguous(tensor)))
            }

            /// The buffer as a tensor of the kind it holds; `RANK` must be the buffer's rank.
            pub(crate) fn into_tensor<const RANK: usize, Kind>(self) -> Result<Tensor<RANK, Kind>>
            where
                Kind: Basic + BackendPrimitive<CubeBackend, Primitive = CubeTensor>,
            {
                let shape = self.0.meta.shape();
                if shape.num_dims() != RANK {
                    return Err(Error::Internal(format!(
                        "launch: a buffer of shape {shape:?} read as rank {RANK}"
                    )));
                }
                Ok(Tensor::from_primitive::<CubeBackend>(self.0))
            }

            /// This buffer when nothing else holds it, else a device copy: writing to it changes
            /// no other tensor (a cache's snapshot is a second holder of the same memory).
            fn unshared(self) -> DevBuf {
                if self.0.can_mut() {
                    self
                } else {
                    DevBuf(into_contiguous(self.0.copy()))
                }
            }
        }

        impl Site {
            /// The site of `device`; `None` off CubeCL.
            pub(crate) fn open(device: &Device, caps: &BackendCaps) -> Option<Arc<Site>> {
                let DispatchDevice::Cube(cube) = device.as_dispatch() else {
                    return None;
                };
                let mut sites = SITES.lock().unwrap_or_else(PoisonError::into_inner);
                if let Some(site) = sites.iter().find(|site| site.cube == *cube) {
                    return Some(site.clone());
                }
                let site = Arc::new(Site {
                    client: cube.client(),
                    device: device.clone(),
                    cube: cube.clone(),
                    caps: devcaps::of_device(device, caps)?,
                });
                sites.push(site.clone());
                Some(site)
            }

            /// An uninitialised dense buffer.
            pub(crate) fn empty<const RANK: usize>(
                &self,
                shape: [usize; RANK],
                dtype: DType,
            ) -> DevBuf {
                DevBuf(konyok_backend::kernel_output(
                    self.client.clone(),
                    self.cube.clone(),
                    Shape::new(shape),
                    dtype,
                ))
            }

            /// Refuses a launch that launcher `id` does not run on this device.
            pub(crate) fn accepts(&self, id: &str, args: &[u32]) -> Result<()> {
                self.bindings(launcher(id)?, args).map(|_| ())
            }

            /// Runs launcher `id` on `inputs` followed by `outputs` (the order of its header) and
            /// returns the outputs. An output is a buffer of [`Site::empty`], or one whose content
            /// the launcher updates; the latter is copied first when something else holds it.
            ///
            /// `Ok` means that the launch was issued: an unknown id, arguments the launcher does
            /// not run here, a wrong number of buffers, a buffer of another device and an output
            /// without elements are errors.
            pub(crate) fn launch<const OUTPUTS: usize>(
                &self,
                id: &str,
                args: &[u32],
                inputs: Vec<DevBuf>,
                outputs: [DevBuf; OUTPUTS],
            ) -> Result<[DevBuf; OUTPUTS]> {
                let launcher = launcher(id)?;
                let bindings = self.bindings(launcher, args)?;
                let given = inputs.len() + OUTPUTS;
                if OUTPUTS == 0 || given < bindings {
                    return Err(Error::InvalidInput(format!(
                        "launch {id}: {given} buffers with {OUTPUTS} outputs, {bindings} are bound"
                    )));
                }
                if outputs.iter().any(|output| output.0.meta.shape().num_elements() == 0) {
                    return Err(Error::InvalidInput(format!(
                        "launch {id}: an output has no elements"
                    )));
                }
                let outputs = outputs.map(DevBuf::unshared);
                let bufs: Vec<CubeTensor> = inputs
                    .into_iter()
                    .chain(outputs.iter().cloned())
                    .map(|buf| buf.0)
                    .collect();
                if bufs.iter().any(|buf| buf.device != self.cube) {
                    return Err(Error::InvalidInput(format!(
                        "launch {id}: a buffer is not on {:?}",
                        self.cube
                    )));
                }
                let context = LaunchCx {
                    client: &self.client,
                    device: &self.device,
                    caps: &self.caps,
                };
                launcher.launch(&context, args, &bufs)?;
                Ok(outputs)
            }

            /// The most buffers one dispatch of the launch binds.
            fn bindings(&self, launcher: &dyn Launcher, args: &[u32]) -> Result<usize> {
                launcher
                    .describe(args, &self.caps)
                    .and_then(|launches| launches.iter().map(|launch| launch.sizes.len()).max())
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                            "launcher {} does not run {args:?} on {}",
                            launcher.id(),
                            self.caps.runtime
                        ))
                    })
            }
        }

        /// The registered launcher `id`.
        fn launcher(id: &str) -> Result<&'static dyn Launcher> {
            LaunchRegistry::get(id)
                .ok_or_else(|| Error::Unsupported(format!("no launcher {id:?} in this build")))
        }
    }
}

konyok_backend::without_cube! {
    /// This build has no CubeCL runtime: no [`Site`], so nothing launches.
    mod device {
        use burn::tensor::kind::Basic;
        use burn::tensor::{DType, Device, Tensor};
        use konyok_backend::BackendCaps;
        use konyok_core::{Error, Result};
        use std::sync::Arc;

        /// No value of this type exists.
        pub(crate) enum Site {}

        /// Stands in for a buffer; without a [`Site`] nothing binds it.
        #[derive(Clone)]
        pub(crate) struct DevBuf;

        impl DevBuf {
            /// A stand-in, whatever the tensor.
            pub(crate) fn of<const RANK: usize, Kind: Basic>(_: Tensor<RANK, Kind>) -> Result<DevBuf> {
                Ok(DevBuf)
            }

            /// Always refused: a stand-in holds no values.
            pub(crate) fn into_tensor<const RANK: usize, Kind: Basic>(
                self,
            ) -> Result<Tensor<RANK, Kind>> {
                Err(Error::Unsupported("launch: no CubeCL runtime in this build".into()))
            }
        }

        impl Site {
            /// Always `None`.
            pub(crate) fn open(_: &Device, _: &BackendCaps) -> Option<Arc<Site>> {
                None
            }

            /// Never called.
            pub(crate) fn empty<const RANK: usize>(&self, _: [usize; RANK], _: DType) -> DevBuf {
                match *self {}
            }

            /// Never called.
            pub(crate) fn accepts(&self, _: &str, _: &[u32]) -> Result<()> {
                match *self {}
            }

            /// Never called.
            pub(crate) fn launch<const OUTPUTS: usize>(
                &self,
                _: &str,
                _: &[u32],
                _: Vec<DevBuf>,
                _: [DevBuf; OUTPUTS],
            ) -> Result<[DevBuf; OUTPUTS]> {
                match *self {}
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    konyok_backend::with_cube! {
        use super::{DevBuf, Site, words};
        use burn::tensor::{DType, Tensor, TensorData};
        use konyok_core::Result;
        use std::sync::Arc;

        const LAUNCHER: &str = "ops.hc_post_lowrank";
        /// Tokens, streams, width.
        const SHAPE: [usize; 3] = [2, 3, 5];

        /// The site of the CubeCL CPU runtime; `None` when this build has none.
        fn site() -> Option<Arc<Site>> {
            konyok_backend::BackendRegistry::get("cpu")?;
            let (device, caps) = konyok_backend::open_with_caps(&"cpu".parse().unwrap()).unwrap();
            Site::open(&device, &caps)
        }

        fn device() -> burn::tensor::Device {
            konyok_backend::open_with_caps(&"cpu".parse().unwrap()).unwrap().0
        }

        /// `0, 1, 2, ..` in `shape`.
        fn counted<const RANK: usize>(shape: [usize; RANK]) -> Tensor<RANK> {
            let count = shape.iter().product::<usize>();
            let values: Vec<f32> = (0..count).map(|value| value as f32).collect();
            Tensor::from_data(TensorData::new(values, shape), &device())
        }

        fn inputs() -> Vec<DevBuf> {
            let [tokens, streams, width] = SHAPE;
            vec![
                DevBuf::of(counted(SHAPE)).unwrap(),
                DevBuf::of(counted([tokens, width])).unwrap(),
                DevBuf::of(counted([tokens, streams * width + streams])).unwrap(),
            ]
        }

        fn launch(site: &Site, id: &str, inputs: Vec<DevBuf>, out: DevBuf) -> Result<Vec<f32>> {
            let [out] = site.launch(id, &words(SHAPE)?, inputs, [out])?;
            konyok_ops::tensor::to_host(out.into_tensor::<3, burn::tensor::Float>()?)
        }

        fn refusal(result: Result<Vec<f32>>) -> String {
            result.expect_err("the launch must be refused").to_string()
        }

        #[test]
        fn a_launch_that_cannot_run_is_an_error() {
            let Some(site) = site() else { return };
            let out = || site.empty(SHAPE, DType::F32);
            let error = refusal(launch(&site, "ops.none", inputs(), out()));
            assert!(error.contains("no launcher"), "{error}");
            let mut few = inputs();
            few.pop();
            let error = refusal(launch(&site, LAUNCHER, few, out()));
            assert!(error.contains("3 buffers"), "{error}");
            let mut many = inputs();
            many.push(out());
            refusal(launch(&site, LAUNCHER, many, out()));
            let error = refusal(launch(&site, LAUNCHER, inputs(), site.empty([0, 3, 5], DType::F32)));
            assert!(error.contains("no elements"), "{error}");
            assert!(site.launch(LAUNCHER, &[0, 3, 5], inputs(), [out()]).is_err());
            assert!(site.launch(LAUNCHER, &words(SHAPE).unwrap(), inputs(), []).is_err());
            assert!(site.accepts(LAUNCHER, &[1, 3]).is_err());
            assert!(site.accepts("ops.none", &[1, 3, 5]).is_err());
            assert!(site.accepts(LAUNCHER, &[1, 3, 5]).is_ok());
        }

        /// A transposed tensor is laid out densely before the launch; the rank stays.
        #[test]
        fn rows_are_made_dense_and_keep_their_rank() {
            let Some(site) = site() else { return };
            let want = launch(&site, LAUNCHER, inputs(), site.empty(SHAPE, DType::F32)).unwrap();
            let transposed = counted(SHAPE).swap_dims(1, 2);
            let dense = konyok_ops::tensor::to_host(transposed.clone()).unwrap();
            let turned = Tensor::<3>::from_data(TensorData::new(dense, [2, 5, 3]), &device());
            let mut bufs = inputs();
            bufs[0] = DevBuf::of(turned.swap_dims(1, 2)).unwrap();
            assert_eq!(launch(&site, LAUNCHER, bufs, site.empty(SHAPE, DType::F32)).unwrap(), want);
            let buf = DevBuf::of(transposed).unwrap();
            assert!(buf.clone().into_tensor::<1, burn::tensor::Float>().is_err());
            assert_eq!(buf.into_tensor::<3, burn::tensor::Float>().unwrap().dims(), [2, 5, 3]);
        }

        /// Writing to a buffer that a tensor still holds leaves that tensor as it was.
        #[test]
        fn a_shared_output_is_copied_first() {
            let Some(site) = site() else { return };
            let want = launch(&site, LAUNCHER, inputs(), site.empty(SHAPE, DType::F32)).unwrap();
            let held = counted(SHAPE);
            let before = konyok_ops::tensor::to_host(held.clone()).unwrap();
            let out = DevBuf::of(held.clone()).unwrap();
            assert_eq!(launch(&site, LAUNCHER, inputs(), out).unwrap(), want);
            assert_eq!(konyok_ops::tensor::to_host(held).unwrap(), before);
            assert_ne!(want, before);
        }

        /// A buffer nothing else holds is written where it is.
        #[test]
        fn a_fresh_output_is_not_copied() {
            let Some(site) = site() else { return };
            let out = site.empty(SHAPE, DType::F32);
            let place = |buf: &DevBuf| {
                let tensor = buf.clone().into_tensor::<3, burn::tensor::Float>().unwrap();
                konyok_ops::graph::buffer_key(&tensor)
            };
            let before = place(&out);
            let [out] = site.launch(LAUNCHER, &words(SHAPE).unwrap(), inputs(), [out]).unwrap();
            assert_eq!(place(&out), before);
        }

        #[test]
        fn a_device_has_one_site() {
            let (Some(first), Some(second)) = (site(), site()) else { return };
            assert!(Arc::ptr_eq(&first, &second));
        }
    }
}
