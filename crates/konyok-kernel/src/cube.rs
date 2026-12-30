// SPDX-License-Identifier: Apache-2.0

//! The parts that need a CubeCL runtime: [`Problem`], the registry, the device sweep, [`check`].

use crate::tune::{Ranking, with_ranking};
use crate::{Case, Config, Knob, Reference, Rng, Tol, Work};
use burn::tensor::{Tensor, TensorData};
use konyok_backend::burn_cubecl::{CubeBackend, tensor::CubeTensor};
use konyok_backend::cubecl::server::Handle;
use konyok_core::{Error, Result};

pub use burn::tensor::Device;

/// A kernel family's test and bench harness: built once per case and device, launched many times.
pub trait Problem: Sized + 'static {
    /// Inputs for `case` on `dev` from `rng` (weights, activations, cold copies for benches).
    /// [`Error::Unsupported`] skips the device.
    fn new(dev: &Device, case: &Case, rng: &mut Rng) -> Result<Self>;

    /// The knob configurations to test and sweep: by default every combination of the declared
    /// knobs ([`crate::product`]). Problems whose candidates depend on the device (fragment
    /// shapes) list them here instead.
    fn configs(&self, knobs: &[Knob]) -> Vec<Config> {
        crate::product(knobs)
    }

    /// One call: `config` `None` = the production path (autotune or the selected shape), else
    /// that configuration ([`Error::InvalidInput`] / [`Error::Unsupported`]: it does not apply to
    /// this case or device and is skipped). `i` counts the calls (cycle weight copies on it).
    fn launch(&self, config: Option<&Config>, i: u64) -> Result<CubeTensor>;

    /// Other implementations of the same operation on this device (e.g. `konyok-msl`, the
    /// hand-written kernel), benched next to the kernel and cross-checked in the tests.
    fn baselines(&self) -> Vec<&'static str> {
        Vec::new()
    }

    /// One call of baseline `name`.
    fn launch_baseline(&self, name: &str, _i: u64) -> Result<CubeTensor> {
        Err(Error::Unsupported(format!("no baseline {name}")))
    }

    /// Bytes read and FLOPs per call.
    fn work(&self) -> Work;

    /// The weight and activation buffers of call `i` for the ggml reference kernel (same layout
    /// as ggml's: weight rows of blocks, activations `[tokens, cols]` f32), if it can read them.
    fn ggml_inputs(&self, _i: u64) -> Option<(Handle, Handle)> {
        None
    }

    /// The buffers of call `i` for ggml's expert-indexed GEMV (`ggml = "mul_mv_id <type>"`,
    /// `kernel_mul_mv_id`), if the problem routes over an expert bank.
    fn ggml_id_inputs(&self, _i: u64) -> Option<GgmlId> {
        None
    }
}

/// The inputs of ggml's `kernel_mul_mv_id`: `bank` = `experts` matrices of `rows × cols` blocks
/// back to back, `x` `[tokens, cols]` f32 (every slot reads its token's row), `ids` `[tokens, k]`
/// i32; the output is `[tokens, k, rows]` f32.
#[derive(Debug, Clone)]
pub struct GgmlId {
    pub bank: Handle,
    pub x: Handle,
    pub ids: Handle,
    pub experts: usize,
    pub k: usize,
}

/// A [`Problem`] with its reference function and knobs, type-erased for the registry.
pub trait DynProblem {
    fn configs(&self) -> Vec<Config>;
    fn launch(&self, config: Option<&Config>, i: u64) -> Result<CubeTensor>;
    fn baselines(&self) -> Vec<&'static str>;
    fn launch_baseline(&self, name: &str, i: u64) -> Result<CubeTensor>;
    fn reference(&self) -> Reference;
    fn work(&self) -> Work;
    fn ggml_inputs(&self, i: u64) -> Option<(Handle, Handle)>;
    fn ggml_id_inputs(&self, i: u64) -> Option<GgmlId>;
}

struct Bound<P> {
    problem: P,
    reference: fn(&P) -> Reference,
    knobs: &'static [Knob],
}

impl<P: Problem> DynProblem for Bound<P> {
    fn configs(&self) -> Vec<Config> {
        self.problem.configs(self.knobs)
    }
    fn launch(&self, config: Option<&Config>, i: u64) -> Result<CubeTensor> {
        self.problem.launch(config, i)
    }
    fn baselines(&self) -> Vec<&'static str> {
        self.problem.baselines()
    }
    fn launch_baseline(&self, name: &str, i: u64) -> Result<CubeTensor> {
        self.problem.launch_baseline(name, i)
    }
    fn reference(&self) -> Reference {
        (self.reference)(&self.problem)
    }
    fn work(&self) -> Work {
        self.problem.work()
    }
    fn ggml_inputs(&self, i: u64) -> Option<(Handle, Handle)> {
        self.problem.ggml_inputs(i)
    }
    fn ggml_id_inputs(&self, i: u64) -> Option<GgmlId> {
        self.problem.ggml_id_inputs(i)
    }
}

/// Builds `P` for a case and binds its reference (what `#[konyok_kernel]`'s `prepare` calls).
pub fn bind<P: Problem>(
    dev: &Device,
    case: &Case,
    rng: &mut Rng,
    reference: fn(&P) -> Reference,
    knobs: &'static [Knob],
) -> Result<Box<dyn DynProblem>> {
    Ok(Box::new(Bound {
        problem: P::new(dev, case, rng)?,
        reference,
        knobs,
    }))
}

/// A kernel declared with `#[konyok_kernel]`.
pub struct Kernel {
    /// The kernel fn's name.
    pub name: &'static str,
    /// Its module path.
    pub module: &'static str,
    pub formats: &'static [&'static str],
    /// Test shapes `(rows, cols, tokens)`.
    pub shapes: &'static [(usize, usize, usize)],
    pub knobs: &'static [Knob],
    pub tol: Tol,
    /// The bench group (`gemv-kq/q8_0`); `None`: not benched.
    pub bench: Option<&'static str>,
    pub bench_shapes: &'static [crate::BenchShape],
    /// The ggml reference column: `mul_mv <type>` or `mul_mm <type>`.
    pub ggml: Option<&'static str>,
    /// The kernel's column name in the bench table.
    pub contender: &'static str,
    pub prepare: fn(&Device, &Case, &mut Rng) -> Result<Box<dyn DynProblem>>,
}

impl std::fmt::Debug for Kernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Kernel({}::{})", self.module, self.name)
    }
}

/// The registry item (`inventory`).
#[derive(Debug)]
pub struct Registered(pub &'static Kernel);

inventory::collect!(Registered);

/// Every kernel declared with `#[konyok_kernel]` in the crates linked into this binary, by module
/// and name.
pub fn kernels() -> Vec<&'static Kernel> {
    let mut v: Vec<&'static Kernel> = inventory::iter::<Registered>
        .into_iter()
        .map(|r| r.0)
        .collect();
    v.sort_by_key(|k| (k.module, k.name));
    v
}

/// Every cube device this build can open (`cpu`, `metal:0`, `vulkan:0`, `cuda:0`), or the ones in
/// `KONYOK_KERNEL_DEVICES` (comma-separated specs). Panics (fails the test) when a device the variable
/// names does not open: a run that asks for a device must not pass on another one, or on none.
#[allow(clippy::panic)]
pub fn devices() -> Vec<(String, Device)> {
    if let Some(list) = crate::knobs::test::get().devices.as_deref()
        && !list.trim().is_empty()
    {
        return named_devices(list)
            .unwrap_or_else(|e| panic!("KONYOK_KERNEL_DEVICES={list}: {e}"));
    }
    ["cpu", "metal:0", "vulkan:0", "cuda:0"]
        .into_iter()
        .filter_map(|name| {
            let spec: konyok_backend::DeviceSpec = name.parse().ok()?;
            match konyok_backend::open(&spec) {
                Ok(device) => Some((name.to_string(), device)),
                Err(e) => {
                    eprintln!("cube runtime {name} not available: {e}");
                    None
                }
            }
        })
        .collect()
}

/// The cube devices of a comma-separated list of specs, all of them; the error of a backend this
/// build lacks names the feature that adds it.
fn named_devices(list: &str) -> Result<Vec<(String, Device)>> {
    list.split(',')
        .map(|name| {
            let name = name.trim();
            let (device, _) = konyok_backend::open_with_caps(&name.parse()?)?;
            if !matches!(device.as_dispatch(), burn::backend::DispatchDevice::Cube(_)) {
                return Err(Error::Unsupported(format!("{name} is not a cube device in this build")));
            }
            Ok((name.to_string(), device))
        })
        .collect()
}

/// A rank-1 or rank-2 f32 output (e.g. `[tokens, rows]`) read back to the host, row-major.
pub fn read_f32(t: CubeTensor) -> Result<Vec<f32>> {
    let data = match t.meta.shape().num_dims() {
        1 => Tensor::<1>::from_primitive::<CubeBackend>(t).into_data(),
        2 => Tensor::<2>::from_primitive::<CubeBackend>(t).into_data(),
        rank => {
            return Err(Error::InvalidInput(format!(
                "konyok-kernel: rank-{rank} output"
            )));
        }
    };
    data.try_into_vec_as::<f32>()
        .map_err(|e| Error::Internal(format!("konyok-kernel: read back: {e:?}")))
}

/// Uploads `data` as a `[rows, cols]` f32 tensor.
pub fn upload_f32(dev: &Device, data: Vec<f32>, rows: usize, cols: usize) -> Result<CubeTensor> {
    Tensor::<2>::from_data(TensorData::new(data, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .map_err(|_| Error::Unsupported("konyok-kernel: not a cube device".into()))
}

/// The worst `|got − want| / Σ|terms|` over the outputs, with the index; `Err` on a length
/// mismatch or a non-finite value.
fn worst(got: &[f32], want: &[f64], mag: &[f64]) -> std::result::Result<(f64, usize), String> {
    if got.len() != want.len() {
        return Err(format!("{} outputs, expected {}", got.len(), want.len()));
    }
    let mut w = (0f64, 0usize);
    for (i, (&g, &e)) in got.iter().zip(want).enumerate() {
        if !g.is_finite() {
            return Err(format!("[{i}] = {g}"));
        }
        let r = (f64::from(g) - e).abs() / mag[i].max(1e-30);
        if r > w.0 {
            w = (r, i);
        }
    }
    Ok(w)
}

/// Whether an error means "this configuration / device does not apply" (skipped), not a failure.
fn skips(e: &Error) -> bool {
    matches!(e, Error::InvalidInput(_) | Error::Unsupported(_))
}

/// The test `#[konyok_kernel]` generates for one format × shape: on every device ([`devices`]),
/// seeded random inputs, every baseline within the bound of the reference, then the production
/// path (its shape not tuned but the first that runs: every candidate is among the
/// configurations) and every knob configuration within the bound of the reference and twice it of each
/// baseline. Panics (fails the test) on any violation; at least the production path must run on
/// each device that builds the problem.
#[allow(clippy::panic)]
pub fn check(kernel: &Kernel, fmt: &'static str, (rows, cols, tokens): (usize, usize, usize)) {
    let case = Case {
        fmt,
        rows,
        cols,
        tokens,
        cold_mb: 0,
    };
    let tag = format!(
        "{}::{} {fmt} {rows}x{cols} t{tokens}",
        kernel.module, kernel.name
    );
    let bound = kernel.tol.bound(cols);
    let devs = devices();
    if devs.is_empty() {
        eprintln!("{tag}: no cube device in this build: skipped");
        return;
    }
    for (spec, dev) in devs {
        let mut rng = Rng::from_label(&tag);
        let p = match (kernel.prepare)(&dev, &case, &mut rng) {
            Ok(p) => p,
            Err(e) if skips(&e) => {
                eprintln!("{tag} on {spec}: skipped ({e})");
                continue;
            }
            Err(e) => panic!("{tag} on {spec}: building the problem failed: {e}"),
        };
        let r = p.reference();
        let mut base: Vec<(&'static str, Vec<f64>)> = Vec::new();
        for b in p.baselines() {
            let got = p
                .launch_baseline(b, 0)
                .and_then(read_f32)
                .unwrap_or_else(|e| panic!("{tag} on {spec}: baseline {b}: {e}"));
            let (w, i) = worst(&got, &r.exact, &r.mag)
                .unwrap_or_else(|e| panic!("{tag} on {spec}: baseline {b}: {e}"));
            assert!(
                w <= bound,
                "{tag} on {spec}: baseline {b} [{i}] = {} vs exact {} ({w:.2e} > {bound:.2e} of sum |terms|)",
                got[i],
                r.exact[i]
            );
            base.push((b, got.iter().map(|&v| f64::from(v)).collect()));
        }
        let mut configs: Vec<Option<Config>> = vec![None];
        configs.extend(p.configs().into_iter().map(Some));
        let (mut ran, mut skipped, mut worst_ref, mut worst_base) = (0usize, 0usize, 0f64, 0f64);
        for c in &configs {
            let name = c.as_ref().map_or("production", |c| c.label.as_str());
            let launched = with_ranking(Ranking::First, || p.launch(c.as_ref(), 0));
            let got = match launched {
                Ok(t) => read_f32(t).unwrap_or_else(|e| panic!("{tag} on {spec}: {name}: {e}")),
                Err(e) if c.is_some() && skips(&e) => {
                    skipped += 1;
                    continue;
                }
                Err(e) => panic!("{tag} on {spec}: {name}: {e}"),
            };
            let (w, i) = worst(&got, &r.exact, &r.mag)
                .unwrap_or_else(|e| panic!("{tag} on {spec}: {name}: {e}"));
            assert!(
                w <= bound,
                "{tag} on {spec}: {name} [{i}] = {} vs exact {} ({w:.2e} > {bound:.2e} of sum |terms|)",
                got[i],
                r.exact[i]
            );
            worst_ref = worst_ref.max(w);
            for (b, want) in &base {
                let (w, i) = worst(&got, want, &r.mag)
                    .unwrap_or_else(|e| panic!("{tag} on {spec}: {name} vs {b}: {e}"));
                assert!(
                    w <= 2.0 * bound,
                    "{tag} on {spec}: {name} [{i}] = {} vs {b} {} ({w:.2e} > 2 x {bound:.2e})",
                    got[i],
                    want[i]
                );
                worst_base = worst_base.max(w);
            }
            ran += 1;
        }
        let bl = if base.is_empty() {
            String::new()
        } else {
            format!(
                ", {worst_base:.2e} vs {}",
                base.iter().map(|b| b.0).collect::<Vec<_>>().join("/")
            )
        };
        eprintln!(
            "{tag} on {spec}: {ran} configurations ({skipped} not applicable), worst {worst_ref:.2e} vs exact{bl} (of sum |terms|; bound {bound:.2e})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::named_devices;

    #[test]
    fn a_named_device_without_its_plugin_fails_and_names_the_feature() {
        let error = named_devices("cuda:0").unwrap_err().to_string();
        assert!(error.contains("--features cuda"), "{error}");
    }

    #[test]
    fn a_spec_that_does_not_parse_fails() {
        assert!(named_devices("metal:first").is_err());
        assert!(named_devices("cuda:0,").is_err());
    }
}
