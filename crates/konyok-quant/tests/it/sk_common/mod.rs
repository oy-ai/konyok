// SPDX-License-Identifier: Apache-2.0

//! konyok M4-C5: shared helpers of the skeleton tests (`dq16`, `sk_exact`): blocks of every
//! format (ggml goldens where they exist, else seeded blocks with finite scales), their host
//! decode (`QuantFormat::decode_block`), and the CubeCL device.

#![allow(dead_code, clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use burn::tensor::{Int, Tensor, TensorData};
use konyok_backend::burn_cubecl::CubeBackend;
use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_quant::sk::{self, bb_of, qk_of};
use konyok_quant::{QuantFormat, QuantRegistry};

pub fn link() {
    konyok_core::link_plugins!(konyok_quant, konyok_format_kquant, konyok_format_prism);
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
}

/// The first CubeCL device this build can open: cube-cpu, else the GPU (a Metal build has no
/// cube-cpu); `KONYOK_KERNEL_DEVICES` picks another.
pub fn dev() -> burn::tensor::Device {
    link();
    konyok_kernel::devices().into_iter().next().expect("a CubeCL device").1
}

/// Every (format, group) the skeletons cover (affine at both groups).
pub fn cases() -> Vec<(u32, u32)> {
    let mut v: Vec<(u32, u32)> = sk::FORMATS
        .iter()
        .filter(|&&f| f != sk::F_AFFINE2)
        .map(|&f| (f, 0))
        .collect();
    v.insert(0, (sk::F_AFFINE2, 128));
    v.insert(0, (sk::F_AFFINE2, 64));
    v
}

/// The test name of a case (`affine2` → `q2_0` / `pq2_0`).
pub fn case_name(fmt: u32, group: u32) -> &'static str {
    match (fmt, group) {
        (sk::F_AFFINE2, 64) => "q2_0",
        (sk::F_AFFINE2, _) => "pq2_0",
        _ => sk::name_of(fmt),
    }
}

pub fn format(fmt: u32, group: u32) -> &'static dyn QuantFormat {
    link();
    QuantRegistry::require(case_name(fmt, group)).unwrap()
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// Byte offsets of the f16 scale fields of a block (set to small finite values in seeded blocks).
fn f16_fields(fmt: u32) -> &'static [usize] {
    match fmt {
        sk::F_Q4_1 | sk::F_Q5_1 | sk::F_Q4_K | sk::F_Q5_K => &[0, 2],
        sk::F_Q2_K => &[80, 82],
        sk::F_Q3_K => &[108],
        sk::F_Q6_K => &[208],
        sk::F_MXFP4 | sk::F_F32 | sk::F_F16 | sk::F_BF16 => &[],
        _ => &[0],
    }
}

/// `n` seeded blocks of a format.
pub fn seeded_blocks(fmt: u32, group: u32, n: usize, seed: u64) -> Vec<u8> {
    let bb = bb_of(fmt, group);
    let mut r = Rng(seed);
    let mut out = Vec::with_capacity(n * bb);
    for _ in 0..n {
        let mut b: Vec<u8> = (0..bb).map(|_| r.next() as u8).collect();
        match fmt {
            sk::F_F32 => b = (0..16).flat_map(|_| r.unit().to_le_bytes()).collect(),
            sk::F_F16 => {
                b = (0..16)
                    .flat_map(|_| half::f16::from_f32(r.unit()).to_le_bytes())
                    .collect()
            }
            sk::F_BF16 => {
                b = (0..16)
                    .flat_map(|_| half::bf16::from_f32(r.unit()).to_le_bytes())
                    .collect()
            }
            sk::F_MXFP4 => b[0] = 118 + (r.next() % 16) as u8,
            _ => {
                for &o in f16_fields(fmt) {
                    let v = half::f16::from_f32(r.unit() * 0.06);
                    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        out.extend(b);
    }
    out
}

/// The ggml golden blocks of a format (`plugins/konyok-format-kquant/tests/golden/<fmt>-*.bin`).
pub fn golden_blocks(fmt: u32, group: u32) -> Vec<Vec<u8>> {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../plugins/konyok-format-kquant/tests/golden");
    let name = case_name(fmt, group);
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(&dir) else {
        return out;
    };
    let mut files: Vec<_> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    files.sort();
    for p in files {
        let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("");
        if stem.split('-').next() != Some(name) {
            continue;
        }
        let b = std::fs::read(&p).unwrap();
        let u = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        let (bb, nb) = (u(8), u(16));
        assert_eq!(bb, bb_of(fmt, group), "{}", p.display());
        out.push(b[20..20 + nb * bb].to_vec());
    }
    out
}

/// The host decode of `blocks`.
pub fn decode(fmt: u32, group: u32, blocks: &[u8]) -> Vec<f32> {
    let f = format(fmt, group);
    let (bb, qk) = (bb_of(fmt, group), qk_of(fmt, group));
    if f.block_elems() == 1 {
        assert_eq!(
            16 * f.block_bytes(),
            bb,
            "{}: 16 plain values per skeleton block",
            f.id()
        );
    } else {
        assert_eq!(
            (f.block_bytes(), f.block_elems()),
            (bb, qk),
            "{}: block layout",
            f.id()
        );
    }
    let mut out = Vec::new();
    if f.block_elems() == 1 {
        let es = bb / 16;
        let mut v = [0f32];
        for c in blocks.chunks_exact(es) {
            f.decode_block(c, &mut v).unwrap();
            out.push(v[0]);
        }
        return out;
    }
    let mut v = vec![0f32; qk];
    for c in blocks.chunks_exact(bb) {
        f.decode_block(c, &mut v).unwrap();
        out.extend_from_slice(&v);
    }
    out
}

/// Packed words of `bytes` (+ 2 zero words) on `dev`.
pub fn words(bytes: &[u8], dev: &burn::tensor::Device) -> CubeTensor {
    let mut w: Vec<i32> = bytes
        .chunks(4)
        .map(|c| {
            let mut b = [0u8; 4];
            b[..c.len()].copy_from_slice(c);
            i32::from_le_bytes(b)
        })
        .collect();
    w.extend([0, 0]);
    let n = w.len();
    Tensor::<1, Int>::from_data(TensorData::new(w, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

pub fn ints(v: Vec<i32>, dev: &burn::tensor::Device) -> CubeTensor {
    let n = v.len();
    Tensor::<1, Int>::from_data(TensorData::new(v, [n]), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap()
}

/// `[rows, cols]` values with no gap between the rows, as the kernels index them (an upload to CUDA
/// pads every row to the device's pitch).
pub fn floats(v: Vec<f32>, rows: usize, cols: usize, dev: &burn::tensor::Device) -> CubeTensor {
    let uploaded = Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev)
        .try_into_primitive::<CubeBackend>()
        .unwrap_or_else(|_| panic!("not a CubeCL tensor"));
    konyok_backend::burn_cubecl::kernel::into_contiguous(uploaded)
}

/// The bytes of the values of `t`, without the buffer's padding.
pub fn host_bytes(t: &CubeTensor) -> Vec<u8> {
    let values = t.handle.clone().copy_descriptor(
        t.meta.shape().clone(),
        t.meta.strides().clone(),
        t.dtype.size(),
    );
    t.client.read_one_unchecked_tensor(values).to_vec()
}

pub fn host(t: &CubeTensor) -> Vec<f32> {
    bytemuck::pod_collect_to_vec(&host_bytes(t))
}

/// Seeded activations.
pub fn acts(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.unit()).collect()
}
