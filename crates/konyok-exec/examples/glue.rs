// SPDX-License-Identifier: Apache-2.0

//! Seeded glue for example (c) (konyok-m5m6 5E10): the `a2c` / `c2a` projections between two
//! residual streams of widths `a` and `c`, written as a safetensors image.
//!
//! ```text
//! cargo run -p konyok-exec --example glue -- <a> <c> <f32|f16|bf16> <seed> <out.safetensors>
//! ```
//!
//! `a2c.weight` is `[c, a]` (seed `seed`), `c2a.weight` is `[a, c]` (seed `seed + 1`), values
//! uniform in `[-0.2, 0.2)` from `konyok_testkit::tiny::Rng`, the layout of `tests/m5/mod.rs::glue`
//! (at `f32` the bytes are the same).

#![allow(clippy::print_stdout)]

use std::collections::BTreeMap;
use std::process::ExitCode;

use konyok_loader::safetensors::{StTensor, write_image};
use konyok_testkit::tiny::Rng;

const USAGE: &str = "usage: glue <a> <c> <f32|f16|bf16> <seed> <out.safetensors>";

/// The safetensors dtype for `ty` and the little-endian bytes of `vals` in it.
fn encode(vals: &[f32], ty: &str) -> Result<(&'static str, Vec<u8>), String> {
    Ok(match ty {
        "f32" => ("F32", vals.iter().flat_map(|x| x.to_le_bytes()).collect()),
        "f16" => (
            "F16",
            vals.iter()
                .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
                .collect(),
        ),
        "bf16" => (
            "BF16",
            vals.iter()
                .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
                .collect(),
        ),
        _ => return Err(format!("type {ty:?}: expected f32, f16 or bf16")),
    })
}

fn run(args: &[String]) -> Result<(), String> {
    let [a, c, ty, seed, out] = args else {
        return Err(USAGE.into());
    };
    let width = |s: &str, what: &str| -> Result<usize, String> {
        match s.parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(format!("{what} {s:?}: expected a positive width")),
        }
    };
    let (a, c) = (width(a, "a")?, width(c, "c")?);
    let seed: u64 = seed
        .parse()
        .map_err(|_| format!("seed {seed:?}: expected an unsigned integer"))?;
    let t = |rows: usize, cols: usize, s: u64| -> Result<StTensor, String> {
        let n = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("{rows} x {cols} overflows"))?;
        let (dtype, data) = encode(&Rng::new(s).vec(n, 0.2), ty)?;
        Ok(StTensor {
            dtype: dtype.into(),
            shape: vec![rows, cols],
            data,
        })
    };
    let ts = BTreeMap::from([
        ("a2c.weight".to_string(), t(c, a, seed)?),
        ("c2a.weight".to_string(), t(a, c, seed.wrapping_add(1))?),
    ]);
    let image = write_image(&ts, &BTreeMap::new()).map_err(|e| e.to_string())?;
    std::fs::write(out, image).map_err(|e| format!("{out}: {e}"))?;
    println!("glue: a2c [{c}, {a}], c2a [{a}, {c}], {ty}, seed {seed} -> {out}");
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("glue: {e}");
            ExitCode::FAILURE
        }
    }
}
