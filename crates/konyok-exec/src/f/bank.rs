// SPDX-License-Identifier: Apache-2.0

//! Task F13 (H, line numbers at `4c1df10`): `moe.rs:61–150` (`ExpertBank::{new, bytes, view}`; the
//! struct is `seams::ExpertBank`).
//!
//! Replace the stub body with the moved lines (unchanged but for the seam types). Accept: `cargo
//! test -p konyok-exec --test tiny_diff -- qwen35moe`.

use crate::seams::ExpertBank;
use burn::tensor::Device;
use konyok_core::{Error, Result, SharedBytes};
use konyok_ops::KernelCtx;
use konyok_quant::{QMatmulKernel, QMatmulRegistry, QWeight, QuantFormat};

impl ExpertBank {
    /// `moe.rs::ExpertBank::new`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: String,
        format: &'static dyn QuantFormat,
        n_expert: usize,
        rows: usize,
        cols: usize,
        host: SharedBytes,
        kctx: &KernelCtx,
        device: &Device,
    ) -> Result<ExpertBank> {
        let rb = konyok_quant::row_bytes(format, cols)?;
        if host.len() != rb * rows * n_expert {
            return Err(Error::Format(format!(
                "{name}: {} bytes, {n_expert} x {rows} x {cols} {} needs {}",
                host.len(),
                format.id(),
                rb * rows * n_expert
            )));
        }
        let c: Vec<&'static dyn QMatmulKernel> = QMatmulRegistry::all()
            .into_iter()
            .filter(|k| k.supports(format))
            .collect();
        let kernel = konyok_ops::select(c, kctx, None)?;
        #[allow(
            clippy::let_unit_value,
            reason = "`DevBank` is `()` without a cube backend"
        )]
        let dev = Self::upload(format, &host, n_expert, rows, cols, device)?;
        Ok(ExpertBank {
            name,
            format,
            n_expert,
            rows,
            cols,
            host,
            kernel,
            dev,
        })
    }

    konyok_backend::with_cube! {
        /// `moe.rs::ExpertBank::upload`: the device copy when the MoE kernels run here.
        fn upload(
            format: &'static dyn QuantFormat,
            host: &SharedBytes,
            n_expert: usize,
            rows: usize,
            cols: usize,
            device: &burn::tensor::Device,
        ) -> Result<crate::seams::DevBank> {
            use burn::tensor::Tensor;
            if reference_forced() {
                return Ok(None);
            }
            let probe = Tensor::<2>::zeros([1, 1], device);
            if !konyok_quant::cube::moe::runs_here(&probe) {
                return Ok(None);
            }
            konyok_quant::cube::moe::DeviceBank::upload(format, host, n_expert, rows, cols, device)
        }
    }
    konyok_backend::without_cube! {
        fn upload(
            _format: &'static dyn QuantFormat,
            _host: &SharedBytes,
            _n_expert: usize,
            _rows: usize,
            _cols: usize,
            _device: &burn::tensor::Device,
        ) -> Result<crate::seams::DevBank> {
            Ok(())
        }
    }

    /// `moe.rs::ExpertBank::view`: expert `e`'s `[rows, cols]` weight, zero-copy.
    pub fn view(&self, e: usize) -> Result<QWeight> {
        let rb = konyok_quant::row_bytes(self.format, self.cols)?;
        let n = rb * self.rows;
        Ok(QWeight {
            name: format!("{}[{e}]", self.name),
            format: self.format,
            rows: self.rows,
            cols: self.cols,
            host: self.host.slice(e * n..(e + 1) * n)?,
            device: None,
            ternary: false,
        })
    }
}

#[allow(dead_code, reason = "CubeCL builds only")]
fn reference_forced() -> bool {
    konyok_ops::knobs::run::get().moe_ref
}
