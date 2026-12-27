// SPDX-License-Identifier: Apache-2.0

//! job-runner check (job `engine-runtime-meminfo`): the plugin's live `cuMemGetInfo` against
//! `nvidia-smi`, read back to back while this process holds its CUDA context, `rounds` times.
//! Prints one JSON object per line: `{"round":i,"plugin_free_mib":..,"plugin_total_mib":..,
//! "smi_free_mib":..,"smi_total_mib":..,"smi_reserved_mib":..,"plugin_after_free_mib":..}`; the job's
//! verdict compares them. `cuMemGetInfo`'s total excludes the memory the driver reserves for itself
//! (`nvidia-smi --query-gpu=memory.reserved`, 453 MiB on the RTX 3090 with driver 58x), whereas
//! nvidia-smi's `memory.total` includes it: the comparable total is `smi_total - smi_reserved`.
//! Usage: `cuda_meminfo [device] [rounds]`.

#![allow(clippy::print_stdout)]

use konyok_backend::BackendRegistry;
use std::process::Command;

fn mib(b: konyok_core::Bytes) -> f64 {
    b.0 as f64 / (1u64 << 20) as f64
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let _ = konyok_core::link_plugins!(konyok_backend_cuda);
    let mut args = std::env::args().skip(1);
    let index: usize = args.next().map(|a| a.parse()).transpose()?.unwrap_or(0);
    let rounds: usize = args.next().map(|a| a.parse()).transpose()?.unwrap_or(5);
    let cuda = BackendRegistry::require("cuda")?;
    println!(
        "{{\"device_count\":{},\"index\":{index}}}",
        cuda.device_count()
    );
    for round in 0..rounds {
        let before = cuda.memory(index)?;
        let smi = Command::new("nvidia-smi")
            .args([
                &format!("--id={index}"),
                "--query-gpu=memory.free,memory.total,memory.reserved",
                "--format=csv,noheader,nounits",
            ])
            .output()?;
        let after = cuda.memory(index)?;
        let text = String::from_utf8_lossy(&smi.stdout);
        let mut it = text.trim().split(',').map(|v| v.trim().parse::<f64>());
        let (smi_free, smi_total, smi_reserved) = match (it.next(), it.next(), it.next()) {
            (Some(Ok(f)), Some(Ok(t)), Some(Ok(r))) => (f, t, r),
            _ => return Err(format!("unexpected nvidia-smi output {text:?}").into()),
        };
        println!(
            "{{\"round\":{round},\"plugin_free_mib\":{:.1},\"plugin_total_mib\":{:.1},\"smi_free_mib\":{smi_free},\"smi_total_mib\":{smi_total},\"smi_reserved_mib\":{smi_reserved},\"plugin_after_free_mib\":{:.1}}}",
            mib(before.free),
            mib(before.total),
            mib(after.free)
        );
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    Ok(())
}
