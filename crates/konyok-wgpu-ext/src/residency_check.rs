// SPDX-License-Identifier: Apache-2.0

//! Check of the fork's Metal residency sets (`cubecl_wgpu::native_metal::Residency`): the
//! storage pages of a CubeCL client, pinned once, stay resident over a stream of 1 000 launches
//! with a single residency request.

use burn::tensor::DType;
use burn_cubecl::tensor::CubeTensor;
use cubecl::prelude::*;
use cubecl_server::kernel::BufferIOAttr;
use cubecl_server::runtime::Runtime;
use cubecl_wgpu::hooks::{self, NativeBuffer, NativeEncoder, NativePipeline, NativeStream};
use cubecl_wgpu::native_metal::{Residency, create_buffer};
use cubecl_wgpu::{AutoCompiler, Metal, RuntimeOptions, WgpuDevice, WgpuRuntime, init_setup, wgpu};
use std::sync::Mutex;

const LAUNCHES: u32 = 1000;
const WORDS: u32 = 256;
const CUBE_UNITS: u32 = 64;

static ALLOCATED: Mutex<Vec<NativeBuffer>> = Mutex::new(Vec::new());

/// Allocates the storage pages natively (recording each) and leaves every launch to wgpu.
struct NativeAllocator;

impl NativeEncoder for NativeAllocator {
    fn create_buffer(
        &self,
        device: &wgpu::Device,
        descriptor: &wgpu::BufferDescriptor<'_>,
    ) -> Option<(wgpu::Buffer, NativeBuffer)> {
        let (buffer, native) = create_buffer(device, descriptor)?;
        ALLOCATED.lock().ok()?.push(native);
        Some((buffer, native))
    }
    fn compile(
        &self,
        _device: &wgpu::Device,
        _source: &str,
        _entry: &str,
        _cube_dim: (u32, u32, u32),
        _io: Option<&[BufferIOAttr]>,
    ) -> Option<NativePipeline> {
        None
    }
    fn new_stream(&self, _queue: &wgpu::Queue) -> Option<Box<dyn NativeStream>> {
        None
    }
    fn sched_tasks(&self) -> usize {
        RuntimeOptions::default().tasks_max
    }
    fn ramp_base(&self) -> Option<usize> {
        None
    }
    fn ramp_group_end(&self, _launch: usize, _base: usize) -> Option<bool> {
        None
    }
    fn max_inline_write(&self) -> usize {
        0
    }
    fn count_fallback(&self) {}
    fn trace_now(&self) -> Option<f64> {
        None
    }
    fn trace(&self, _tag: &str, _stamps: &[f64]) {}
}

#[cube(launch)]
fn add_index(words: &mut [u32]) {
    let index = ABSOLUTE_POS;
    if index < words.len() {
        words[index] += index as u32 + 1;
    }
}

#[test]
fn pinned_pages_stay_resident_over_a_thousand_launches_with_one_request() {
    hooks::set_native_encoder(Box::new(NativeAllocator));
    let device = WgpuDevice::default();
    let setup = init_setup::<Metal>(&device, RuntimeOptions::default());
    let client = WgpuRuntime::<AutoCompiler>::client(&device);
    let words = client.create_from_slice(u32::as_bytes(&[0; WORDS as usize]));
    let uploaded = client.read_one(words.clone()).expect("upload read-back");
    assert!(u32::from_bytes(&uploaded).iter().all(|word| *word == 0));
    let pages = ALLOCATED.lock().expect("allocation record").clone();
    assert!(!pages.is_empty(), "the storage allocated natively");

    let mut residency =
        Residency::new(&setup.device, &setup.queue).expect("a Metal device with residency sets");
    residency.pin(pages.iter().copied());
    let tensor = CubeTensor::new_contiguous(
        client.clone(),
        device.into(),
        [WORDS as usize].into(),
        words.clone(),
        DType::U32,
    );
    for _ in 0..LAUNCHES {
        add_index::launch(
            &client,
            CubeCount::Static(WORDS / CUBE_UNITS, 1, 1),
            CubeDim::new_1d(CUBE_UNITS),
            tensor.clone().into_buffer_arg(),
        );
    }

    let bytes = client.read_one(words).expect("read-back");
    let expected: Vec<u32> = (0..WORDS).map(|index| LAUNCHES * (index + 1)).collect();
    assert_eq!(u32::from_bytes(&bytes), expected.as_slice());
    assert_eq!(
        residency.requests(),
        1,
        "residency is requested once, not per launch"
    );
    assert_eq!(residency.allocations(), pages.len());
}
