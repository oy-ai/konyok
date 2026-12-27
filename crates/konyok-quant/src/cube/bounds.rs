// SPDX-License-Identifier: Apache-2.0

//! Host-side extent checks guarding the `unsafe` kernel launches of [`super`]: every launcher
//! derives its buffer extents in a safety comment, and [`require`] turns them into integer
//! compares (one contiguity check and one `>=` per buffer) before the launch, so a short or
//! non-contiguous buffer fails as an [`Error::InvalidInput`] instead of reading past its storage.

use konyok_backend::burn_cubecl::tensor::CubeTensor;
use konyok_core::{Error, Result};

/// One buffer a kernel launch is about to touch, with the extent the launch needs.
#[derive(Debug)]
pub(crate) struct Need<'a> {
    /// The buffer's name in the launcher, for the error message.
    pub name: &'static str,
    /// The buffer: must be contiguous and hold at least [`Need::elems`] elements of its own dtype.
    pub tensor: &'a CubeTensor,
    /// How many elements of the tensor's own dtype the kernel may touch (highest index + 1),
    /// exactly as the launcher's safety comment derives it.
    pub elems: usize,
}

/// Checks every [`Need`]: each tensor must be contiguous and hold at least its `elems` elements.
///
/// O(number of buffers), integer compares only; the message (name, have, need) is built only on
/// the failure path, so the success path allocates and formats nothing.
///
/// # Errors
///
/// [`Error::InvalidInput`] for the first non-contiguous or undersized buffer.
///
/// ```text
/// require(&[Need { name: "x", tensor: &x, elems: x.meta.shape().num_elements() }])?;
/// ```
pub(crate) fn require(needs: &[Need<'_>]) -> Result<()> {
    for need in needs {
        let tensor = need.tensor;
        let have = tensor.meta.shape().num_elements();
        if !tensor.is_contiguous() {
            return Err(Error::InvalidInput(format!(
                "bounds: {} is not contiguous ({} elements, needs {})",
                need.name, have, need.elems
            )));
        }
        if have < need.elems {
            return Err(Error::InvalidInput(format!(
                "bounds: {} holds {} elements, needs {}",
                need.name, have, need.elems
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CubeTensor, Need, require};
    use burn::tensor::{Device, Tensor, TensorData};
    use konyok_backend::burn_cubecl::CubeBackend;

    /// The CubeCL CPU device, or `None` when the runtime is not compiled in; every test that
    /// needs it then returns early.
    fn cube_cpu() -> Option<Device> {
        match konyok_backend::open(&"cpu".parse().ok()?) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("cube-cpu runtime not available: {e}");
                None
            }
        }
    }

    /// A contiguous f32 tensor of `n` elements on `dev`.
    fn f32_tensor(n: usize, dev: &Device) -> CubeTensor {
        Tensor::<1>::from_data(TensorData::new(vec![0f32; n], [n]), dev)
            .try_into_primitive::<CubeBackend>()
            .unwrap()
    }

    #[test]
    fn undersized_tensor_is_rejected() {
        let Some(dev) = cube_cpu() else { return };
        let tensor = f32_tensor(4, &dev);
        let need = Need {
            name: "x",
            tensor: &tensor,
            elems: 5,
        };
        assert!(require(&[need]).is_err());
    }

    #[test]
    fn exact_size_tensor_is_accepted() {
        let Some(dev) = cube_cpu() else { return };
        let tensor = f32_tensor(4, &dev);
        let need = Need {
            name: "x",
            tensor: &tensor,
            elems: 4,
        };
        assert!(require(&[need]).is_ok());
    }

    #[test]
    fn empty_needs_are_accepted() {
        assert!(require(&[]).is_ok());
    }
}