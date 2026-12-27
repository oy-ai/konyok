use std::fmt::Display;

use crate::shared::Architecture;

// We support Metal 3 family of GPUs; `Metal4` adds the tensor-op (`mpp::tensor_ops::matmul2d`)
// cooperative-matrix shapes (see `metal::mma`).

pub enum MetalArchitecture {
    Metal3,
    /// A Metal 3 GPU whose tensor ops run on matrix hardware (Apple10 / M5 and later) with a
    /// Metal 4 compiler.
    Metal4,
    Other,
}

impl Display for MetalArchitecture {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::Metal3 => write!(f, "metal3"),
            Self::Metal4 => write!(f, "metal4"),
            Self::Other => write!(f, "other"),
        }
    }
}

impl MetalArchitecture {
    pub fn parse(arg: &str) -> Result<Self, String> {
        let norm = arg.to_lowercase();
        if norm.starts_with("metal4") {
            Ok(MetalArchitecture::Metal4)
        } else if norm.starts_with("metal3") {
            Ok(MetalArchitecture::Metal3)
        } else {
            Ok(MetalArchitecture::Other)
        }
    }
}

impl Architecture for MetalArchitecture {
    fn warp_size(&self) -> u32 {
        32
    }

    fn is_wmma_capable(&self) -> bool {
        true
    }

    fn is_mfma_capable(&self) -> bool {
        false
    }
}
