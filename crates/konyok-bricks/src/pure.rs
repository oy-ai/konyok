// SPDX-License-Identifier: Apache-2.0

//! The shared shell of a brick without weights and state that has one output.

/// Implements `Plugin` and `Brick` for `$brick` and registers it. `$out(attrs, inputs)` gives the
/// output type or refuses, `$run(attrs, inputs)` gives the output value.
macro_rules! pure_brick {
    ($brick:ident, $id:literal, $out:path, $run:path) => {
        impl Plugin for $brick {
            fn id(&self) -> &'static str {
                $id
            }
        }

        impl Brick for $brick {
            fn eval(
                &self,
                a: &Attrs,
                ins: &[HostVal],
                _w: &[Option<HostW<'_>>],
                _st: Option<&mut HostState>,
                _seqs: &[SeqRows],
            ) -> Result<Vec<HostVal>> {
                Ok(vec![$run(a, ins)?])
            }

            fn infer(&self, a: &Attrs, ins: &[VTy]) -> Result<Sig> {
                Ok(Sig {
                    outs: vec![$out(a, ins)?],
                    weights: vec![],
                    state: None,
                })
            }
        }

        konyok_core::register!(BrickRegistry, $brick);
    };
}
pub(crate) use pure_brick;
