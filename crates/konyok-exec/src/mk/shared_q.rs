// SPDX-License-Identifier: Apache-2.0

//! What several q kernels (`q_*.rs`) share: their registration, their context at load, the emit of a
//! kernel with one fragment, and the launches two kernels have in common.

use super::q::{self, Act, Cx, Hp, Knobs, Pre, QEnc, Sq, St};
use super::q_hc::{self, HcK};
use crate::plan::cx::{B, PlanLoad};
use crate::plan::frag::Frag;
use konyok_core::Result;
use konyok_ir::kernel::{Encoder, Prep};

/// Declares and registers the q kernel `$name` (id `$id`) of pattern `$pat`.
macro_rules! register_kernel {
    ($name:ident, $id:literal, $pat:ident, $guard:ident, $prepare:ident, $emit:ident) => {
        pub(crate) static $name: $crate::mk::q::QK = $crate::mk::q::QK {
            id: $id,
            decl: {
                static DECL: konyok_ir::KernelDecl = $crate::mk::q::decl(&$pat, 10);
                &DECL
            },
            guard: $guard,
            prepare: $prepare,
            emit: $emit,
        };
        konyok_core::register!(konyok_ir::KernelRegistry, $name);
    };
}
pub(crate) use register_kernel;

/// The kernel's context around its part `l`, on layer `il` (-1: the head).
pub(crate) fn context<W>(load: &mut PlanLoad, hp: Hp, l: W, il: i32) -> Cx<W> {
    let a = Act::of(load, &hp);
    let s = Sq::none(&a);
    let k = Knobs::of(load);
    Cx {
        hp,
        l,
        a,
        s,
        k,
        st: St {
            il,
            ..St::default()
        },
    }
}

/// The emit of a kernel whose only fragment is `body`, named `id`.
pub(crate) fn emit_one<W: Clone + Send + Sync + 'static>(
    p: &Prep,
    e: &mut dyn Encoder,
    id: &'static str,
    body: fn(&mut Cx<W>, &mut QEnc<'_>) -> Result<()>,
) -> Result<()> {
    let mut c = Pre::<W>::of(p, e)?;
    q::run(&[Frag { id, emit: body }], &mut c, &mut QEnc::new(e))
}

/// The last combine of a graph, launched as `label`: the last layer's FFN output into the other
/// residual buffer, which is returned. `norm` fills the unused norm arguments.
pub(crate) fn last_combine<W>(c: &Cx<W>, e: &mut QEnc<'_>, label: &str, norm: &B) -> Result<B> {
    let (n, streams, nt) = (c.hp.n_embd, c.hp.hc, c.st.nt);
    let normed = &c.a.xn;
    let p = e.pso("q_hc_pre")?;
    let xi = e.xi();
    e.set_xi(1 - xi);
    let (from, to) = (&c.a.xs[xi], &c.a.xs[1 - xi]);
    let split = q_hc::spl(&c.hp, c.st.pick(nt));
    e.dispatch(
        label,
        &p,
        &[
            from, &c.a.bo, &c.a.inj_f, norm, norm, normed, normed, to, to,
        ],
        &[
            n as u64,
            streams as u64,
            q::fb(c.hp.eps),
            1,
            0,
            0,
            split as u64,
            (streams * split) as u64,
            0,
        ],
        (streams * split, nt, 1),
        256,
    );
    Ok(to.clone())
}

/// The decode up-mix of a site: the low-rank rows `lo` through `up`, mixed with the normed streams
/// into `cur`, every row of the call in one launch. A cube takes 4 columns where the weight rows of
/// those are whole 16-byte vectors, else 8.
pub(crate) fn up_mix(c: &Cx<HcK>, e: &mut QEnc<'_>) -> Result<()> {
    let (n, streams, lr, nt) = (c.hp.n_embd, c.hp.hc, c.hp.hc_lr, c.st.nt);
    let up = &c.l.h.up;
    let (columns, kernel) = if (4 * up.rb).is_multiple_of(16) {
        (4, "q_hc_upmix_s4")
    } else {
        (8, "q_hc_upmix_s")
    };
    let p = e.pso(kernel)?;
    e.dispatch(
        "hc_upmix_s",
        &p,
        &[&up.buf, &c.a.lo, &c.a.xn, &c.a.cur],
        &[n as u64, streams as u64, lr as u64, up.rb as u64, nt as u64],
        (n / columns, 1, 1),
        128,
    );
    Ok(())
}
