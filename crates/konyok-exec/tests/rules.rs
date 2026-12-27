// SPDX-License-Identifier: Apache-2.0

//! Per portable rule: on the tiny checkpoints listed, on cube-cpu, the plan with the rule and
//! islands elsewhere equals the same plan with the rule switched off bit for bit
//! (`check_rule_values`). `-- <stem>` selects one.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod common;

konyok_backend::with_cube! {
    macro_rules! rules {
        ($($(#[$meta:meta])* $f:ident = $stem:literal, [$($arch:literal),*];)+) => {
            $(
                #[test]
                $(#[$meta])*
                fn $f() {
                    common::region::on_cube(|| {
                        common::region::check_rule_values($stem, &[$($arch),*]);
                    });
                }
            )+
        };
    }

    rules! {
        rms_norm = "rms_norm", ["qwen35", "qwen3"];
        norm_lead_had = "norm_lead_had", ["qwen35", "qwen3"];
        hadamard = "hadamard", ["qwen35", "qwen3"];
        glu = "glu", ["qwen35", "qwen3"];
        glu_had = "glu_had", ["qwen35", "qwen3"];
        gate = "gate", ["qwen35", "qwen3"];
        gate_had = "gate_had", ["qwen35", "qwen3"];
        gdn_out = "gdn_out", ["qwen35"];
        gdn_out_had = "gdn_out_had", ["qwen35"];
        kv_append = "kv_append", ["qwen35", "qwen3"];
        attn_many = "attn_many", ["qwen35", "qwen3"];
        attn_one = "attn_one", ["qwen35", "qwen3"];
        attn_one_gate_had = "attn_one_gate_had", ["qwen35"];
        attend = "attend", ["qwen35", "qwen3"];
        rope_norm = "rope_norm", ["qwen35", "qwen3"];
        linear_kq_cube = "linear_kq_cube", ["qwen3"];
        gdn_decode = "gdn_decode", ["qwen35"];
        glu_norm = "glu_norm", ["dory"];
        ngpt_residual = "ngpt_residual", ["dory"];
        embed = "embed", ["qwen35", "gemma4", "dory"];
        select_rows = "select_rows", ["qwen35"];
    }
}
