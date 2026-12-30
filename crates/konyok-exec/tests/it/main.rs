// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-exec: the former tests/<name>.rs files, one module each.

#[cfg(target_vendor = "apple")]
#[path = "common/agents.rs"]
mod agents;
#[cfg(target_vendor = "apple")]
#[path = "common/draft_twin.rs"]
mod draft_twin;
#[cfg(target_vendor = "apple")]
#[path = "common/guessed.rs"]
mod guessed;
#[cfg(target_vendor = "apple")]
#[path = "common/m3.rs"]
mod m3;
#[cfg(target_vendor = "apple")]
#[path = "common/mk_q.rs"]
mod mk_q;
#[cfg(target_vendor = "apple")]
#[path = "common/mk_qb.rs"]
mod mk_qb;
#[cfg(target_vendor = "apple")]
#[path = "common/mk_seam.rs"]
mod mk_seam;
#[cfg(target_vendor = "apple")]
#[path = "common/plugged.rs"]
mod plugged;
#[cfg(target_vendor = "apple")]
#[path = "common/real.rs"]
mod real;
#[cfg(target_vendor = "apple")]
#[path = "common/twin.rs"]
mod twin;

mod arena;
mod attach;
mod attach_ports;
mod attn_rest;
mod batch;
mod c_hc_collapse;
mod c_hc_post;
mod c_index;
mod c_kv_compress;
mod c_ngram_gate;
mod c_ngram_rows;
mod common;
mod coverage_matrix;
mod cube_attn_lists;
mod cube_batch_step;
mod cube_coverage;
mod cube_decode;
mod cube_loader;
mod cube_pick_rows;
mod cube_rated_argmax;
mod cube_replay;
mod cube_seq_rows;
mod cube_weight_rows;
mod dense_decoded;
mod dense_to_q8;
mod device_api;
mod device_host;
mod dory2_load;
mod dory2_mdf;
mod dory2_reference;
mod draft_rows_real;
mod eager_pools;
mod enc_focus;
mod enc_trace;
mod expert_rows;
mod f_g4;
mod f_ngpt;
mod fallback_dequant;
mod fmt;
mod gate_id;
mod guards_b;
mod half_prefill;
mod half_products;
mod head;
mod inst_b;
mod io;
mod island;
mod k_act;
mod k_adapt;
mod k_attend;
mod k_combine;
mod k_embed;
mod k_ew;
mod k_gdn;
mod k_gdp;
mod k_inject;
mod k_kv_append;
mod k_linear;
mod k_linear_id;
mod k_markov_head;
mod k_norm;
mod k_patch;
mod k_rope;
mod k_route;
mod k_select_rows;
mod k_short_conv;
mod k_view;
mod k_wave_embed;
mod kernel_census;
mod knobs;
mod kx_act;
mod kx_attend;
mod kx_combine;
mod kx_embed;
mod kx_ew;
mod kx_lerp;
mod kx_norm;
mod kx_rope;
mod kx_softcap;
mod layer_states;
mod llama_oracle;
mod load;
mod load_b;
mod lock;
mod lock_rows;
mod m5;
mod m5_attach_false;
mod m5_exec;
mod m5_refs;
mod m6_hooks;
mod map_plan;
mod mdf_taps;
mod media_lm;
mod metal_api;
mod metal_cube;
mod metal_hostile;
mod mk_ds_attn_comp;
mod mk_ds_attn_idx;
mod mk_ds_attn_out;
mod mk_ds_attn_qkv;
mod mk_ds_attn_run;
mod mk_ds_attn_seam;
mod mk_ds_attn_topk;
mod mk_ds_embed_seam;
mod mk_ds_engram_gate;
mod mk_ds_engram_host;
mod mk_ds_engram_seam;
mod mk_ds_ffn_seam;
mod mk_ds_glu1;
mod mk_ds_hc_mix_f;
mod mk_ds_hc_post_f;
mod mk_ds_hc_pre_f;
mod mk_ds_hc_seam;
mod mk_ds_head_seam;
mod mk_ds_logits_f;
mod mk_ds_mm;
mod mk_ds_moe_dec;
mod mk_ds_moe_pre;
mod mk_ds_pick_f;
mod mk_ds_router_f;
mod mk_ds_seam;
mod mk_dsp_attn;
mod mk_dsp_feat;
mod mk_dsp_ffn;
mod mk_dsp_hc;
mod mk_dsp_head;
mod mk_dsp_seam;
mod mk_hy_attn_idx;
mod mk_hy_attn_qkv;
mod mk_hy_attn_run;
mod mk_hy_attn_seam;
mod mk_hy_dense;
mod mk_hy_ffn_seam;
mod mk_hy_hc_f;
mod mk_hy_hc_seam;
mod mk_hy_head_f;
mod mk_hy_head_seam;
mod mk_hy_mm;
mod mk_hy_moe_dec;
mod mk_hy_moe_pre;
mod mk_hy_seam;
mod mk_q_attn;
mod mk_q_attn_seam;
mod mk_q_embed_seam;
mod mk_q_ffn;
mod mk_q_ffn_seam;
mod mk_q_gdn;
mod mk_q_gdn_seam;
mod mk_q_hc;
mod mk_q_hc_seam;
mod mk_q_head_seam;
mod mk_q_mtp_seam;
mod mk_q_ple;
mod mk_q_ple_seam;
mod mk_q_state_seam;
mod mk_q_sync_seam;
mod mk_vis_block;
mod mk_vis_patch;
mod mk_vis_proj;
mod mk_vis_seam;
mod mtp_rows;
mod mtp_state;
mod mtp_state_rows;
mod mtp_sure;
mod nrk;
mod opts;
mod override_b;
mod par;
mod pat_nrk;
mod pipeline;
mod plan_diff;
mod plan_fast_calls;
mod plan_fixed_sizes;
mod plan_isolation;
mod plan_load;
mod plan_logits_rows;
mod plan_mem;
mod plan_pool_full;
mod plan_resume;
mod plan_resume_drafts;
mod plan_rollback;
mod plan_sessions;
mod plan_sessions_disk;
mod plan_sessions_real;
mod plan_slots;
mod plan_solo_real;
mod plan_state;
mod preread;
mod prop_rope;
mod reference;
mod reference_b;
mod relu_squared;
mod rows_over_eight;
mod rules;
mod same_beside;
mod same_beside_many;
mod scale_softplus;
mod served_archs;
mod tiny_finite;
mod tiny_golden;
mod trace_ds_t4;
mod trace_ds_t4_dsp;
mod trace_ds_t4_v;
mod trace_ds_v;
mod trace_hy_t4;
mod trace_json;
mod trace_q38_t8;
mod trace_q4_t8;
mod trace_q4d_t8;
mod trace_q4p_t8;
mod train_b;
mod train_golden;
mod vision_real;
mod vision_tiny;
mod wmask;
