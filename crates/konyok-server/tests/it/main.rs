// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! One integration-test program for konyok-server: the former tests/<name>.rs files, one module each.

mod arch_registry;
mod as_vision;
mod capture_optin;
mod capture_zone_trust;
mod context_fit;
mod context_setting;
mod device_path;
mod e2e;
mod facade;
mod frontdoor_auth;
mod home_paths;
mod hostile_requests;
mod json_calls;
mod key_header;
mod media_prompt;
mod messages_translate;
mod model_names;
mod request_sizes;
mod scheduler_sizes;
mod slots_hint;
mod tool_tag_in_text;
mod vision_graph;
mod xv_gone;
