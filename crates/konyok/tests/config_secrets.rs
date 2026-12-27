// SPDX-License-Identifier: Apache-2.0

//! 6K-O1: tokens read through `konyok_config::foreign` (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`) never reach
//! `konyok config show|doc|check` output, stdout or stderr.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::process::Command;

const SECRET: &str = "hf_m6kSECRETtokenValue";

#[test]
fn config_commands_never_print_a_token() {
    for args in [["config", "show"], ["config", "doc"], ["config", "check"]] {
        let o = Command::new(env!("CARGO_BIN_EXE_konyok"))
            .env_clear()
            .env("HF_TOKEN", SECRET)
            .env("HUGGING_FACE_HUB_TOKEN", SECRET)
            .args(args)
            .output()
            .unwrap();
        let all = format!(
            "{}{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr)
        );
        assert!(!all.contains("m6kSECRET"), "{args:?} printed the token");
    }
}
