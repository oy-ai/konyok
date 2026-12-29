// SPDX-License-Identifier: Apache-2.0

//! The `n_slots` hint a model whose device runs its own slots gets when the scheduler's
//! `n_slots` disagrees with the device: [`ServerOptions::ignored_slots`] names the model, both
//! numbers and the `slots` key in `[model.options.extra]` that the device actually reads.

use konyok_server::config::{SchedulerOverride, ServerOptions};

fn options(
    server_slots: Option<usize>,
    model_id: &str,
    model_slots: Option<usize>,
) -> ServerOptions {
    let mut options = ServerOptions::default();
    options.scheduler.n_slots = server_slots;
    let model = SchedulerOverride {
        n_slots: model_slots,
        ..SchedulerOverride::default()
    };
    options
        .scheduler_per_model
        .insert(model_id.to_string(), model);
    options
}

#[test]
fn no_setting_no_hint() {
    let options = options(None, "qwen4", None);
    assert!(options.ignored_slots("qwen4", 8).is_none());
}

#[test]
fn the_same_number_gives_no_hint() {
    let options = options(Some(8), "qwen4", None);
    assert!(options.ignored_slots("qwen4", 8).is_none());
}

#[test]
fn another_number_names_the_right_key() {
    let options = options(None, "qwen4", Some(4));
    let hint = options.ignored_slots("qwen4", 8).unwrap();
    assert!(hint.contains("qwen4"));
    assert!(hint.contains('4'));
    assert!(hint.contains('8'));
    assert!(hint.contains("slots"));
    assert!(hint.contains("[model.options.extra]"));
}

#[test]
fn the_setting_for_one_model_wins() {
    let options = options(Some(8), "qwen4", Some(4));
    assert!(options.ignored_slots("qwen4", 8).is_some());
    assert!(options.ignored_slots("gemma", 8).is_none());
}
