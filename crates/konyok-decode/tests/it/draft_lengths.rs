// SPDX-License-Identifier: Apache-2.0

//! How many tokens a request alone drafts a round when it may draft up to three: as many as pay on a
//! device whose drafts are right up to a depth.

use crate::dev::Dev;
use konyok_cache::DeviceStream;
use konyok_decode::stream::Stream;
use konyok_graph::DeviceDecode;
use konyok_mdf::resolved::Spec;
use konyok_mdf::schema::SpecMode;

/// `count` greedy tokens, up to `longest` drafts a round, the first `right` of which are right: the
/// drafts made each round, and the device's time.
fn drafted(longest: u32, right: usize, count: usize) -> (Vec<usize>, f64) {
    let prompt: Vec<u32> = (0..40).map(|at| 7919 + at * 31).collect();
    let mut device = Dev::new();
    device.draft_miss = right;
    device.no_confidences = true;
    device.prefill(&prompt, None, true, None, &[]).unwrap();
    let spec = Spec {
        mode: SpecMode::Mtp,
        n_max: longest,
        n_min: 1,
        adaptive: true,
        p_min: 0.0,
    };
    let mut stream = Stream::new(spec, 0.0, &prompt);
    let mut text = vec![device.chosen()];
    let start = device.spent;
    while text.len() < count {
        let (last, room) = (text[text.len() - 1], count - text.len());
        text.extend(stream.next(&mut device, last, room, &mut || 0.5).unwrap());
    }
    assert_eq!(text, Dev::greedy(&prompt, count), "up to {longest} drafts");
    (device.made.clone(), (device.spent - start).as_secs_f64())
}

/// The share of the rounds after the first 16 that made at least `count` drafts.
fn share(made: &[usize], count: usize) -> f64 {
    let settled = &made[16.min(made.len())..];
    settled.iter().filter(|&&one| one >= count).count() as f64 / settled.len() as f64
}

#[test]
fn a_request_alone_drafts_three_when_all_are_kept() {
    let (made, time) = drafted(3, 3, 600);
    assert!(share(&made, 3) > 0.95, "{made:?}");
    let (_, single) = drafted(1, 3, 600);
    assert!(time < 0.9 * single, "{time} s against {single} s");
}

#[test]
fn it_goes_back_to_one_when_the_second_is_refused() {
    let (made, time) = drafted(3, 1, 600);
    assert!(made.len() > 64 && share(&made, 2) < 0.2, "{made:?}");
    let (_, single) = drafted(1, 1, 600);
    assert!(time < 1.02 * single, "{time} s against {single} s");
}

#[test]
fn it_stops_when_none_is_kept() {
    let (made, time) = drafted(3, 0, 600);
    assert!(made.len() < 60, "{made:?}");
    let (_, single) = drafted(1, 0, 600);
    assert!(time < 1.02 * single, "{time} s against {single} s");
}

#[test]
fn the_text_is_the_same_for_every_length() {
    for longest in 1..=7 {
        for right in 0..=3 {
            drafted(longest, right, 100);
        }
    }
}
