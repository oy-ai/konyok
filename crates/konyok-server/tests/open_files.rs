// SPDX-License-Identifier: Apache-2.0

//! `Limits::fitted` raises the limit of open files that a service starts with.
#![cfg(unix)]

use konyok_server::limits::Limits;
use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};

#[test]
fn a_service_with_few_files_gets_enough_for_its_connections() {
    let before = getrlimit(Resource::Nofile);
    let few = Rlimit {
        current: Some(256),
        maximum: before.maximum,
    };
    setrlimit(Resource::Nofile, few).unwrap();
    let fitted = Limits::default().fitted(1);
    let after = getrlimit(Resource::Nofile).current.unwrap_or(u64::MAX);
    assert!(after > 256, "{after}");
    assert!((fitted.max_connections as u64) < after);
    if before.maximum.is_none_or(|most| most >= 4096) {
        assert_eq!(fitted.max_connections, Limits::default().max_connections);
    }
}
