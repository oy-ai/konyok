// SPDX-License-Identifier: Apache-2.0

//! Paths of the serve config start at the home folder: a leading `~/` (or a lone `~`) in a model
//! `path`, in a listener's `bearer_file`, `admin_bearer_file` and its `tls` `cert`, `key` and
//! `client_ca`, and in a `[server.adapters]` folder moves under `konyok_config::foreign("HOME")`;
//! a `~` anywhere else, a `~name` prefix and a hub reference such as `hf:org/repo:Q8_0` stay.
//! The environment is not changed: every expectation is compared with the current home folder.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use konyok_server::config::ServeConfig;
use std::path::PathBuf;

/// The home folder of this environment, or `None` when it has none.
fn home_folder() -> Option<PathBuf> {
    konyok_config::foreign("HOME").map(PathBuf::from)
}

/// A model `path` that is `~/...` moves under the home folder; without a home folder the config
/// is refused with an error naming the path.
#[test]
fn a_model_path_starts_at_home() {
    let text = r#"
[[model]]
id = "local"
path = "~/models/x.gguf"
"#;
    let parsed = ServeConfig::from_toml(text);
    match home_folder() {
        Some(home) => {
            let served = parsed.unwrap();
            assert_eq!(served.registry.models[0].path, home.join("models/x.gguf"));
        }
        None => {
            let error = parsed.err().unwrap();
            assert!(error.to_string().contains("~/models/x.gguf"));
        }
    }
}

/// All five listener files move under the home folder.
#[test]
fn listener_files_start_at_home() {
    let text = r#"
[[listener]]
bind = "127.0.0.1:8443"
bearer_file = "~/keys/api"
admin_bearer_file = "~/keys/admin"

[listener.tls]
cert = "~/tls/cert.pem"
key = "~/tls/key.pem"
client_ca = "~/tls/ca.pem"
"#;
    let parsed = ServeConfig::from_toml(text);
    match home_folder() {
        Some(home) => {
            let served = parsed.unwrap();
            let listener = &served.listeners[0];
            assert_eq!(listener.bearer_file, Some(home.join("keys/api")));
            assert_eq!(listener.admin_bearer_file, Some(home.join("keys/admin")));
            let tls = listener.tls.as_ref().unwrap();
            assert_eq!(tls.cert, home.join("tls/cert.pem"));
            assert_eq!(tls.key, home.join("tls/key.pem"));
            assert_eq!(tls.client_ca, Some(home.join("tls/ca.pem")));
        }
        None => {
            let error = parsed.err().unwrap();
            assert!(error.to_string().contains("~/keys/api"));
        }
    }
}

/// A `~` that is not at the start, a `~name` prefix and a hub reference stay as they are.
#[test]
fn other_paths_stay() {
    let served = ServeConfig::from_toml(
        r#"
[[model]]
id = "nested"
path = "/x/~/y"

[[model]]
id = "prefixed"
path = "~name/x"

[[model]]
id = "hub"
path = "hf:org/repo:Q8_0"
"#,
    )
    .unwrap();
    let paths: Vec<PathBuf> = served
        .registry
        .models
        .iter()
        .map(|model| model.path.clone())
        .collect();
    assert_eq!(
        paths,
        vec![
            PathBuf::from("/x/~/y"),
            PathBuf::from("~name/x"),
            PathBuf::from("hf:org/repo:Q8_0"),
        ]
    );
}
