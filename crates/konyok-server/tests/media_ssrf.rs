// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

//! SSRF guards of the image-URL downloader: private LAN addresses are refused unless the
//! `[media] allow_private` setting is set, and the fetch connects only to the addresses the
//! check verified (a name that rebinds between the check and the fetch cannot redirect it).

use konyok_server::{config::ServeConfig, media};
use std::io::{self, Write};
use std::net::{IpAddr, SocketAddr, TcpListener};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

/// A resolver stub: a few names map to the addresses the tests need, other hosts are IP
/// literals and resolve to themselves.
fn stub_lookup(host: &str, port: u16) -> io::Result<Vec<SocketAddr>> {
    let address: IpAddr = match host {
        "home.example" => IpAddr::from([192, 168, 1, 10]),
        "office.example" => IpAddr::from([10, 0, 0, 5]),
        "shop.example" => IpAddr::from([172, 16, 5, 4]),
        "mesh.example" => IpAddr::from([0xfd00, 0, 0, 0, 0, 0, 0, 5]),
        "edge.example" => IpAddr::from([172, 32, 0, 1]),
        other => other
            .parse()
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "not an address"))?,
    };
    Ok(vec![SocketAddr::new(address, port)])
}

/// A local HTTP server on an ephemeral loopback port: the handle counts the connections that
/// reached it and stops when the returned flag is set.
fn local_server() -> (SocketAddr, Arc<AtomicBool>, thread::JoinHandle<usize>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_flag = stop.clone();
    let server = thread::spawn(move || {
        let mut hits = 0usize;
        while !stop_flag.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut stream, _peer)) => {
                    hits += 1;
                    let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n");
                    let _ = stream.flush();
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(2));
                }
                Err(_) => break,
            }
        }
        hits
    });
    (address, stop, server)
}

/// Private LAN addresses are refused by default, before any connection is made.
#[test]
fn private_addresses_refused_by_default() {
    let lookup: media::Lookup = Arc::new(stub_lookup);
    for url in [
        "http://home.example/img.png",
        "http://office.example/img.png",
        "http://shop.example/img.png",
        "http://mesh.example/img.png",
        "http://[fd12:3456:789a::1]/img.png",
    ] {
        let error = media::resolve_allowed(url, false, &lookup)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not allowed"), "{url}: {error}");
    }
}

/// With `allow_private`, private LAN addresses pass the check and resolve to themselves; public
/// addresses outside the private ranges pass too.
#[test]
fn private_addresses_allowed_with_flag() {
    let lookup: media::Lookup = Arc::new(stub_lookup);
    for (url, address) in [
        (
            "http://home.example/img.png",
            IpAddr::from([192, 168, 1, 10]),
        ),
        ("http://office.example/img.png", IpAddr::from([10, 0, 0, 5])),
        ("http://shop.example/img.png", IpAddr::from([172, 16, 5, 4])),
        (
            "http://mesh.example/img.png",
            IpAddr::from([0xfd00, 0, 0, 0, 0, 0, 0, 5]),
        ),
        ("http://edge.example/img.png", IpAddr::from([172, 32, 0, 1])),
    ] {
        let addresses = media::resolve_allowed(url, true, &lookup).unwrap();
        assert_eq!(addresses, vec![SocketAddr::new(address, 80)]);
    }
}

/// Loopback, link-local, unspecified, multicast and broadcast stay refused even with the flag.
#[test]
fn local_addresses_stay_refused_with_flag() {
    let lookup: media::Lookup = Arc::new(stub_lookup);
    for url in [
        "http://127.0.0.1/img.png",
        "http://[::1]/img.png",
        "http://169.254.169.254/latest/meta-data/",
        "http://0.0.0.0/img.png",
        "http://[fe80::1]/img.png",
        "http://224.0.0.1/img.png",
        "http://255.255.255.255/img.png",
    ] {
        let error = media::resolve_allowed(url, true, &lookup)
            .unwrap_err()
            .to_string();
        assert!(error.contains("not allowed"), "{url}: {error}");
    }
}

/// A name whose answer changes between the check and the fetch cannot redirect the fetch: the
/// stub hands the check one (public) address and keeps another (the local server's) for later
/// lookups. The fetch must use only the checked address, so the server sees nothing and the name
/// is never resolved a second time.
#[test]
fn rebinding_cannot_redirect_the_fetch() {
    let (server_address, stop, server) = local_server();
    let calls = Arc::new(AtomicUsize::new(0));
    let stub_calls = calls.clone();
    let checked = SocketAddr::from(([203, 0, 113, 10], 80));
    let stub: media::Lookup = Arc::new(move |_host: &str, _port: u16| {
        let call = stub_calls.fetch_add(1, Ordering::SeqCst);
        if call == 0 {
            Ok(vec![checked])
        } else {
            Ok(vec![server_address])
        }
    });
    let result = media::load_image("http://rebind.invalid/img.png", false, &stub);
    assert!(
        result.is_err(),
        "the fetch must not succeed through the rebound answer"
    );
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the fetch must not resolve the name again"
    );
    stop.store(true, Ordering::SeqCst);
    let hits = server.join().unwrap();
    assert_eq!(
        hits, 0,
        "the fetch reached the private address kept for later lookups"
    );
}

/// The `[media]` table installs the policy the downloader reads; the default is false.
#[test]
fn media_allow_private_table() {
    let plain = ServeConfig::from_toml("[server]\nshutdown_grace_s = 5\n").unwrap();
    assert!(!plain.media.allow_private);
    assert!(!media::allow_private());
    let opened = ServeConfig::from_toml("[media]\nallow_private = true\n").unwrap();
    assert!(opened.media.allow_private);
    assert!(media::allow_private());
    media::set_allow_private(false);
}
