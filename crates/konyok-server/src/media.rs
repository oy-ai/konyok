// SPDX-License-Identifier: Apache-2.0

//! Image parts of chat requests, as llama-server 0.9.0 takes them (`handle_media`,
//! `oaicompat_content_load_media`): `image_url.url` is a `data:image/...;base64,` URL, an
//! `http(s)://` URL (downloaded: 10 MB, 10 s, as llama-server), or raw base64. Each image part
//! becomes the process's media marker in the rendered prompt; the model (through its
//! vision encoder) turns the marker into its image tokens.

use konyok_core::{Error, Result};
use serde_json::Value;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use ureq::unversioned::resolver::{ResolvedSocketAddrs, Resolver};

/// Longest download (llama-server: `params.max_size = 10 MB`).
const MAX_DOWNLOAD: u64 = 10 * 1024 * 1024;
/// Images in one request: a guard against a request that would encode thousands of images.
pub const MAX_IMAGES: usize = 64;

/// Bytes of the image files of one request together.
const MAX_IMAGE_BYTES: usize = 64 * 1024 * 1024;
/// Time for the downloads of one request together.
const DOWNLOAD_TIME: Duration = Duration::from_secs(30);

/// The media marker of this process: random, so prompt text cannot forge an image position
/// (llama-server: `<__media_<random>__>`, `LLAMA_MEDIA_MARKER` pins it).
pub fn marker() -> &'static str {
    static M: OnceLock<String> = OnceLock::new();
    M.get_or_init(|| {
        if let Some(m) = konyok_config::foreign("LLAMA_MEDIA_MARKER")
            && !m.is_empty()
        {
            return m;
        }
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0),
        );
        format!("<__media_{:016x}__>", h.finish())
    })
}

/// The URL of an `image_url` part (`{"url": …}`, or the bare string some clients send).
fn part_url(p: &Value) -> Option<&str> {
    match p.get("image_url")? {
        Value::String(s) => Some(s),
        v => v.get("url")?.as_str(),
    }
}

/// The image URLs of a chat request, in prompt order (messages, then parts).
pub fn image_urls(req: &Value) -> Vec<String> {
    let mut out = Vec::new();
    for m in req
        .get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        for p in m
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if p.get("type").and_then(Value::as_str) == Some("image_url") {
                out.push(part_url(p).unwrap_or_default().to_string());
            }
        }
    }
    out
}

/// Whether every non-text part of the request is an image (what a vision model takes natively).
pub fn only_images(req: &Value) -> bool {
    req.get("messages")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .all(|m| {
            m.get("content").and_then(Value::as_array).is_none_or(|ps| {
                ps.iter().all(|p| {
                    matches!(
                        p.get("type").and_then(Value::as_str),
                        Some("text" | "image_url")
                    )
                })
            })
        })
}

/// llama.cpp `base64_decode`: the standard alphabet, stops at the first `=` or foreign byte.
pub fn base64_decode(s: &str) -> Vec<u8> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => u32::from(c - b'A'),
            b'a'..=b'z' => u32::from(c - b'a') + 26,
            b'0'..=b'9' => u32::from(c - b'0') + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    };
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in s.as_bytes() {
        let Some(v) = val(c) else { break };
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    out
}

fn bad(m: impl Into<String>) -> Error {
    Error::InvalidInput(m.into())
}

/// Whether an address an image URL resolves to is refused (docs/security.md): loopback (this
/// host's own services, the admin API), link-local (cloud metadata at 169.254.169.254),
/// unspecified, multicast and broadcast are always refused; private LAN addresses are refused
/// unless `allow_private` is set explicitly.
fn forbidden_ip(ip: std::net::IpAddr, allow_private: bool) -> bool {
    use std::net::IpAddr;
    match ip {
        IpAddr::V4(v) => {
            v.is_loopback()
                || v.is_link_local()
                || v.is_unspecified()
                || v.is_multicast()
                || v.is_broadcast()
                || (!allow_private && v.is_private())
        }
        IpAddr::V6(v) => {
            if let Some(m) = v.to_ipv4_mapped() {
                return forbidden_ip(IpAddr::V4(m), allow_private);
            }
            v.is_loopback()
                || v.is_unspecified()
                || v.is_multicast()
                || v.is_unicast_link_local()
                || (!allow_private && (v.segments()[0] & 0xfe00) == 0xfc00)
        }
    }
}

/// Process-wide image-URL policy: the serve config's `[media]` table installs it at startup;
/// default false (private LAN addresses refused).
static ALLOW_PRIVATE: AtomicBool = AtomicBool::new(false);

/// Install the process-wide image-URL policy read by [`load_images`].
pub fn set_allow_private(allow: bool) {
    ALLOW_PRIVATE.store(allow, Ordering::Relaxed);
}

/// Whether image URLs may point at private LAN addresses.
pub fn allow_private() -> bool {
    ALLOW_PRIVATE.load(Ordering::Relaxed)
}

/// Resolves an image URL's host to the addresses to try, in order (std's resolver in production,
/// a stub in tests).
pub type Lookup = Arc<dyn Fn(&str, u16) -> std::io::Result<Vec<SocketAddr>> + Send + Sync>;

/// The production [`Lookup`]: std's resolver.
pub fn system_lookup(host: &str, port: u16) -> std::io::Result<Vec<SocketAddr>> {
    use std::net::ToSocketAddrs;
    (host, port).to_socket_addrs().map(Iterator::collect)
}

/// `Err` unless every address `url`'s host resolves to (through `lookup`) is allowed; returns
/// those addresses for the fetch to connect to, so a name whose answer changes between this
/// check and the connect cannot redirect the request elsewhere. Messages stay generic: the client
/// must not learn which internal hosts or ports exist.
pub fn resolve_allowed(url: &str, allow_private: bool, lookup: &Lookup) -> Result<Vec<SocketAddr>> {
    let denied = || bad("Failed to download image: URL not allowed");
    let uri: ureq::http::Uri = url.parse().map_err(|_| denied())?;
    let https = match uri.scheme_str() {
        Some("http") => false,
        Some("https") => true,
        _ => return Err(denied()),
    };
    let host = uri
        .host()
        .ok_or_else(denied)?
        .trim_start_matches('[')
        .trim_end_matches(']');
    let port = uri.port_u16().unwrap_or(if https { 443 } else { 80 });
    let addresses = lookup(host, port).map_err(|_| bad("Failed to download image"))?;
    if addresses.is_empty()
        || addresses
            .iter()
            .any(|a| forbidden_ip(a.ip(), allow_private))
    {
        return Err(denied());
    }
    Ok(addresses)
}

/// A ureq resolver answering with the addresses the check already verified: the fetch performs no
/// name resolution of its own.
#[derive(Debug)]
struct PinnedResolver {
    addresses: Vec<SocketAddr>,
}

impl Resolver for PinnedResolver {
    fn resolve(
        &self,
        _uri: &ureq::http::Uri,
        _settings: &ureq::config::Config,
        _timeout: ureq::unversioned::transport::NextTimeout,
    ) -> std::result::Result<ResolvedSocketAddrs, ureq::Error> {
        if self.addresses.is_empty() {
            return Err(ureq::Error::HostNotFound);
        }
        let mut resolved = ResolvedSocketAddrs::from_fn(|_| SocketAddr::from(([127, 0, 0, 1], 0)));
        for address in &self.addresses {
            if resolved.try_push(*address).is_err() {
                break;
            }
        }
        Ok(resolved)
    }
}

/// One GET through an agent whose resolver pins `addresses`: the connect goes to exactly the
/// addresses the check verified, never to a fresh DNS answer.
fn fetch(url: &str, addresses: &[SocketAddr]) -> Result<ureq::http::Response<ureq::Body>> {
    let agent = ureq::Agent::with_parts(
        ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(10)))
            .max_redirects(0)
            .build(),
        ureq::unversioned::transport::DefaultConnector::default(),
        PinnedResolver {
            addresses: addresses.to_vec(),
        },
    );
    agent
        .get(url)
        .call()
        .map_err(|_| bad("Failed to download image"))
}

/// The bytes of one image URL (blocking: downloads run on the blocking pool). Redirects are
/// followed by hand, so every hop is checked: `lookup` resolves each hop's host and the fetch
/// connects only to the addresses it returned for that hop (no second lookup between the check
/// and the connect).
pub fn load_image(url: &str, allow_private: bool, lookup: &Lookup) -> Result<Vec<u8>> {
    if url.starts_with("http") {
        let mut cur = url.to_string();
        for _ in 0..=5 {
            let addresses = resolve_allowed(&cur, allow_private, lookup)?;
            let mut resp = fetch(&cur, &addresses)?;
            if resp.status().is_redirection() {
                let next = resp
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .filter(|l| l.starts_with("http://") || l.starts_with("https://"))
                    .ok_or_else(|| bad("Failed to download image: bad redirect"))?;
                cur = next.to_string();
                continue;
            }
            let body = resp
                .body_mut()
                .with_config()
                .limit(MAX_DOWNLOAD)
                .read_to_vec()
                .map_err(|_| bad("Failed to download image"))?;
            return Ok(body);
        }
        return Err(bad("Failed to download image: too many redirects"));
    }
    if url.starts_with("file://") {
        return Err(bad("file:// URLs are not allowed"));
    }
    if let Some(rest) = url.strip_prefix("data:") {
        let (head, data) = rest
            .split_once(',')
            .ok_or_else(|| bad("Invalid uri-encoded base64 value"))?;
        if data.contains(',') {
            return Err(bad("Invalid uri-encoded base64 value"));
        }
        if !head.starts_with("image/") {
            return Err(bad(format!("Invalid uri format: data:{head}")));
        }
        if !head.ends_with("base64") {
            return Err(bad("uri must be base64 encoded"));
        }
        return Ok(base64_decode(data));
    }
    let v = base64_decode(url);
    if v.is_empty() {
        return Err(bad("Invalid base64 value"));
    }
    Ok(v)
}

/// `load` over `urls`; an error when the images hold more than `max_bytes` together, or when an
/// image would start loading after `time`.
fn load_all(
    urls: &[String],
    time: Duration,
    max_bytes: usize,
    load: impl Fn(&str) -> Result<Vec<u8>>,
) -> Result<Vec<Vec<u8>>> {
    let start = std::time::Instant::now();
    let mut total = 0usize;
    let mut images = Vec::with_capacity(urls.len());
    for url in urls {
        if start.elapsed() > time {
            return Err(bad("the images took too long to download"));
        }
        let image = load(url)?;
        total = total.saturating_add(image.len());
        if total > max_bytes {
            return Err(bad(format!(
                "the images of one request hold more than {max_bytes} bytes"
            )));
        }
        images.push(image);
    }
    Ok(images)
}

/// The bytes of every image part of `req`, in prompt order.
pub async fn load_images(req: &Value) -> Result<Vec<Vec<u8>>> {
    let urls = image_urls(req);
    if urls.len() > MAX_IMAGES {
        return Err(bad(format!(
            "{} images in one request (at most {MAX_IMAGES})",
            urls.len()
        )));
    }
    if urls.is_empty() {
        return Ok(Vec::new());
    }
    let allow = allow_private();
    let lookup: Lookup = Arc::new(system_lookup);
    tokio::task::spawn_blocking(move || {
        load_all(&urls, DOWNLOAD_TIME, MAX_IMAGE_BYTES, |url| {
            load_image(url, allow, &lookup)
        })
    })
    .await
    .map_err(|e| Error::Internal(format!("image loading task: {e}")))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_images_of_a_request_share_one_budget() {
        let urls: Vec<String> = (0..4).map(|i| format!("{i}")).collect();
        let load = |_: &str| Ok(vec![0u8; 10]);
        let long = Duration::from_secs(60);
        assert_eq!(load_all(&urls, long, 40, load).unwrap().len(), 4);
        assert!(load_all(&urls, long, 39, load).is_err());
        let slow = |_: &str| {
            std::thread::sleep(Duration::from_millis(30));
            Ok(vec![0u8; 1])
        };
        assert!(load_all(&urls, Duration::from_millis(20), 40, slow).is_err());
    }
    use serde_json::json;

    /// A lookup stub: a few names map to the addresses the tests need, other hosts are IP
    /// literals and resolve to themselves.
    fn stub_lookup(host: &str, port: u16) -> std::io::Result<Vec<SocketAddr>> {
        let address: std::net::IpAddr = match host {
            "localhost" => std::net::IpAddr::from([127, 0, 0, 1]),
            "nas.example" => std::net::IpAddr::from([192, 168, 1, 10]),
            other => other.parse().map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidInput, "not an address")
            })?,
        };
        Ok(vec![SocketAddr::new(address, port)])
    }

    #[test]
    fn b64() {
        assert_eq!(base64_decode("aGVsbG8="), b"hello");
        assert_eq!(base64_decode("aGVsbG8gd29ybGQ"), b"hello world");
        let lookup: Lookup = Arc::new(stub_lookup);
        assert!(load_image("data:text/plain;base64,aGk=", false, &lookup).is_err());
        assert_eq!(
            load_image("data:image/png;base64,aGk=", false, &lookup).ok(),
            Some(b"hi".to_vec())
        );
    }

    /// SSRF: image URLs must not reach loopback, link-local or (by default) private hosts,
    /// directly or by redirect; private hosts pass only with `allow_private`.
    #[test]
    fn internal_hosts_are_refused() {
        let lookup: Lookup = Arc::new(stub_lookup);
        for u in [
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:9/admin/models",
            "http://localhost/x.png",
            "http://[::1]/x.png",
            "http://[::ffff:127.0.0.1]/x.png",
            "http://0.0.0.0/x.png",
            "http://[fe80::1]/x.png",
            "http://nas.example/x.png",
        ] {
            let e = load_image(u, false, &lookup).unwrap_err().to_string();
            assert!(e.contains("not allowed"), "{u}: {e}");
        }
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        assert!(resolve_allowed(&format!("http://127.0.0.1:{port}/"), false, &lookup).is_err());
        assert!(forbidden_ip("169.254.169.254".parse().unwrap(), false));
        let nas = std::net::IpAddr::from([192, 168, 1, 10]);
        assert!(forbidden_ip(nas, false));
        assert!(!forbidden_ip(nas, true));
        assert!(!forbidden_ip("93.184.216.34".parse().unwrap(), false));
    }

    #[test]
    fn urls_in_order() {
        let r = json!({"messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "a"}}, {"type": "text", "text": "x"}]},
            {"role": "user", "content": [{"type": "image_url", "image_url": "b"}]}
        ]});
        assert_eq!(image_urls(&r), vec!["a", "b"]);
        assert!(only_images(&r));
        let r2 = json!({"messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]});
        assert!(!only_images(&r2));
    }
}
