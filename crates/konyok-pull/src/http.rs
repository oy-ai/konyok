// SPDX-License-Identifier: Apache-2.0

//! The blocking HTTP client (ureq): proxies from the environment, the HF token only towards the
//! HF endpoint's origin (scheme, host and port), offline mode refused before any connection.
//!
//! Redirects are followed here, not by ureq: every hop decides afresh whether the token goes
//! along, so a redirect to the CDN, to another port of the same host or down to plain `http`
//! never carries it (ureq's own `SameHost` rule ignores the port).

use crate::PullConfig;
use crate::error::{PullError, Result};
use std::fmt;
use std::time::Duration;
use ureq::http::{HeaderMap, Response};

/// A credential: never printed (`Debug`/`Display` show `***`).
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(String);

impl Secret {
    pub fn new(s: impl Into<String>) -> Self {
        Secret(s.into())
    }
    pub(crate) fn expose(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(***)")
    }
}

impl fmt::Display for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("***")
    }
}

/// Where requests go through.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ProxyMode {
    /// `ALL_PROXY` / `HTTPS_PROXY` / `HTTP_PROXY` (and lower-case), honouring `NO_PROXY`.
    #[default]
    Env,
    /// Direct connections.
    None,
    /// This proxy (`http://`, `https://`, `socks5://`, ...).
    Url(String),
}

/// `scheme://host[:port]` of a URL, lower-cased, with the default port made explicit: what the
/// token is bound to.
pub(crate) fn origin_of(url: &str) -> String {
    let (scheme, _) = url.split_once("://").unwrap_or(("", url));
    let scheme = scheme.to_ascii_lowercase();
    let hp = host_of(url);
    let has_port = match hp.rfind(':') {
        Some(i) => !hp[i..].contains(']') && hp[i + 1..].chars().all(|c| c.is_ascii_digit()),
        None => false,
    };
    let hp = if has_port {
        hp
    } else {
        match scheme.as_str() {
            "https" => format!("{hp}:443"),
            "http" => format!("{hp}:80"),
            _ => hp,
        }
    };
    format!("{scheme}://{hp}")
}

/// `loc` (a `Location` header) resolved against `base`.
pub(crate) fn join_url(base: &str, loc: &str) -> String {
    let loc = loc.trim();
    if loc.contains("://")
        && loc
            .split("://")
            .next()
            .is_some_and(|s| !s.contains(['/', '?']))
    {
        return loc.to_string();
    }
    let (scheme, rest) = base.split_once("://").unwrap_or(("https", base));
    if let Some(r) = loc.strip_prefix("//") {
        return format!("{scheme}://{r}");
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if loc.starts_with('/') {
        return format!("{scheme}://{authority}{loc}");
    }
    let path = rest[authority.len()..]
        .split(['?', '#'])
        .next()
        .unwrap_or_default();
    let dir = match path.rfind('/') {
        Some(i) => &path[..=i],
        None => "/",
    };
    format!("{scheme}://{authority}{dir}{loc}")
}

/// Host (and port) of an `http(s)://host[:port]/...` URL, lower-cased.
pub(crate) fn host_of(url: &str) -> String {
    let after = url.split_once("://").map(|x| x.1).unwrap_or(url);
    let hostport = after.split(['/', '?', '#']).next().unwrap_or_default();
    let hostport = hostport.rsplit('@').next().unwrap_or(hostport);
    hostport.to_ascii_lowercase()
}

/// Percent-encode one path segment (RFC 3986 unreserved characters stay).
pub(crate) fn enc_segment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Percent-encode a `/`-separated path, keeping the slashes.
pub(crate) fn enc_path(p: &str) -> String {
    p.split('/').map(enc_segment).collect::<Vec<_>>().join("/")
}

#[derive(Debug, Clone)]
pub(crate) struct Client {
    agent: ureq::Agent,
    token: Option<Secret>,
    token_origin: String,
    max_redirects: u32,
    offline: bool,
}

impl Client {
    /// The agent follows no redirects: `get` does, and decides per hop whether the token goes
    /// along.
    pub(crate) fn new(cfg: &PullConfig) -> Result<Client> {
        let proxy = match &cfg.proxy {
            ProxyMode::Env => ureq::Proxy::try_from_env(),
            ProxyMode::None => None,
            ProxyMode::Url(u) => Some(
                ureq::Proxy::new(u).map_err(|e| PullError::Network(format!("proxy {u:?}: {e}")))?,
            ),
        };
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .proxy(proxy)
            .max_redirects(0)
            .redirect_auth_headers(ureq::config::RedirectAuthHeaders::Never)
            .user_agent(concat!("konyok/", env!("CARGO_PKG_VERSION")))
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_per_read(Some(cfg.read_timeout))
            .build()
            .into();
        Ok(Client {
            agent,
            token: cfg.hf_token.clone(),
            token_origin: origin_of(&cfg.hf_endpoint),
            max_redirects: 10,
            offline: cfg.offline,
        })
    }

    /// GET with extra headers, following redirects. The HF token is attached to a hop only when
    /// that hop's URL has the HF endpoint's exact origin (scheme, host, port).
    pub(crate) fn get(&self, url: &str, headers: &[(&str, &str)]) -> Result<Response<ureq::Body>> {
        if self.offline {
            return Err(PullError::Offline(format!("refusing to fetch {url}")));
        }
        let mut cur = url.to_string();
        for _ in 0..=self.max_redirects {
            let mut req = self.agent.get(&cur);
            for (k, v) in headers {
                req = req.header(*k, *v);
            }
            if let Some(t) = &self.token
                && origin_of(&cur) == self.token_origin
            {
                req = req.header("Authorization", format!("Bearer {}", t.expose()));
            }
            let resp = req
                .call()
                .map_err(|e| PullError::Network(format!("{cur}: {e}")))?;
            let st = resp.status().as_u16();
            if !matches!(st, 301 | 302 | 303 | 307 | 308) {
                return Ok(resp);
            }
            let Some(loc) = resp.headers().get("location").and_then(|v| v.to_str().ok()) else {
                return Ok(resp);
            };
            cur = join_url(&cur, loc);
        }
        Err(PullError::Network(format!("{url}: too many redirects")))
    }

    /// GET a JSON document (error statuses become [`PullError::Http`] with a hint).
    pub(crate) fn get_json(
        &self,
        url: &str,
        headers: &[(&str, &str)],
    ) -> Result<(serde_json::Value, HeaderMap)> {
        let resp = self.get(url, headers)?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(status_error(status, url));
        }
        let (parts, mut body) = resp.into_parts();
        let text = body
            .with_config()
            .limit(256 << 20)
            .read_to_string()
            .map_err(|e| PullError::Network(format!("{url}: {e}")))?;
        let v = serde_json::from_str(&text)
            .map_err(|e| PullError::Protocol(format!("{url}: not JSON: {e}")))?;
        Ok((v, parts.headers))
    }
}

/// An error status, with a hint a person can act on.
pub(crate) fn status_error(status: u16, url: &str) -> PullError {
    let hint = match status {
        401 | 403 => {
            "unauthorized: private or gated repo? set HF_TOKEN (or the token file) and accept the license on the hub"
        }
        404 => "not found",
        416 => "range not satisfiable",
        429 => "rate limited; retry later (a token raises the limit)",
        500..=599 => "server error",
        _ => "unexpected status",
    };
    PullError::Http {
        status,
        url: url.to_string(),
        hint: hint.to_string(),
    }
}

/// The `rel="next"` target of a `Link` header.
pub(crate) fn next_link(headers: &HeaderMap) -> Option<String> {
    let link = headers.get("link")?.to_str().ok()?;
    for part in link.split(',') {
        let (target, params) = part.split_once(';')?;
        if params.replace(' ', "").contains("rel=\"next\"") {
            let t = target.trim();
            return Some(t.trim_start_matches('<').trim_end_matches('>').to_string());
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_do_not_print() {
        let s = Secret::new("hf_abcdef");
        assert_eq!(format!("{s:?} {s}"), "Secret(***) ***");
    }

    #[test]
    fn hosts_and_encoding() {
        assert_eq!(host_of("https://HuggingFace.co/api/x"), "huggingface.co");
        assert_eq!(host_of("http://127.0.0.1:8080/a?b"), "127.0.0.1:8080");
        assert_eq!(host_of("https://u:p@h.example/x"), "h.example");
        assert_eq!(enc_path("dir/a b+c.gguf"), "dir/a%20b%2Bc.gguf");
        assert_eq!(enc_segment("refs/pr/1"), "refs%2Fpr%2F1");
        assert_eq!(origin_of("https://HF.co/x"), "https://hf.co:443");
        assert_eq!(origin_of("https://hf.co:443/x"), "https://hf.co:443");
        assert_eq!(origin_of("http://hf.co/x"), "http://hf.co:80");
        assert_eq!(origin_of("http://127.0.0.1:81"), "http://127.0.0.1:81");
        assert_eq!(origin_of("https://[::1]/x"), "https://[::1]:443");
        assert_eq!(origin_of("https://[::1]:8443/x"), "https://[::1]:8443");
    }

    #[test]
    fn redirect_targets() {
        assert_eq!(
            join_url("https://a/x/y?q", "https://cdn/z"),
            "https://cdn/z"
        );
        assert_eq!(join_url("https://a/x/y?q", "//cdn/z"), "https://cdn/z");
        assert_eq!(join_url("https://a:1/x/y?q", "/z?s=1"), "https://a:1/z?s=1");
        assert_eq!(join_url("https://a/x/y?q", "z"), "https://a/x/z");
        assert_eq!(join_url("https://a", "z"), "https://a/z");
    }

    #[test]
    fn link_header() {
        let mut h = HeaderMap::new();
        h.insert(
            "link",
            "<https://hf.co/api/models/a/b/tree/main?cursor=xyz>; rel=\"next\""
                .parse()
                .unwrap(),
        );
        assert_eq!(
            next_link(&h).as_deref(),
            Some("https://hf.co/api/models/a/b/tree/main?cursor=xyz")
        );
        assert_eq!(next_link(&HeaderMap::new()), None);
    }
}
