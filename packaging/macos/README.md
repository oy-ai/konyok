# macOS packaging

Used by `tools/macos-sign.sh` (called from `tools/release-archive.sh` when Developer ID identities exist).

- `entitlements.plist`: the hardened-runtime entitlements of the `konyok` binary, intentionally none
  (an empty dictionary; the code signature parser rejects comments, so the reasons live here):
  - Metal needs none: MSL compiled at run time (`newLibraryWithSource`) is compiled by the system's
    Metal compiler service, never mapped writable and executable in this process.
  - Model files are memory-mapped read-only: no executable memory, so no `allow-jit`,
    `allow-unsigned-executable-memory` or `disable-executable-page-protection`.
  - Only system frameworks are linked and nothing is loaded at run time: no `disable-library-validation`.
  - The hardened runtime does not restrict networking or file access (that is the App Sandbox, which a
    command-line server does not use).

  Checked by `tools/macos-sign.sh --dry-run --model <gguf>`: an ad-hoc hardened-runtime signature with this
  file runs a real Metal workload (`bench -p 128 -n 16`).
- `distribution.xml`: the `productbuild` distribution (title `konyok`, license screen from `LICENSE`,
  arm64, macOS 15+). The package installs `/usr/local/bin/konyok` and the documents in
  `/usr/local/share/konyok` (LICENSE, NOTICE, THIRD_PARTY_NOTICES, QUICKSTART.md, serve.toml,
  bench-vs-llamacpp.sh).
- Payload note: `pkgbuild` stores extended attributes it cannot drop (e.g. `com.apple.provenance`) as
  AppleDouble `._*` entries; the installer folds them back into attributes, no `._` files appear on disk.
