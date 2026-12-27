# konyok trademark policy

The code of konyok is open source under the Apache License 2.0 (see [LICENSE](LICENSE)). The license
covers the code. It does not grant rights to the **konyok** name or logo (Apache-2.0 section 6). This page
says how you may use them. It follows the spirit of the policies of Rust, Python and other open-source
projects: use the name freely to talk about the project, but do not make people think your product *is*
konyok when it is not.

The name and logo are held by the maintainer on behalf of the oy-ai project (https://github.com/oy-ai/konyok).

## Fine without asking

- Saying that your product uses, runs on, or is compatible with konyok: "powered by konyok",
  "based on konyok", "built with konyok", "konyok-compatible".
- The "Powered by konyok" badge [below](#badge).
- Writing about konyok: articles, talks, tutorials, benchmarks, videos, books.
- Packaging **unmodified** konyok, or konyok with only the changes needed to build and install it on
  your platform (Linux distributions, Homebrew, Nix, containers), under the konyok name.
- Community groups, meetups and chats that make clear they are not the official project.

## Please rename

- **Forks and modified versions.** If you distribute a version with changes beyond packaging, give it a
  different name, and do not use the konyok logo for it. You are welcome to say "based on konyok" or
  "a fork of konyok".
- Products and services whose name contains "konyok" or something confusingly similar to it.
- Domain names, package names and accounts that could be taken for official ones.

## Not allowed

- Suggesting that the oy-ai project endorses, certifies or supports your product when it does not.
- Changing the logo, or using it in a way that is misleading or disparaging.

## Badge

If you ship something built on konyok, we would be glad to see it among your credits:

```markdown
[![Powered by konyok](https://img.shields.io/badge/powered%20by-konyok-2f6f4f)](https://github.com/oy-ai/konyok)
```

konyok also names itself in `konyok --version`, in the startup banner and in the HTTP `Server` header. Please leave that in
place in builds you distribute.

## Questions

When you are not sure, open an issue or ask at https://github.com/oy-ai/konyok. We usually say yes.

This policy does not limit what the Apache License 2.0 lets you do with the code. It may be updated;
the current version is in the main repository.
