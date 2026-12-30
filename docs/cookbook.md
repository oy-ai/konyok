# Recipes

Short answers to the first questions people have. All of them assume that you have done [Try it](../README.md#try-it) once.

- [The config file](#the-config-file)
- [Connect a tool](tools.md): OpenCode, Open WebUI, Zed, Continue, Cline, aider, Python
- [Set a password](#set-a-password)
- [Use it from other devices at home](#use-it-from-other-devices-at-home)
- [Set limits](#set-limits)
- [Run several models](#run-several-models)
- [Start it when you log in](#start-it-when-you-log-in)
- [Exact answers, and drafts on or off](#exact-answers-and-drafts-on-or-off)
- [When it does not work](#when-it-does-not-work)

## The config file

Most recipes add a few lines to one file. This is where we start. It is called `serve.toml` here.

```toml
[[model]]
id = "qwen3.5-4b"
path = "hf:unsloth/Qwen3.5-4B-GGUF:Q4_K_M"
device = "metal:0"
[model.options]
n_ctx = 32768
```

Download the model once, check the file, then start the server:

```sh
konyok pull hf:unsloth/Qwen3.5-4B-GGUF:Q4_K_M
konyok config check --config serve.toml
konyok serve --config serve.toml
```

The server now listens on `http://127.0.0.1:8080`. Only programs on this Mac can reach it. It reads its config when it starts, so
restart it after every change. Stop it with Ctrl-C.

A section like `[server]` may appear only once in the file. If a recipe shows one that you already have, add the new lines to
yours.

Write full paths in the config. A `~` does not work there.

## Set a password

After this, only programs that know a key can use the server. Make a random key in a file that only you can read:

```sh
mkdir -p ~/.config/konyok
(umask 077; openssl rand -hex 32 > ~/.config/konyok/api-key)
```

This adds the key file to `serve.toml`. Run it in the folder of that file:

```sh
cat >> serve.toml <<EOF

[[listener]]
bind = "127.0.0.1:8080"
bearer_file = "$HOME/.config/konyok/api-key"
EOF
```

Restart the server and try it without the key and with it:

```sh
curl -i http://127.0.0.1:8080/v1/models
curl -i http://127.0.0.1:8080/v1/models -H "Authorization: Bearer $(cat ~/.config/konyok/api-key)"
```

The first one gets `401`, the second one `200`. In a tool, paste the content of the file as the API key.

You can give every person a key of their own, one per line. To take a key away, delete its line and restart. `/health` answers
without a key, so that you can check whether the server is alive.

Once the config has a `[[listener]]`, leave out the `--bind` option: the server refuses to start with both.

## Use it from other devices at home

This lets your laptop or phone use the model on your Mac. First make a key as in [Set a password](#set-a-password). If you
added its `[[listener]]` to `serve.toml`, delete it again, because these two replace it:

```sh
cat >> serve.toml <<EOF

[[listener]]
bind = "127.0.0.1:8080"

[[listener]]
bind = "0.0.0.0:8081"
bearer_file = "$HOME/.config/konyok/api-key"
EOF
```

Programs on the Mac keep using port 8080 without a key. Other devices use port 8081 and need one. Without a key file the server
refuses to start.

Now find the address of the Mac:

```sh
ipconfig getifaddr en0
```

If that prints nothing, try `en1`, or look under System Settings, Network. On the other
device, with that address and the key filled in:

```sh
curl http://ADDRESS:8081/v1/models -H "Authorization: Bearer YOUR_KEY"
```

You should see your model. If the macOS firewall is on, it may ask whether `konyok` may accept incoming connections. Allow it.
A sleeping Mac does not answer.

**Do not open this port in your router.** At home the key travels unencrypted, and on the internet others could read it. To reach
your Mac from outside, put both devices into a VPN such as [Tailscale](https://tailscale.com) or
[WireGuard](https://www.wireguard.com) and use the Mac's address in that VPN. If you know your way around certificates, the
listener can also do TLS. [`examples/serve.toml`](../examples/serve.toml) shows how.

## Set limits

All of these are optional. The numbers in the tables are the defaults.

### Memory

konyok always leaves some memory for macOS and your other programs, 10 % of it or 8 GB, whichever is more. To leave
more, say so at the start:

```sh
konyok serve --config serve.toml --mem-reserve 24G
```

Or set the most that all models together may take on the GPU, in MiB. This line goes to the very top of the file:

```toml
budgets_mib = { "metal:0" = 32768 }
```

If a model does not fit, konyok first unloads one that nobody is using. If that is not enough, the request gets
HTTP 503, and the message says what was missing.

To see what is loaded and how much it takes, open `http://127.0.0.1:8080/status`.

### Context and requests at once

These belong to one model, because each request that runs at the same time takes memory for a full context.

| what | default | setting |
|---|---|---|
| context, prompt and answer together | 4096 tokens | `n_ctx` in `[model.options]` |
| requests at once, most models | 2 | `n_slots` in `[server.scheduler]` |
| requests at once, Qwen4, Qwen3.8-Flash-Next, DeepSeek-V4.1 and Hy4 on Metal | 1 to 8, by free memory | `slots` in `[model.options.extra]` |

For most models:

```toml
[server.scheduler]
n_slots = 4
```

For Qwen4, below its `[[model]]`:

```toml
[model.options]
n_ctx = 32768
[model.options.extra]
slots = 4
```

A prompt that is longer than the context gets HTTP 400 with both numbers in the message.

Set the context with `n_ctx` in `[model.options]`, as above. `n_ctx` in `[server.scheduler]` sets it for every model that has none of its own.

### Long chats with Qwen4

With Qwen4, each turn of a chat reads up to 4,095 old tokens again before the new ones. With this setting a chat goes on from
the end of the last answer. Your tool has to send that answer back unchanged, with the thinking in `reasoning_content`. It goes
below its `[[model]]`:

```toml
[model.options.extra]
prompt_cache_exact = false
```

`cached_tokens` in the answer shows whether it works. Answers can then differ slightly from those without the cache.

### Keep long chats after a restart

New in 0.1.1 and off by default. It works with Qwen4, Qwen3.8-Flash-Next, DeepSeek-V4.1 and Hy4 on a Mac. konyok writes a long
chat to disk before it leaves the memory, for example when the server stops. After a restart the next turn goes on from there instead
of reading the whole chat again:

```toml
[model.options.extra]
prompt_cache_disk = true
prompt_cache_dir = "/full/path/to/a/folder"  # ~ does not work here
prompt_cache_disk_min_tokens = 32768         # default 131072, shorter chats are not kept
```

The files hold your chats in a form that can be read back, so treat the folder like the chats themselves. It takes at most half of the
free disk space beyond 20 GB; `prompt_cache_disk_mib` sets a lower limit. With Qwen4 a chat takes about 31 kB per token and 69 MB more.

### Answers and the queue

```toml
[server]
default_max_tokens = 2048

[server.scheduler]
max_queue = 16

[server.limits]
max_output_tokens = 8192
max_requests = 32
```

| setting | what it does | default |
|---|---|---|
| `default_max_tokens` | longest answer if the request does not say | until the context is full |
| `max_output_tokens` | longest answer, whatever the request says | until the context is full |
| `max_queue` | requests that may wait for one model | 64 |
| `max_requests` | requests the whole server takes, waiting ones included | 256 |

A request too many gets HTTP 503 and can try again a little later. The limits count for the whole server, not per person.

### Unload an idle model

```toml
[[model]]
id = "qwen3.5-4b"
path = "hf:unsloth/Qwen3.5-4B-GGUF:Q4_K_M"
device = "metal:0"
ttl_s = 600
```

After 10 minutes without a request the model leaves memory. The next request loads it again and takes longer. By default a model
stays until another one needs the room. The list `loaded` at `http://127.0.0.1:8080/health` shows which ones are in memory.

## Run several models

Give every model its own `[[model]]` block:

```toml
[[model]]
id = "qwen3.5-4b"
path = "hf:unsloth/Qwen3.5-4B-GGUF:Q4_K_M"
device = "metal:0"

[[model]]
id = "small"
path = "hf:Qwen/Qwen3-0.6B-GGUF:Q8_0"
device = "metal:0"
```

Each request picks one with its `model` field. `curl http://127.0.0.1:8080/v1/models` lists the names.

By default only one model is in memory at a time, and asking for the other one swaps them. If your Mac has room for all of them,
add this line to the very top of the file:

```toml
coreside_default = true
```

A model loads on its first request. With `preload = true` in its block it loads when the server starts.

## Start it when you log in

macOS starts programs through launchd, which wants a small file per program. Put your config into
`~/.config/konyok/serve.toml`, then let this write the file with your own paths in it:

```sh
cat > ~/Library/LaunchAgents/local.konyok.plist <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>local.konyok</string>
  <key>ProgramArguments</key>
  <array>
    <string>$(which konyok)</string>
    <string>serve</string>
    <string>--config</string>
    <string>$HOME/.config/konyok/serve.toml</string>
  </array>
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>StandardErrorPath</key>
  <string>$HOME/Library/Logs/konyok.log</string>
</dict>
</plist>
EOF
```

Start the server once by hand with the same config first. With a mistake in the config, launchd would try again and again. Then:

```sh
plutil -lint ~/Library/LaunchAgents/local.konyok.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/local.konyok.plist
curl http://127.0.0.1:8080/health
tail -f ~/Library/Logs/konyok.log
```

To restart it after a change in the config, and to remove it:

```sh
launchctl kickstart -k gui/$(id -u)/local.konyok
launchctl bootout gui/$(id -u)/local.konyok
```

## Exact answers, and drafts on or off

With many requests at once, konyok [rounds a little](benchmarks.md#accuracy) to be faster. The text of an answer can then
depend on what else is running. This only happens on an M5, and not with the default number of slots. To rule it out for the
whole server:

```toml
[engine]
numerics = "exact"
```

On the CPU, and for models on the general executor, add this too. A request that runs alone there
[drafts from repeated text](limits.md#speed-memory-and-accuracy), and that can change its answer:

```toml
[engine.spec]
mode = "off"
```

This turns off all drafts of the server, MTP included.

For a single request, `"fast": false` does the same as `numerics = "exact"`.

Drafts (MTP) are something else. The model guesses the next tokens and then checks them, which makes answers faster. They are on
by default on Metal when the model has them, as Qwen4 does. This turns them off for one model, below its `[[model]]`:

```toml
[model.options.extra]
mtp = false
```

In exact mode MTP drafts are off. Write `mtp = true` there if you want them anyway.

To see which settings the server uses, run `konyok config show --config serve.toml | grep numerics`.

## When it does not work

Look at the terminal or the log first. The last line with `ERROR` usually names the problem.

| you see | what it means | what to do |
|---|---|---|
| `Address already in use` | another program has the port, maybe a second konyok | `lsof -nP -iTCP:8080 -sTCP:LISTEN` shows which one. Stop it or use another port |
| `not a loopback address and clients are not authenticated` | you opened a port to the network without a key | [Set a password](#set-a-password) |
| `is not in the cache` | the model is not downloaded | run the `pull` command from the message |
| `unknown field` | a typo, or a setting in the wrong section | the message lists the names that section knows |
| `401` | the key is missing or wrong | send `Authorization: Bearer KEY`. A header `x-api-key` does not work |
| `403` with `Host header` | a program reaches the server under a name it does not know | add the name to `allowed_hosts`, as for [Open WebUI](tools.md#open-webui) |
| `404` with `model` | no model has that name | use an `id` from `/v1/models` |
| `400` with `context size` | the prompt is too long | raise `n_ctx` in `[model.options]` |
| `501` with `tool-call format` | this model cannot make tool calls | [take another one](tools.md) |
| `501` or `500` when the model loads | konyok cannot read this model or file | see [which files work](models.md#which-files-work) |
| `503` with `memory` | the model does not fit | close programs, lower `n_ctx` or take a smaller model |
| `503` with `busy` | too many requests | try again, or raise [the limits](#answers-and-the-queue) |
| an empty answer that ends with `length` | the model used up all its tokens for thinking | raise `max_tokens` or leave it out. Qwen4 can think for 1,500 tokens before it writes a haiku |

Still stuck? [Open an issue](https://github.com/oy-ai/konyok/issues) with the last lines of the log and your config, without
the key.
