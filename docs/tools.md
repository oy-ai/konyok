# Connect a tool

This uses the config from [the first recipe](cookbook.md#the-config-file). Start the server with it first.

Nearly every tool asks for the same three things:

| what | value |
|---|---|
| base URL | `http://127.0.0.1:8080/v1` |
| model | the `id` from your config, here `qwen3.5-4b` |
| API key | anything, for example `none`, unless you [set a password](cookbook.md#set-a-password) |

**Coding tools need a model that can make tool calls.** That works with Qwen3.5, Qwen3.6, Qwen3.8, Qwen4 and Bonsai, because they
write tool calls the way Qwen3-Coder does. The small Qwen3 from the README can do it too, but it is too small for real work. It does
not work with Gemma 4, which answers with HTTP 501.

Qwen3.5-4B is a 2.7 GB download and good for finding out whether everything is connected. Do not expect much of its code.
For real work take Qwen3.6-35B-A3B (21 GB).

Coding tools also send long prompts. The default context of 4096 tokens is too small for them, so keep the `n_ctx = 32768`
from that config.

The very first request can take half a minute. Later ones are faster.

## OpenCode

Put this into `opencode.json` in your project, or into `~/.config/opencode/opencode.json` for all projects:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "providers": {
    "konyok": {
      "name": "konyok",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "qwen3.5-4b": {
          "name": "Qwen3.5 4B",
          "limit": { "context": 32768, "output": 4096 }
        }
      }
    }
  }
}
```

`opencode models` should now list `konyok/qwen3.5-4b`. Try it with a file that exists in your project:

```sh
opencode run -m konyok/qwen3.5-4b "Read README.md and tell me what this project does."
```

If you set a password, add `"apiKey": "{env:LLM_KEY}"` next to `baseURL`, and put the key into that variable.

## Python

Install the SDK with `pip install openai`. We tried this request with curl, not with the SDK itself.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
answer = client.chat.completions.create(
    model="qwen3.5-4b",
    messages=[{"role": "user", "content": "Say hello."}],
)
print(answer.choices[0].message.content)
```

## Open WebUI

From their docs, not tried by us.

1. Open the admin settings, then **Connections**, and click **+**.
2. Choose **OpenAI-Compatible (Chat Completions)**.
3. Enter the base URL and save. The models should then appear in the model list.

If Open WebUI runs in Docker, the URL is `http://host.docker.internal:8080/v1`. konyok refuses unknown host names, so add
this one to your config:

```toml
[server]
allowed_hosts = ["host.docker.internal"]
```

## Zed

From their docs, not tried by us. In Zed's `settings.json`:

```json
{
  "language_models": {
    "openai_compatible": {
      "konyok": {
        "api_url": "http://127.0.0.1:8080/v1",
        "available_models": [
          { "name": "qwen3.5-4b", "display_name": "Qwen3.5 4B", "max_tokens": 32768 }
        ]
      }
    }
  }
}
```

Zed asks for the API key in its agent settings. Do not put it into this file.

## Continue

From their docs, not tried by us. In `~/.continue/config.yaml`:

```yaml
name: Local
version: 0.0.1
schema: v1
models:
  - name: Qwen3.5 4B
    provider: openai
    model: qwen3.5-4b
    apiBase: http://127.0.0.1:8080/v1
    apiKey: none
    capabilities:
      - tool_use
```

## Cline

From their docs, not tried by us. In the settings choose the API provider **OpenAI Compatible**. Fill in the base URL, the key and
the model from the table above. Under **Model Configuration** set the context window to 32768.

## aider

From their docs, not tried by us.

```sh
export OPENAI_API_BASE=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=none
aider --model openai/qwen3.5-4b
```

## Claude Code

This does not work directly today. Claude Code speaks Anthropic's Messages API, and konyok speaks only OpenAI's. The same goes
for tools that insist on OpenAI's newer Responses API.
