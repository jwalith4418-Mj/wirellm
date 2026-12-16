<div align="center">

# WireLLM

**Zero-config local AI gateway & DevTools inspector.**

Bridge **Ollama, LM Studio, llama.cpp, vLLM & MLX** to **Claude Code, Cursor, Cline, OpenAI SDK & Gemini CLI** — inspect every prompt & tool call in real time, configure local-first cloud fallback, and **1-click replay requests across models**.

[![CI](https://github.com/wendi0608/wirellm/actions/workflows/ci.yml/badge.svg)](https://github.com/wendi0608/wirellm/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/wirellm.svg)](https://pypi.org/project/wirellm/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[简体中文](README_ZH.md) · [Quick Start](#quick-start) · [Client Setup](#client-setup) · [Contributing](CONTRIBUTING.md)

<br />
<br />

<img src="https://raw.githubusercontent.com/wendi0608/wirellm/main/docs/assets/dashboard-inspector.png" alt="WireLLM DevTools Traffic Inspector" width="920" />

</div>

---

## Why WireLLM?

Running coding agents (`Claude Code`, `Cursor`, `Cline`, `Gemini CLI`) against local inference engines usually means juggling incompatible API schemas, blind debugging when tool calls fail, and manual failover when your local GPU is busy.

**WireLLM** solves this in a single lightweight command (`uvx wirellm`):

- **Zero-Config Local Discovery** — Automatically scans Ollama (`11434`), LM Studio (`1234`), llama.cpp (`8080`), vLLM (`8000`), MLX (`8081`), SGLang (`30000`), TabbyAPI (`5000`), and LocalAI (`8080`). LocalAI and llama.cpp share a default port and may both list the same server; configure distinct backend URLs when running both.
- **Full Multi-Protocol Bridge** — Translates **Anthropic Messages API** (including `tools`, `tool_use`/`tool_result`, `thinking` blocks, and stateful SSE streaming) and **Gemini REST API** (`:generateContent` & `:streamGenerateContent`) to any OpenAI-compatible backend.
- **Local-First + Cloud Fallback** — Map aliases like `claude-sonnet-4-20250514` or `gpt-4o` to a local model with automatic sync & streaming failover to OpenRouter / OpenAI / Anthropic when the local server is offline or returns `5xx`.
- **Built-in DevTools Traffic Inspector** — Filter by protocol, errors, or tool calls; inspect structured conversations, reasoning blocks, TTFT, and `tok/s`; export captured traces as **JSONL**, **Markdown**, or `cURL`.
- **1-Click Cross-Model Replay & Diff** — Replay any real agent request onto another local or cloud model and compare outputs, latency, and throughput side-by-side.
- **Secure by Default** — Binds to `127.0.0.1` by default, masks upstream API keys in management APIs, and supports optional `WIRELLM_API_KEY` protection across all gateway & DevTools endpoints.

---

## Quick Start

Run instantly with [`uv`](https://docs.astral.sh/uv/) (no virtualenv setup required):

```bash
uvx wirellm --open
```

Or install globally via `pipx` / `pip`:

```bash
pipx install wirellm
wirellm serve --open
```

Check discovered local engines and print ready-to-copy environment variables:

```bash
wirellm scan
wirellm doctor
```

---

## Client Setup

Once `wirellm` is running on `http://127.0.0.1:8787`:

<details open>
<summary><b>Claude Code (Anthropic Messages API + Tool Calling)</b></summary>

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
export ANTHROPIC_AUTH_TOKEN=wirellm
claude
```

Tip: In the **Routes & Fallback** tab, map `claude-sonnet-4-20250514` → `ollama/qwen2.5-coder:14b` (and optionally set a cloud fallback).
</details>

<details>
<summary><b>Cursor / Cline / Continue (OpenAI Compatible)</b></summary>

- **Base URL**: `http://127.0.0.1:8787/v1`
- **API Key**: `wirellm` (or your `WIRELLM_API_KEY`)
- **Model**: `ollama/qwen2.5-coder:14b` or any custom route alias
</details>

<details>
<summary><b>OpenAI Python SDK</b></summary>

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8787/v1", api_key="wirellm")
resp = client.chat.completions.create(
    model="ollama/qwen2.5:7b",
    messages=[{"role": "user", "content": "Explain Python's asyncio event loop."}],
)
print(resp.choices[0].message.content)
```
</details>

<details>
<summary><b>Gemini CLI / REST API</b></summary>

```bash
export GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8787

curl -X POST "http://127.0.0.1:8787/v1beta/models/ollama/qwen2.5:7b:generateContent" \
  -H "Content-Type: application/json" \
  -d '{"contents":[{"role":"user","parts":[{"text":"Hello from Gemini protocol!"}]}]}'
```
</details>

---

## Configuration

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `WIRELLM_HOST` | `127.0.0.1` | Bind host (`--host`) |
| `WIRELLM_PORT` | `8787` | Bind port (`--port`) |
| `WIRELLM_DB_PATH` | `~/.wirellm/wirellm.db` | SQLite database file (`--db`) |
| `WIRELLM_API_KEY` | *(empty)* | Optional API key protecting `/v1/*`, `/v1beta/*`, and `/api/*` |
| `WIRELLM_BACKEND_HOST` | `127.0.0.1` | Host used for auto-discovering local engines |
| `WIRELLM_REQUEST_TIMEOUT` | `120.0` | Upstream request timeout in seconds |

---

## Development

```bash
git clone https://github.com/wendi0608/wirellm.git
cd wirellm
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv run mypy src
```

## License

MIT © WireLLM Maintainers. See [LICENSE](LICENSE) for details.
