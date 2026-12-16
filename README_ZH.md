<div align="center">

# WireLLM

**零配置本地 AI 全协议网关与 DevTools 抓包调试台**

一键自动发现 **Ollama、LM Studio、llama.cpp、vLLM、MLX**，将 **Claude Code、Cursor、Cline、OpenAI SDK、Gemini CLI** 无缝接入本地模型；实时可视化抓包每次 Prompt 与 Tool Call，支持本地优先 + 云端自动兜底，以及**一键跨模型回放对比**。

[English](README.md) · [快速开始](#快速开始) · [客户端接入](#客户端接入) · [参与贡献](CONTRIBUTING.md)

<br />
<br />

<img src="https://raw.githubusercontent.com/wendi0608/wirellm/main/docs/assets/dashboard-inspector.png" alt="WireLLM DevTools 抓包调试台" width="920" />

</div>

---

## 核心特性

- **零配置引擎发现**：启动自动扫描本机 Ollama (`11434`)、LM Studio (`1234`)、llama.cpp (`8080`)、vLLM (`8000`)、MLX (`8081`)、SGLang (`30000`)、TabbyAPI (`5000`) 与 LocalAI (`8080`)（注：LocalAI 与 llama.cpp 默认共享 `8080` 端口，同时运行时请配置不同端口）。
- **全协议双向转换**：完整支持 **OpenAI Chat Completions**、**Anthropic Messages API**（含 `tools`、`tool_use` / `tool_result`、`thinking` 思考块与流式 SSE 状态机）以及 **Gemini REST**（`:generateContent` 与 `:streamGenerateContent`）。
- **本地优先 + 云端自动兜底**：把 `claude-sonnet-4-20250514` 或 `gpt-4o` 路由到本地模型，当本地离线、超时或返回 `5xx` 时，同步与流式请求均可无缝切换至云端节点（如 OpenRouter / OpenAI）。
- **DevTools 实时抓包面板**：按协议、工具调用、报错状态和关键词快速检索，结构化展示对话、思考过程与 Tool Call，支持一键导出 **JSONL**、**Markdown** 与 `cURL`。
- **一键跨模型回放对比（1-Click Replay）**：将历史抓包中的真实 Agent 请求一键重放到任意其他本地/云端模型，并排对比输出效果、延迟差值与 `tok/s`。
- **默认安全**：默认仅监听 `127.0.0.1`，管理接口自动脱敏隐藏上游 `api_key`，配置 `WIRELLM_API_KEY` 后统一保护网关与面板接口。

---

## 快速开始

使用 [`uv`](https://docs.astral.sh/uv/) 一条命令零配置启动：

```bash
uvx wirellm --open
```

或通过 `pipx` / `pip` 安装：

```bash
pipx install wirellm
wirellm serve --open
```

终端快速扫描本机引擎与打印客户端接入命令：

```bash
wirellm scan
wirellm doctor
```

---

## 客户端接入

默认监听 `http://127.0.0.1:8787`：

- **Claude Code**：
  ```bash
  export ANTHROPIC_BASE_URL=http://127.0.0.1:8787
  export ANTHROPIC_AUTH_TOKEN=wirellm
  claude
  ```
- **Cursor / Cline / Continue**：将 OpenAI Base URL 设为 `http://127.0.0.1:8787/v1`，API Key 填 `wirellm`。
- **Gemini CLI / REST**：将 `GOOGLE_GEMINI_BASE_URL` 设为 `http://127.0.0.1:8787`。

---

## 本地开发与测试

```bash
git clone https://github.com/wendi0608/wirellm.git
cd wirellm
uv sync --extra dev
uv run pytest
uv run ruff check src tests
uv run mypy src
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
