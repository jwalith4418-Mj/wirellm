# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Discover SGLang, TabbyAPI, and LocalAI through their OpenAI-compatible model lists (#4).

## [0.1.1] - 2026-12-15

### Added
- `GET /api/logs/export?format=jsonl|markdown` endpoint supporting protocol, search, tool-call, and error filters (#2).
- One-click **Export JSONL** and **Export Markdown** buttons in the Traffic Inspector toolbar (#2).
- High-resolution DevTools dashboard screenshots in README.

## [0.1.0] - 2026-12-14

### Added
- Zero-config auto-discovery for Ollama, LM Studio, llama.cpp, vLLM, and MLX local inference servers.
- Bidirectional protocol translation for OpenAI Chat Completions, Anthropic Messages API (including Tool Calling, `thinking` blocks, and stateful SSE streaming), and Gemini REST API (`:generateContent` and `:streamGenerateContent`).
- Local-first routing with automatic sync & streaming failover to fallback backends on network errors or `5xx` responses.
- Offline-first DevTools web dashboard with structured conversation/tool-call inspection, cURL export, and 1-click cross-model Replay & Diff.
- CLI entrypoint (`wirellm serve`, `wirellm scan`, `wirellm doctor`) with `uvx wirellm` support.
- Security hardening: default loopback bind (`127.0.0.1`), API key sanitization in management responses, optional `WIRELLM_API_KEY` auth across gateway & management APIs, and XSS-safe dashboard rendering.
