"""WireLLM 命令行入口（serve / scan / doctor）。"""

from __future__ import annotations

import argparse
import asyncio
import sys
import webbrowser

import uvicorn

from wirellm import __version__
from wirellm.app import create_app
from wirellm.config import Settings
from wirellm.discovery import scan_all_backends
from wirellm.storage import Storage


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="wirellm",
        description="WireLLM — Zero-config local AI gateway & DevTools inspector.",
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"wirellm {__version__}"
    )
    sub = parser.add_subparsers(dest="command")

    # serve（默认命令）
    p_serve = sub.add_parser("serve", help="Start the WireLLM gateway and DevTools UI")
    _add_serve_args(p_serve)

    # 顶层快捷参数（直接执行 `wirellm` 等价于 `wirellm serve`）
    _add_serve_args(parser)

    # scan
    p_scan = sub.add_parser("scan", help="Probe local inference engines and list models")
    p_scan.add_argument("--db", default=None, help="SQLite database path")
    p_scan.add_argument("--backend-host", default=None, help="Local engine host (default: 127.0.0.1)")

    # doctor
    p_doc = sub.add_parser("doctor", help="Inspect setup and print client env snippets")
    p_doc.add_argument("--port", type=int, default=None, help="Gateway port (default: 8787)")
    p_doc.add_argument("--db", default=None, help="SQLite database path")

    return parser


def _add_serve_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default=None, help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Bind port (default: 8787)")
    parser.add_argument("--db", default=None, help="SQLite database path")
    parser.add_argument("--api-key", default=None, help="Optional API key for gateway & UI")
    parser.add_argument("--backend-host", default=None, help="Default local engine host")
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        default=False,
        help="Automatically open the DevTools dashboard in default browser",
    )


def _settings_from_args(args: argparse.Namespace) -> Settings:
    cfg = Settings.from_env()
    if getattr(args, "host", None):
        cfg.host = args.host
    if getattr(args, "port", None):
        cfg.port = args.port
    if getattr(args, "db", None):
        cfg.db_path = args.db
    if getattr(args, "api_key", None) is not None:
        cfg.api_key = args.api_key.strip()
    if getattr(args, "backend_host", None):
        cfg.backend_host = args.backend_host
    return cfg


def _cmd_scan(cfg: Settings) -> int:
    storage = Storage(cfg.db_path)
    storage.seed_default_backends(cfg.default_engines())
    cache: dict[str, dict] = {}
    try:
        results = asyncio.run(scan_all_backends(storage, cache, timeout=cfg.probe_timeout))
    finally:
        storage.close()

    print(f"\nWireLLM v{__version__} — Local Engine Scan\n")
    print(f"{'ENGINE':<14} {'STATUS':<10} {'LATENCY':<10} {'MODELS'}")
    print("-" * 72)
    online_count = 0
    for item in results:
        status = "ONLINE" if item["online"] else "OFFLINE"
        if item["online"]:
            online_count += 1
        lat = f"{item['latency_ms']}ms" if item["online"] else "-"
        models = ", ".join(item["models"][:5]) if item["models"] else (item["error"] or "-")
        if len(item["models"]) > 5:
            models += f" (+{len(item['models']) - 5} more)"
        print(f"{item['name']:<14} {status:<10} {lat:<10} {models}")
    print(f"\nOnline engines: {online_count}/{len(results)}\n")
    return 0


def _cmd_doctor(cfg: Settings) -> int:
    _cmd_scan(cfg)
    base = f"http://127.0.0.1:{cfg.port}"
    print("Quick Client Setup:")
    print(f"  Dashboard : {base}")
    print(f"  OpenAI SDK: OPENAI_BASE_URL={base}/v1 OPENAI_API_KEY=wirellm")
    print(f"  ClaudeCode: ANTHROPIC_BASE_URL={base} ANTHROPIC_AUTH_TOKEN=wirellm")
    print(f"  Gemini CLI: GOOGLE_GEMINI_BASE_URL={base}")
    print()
    return 0


def _cmd_serve(cfg: Settings, open_browser: bool) -> int:
    display_host = "127.0.0.1" if cfg.host in ("0.0.0.0", "::") else cfg.host
    url = f"http://{display_host}:{cfg.port}"
    print(f"\n  WireLLM v{__version__} — Local AI Gateway & DevTools")
    print(f"  Dashboard : {url}")
    print(f"  OpenAI    : {url}/v1")
    print(f"  Anthropic : {url}/v1/messages")
    print(f"  Gemini    : {url}/v1beta/models/<model>:generateContent")
    if cfg.api_key:
        print("  Auth      : API Key enabled (protects /v1/*, /v1beta/*, /api/*)")
    print()
    if open_browser:
        webbrowser.open(url)
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口函数。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    cfg = _settings_from_args(args)
    cmd = args.command or "serve"

    if cmd == "scan":
        return _cmd_scan(cfg)
    if cmd == "doctor":
        return _cmd_doctor(cfg)
    return _cmd_serve(cfg, open_browser=bool(getattr(args, "open_browser", False)))


if __name__ == "__main__":
    sys.exit(main())
