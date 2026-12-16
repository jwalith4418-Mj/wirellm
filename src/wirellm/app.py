"""WireLLM FastAPI 应用工厂：多协议网关、抓包管理接口与一键跨模型回放对比。"""

from __future__ import annotations

import json
import shlex
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from wirellm import __version__
from wirellm.config import Settings
from wirellm.discovery import probe_backend, scan_all_backends
from wirellm.router import (
    post_with_fallback,
    resolve_target,
    safe_parse_json,
    stream_with_fallback,
)
from wirellm.storage import Storage, sanitize_backend
from wirellm.translators import (
    AnthropicStreamTranslator,
    anthropic_error_response,
    anthropic_to_openai_request,
    gemini_error_response,
    gemini_to_openai_request,
    openai_sse_line_to_gemini_chunk,
    openai_to_anthropic_response,
    openai_to_gemini_response,
)

STATIC_DIR = Path(__file__).parent / "static"


class BackendIn(BaseModel):
    """新增/更新后端节点请求体。"""

    name: str = Field(..., min_length=1, max_length=64)
    base_url: str = Field(..., min_length=4, max_length=512)
    engine_type: str = Field(default="openai_compatible")
    api_key: str = Field(default="")
    clear_api_key: bool = Field(default=False)


class RouteIn(BaseModel):
    """新增/更新路由与兜底规则请求体。"""

    alias: str = Field(..., min_length=1, max_length=128)
    target_backend: str = Field(..., min_length=1, max_length=64)
    target_model: str = Field(..., min_length=1, max_length=256)
    fallback_backend: str = Field(default="", max_length=64)
    fallback_model: str = Field(default="", max_length=256)


class ReplayIn(BaseModel):
    """跨模型一键回放对比请求体。"""

    log_id: int = Field(..., ge=1)
    target_model: str = Field(..., min_length=1, max_length=256)


def _extract_readable_output(protocol: str, payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """从不同协议的响应载荷中提取可读文本与工具调用列表，便于回放对比展示。"""
    tools: list[dict[str, Any]] = []
    if protocol == "openai":
        if "streamed_content" in payload:
            return str(payload.get("streamed_content", "")), payload.get("tool_calls", [])
        msg = ((payload.get("choices") or [{}])[0]).get("message") or {}
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            tools.append({"name": fn.get("name", ""), "arguments": fn.get("arguments", "")})
        return str(msg.get("content") or ""), tools

    if protocol == "anthropic":
        texts: list[str] = []
        for block in payload.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text":
                texts.append(str(block.get("text", "")))
            elif block.get("type") == "tool_use":
                tools.append({"name": block.get("name", ""), "input": block.get("input", {})})
        return "\n".join(texts), tools

    if protocol == "gemini":
        if "streamed_content" in payload:
            return str(payload.get("streamed_content", "")), []
        parts = (((payload.get("candidates") or [{}])[0]).get("content") or {}).get("parts") or []
        texts = []
        for p in parts:
            if isinstance(p, dict):
                if p.get("text"):
                    texts.append(str(p["text"]))
                elif p.get("functionCall"):
                    fc = p["functionCall"]
                    tools.append({"name": fc.get("name", ""), "args": fc.get("args", {})})
        return "\n".join(texts), tools

    return "", tools


def _format_logs_as_jsonl(logs: list[dict[str, Any]]) -> str:
    """将抓包日志序列化为 JSONL（每行一条完整记录，便于评测或微调导入）。"""
    lines: list[str] = []
    for log in logs:
        entry = dict(log)
        for field in ("request_json", "response_json"):
            raw = entry.get(field, "{}")
            try:
                entry[field[:-5]] = json.loads(raw)
            except Exception:
                entry[field[:-5]] = raw
            entry.pop(field, None)
        lines.append(json.dumps(entry, ensure_ascii=False))
    return "\n".join(lines) + ("\n" if lines else "")


def _format_logs_as_markdown(logs: list[dict[str, Any]]) -> str:
    """将抓包日志格式化为易于阅读和提交 Issue 的 Markdown 报告。"""
    chunks = [f"# WireLLM Traffic Export ({len(logs)} requests)\n"]
    for log in logs:
        flags: list[str] = []
        if log.get("stream"):
            flags.append("SSE")
        if log.get("has_tool_calls"):
            flags.append("TOOLS")
        if log.get("fallback_used"):
            flags.append("FALLBACK")
        if log.get("replayed_from_id"):
            flags.append(f"REPLAY #{log['replayed_from_id']}")
        flag_str = f" · {' / '.join(flags)}" if flags else ""
        chunks.append(
            f"## Request #{log['id']} — `{log['protocol'].upper()}` "
            f"`{log['requested_model']}` → `{log['resolved_backend']}/{log['resolved_model']}`\n\n"
            f"- **Status**: `{log['status_code']}`{flag_str}\n"
            f"- **Timing**: TTFT `{log['ttft_ms']} ms` · Latency `{log['latency_ms']} ms` · Speed `{log['tokens_per_sec']} tok/s`\n"
            f"- **Tokens**: prompt `{log['prompt_tokens']}` · completion `{log['completion_tokens']}`\n\n"
            f"### Request\n```json\n{log['request_json']}\n```\n\n"
            f"### Response\n```json\n{log['response_json']}\n```\n"
        )
    return "\n---\n\n".join(chunks)


def _load_dashboard_html() -> str:
    """加载内置离线 DevTools 面板页面。"""
    html_path = STATIC_DIR / "dashboard.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<html><body><h1>WireLLM</h1><p>Dashboard asset missing.</p></body></html>"


def create_app(settings: Settings | None = None) -> FastAPI:
    """创建并配置 WireLLM FastAPI 应用实例。"""
    cfg = settings or Settings.from_env()
    storage = Storage(cfg.db_path)
    discovery_cache: dict[str, dict[str, Any]] = {}
    dashboard_html = _load_dashboard_html()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        storage.seed_default_backends(cfg.default_engines())
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(cfg.request_timeout, connect=10.0),
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        )
        application.state.http_client = client
        application.state.storage = storage
        application.state.discovery_cache = discovery_cache
        application.state.settings = cfg
        try:
            if cfg.auto_discover:
                await scan_all_backends(
                    storage,
                    discovery_cache,
                    client=client,
                    timeout=cfg.probe_timeout,
                )
            yield
        finally:
            await client.aclose()
            storage.close()

    app = FastAPI(title="WireLLM", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def get_client() -> httpx.AsyncClient:
        return app.state.http_client

    def check_auth(request: Request) -> None:
        if not cfg.api_key:
            return
        auth = request.headers.get("authorization", "")
        bearer = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        candidates = (
            bearer,
            request.headers.get("x-api-key", "").strip(),
            request.headers.get("x-goog-api-key", "").strip(),
            request.query_params.get("key", "").strip(),
        )
        if cfg.api_key not in candidates:
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    # ------------------------------------------------------------------
    # Dashboard & Health
    # ------------------------------------------------------------------

    @app.get("/", response_class=HTMLResponse)
    async def ui_home() -> HTMLResponse:
        return HTMLResponse(dashboard_html)

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "auth_required": bool(cfg.api_key),
        }

    # ------------------------------------------------------------------
    # Management & DevTools APIs
    # ------------------------------------------------------------------

    @app.get("/api/overview")
    async def api_overview(request: Request) -> dict[str, Any]:
        check_auth(request)
        backends = [
            discovery_cache.get(b["name"]) or {**sanitize_backend(b), "online": False, "latency_ms": 0.0, "models": [], "error": ""}
            for b in storage.list_backends()
        ]
        return {
            "version": __version__,
            "auth_required": bool(cfg.api_key),
            "stats": storage.get_stats(),
            "backends": backends,
            "routes": storage.list_routes(),
        }

    @app.post("/api/discover")
    async def api_discover(request: Request) -> dict[str, Any]:
        check_auth(request)
        scanned = await scan_all_backends(
            storage,
            discovery_cache,
            client=get_client(),
            timeout=cfg.probe_timeout,
        )
        return {"backends": scanned}

    @app.post("/api/backends")
    async def api_add_backend(body: BackendIn, request: Request) -> dict[str, Any]:
        check_auth(request)
        saved = storage.upsert_backend(
            name=body.name.strip(),
            base_url=body.base_url.strip(),
            engine_type=body.engine_type.strip() or "openai_compatible",
            api_key=body.api_key.strip(),
            enabled=True,
            is_custom=True,
            clear_api_key=body.clear_api_key,
        )
        probed = await probe_backend(saved, client=get_client(), timeout=cfg.probe_timeout)
        discovery_cache[probed["name"]] = probed
        return {"probe": probed}

    @app.delete("/api/backends/{name}")
    async def api_del_backend(name: str, request: Request) -> dict[str, Any]:
        check_auth(request)
        deleted = storage.delete_backend(name)
        discovery_cache.pop(name, None)
        return {"deleted": name, "found": deleted}

    @app.post("/api/routes")
    async def api_add_route(body: RouteIn, request: Request) -> dict[str, Any]:
        check_auth(request)
        route = storage.upsert_route(
            alias=body.alias.strip(),
            target_backend=body.target_backend.strip(),
            target_model=body.target_model.strip(),
            fallback_backend=body.fallback_backend.strip(),
            fallback_model=body.fallback_model.strip(),
        )
        return {"route": route}

    @app.delete("/api/routes/{alias:path}")
    async def api_del_route(alias: str, request: Request) -> dict[str, Any]:
        check_auth(request)
        deleted = storage.delete_route(alias)
        return {"deleted": alias, "found": deleted}

    @app.get("/api/logs")
    async def api_logs(
        request: Request,
        limit: int = 50,
        protocol: str | None = None,
        search: str | None = None,
        only_errors: bool = False,
        only_tools: bool = False,
    ) -> dict[str, Any]:
        check_auth(request)
        return {
            "logs": storage.list_logs(
                limit=limit,
                protocol=protocol or None,
                search=search or None,
                only_errors=only_errors,
                only_tools=only_tools,
            )
        }

    @app.get("/api/logs/export")
    async def api_export_logs(
        request: Request,
        format: str = "jsonl",
        limit: int = 200,
        protocol: str | None = None,
        search: str | None = None,
        only_errors: bool = False,
        only_tools: bool = False,
    ) -> PlainTextResponse:
        check_auth(request)
        fmt = format.lower().strip()
        if fmt not in ("jsonl", "markdown", "md"):
            raise HTTPException(
                status_code=400, detail="Unsupported format. Use 'jsonl' or 'markdown'."
            )
        logs = storage.list_logs(
            limit=limit,
            protocol=protocol or None,
            search=search or None,
            only_errors=only_errors,
            only_tools=only_tools,
        )
        if fmt == "jsonl":
            return PlainTextResponse(
                content=_format_logs_as_jsonl(logs),
                media_type="application/x-ndjson; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="wirellm-traces.jsonl"'},
            )
        return PlainTextResponse(
            content=_format_logs_as_markdown(logs),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="wirellm-traces.md"'},
        )

    @app.get("/api/logs/{log_id}")
    async def api_log_detail(log_id: int, request: Request) -> dict[str, Any]:
        check_auth(request)
        log = storage.get_log(log_id)
        if not log:
            raise HTTPException(status_code=404, detail="Log not found")
        return {"log": log}

    @app.delete("/api/logs")
    async def api_clear_logs(request: Request) -> dict[str, Any]:
        check_auth(request)
        storage.clear_logs()
        return {"cleared": True}

    @app.get("/api/logs/{log_id}/curl")
    async def api_export_curl(log_id: int, request: Request) -> dict[str, Any]:
        check_auth(request)
        log = storage.get_log(log_id)
        if not log:
            raise HTTPException(status_code=404, detail="Log not found")
        origin = str(request.base_url).rstrip("/")
        proto = log["protocol"]
        if proto == "anthropic":
            url = f"{origin}/v1/messages"
        elif proto == "gemini":
            url = f"{origin}/v1beta/models/{log['requested_model']}:generateContent"
        else:
            url = f"{origin}/v1/chat/completions"
        cmd = (
            f"curl -X POST {shlex.quote(url)} "
            f"-H 'Content-Type: application/json' "
            f"-d {shlex.quote(log['request_json'])}"
        )
        return {"curl": cmd}

    @app.post("/api/replay")
    async def api_replay(body: ReplayIn, request: Request) -> dict[str, Any]:
        """一键将历史抓包请求重放到另一个模型，并返回并排对比结果。"""
        check_auth(request)
        orig = storage.get_log(body.log_id)
        if not orig:
            raise HTTPException(status_code=404, detail="Original log not found")

        try:
            orig_req = json.loads(orig["request_json"])
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Original request payload is not valid JSON") from exc

        try:
            orig_resp = json.loads(orig["response_json"])
        except json.JSONDecodeError:
            orig_resp = {}

        proto = orig["protocol"]
        if proto == "anthropic":
            oai_body = anthropic_to_openai_request({**orig_req, "model": body.target_model, "stream": False})
        elif proto == "gemini":
            oai_body = gemini_to_openai_request(body.target_model, orig_req, stream=False)
        else:
            oai_body = {**orig_req, "model": body.target_model, "stream": False}

        target = resolve_target(storage, discovery_cache, body.target_model)
        t0 = time.perf_counter()
        used_be, used_mod, resp, fb_used = await post_with_fallback(
            get_client(),
            target,
            oai_body,
            timeout=cfg.request_timeout,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        data, parse_err = safe_parse_json(resp)

        if data is None or resp.status_code >= 400:
            err_msg = parse_err or json.dumps(data or {}, ensure_ascii=False)
            replay_id = storage.log_request(
                protocol=proto,
                requested_model=body.target_model,
                resolved_backend=used_be["name"],
                resolved_model=used_mod,
                status_code=resp.status_code,
                stream=False,
                fallback_used=fb_used,
                replayed_from_id=orig["id"],
                latency_ms=latency_ms,
                request_payload=orig_req,
                response_payload=data or {"error": err_msg},
                error_message=err_msg,
            )
            replay_log = storage.get_log(replay_id)
            orig_text, orig_tools = _extract_readable_output(proto, orig_resp)
            return {
                "original": {
                    "id": orig["id"],
                    "model": f"{orig['resolved_backend']}/{orig['resolved_model']}",
                    "status_code": orig["status_code"],
                    "latency_ms": orig["latency_ms"],
                    "tokens_per_sec": orig["tokens_per_sec"],
                    "text": orig_text,
                    "tool_calls": orig_tools,
                },
                "replay": {
                    "id": replay_id,
                    "model": f"{used_be['name']}/{used_mod}",
                    "status_code": resp.status_code,
                    "latency_ms": latency_ms,
                    "tokens_per_sec": replay_log["tokens_per_sec"] if replay_log else 0.0,
                    "text": f"[HTTP {resp.status_code}] {err_msg}",
                    "tool_calls": [],
                    "fallback_used": fb_used,
                },
            }

        if proto == "anthropic":
            converted = openai_to_anthropic_response(data, body.target_model)
            pt = converted["usage"]["input_tokens"]
            ct = converted["usage"]["output_tokens"]
            has_tools = any(b.get("type") == "tool_use" for b in converted.get("content", []))
        elif proto == "gemini":
            converted = openai_to_gemini_response(data)
            pt = converted["usageMetadata"]["promptTokenCount"]
            ct = converted["usageMetadata"]["candidatesTokenCount"]
            has_tools = any(
                "functionCall" in p
                for p in ((converted.get("candidates") or [{}])[0].get("content") or {}).get("parts", [])
            )
        else:
            converted = data
            usage = data.get("usage") or {}
            pt = int(usage.get("prompt_tokens", 0))
            ct = int(usage.get("completion_tokens", 0))
            msg = ((data.get("choices") or [{}])[0]).get("message") or {}
            has_tools = bool(msg.get("tool_calls"))

        replay_id = storage.log_request(
            protocol=proto,
            requested_model=body.target_model,
            resolved_backend=used_be["name"],
            resolved_model=used_mod,
            status_code=resp.status_code,
            stream=False,
            has_tool_calls=has_tools,
            fallback_used=fb_used,
            replayed_from_id=orig["id"],
            latency_ms=latency_ms,
            prompt_tokens=pt,
            completion_tokens=ct,
            request_payload=orig_req,
            response_payload=converted,
        )
        replay_log = storage.get_log(replay_id)
        orig_text, orig_tools = _extract_readable_output(proto, orig_resp)
        replay_text, replay_tools = _extract_readable_output(proto, converted)

        return {
            "original": {
                "id": orig["id"],
                "model": f"{orig['resolved_backend']}/{orig['resolved_model']}",
                "status_code": orig["status_code"],
                "latency_ms": orig["latency_ms"],
                "tokens_per_sec": orig["tokens_per_sec"],
                "text": orig_text,
                "tool_calls": orig_tools,
            },
            "replay": {
                "id": replay_id,
                "model": f"{used_be['name']}/{used_mod}",
                "status_code": resp.status_code,
                "latency_ms": latency_ms,
                "tokens_per_sec": replay_log["tokens_per_sec"] if replay_log else 0.0,
                "text": replay_text,
                "tool_calls": replay_tools,
                "fallback_used": fb_used,
            },
        }

    # ------------------------------------------------------------------
    # Protocol Endpoints: OpenAI / Anthropic / Gemini
    # ------------------------------------------------------------------

    @app.get("/v1/models")
    async def v1_models(request: Request) -> dict[str, Any]:
        check_auth(request)
        now = int(time.time())
        items: list[dict[str, Any]] = []
        seen: set[str] = set()
        for route in storage.list_routes():
            alias = route["alias"]
            items.append(
                {
                    "id": alias,
                    "object": "model",
                    "created": now,
                    "owned_by": f"route:{route['target_backend']}",
                }
            )
            seen.add(alias)
        for backend in discovery_cache.values():
            if not backend.get("online"):
                continue
            for model in backend.get("models", []):
                for mid in (f"{backend['name']}/{model}", model):
                    if mid not in seen:
                        seen.add(mid)
                        items.append(
                            {
                                "id": mid,
                                "object": "model",
                                "created": now,
                                "owned_by": backend["name"],
                            }
                        )
        return {"object": "list", "data": items}

    @app.post("/v1/chat/completions")
    async def v1_chat(request: Request) -> Any:
        check_auth(request)
        body = await request.json()
        req_model = str(body.get("model", ""))
        target = resolve_target(storage, discovery_cache, req_model)
        t0 = time.perf_counter()

        if body.get("stream"):

            async def event_stream() -> AsyncIterator[bytes]:
                ttft_ms = 0.0
                parts: list[str] = []
                tool_calls_seen: list[dict[str, Any]] = []
                status_code = 200
                err_msg = ""
                used_be = target.primary_backend
                used_mod = target.primary_model
                fb_used = False
                prompt_tokens = 0
                completion_tokens = 0
                try:
                    async with stream_with_fallback(
                        get_client(), target, body, timeout=cfg.request_timeout
                    ) as (be, mod, up, is_fb):
                        used_be, used_mod, fb_used = be, mod, is_fb
                        status_code = up.status_code
                        if status_code >= 400:
                            raw_err = (await up.aread()).decode("utf-8", errors="replace")
                            err_msg = raw_err[:1000]
                            yield f"data: {json.dumps({'error': {'message': err_msg}}, ensure_ascii=False)}\n\n".encode()
                            yield b"data: [DONE]\n\n"
                            return
                        async for line in up.aiter_lines():
                            if not line:
                                continue
                            if ttft_ms == 0.0:
                                ttft_ms = (time.perf_counter() - t0) * 1000
                            if line.startswith("data:") and line[5:].strip() != "[DONE]":
                                try:
                                    chunk = json.loads(line[5:].strip())
                                    usage = chunk.get("usage")
                                    if isinstance(usage, dict):
                                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                                        completion_tokens = int(
                                            usage.get("completion_tokens", completion_tokens)
                                        )
                                    delta = ((chunk.get("choices") or [{}])[0]).get("delta") or {}
                                    if delta.get("content"):
                                        parts.append(str(delta["content"]))
                                    if delta.get("tool_calls"):
                                        tool_calls_seen.extend(delta["tool_calls"])
                                except Exception:
                                    pass
                            yield (line + "\n\n").encode("utf-8")
                except HTTPException as exc:
                    status_code = exc.status_code
                    err_msg = str(exc.detail)
                    yield f"data: {json.dumps({'error': {'message': err_msg}}, ensure_ascii=False)}\n\n".encode()
                except Exception as exc:
                    status_code = 502
                    err_msg = f"{type(exc).__name__}: {exc}"
                    yield f"data: {json.dumps({'error': {'message': err_msg}}, ensure_ascii=False)}\n\n".encode()
                finally:
                    full_txt = "".join(parts)
                    est_comp = completion_tokens or (max(1, len(full_txt) // 4) if full_txt else 0)
                    storage.log_request(
                        protocol="openai",
                        requested_model=req_model,
                        resolved_backend=used_be["name"],
                        resolved_model=used_mod,
                        status_code=status_code,
                        stream=True,
                        has_tool_calls=bool(tool_calls_seen),
                        fallback_used=fb_used,
                        ttft_ms=ttft_ms,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=est_comp,
                        request_payload=body,
                        response_payload={
                            "streamed_content": full_txt,
                            "tool_calls": tool_calls_seen,
                        },
                        error_message=err_msg,
                    )

            return StreamingResponse(event_stream(), media_type="text/event-stream")

        used_be, used_mod, resp, fb_used = await post_with_fallback(
            get_client(), target, body, timeout=cfg.request_timeout
        )
        data, parse_err = safe_parse_json(resp)
        latency_ms = (time.perf_counter() - t0) * 1000

        if data is None:
            err_body = {"error": {"message": parse_err, "type": "upstream_error"}}
            storage.log_request(
                protocol="openai",
                requested_model=req_model,
                resolved_backend=used_be["name"],
                resolved_model=used_mod,
                status_code=resp.status_code,
                stream=False,
                fallback_used=fb_used,
                latency_ms=latency_ms,
                request_payload=body,
                response_payload=err_body,
                error_message=parse_err,
            )
            return JSONResponse(status_code=resp.status_code, content=err_body)

        usage = data.get("usage") or {}
        msg = ((data.get("choices") or [{}])[0]).get("message") or {}
        err_msg = "" if resp.status_code < 400 else json.dumps(data, ensure_ascii=False)[:1000]
        storage.log_request(
            protocol="openai",
            requested_model=req_model,
            resolved_backend=used_be["name"],
            resolved_model=used_mod,
            status_code=resp.status_code,
            stream=False,
            has_tool_calls=bool(msg.get("tool_calls")),
            fallback_used=fb_used,
            latency_ms=latency_ms,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            request_payload=body,
            response_payload=data,
            error_message=err_msg,
        )
        return JSONResponse(status_code=resp.status_code, content=data)

    @app.post("/v1/messages")
    async def v1_anthropic(request: Request) -> Any:
        check_auth(request)
        body = await request.json()
        req_model = str(body.get("model", ""))
        oai_body = anthropic_to_openai_request(body)
        target = resolve_target(storage, discovery_cache, req_model)
        t0 = time.perf_counter()

        if oai_body.get("stream"):
            translator = AnthropicStreamTranslator(
                model=req_model or target.primary_model,
                msg_id=f"msg_{uuid.uuid4().hex[:20]}",
            )

            async def anth_stream() -> AsyncIterator[bytes]:
                ttft_ms = 0.0
                status_code = 200
                err_msg = ""
                used_be = target.primary_backend
                used_mod = target.primary_model
                fb_used = False
                try:
                    async with stream_with_fallback(
                        get_client(), target, oai_body, timeout=cfg.request_timeout
                    ) as (be, mod, up, is_fb):
                        used_be, used_mod, fb_used = be, mod, is_fb
                        status_code = up.status_code
                        if status_code >= 400:
                            raw_err = (await up.aread()).decode("utf-8", errors="replace")
                            err_msg = raw_err[:1000]
                            err_ev = anthropic_error_response(status_code, err_msg)
                            yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode()
                            return
                        async for line in up.aiter_lines():
                            if not line:
                                continue
                            events = translator.feed_line(line)
                            if events and ttft_ms == 0.0:
                                ttft_ms = (time.perf_counter() - t0) * 1000
                            for ev in events:
                                yield ev.encode("utf-8")
                        for ev in translator.finalize():
                            yield ev.encode("utf-8")
                except HTTPException as exc:
                    status_code = exc.status_code
                    err_msg = str(exc.detail)
                    err_ev = anthropic_error_response(status_code, err_msg)
                    yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode()
                except Exception as exc:
                    status_code = 502
                    err_msg = f"{type(exc).__name__}: {exc}"
                    err_ev = anthropic_error_response(status_code, err_msg)
                    yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode()
                finally:
                    storage.log_request(
                        protocol="anthropic",
                        requested_model=req_model,
                        resolved_backend=used_be["name"],
                        resolved_model=used_mod,
                        status_code=status_code,
                        stream=True,
                        has_tool_calls=translator.has_tool_calls,
                        fallback_used=fb_used,
                        ttft_ms=ttft_ms,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        prompt_tokens=translator.prompt_tokens,
                        completion_tokens=translator.estimated_output_tokens(),
                        request_payload=body,
                        response_payload=translator.summary_payload()
                        if not err_msg
                        else {"error": err_msg},
                        error_message=err_msg,
                    )

            return StreamingResponse(anth_stream(), media_type="text/event-stream")

        used_be, used_mod, resp, fb_used = await post_with_fallback(
            get_client(), target, oai_body, timeout=cfg.request_timeout
        )
        data, parse_err = safe_parse_json(resp)
        latency_ms = (time.perf_counter() - t0) * 1000

        if data is None or resp.status_code >= 400:
            err_msg = parse_err or json.dumps(data or {}, ensure_ascii=False)[:1000]
            err_body = anthropic_error_response(resp.status_code, err_msg)
            storage.log_request(
                protocol="anthropic",
                requested_model=req_model,
                resolved_backend=used_be["name"],
                resolved_model=used_mod,
                status_code=resp.status_code,
                stream=False,
                fallback_used=fb_used,
                latency_ms=latency_ms,
                request_payload=body,
                response_payload=err_body,
                error_message=err_msg,
            )
            return JSONResponse(status_code=resp.status_code, content=err_body)

        anth = openai_to_anthropic_response(data, req_model)
        has_tools = any(b.get("type") == "tool_use" for b in anth.get("content", []))
        storage.log_request(
            protocol="anthropic",
            requested_model=req_model,
            resolved_backend=used_be["name"],
            resolved_model=used_mod,
            status_code=resp.status_code,
            stream=False,
            has_tool_calls=has_tools,
            fallback_used=fb_used,
            latency_ms=latency_ms,
            prompt_tokens=anth["usage"]["input_tokens"],
            completion_tokens=anth["usage"]["output_tokens"],
            request_payload=body,
            response_payload=anth,
        )
        return JSONResponse(status_code=resp.status_code, content=anth)

    @app.post("/v1beta/models/{model_action:path}")
    async def v1_gemini(model_action: str, request: Request) -> Any:
        check_auth(request)
        if ":" in model_action:
            req_model, action = model_action.split(":", 1)
        else:
            req_model, action = model_action, "generateContent"
        is_stream = action == "streamGenerateContent"
        body = await request.json()
        oai_body = gemini_to_openai_request(req_model, body, stream=is_stream)
        target = resolve_target(storage, discovery_cache, req_model)
        t0 = time.perf_counter()

        if is_stream:

            async def gem_stream() -> AsyncIterator[bytes]:
                ttft_ms = 0.0
                parts: list[str] = []
                status_code = 200
                err_msg = ""
                used_be = target.primary_backend
                used_mod = target.primary_model
                fb_used = False
                try:
                    async with stream_with_fallback(
                        get_client(), target, oai_body, timeout=cfg.request_timeout
                    ) as (be, mod, up, is_fb):
                        used_be, used_mod, fb_used = be, mod, is_fb
                        status_code = up.status_code
                        if status_code >= 400:
                            raw_err = (await up.aread()).decode("utf-8", errors="replace")
                            err_msg = raw_err[:1000]
                            err_payload = gemini_error_response(status_code, err_msg)
                            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode()
                            return
                        async for line in up.aiter_lines():
                            if not line:
                                continue
                            sse_out, text = openai_sse_line_to_gemini_chunk(line, req_model or mod)
                            if sse_out:
                                if ttft_ms == 0.0:
                                    ttft_ms = (time.perf_counter() - t0) * 1000
                                if text:
                                    parts.append(text)
                                yield sse_out.encode("utf-8")
                except HTTPException as exc:
                    status_code = exc.status_code
                    err_msg = str(exc.detail)
                    err_payload = gemini_error_response(status_code, err_msg)
                    yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode()
                except Exception as exc:
                    status_code = 502
                    err_msg = f"{type(exc).__name__}: {exc}"
                    err_payload = gemini_error_response(status_code, err_msg)
                    yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode()
                finally:
                    full_txt = "".join(parts)
                    storage.log_request(
                        protocol="gemini",
                        requested_model=req_model,
                        resolved_backend=used_be["name"],
                        resolved_model=used_mod,
                        status_code=status_code,
                        stream=True,
                        fallback_used=fb_used,
                        ttft_ms=ttft_ms,
                        latency_ms=(time.perf_counter() - t0) * 1000,
                        completion_tokens=max(1, len(full_txt) // 4) if full_txt else 0,
                        request_payload=body,
                        response_payload={"streamed_content": full_txt}
                        if not err_msg
                        else {"error": err_msg},
                        error_message=err_msg,
                    )

            return StreamingResponse(gem_stream(), media_type="text/event-stream")

        used_be, used_mod, resp, fb_used = await post_with_fallback(
            get_client(), target, oai_body, timeout=cfg.request_timeout
        )
        data, parse_err = safe_parse_json(resp)
        latency_ms = (time.perf_counter() - t0) * 1000

        if data is None or resp.status_code >= 400:
            err_msg = parse_err or json.dumps(data or {}, ensure_ascii=False)[:1000]
            err_body = gemini_error_response(resp.status_code, err_msg)
            storage.log_request(
                protocol="gemini",
                requested_model=req_model,
                resolved_backend=used_be["name"],
                resolved_model=used_mod,
                status_code=resp.status_code,
                stream=False,
                fallback_used=fb_used,
                latency_ms=latency_ms,
                request_payload=body,
                response_payload=err_body,
                error_message=err_msg,
            )
            return JSONResponse(status_code=resp.status_code, content=err_body)

        gem = openai_to_gemini_response(data)
        parts_out = ((gem.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
        has_tools = any(isinstance(p, dict) and "functionCall" in p for p in parts_out)
        storage.log_request(
            protocol="gemini",
            requested_model=req_model,
            resolved_backend=used_be["name"],
            resolved_model=used_mod,
            status_code=resp.status_code,
            stream=False,
            has_tool_calls=has_tools,
            fallback_used=fb_used,
            latency_ms=latency_ms,
            prompt_tokens=gem["usageMetadata"]["promptTokenCount"],
            completion_tokens=gem["usageMetadata"]["candidatesTokenCount"],
            request_payload=body,
            response_payload=gem,
        )
        return JSONResponse(status_code=resp.status_code, content=gem)

    return app
