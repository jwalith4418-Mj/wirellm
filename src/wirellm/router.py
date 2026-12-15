"""模型路由解析与同步/流式故障自动兜底模块。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import HTTPException

from wirellm.storage import Storage


@dataclass(frozen=True)
class RouteTarget:
    """单次请求的路由目标（含主节点与可选兜底节点）。"""

    primary_backend: dict[str, Any]
    primary_model: str
    fallback_backend: dict[str, Any] | None = None
    fallback_model: str = ""

    def candidates(self) -> list[tuple[dict[str, Any], str, bool]]:
        """按优先级返回候选 (backend, model, is_fallback) 列表。"""
        items: list[tuple[dict[str, Any], str, bool]] = [
            (self.primary_backend, self.primary_model, False)
        ]
        if self.fallback_backend and self.fallback_model:
            items.append((self.fallback_backend, self.fallback_model, True))
        return items


def build_upstream_headers(backend: dict[str, Any]) -> dict[str, str]:
    """构建上游请求头。"""
    headers = {"Content-Type": "application/json"}
    if backend.get("api_key"):
        headers["Authorization"] = f"Bearer {backend['api_key']}"
    return headers


def resolve_target(
    storage: Storage,
    discovery_cache: dict[str, dict[str, Any]],
    requested_model: str,
) -> RouteTarget:
    """按别名规则 -> 显式前缀 -> 在线模型匹配 -> 默认在线节点顺序解析路由目标。"""
    # 1. 优先命中显式别名路由
    route = storage.get_route(requested_model)
    if route:
        primary = storage.get_backend(route["target_backend"])
        fb = (
            storage.get_backend(route["fallback_backend"])
            if route.get("fallback_backend")
            else None
        )
        if primary:
            return RouteTarget(
                primary_backend=primary,
                primary_model=route["target_model"],
                fallback_backend=fb if fb and route.get("fallback_model") else None,
                fallback_model=route.get("fallback_model", ""),
            )

    # 2. 命中显式 backend/model 前缀（仅当 prefix 为已注册后端名）
    if "/" in requested_model:
        prefix, rem = requested_model.split("/", 1)
        backend = storage.get_backend(prefix)
        if backend:
            return RouteTarget(primary_backend=backend, primary_model=rem)

    # 3. 按当前在线引擎发现的模型列表精确匹配
    for name, item in discovery_cache.items():
        if item.get("online") and requested_model in item.get("models", []):
            full = storage.get_backend(name)
            if full:
                return RouteTarget(primary_backend=full, primary_model=requested_model)

    # 4. 退化到第一个在线引擎
    for name, item in discovery_cache.items():
        if item.get("online"):
            full = storage.get_backend(name)
            if full:
                return RouteTarget(primary_backend=full, primary_model=requested_model)

    # 5. 最后退化到任意已配置后端
    all_backends = storage.list_backends()
    if all_backends:
        return RouteTarget(primary_backend=all_backends[0], primary_model=requested_model)

    raise HTTPException(status_code=503, detail="No backend configured")


def safe_parse_json(resp: httpx.Response) -> tuple[dict[str, Any] | None, str]:
    """安全解析上游响应 JSON，避免非 JSON 错误页引发 500 崩溃。"""
    try:
        parsed = resp.json()
        if isinstance(parsed, dict):
            return parsed, ""
        return {"data": parsed}, ""
    except Exception:
        text = resp.text.strip()[:1000]
        return None, text or f"Upstream returned HTTP {resp.status_code} with non-JSON body"


async def post_with_fallback(
    client: httpx.AsyncClient,
    target: RouteTarget,
    body: dict[str, Any],
    *,
    timeout: float = 120.0,
) -> tuple[dict[str, Any], str, httpx.Response, bool]:
    """同步请求上游并在网络异常或 5xx 时自动切换至兜底节点。"""
    candidates = target.candidates()
    last_exc: Exception | None = None

    for idx, (backend, model, is_fallback) in enumerate(candidates):
        headers = build_upstream_headers(backend)
        payload = {**body, "model": model, "stream": False}
        try:
            resp = await client.post(
                f"{backend['base_url']}/v1/chat/completions",
                json=payload,
                headers=headers,
                timeout=timeout,
            )
            if resp.status_code >= 500 and idx < len(candidates) - 1:
                continue
            return backend, model, resp, is_fallback
        except httpx.HTTPError as exc:
            last_exc = exc
            if idx == len(candidates) - 1:
                raise HTTPException(
                    status_code=502,
                    detail=f"Upstream '{backend['name']}' request failed: {type(exc).__name__}: {exc}",
                ) from exc

    raise HTTPException(
        status_code=502,
        detail=f"All upstream backends failed: {last_exc}",
    )


@asynccontextmanager
async def stream_with_fallback(
    client: httpx.AsyncClient,
    target: RouteTarget,
    body: dict[str, Any],
    *,
    timeout: float = 120.0,
) -> AsyncIterator[tuple[dict[str, Any], str, httpx.Response, bool]]:
    """流式请求上游：连接失败或首包返回 5xx 时自动无缝切换至兜底节点。"""
    candidates = target.candidates()
    last_exc: Exception | None = None

    for idx, (backend, model, is_fallback) in enumerate(candidates):
        headers = build_upstream_headers(backend)
        payload = {**body, "model": model, "stream": True}
        stream_ctx = client.stream(
            "POST",
            f"{backend['base_url']}/v1/chat/completions",
            json=payload,
            headers=headers,
            timeout=timeout,
        )
        try:
            resp = await stream_ctx.__aenter__()
        except httpx.HTTPError as exc:
            last_exc = exc
            if idx < len(candidates) - 1:
                continue
            raise HTTPException(
                status_code=502,
                detail=f"Upstream '{backend['name']}' stream failed: {type(exc).__name__}: {exc}",
            ) from exc

        if resp.status_code >= 500 and idx < len(candidates) - 1:
            await stream_ctx.__aexit__(None, None, None)
            continue

        try:
            yield backend, model, resp, is_fallback
            return
        finally:
            await stream_ctx.__aexit__(None, None, None)

    raise HTTPException(
        status_code=502,
        detail=f"All upstream streaming backends failed: {last_exc}",
    )
