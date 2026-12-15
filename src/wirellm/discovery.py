"""本地与自定义推理引擎自动发现与健康探测模块。"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx

from wirellm.storage import Storage, sanitize_backend


async def probe_backend(
    backend: dict[str, Any],
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 1.5,
) -> dict[str, Any]:
    """探测单个推理引擎的在线状态、延迟及可用模型列表（返回已脱敏结果）。"""
    path = "/api/tags" if backend["engine_type"] == "ollama" else "/v1/models"
    headers = (
        {"Authorization": f"Bearer {backend['api_key']}"}
        if backend.get("api_key")
        else {}
    )
    safe = sanitize_backend(backend)
    t0 = time.perf_counter()

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=timeout)
    try:
        resp = await active_client.get(
            f"{backend['base_url']}{path}",
            headers=headers,
            timeout=timeout,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        if resp.status_code >= 400:
            return {
                **safe,
                "online": False,
                "latency_ms": latency_ms,
                "models": [],
                "error": f"HTTP {resp.status_code}",
            }
        data = resp.json()
        if backend["engine_type"] == "ollama" and isinstance(data.get("models"), list):
            models = [m.get("name", "") for m in data["models"] if m.get("name")]
        else:
            models = [m.get("id", "") for m in data.get("data", []) if m.get("id")]
        return {
            **safe,
            "online": True,
            "latency_ms": latency_ms,
            "models": models,
            "error": "",
        }
    except Exception as exc:
        return {
            **safe,
            "online": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "models": [],
            "error": type(exc).__name__,
        }
    finally:
        if owns_client:
            await active_client.aclose()


async def scan_all_backends(
    storage: Storage,
    discovery_cache: dict[str, dict[str, Any]],
    *,
    client: httpx.AsyncClient | None = None,
    timeout: float = 1.5,
) -> list[dict[str, Any]]:
    """并发探测所有已启用引擎并刷新内存缓存。"""
    backends = [b for b in storage.list_backends() if b.get("enabled")]
    if not backends:
        discovery_cache.clear()
        return []

    owns_client = client is None
    active_client = client or httpx.AsyncClient(timeout=timeout)
    try:
        results = await asyncio.gather(
            *(probe_backend(b, client=active_client, timeout=timeout) for b in backends)
        )
        discovery_cache.clear()
        for item in results:
            discovery_cache[item["name"]] = item
        return list(results)
    finally:
        if owns_client:
            await active_client.aclose()
