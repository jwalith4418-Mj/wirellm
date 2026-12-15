"""WireLLM SQLite 持久化存储层（支持脱敏输出、日志过滤与回放关联）。"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

MAX_PAYLOAD_CHARS = 32000


def sanitize_backend(backend: dict[str, Any]) -> dict[str, Any]:
    """对后端节点记录脱敏，避免 API Key 明文暴露到管理接口或前端。"""
    sanitized = {k: v for k, v in backend.items() if k != "api_key"}
    sanitized["has_api_key"] = bool(backend.get("api_key"))
    return sanitized


class Storage:
    """线程安全的 SQLite 存储管理器。"""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            if db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS backends (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE NOT NULL,
                    engine_type TEXT NOT NULL DEFAULT 'openai_compatible',
                    base_url TEXT NOT NULL,
                    api_key TEXT NOT NULL DEFAULT '',
                    enabled INTEGER NOT NULL DEFAULT 1,
                    is_custom INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS routes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alias TEXT UNIQUE NOT NULL,
                    target_backend TEXT NOT NULL,
                    target_model TEXT NOT NULL,
                    fallback_backend TEXT NOT NULL DEFAULT '',
                    fallback_model TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS request_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    protocol TEXT NOT NULL,
                    requested_model TEXT NOT NULL,
                    resolved_backend TEXT NOT NULL,
                    resolved_model TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    stream INTEGER NOT NULL DEFAULT 0,
                    has_tool_calls INTEGER NOT NULL DEFAULT 0,
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    replayed_from_id INTEGER,
                    ttft_ms REAL NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    tokens_per_sec REAL NOT NULL DEFAULT 0,
                    request_json TEXT NOT NULL DEFAULT '{}',
                    response_json TEXT NOT NULL DEFAULT '{}',
                    error_message TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_request_logs_created_at
                    ON request_logs(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_request_logs_protocol
                    ON request_logs(protocol);
                """
            )
            self._ensure_migrations()

    def _ensure_migrations(self) -> None:
        """为旧版数据库平滑补充新增字段。"""
        existing_cols = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(request_logs)").fetchall()
        }
        migrations = {
            "has_tool_calls": "ALTER TABLE request_logs ADD COLUMN has_tool_calls INTEGER NOT NULL DEFAULT 0",
            "fallback_used": "ALTER TABLE request_logs ADD COLUMN fallback_used INTEGER NOT NULL DEFAULT 0",
            "replayed_from_id": "ALTER TABLE request_logs ADD COLUMN replayed_from_id INTEGER",
        }
        for col, stmt in migrations.items():
            if col not in existing_cols:
                self._conn.execute(stmt)

    def close(self) -> None:
        """关闭数据库连接。"""
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------
    # Backends
    # ------------------------------------------------------------------

    def list_backends(self) -> list[dict[str, Any]]:
        """列出全部已配置后端（内部使用，含原始配置）。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM backends ORDER BY is_custom ASC, name ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_backend(self, name: str) -> dict[str, Any] | None:
        """按名称查询单个后端。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM backends WHERE name = ?", (name,)
            ).fetchone()
            return dict(row) if row else None

    def upsert_backend(
        self,
        name: str,
        base_url: str,
        engine_type: str = "openai_compatible",
        api_key: str = "",
        enabled: bool = True,
        is_custom: bool = True,
        clear_api_key: bool = False,
    ) -> dict[str, Any]:
        """新增或更新后端配置；编辑时若未传入新 Key 且未显式清空则保留原 Key。"""
        with self._lock, self._conn:
            existing = self._conn.execute(
                "SELECT api_key FROM backends WHERE name = ?", (name,)
            ).fetchone()
            final_key = api_key
            if existing and not api_key and not clear_api_key:
                final_key = existing["api_key"]
            self._conn.execute(
                """
                INSERT INTO backends (
                    name, engine_type, base_url, api_key, enabled, is_custom, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    engine_type = excluded.engine_type,
                    base_url = excluded.base_url,
                    api_key = excluded.api_key,
                    enabled = excluded.enabled
                """,
                (
                    name,
                    engine_type,
                    base_url.rstrip("/"),
                    final_key,
                    int(enabled),
                    int(is_custom),
                    time.time(),
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM backends WHERE name = ?", (name,)
            ).fetchone()
            assert row is not None
            return dict(row)

    def delete_backend(self, name: str) -> bool:
        """删除后端配置。"""
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM backends WHERE name = ?", (name,))
            return cur.rowcount > 0

    def seed_default_backends(self, defaults: list[tuple[str, str, str]]) -> None:
        """初始化默认本地推理引擎节点（不覆盖用户已有修改）。"""
        existing = {b["name"] for b in self.list_backends()}
        for name, engine_type, base_url in defaults:
            if name not in existing:
                self.upsert_backend(
                    name=name,
                    base_url=base_url,
                    engine_type=engine_type,
                    is_custom=False,
                )

    # ------------------------------------------------------------------
    # Routes
    # ------------------------------------------------------------------

    def list_routes(self) -> list[dict[str, Any]]:
        """列出全部模型别名路由规则。"""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM routes ORDER BY alias ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_route(self, alias: str) -> dict[str, Any] | None:
        """按别名获取路由规则。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM routes WHERE alias = ?", (alias,)
            ).fetchone()
            return dict(row) if row else None

    def upsert_route(
        self,
        alias: str,
        target_backend: str,
        target_model: str,
        fallback_backend: str = "",
        fallback_model: str = "",
    ) -> dict[str, Any]:
        """新增或更新模型别名与兜底路由。"""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO routes (
                    alias, target_backend, target_model, fallback_backend, fallback_model, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(alias) DO UPDATE SET
                    target_backend = excluded.target_backend,
                    target_model = excluded.target_model,
                    fallback_backend = excluded.fallback_backend,
                    fallback_model = excluded.fallback_model
                """,
                (
                    alias,
                    target_backend,
                    target_model,
                    fallback_backend,
                    fallback_model,
                    time.time(),
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM routes WHERE alias = ?", (alias,)
            ).fetchone()
            assert row is not None
            return dict(row)

    def delete_route(self, alias: str) -> bool:
        """删除模型别名路由。"""
        with self._lock, self._conn:
            cur = self._conn.execute("DELETE FROM routes WHERE alias = ?", (alias,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Request Logs & Metrics
    # ------------------------------------------------------------------

    def log_request(
        self,
        *,
        protocol: str,
        requested_model: str,
        resolved_backend: str,
        resolved_model: str,
        status_code: int,
        stream: bool = False,
        has_tool_calls: bool = False,
        fallback_used: bool = False,
        replayed_from_id: int | None = None,
        ttft_ms: float = 0.0,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        request_payload: Any = None,
        response_payload: Any = None,
        error_message: str = "",
    ) -> int:
        """记录单次调用日志并返回自增日志 ID。"""
        lat = max(0.0, float(latency_ms))
        comp = max(0, int(completion_tokens))
        tps = round(comp / (lat / 1000.0), 2) if comp > 0 and lat > 0 else 0.0
        req_str = json.dumps(request_payload or {}, ensure_ascii=False)[:MAX_PAYLOAD_CHARS]
        res_str = json.dumps(response_payload or {}, ensure_ascii=False)[:MAX_PAYLOAD_CHARS]

        with self._lock, self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO request_logs (
                    created_at, protocol, requested_model, resolved_backend, resolved_model,
                    status_code, stream, has_tool_calls, fallback_used, replayed_from_id,
                    ttft_ms, latency_ms, prompt_tokens, completion_tokens, tokens_per_sec,
                    request_json, response_json, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    protocol,
                    requested_model,
                    resolved_backend,
                    resolved_model,
                    int(status_code),
                    int(stream),
                    int(has_tool_calls),
                    int(fallback_used),
                    replayed_from_id,
                    round(max(0.0, float(ttft_ms)), 1),
                    round(lat, 1),
                    max(0, int(prompt_tokens)),
                    comp,
                    tps,
                    req_str,
                    res_str,
                    str(error_message)[:2000],
                ),
            )
            return int(cur.lastrowid or 0)

    def get_log(self, log_id: int) -> dict[str, Any] | None:
        """按 ID 查询单条完整日志记录。"""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM request_logs WHERE id = ?", (log_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_logs(
        self,
        *,
        limit: int = 50,
        protocol: str | None = None,
        search: str | None = None,
        only_errors: bool = False,
        only_tools: bool = False,
    ) -> list[dict[str, Any]]:
        """按条件过滤查询最新请求日志。"""
        clauses: list[str] = []
        params: list[Any] = []
        if protocol:
            clauses.append("protocol = ?")
            params.append(protocol)
        if only_errors:
            clauses.append("status_code >= 400")
        if only_tools:
            clauses.append("has_tool_calls = 1")
        if search:
            like = f"%{search}%"
            clauses.append(
                "(requested_model LIKE ? OR resolved_model LIKE ? OR resolved_backend LIKE ? OR request_json LIKE ? OR response_json LIKE ?)"
            )
            params.extend([like, like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM request_logs {where_sql} ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            return [dict(r) for r in rows]

    def clear_logs(self) -> None:
        """清空全部请求日志。"""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM request_logs")

    def get_stats(self) -> dict[str, Any]:
        """汇总调用指标与协议分布。"""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COALESCE(SUM(CASE WHEN status_code >= 400 THEN 1 ELSE 0 END), 0) AS errors,
                    COALESCE(AVG(CASE WHEN latency_ms > 0 THEN latency_ms END), 0) AS avg_lat,
                    COALESCE(AVG(CASE WHEN ttft_ms > 0 THEN ttft_ms END), 0) AS avg_ttft,
                    COALESCE(AVG(CASE WHEN tokens_per_sec > 0 THEN tokens_per_sec END), 0) AS avg_tps,
                    COALESCE(SUM(prompt_tokens), 0) AS total_prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS total_completion_tokens
                FROM request_logs
                """
            ).fetchone()
            proto_rows = self._conn.execute(
                "SELECT protocol, COUNT(*) AS cnt FROM request_logs GROUP BY protocol"
            ).fetchall()
            return {
                "total_requests": int(row["total"] or 0),
                "error_count": int(row["errors"] or 0),
                "avg_latency_ms": round(float(row["avg_lat"] or 0.0), 1),
                "avg_ttft_ms": round(float(row["avg_ttft"] or 0.0), 1),
                "avg_tps": round(float(row["avg_tps"] or 0.0), 2),
                "total_prompt_tokens": int(row["total_prompt_tokens"] or 0),
                "total_completion_tokens": int(row["total_completion_tokens"] or 0),
                "by_protocol": {r["protocol"]: int(r["cnt"]) for r in proto_rows},
            }
