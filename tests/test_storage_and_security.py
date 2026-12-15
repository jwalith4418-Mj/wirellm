"""SQLite 存储层、API Key 脱敏与日志检索测试。"""

from __future__ import annotations

from wirellm.storage import Storage, sanitize_backend


def test_backend_api_key_preservation_and_sanitization() -> None:
    storage = Storage(":memory:")
    try:
        saved = storage.upsert_backend(
            name="openrouter",
            base_url="https://openrouter.ai/api/",
            engine_type="openai_compatible",
            api_key="sk-secret-123",
        )
        assert saved["base_url"] == "https://openrouter.ai/api"
        assert saved["api_key"] == "sk-secret-123"

        # 脱敏后不能包含原始 api_key
        safe = sanitize_backend(saved)
        assert "api_key" not in safe
        assert safe["has_api_key"] is True

        # 编辑 URL 但不传新 api_key 时应保留旧 Key
        updated = storage.upsert_backend(
            name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            engine_type="openai_compatible",
            api_key="",
        )
        assert updated["api_key"] == "sk-secret-123"

        # 显式清空 api_key
        cleared = storage.upsert_backend(
            name="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="",
            clear_api_key=True,
        )
        assert cleared["api_key"] == ""
        assert sanitize_backend(cleared)["has_api_key"] is False
    finally:
        storage.close()


def test_request_logs_filtering_and_stats() -> None:
    storage = Storage(":memory:")
    try:
        id1 = storage.log_request(
            protocol="anthropic",
            requested_model="claude-sonnet",
            resolved_backend="ollama",
            resolved_model="qwen2.5-coder:14b",
            status_code=200,
            has_tool_calls=True,
            ttft_ms=120.0,
            latency_ms=800.0,
            prompt_tokens=100,
            completion_tokens=40,
            request_payload={"messages": [{"role": "user", "content": "fix bug"}]},
            response_payload={"content": [{"type": "text", "text": "done"}]},
        )
        storage.log_request(
            protocol="openai",
            requested_model="gpt-4o",
            resolved_backend="vllm",
            resolved_model="llama3",
            status_code=502,
            latency_ms=50.0,
            error_message="upstream error",
        )

        assert len(storage.list_logs(protocol="anthropic")) == 1
        assert len(storage.list_logs(only_tools=True)) == 1
        assert len(storage.list_logs(only_errors=True)) == 1
        assert storage.list_logs(search="fix bug")[0]["id"] == id1

        stats = storage.get_stats()
        assert stats["total_requests"] == 2
        assert stats["error_count"] == 1
        assert stats["by_protocol"] == {"anthropic": 1, "openai": 1}
    finally:
        storage.close()
