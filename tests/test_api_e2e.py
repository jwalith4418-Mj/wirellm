"""WireLLM FastAPI 端到端集成测试（含鉴权、兜底切换、流式转发与一键回放对比）。"""

from __future__ import annotations

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from wirellm.app import create_app
from wirellm.config import Settings


@pytest.fixture()
def client() -> TestClient:
    settings = Settings(db_path=":memory:", auto_discover=False)
    app = create_app(settings)
    with TestClient(app) as tc:
        yield tc


def test_overview_hides_api_keys_and_auth_protects_management_routes() -> None:
    settings = Settings(db_path=":memory:", api_key="top-secret", auto_discover=False)
    app = create_app(settings)
    with TestClient(app) as tc:
        # /api/health 无需鉴权
        health = tc.get("/api/health")
        assert health.status_code == 200
        assert health.json()["auth_required"] is True

        # 管理接口和协议接口都必须校验 API Key
        assert tc.get("/api/overview").status_code == 401
        assert tc.get("/v1/models").status_code == 401

        auth_headers = {"Authorization": "Bearer top-secret"}
        with respx.mock(assert_all_called=False) as mock:
            mock.get("http://127.0.0.1:9999/v1/models").mock(
                return_value=httpx.Response(200, json={"data": [{"id": "custom-m"}]})
            )
            add = tc.post(
                "/api/backends",
                headers=auth_headers,
                json={
                    "name": "cloud",
                    "base_url": "http://127.0.0.1:9999",
                    "engine_type": "openai_compatible",
                    "api_key": "upstream-secret-token",
                },
            )
            assert add.status_code == 200
            probe = add.json()["probe"]
            assert "api_key" not in probe
            assert probe["has_api_key"] is True

        overview = tc.get("/api/overview", headers=auth_headers).json()
        for be in overview["backends"]:
            assert "api_key" not in be


def test_openai_sync_and_stream_fallback_on_primary_500(client: TestClient) -> None:
    client.post(
        "/api/routes",
        json={
            "alias": "smart-coder",
            "target_backend": "ollama",
            "target_model": "qwen2.5-coder:14b",
            "fallback_backend": "vllm",
            "fallback_model": "deepseek-v3",
        },
    )

    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(503, text="engine overloaded")
        )
        mock.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "model": "deepseek-v3",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Fallback succeeded!"},
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 5},
                },
            )
        )

        resp = client.post(
            "/v1/chat/completions",
            json={"model": "smart-coder", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert resp.json()["choices"][0]["message"]["content"] == "Fallback succeeded!"

        logs = client.get("/api/logs").json()["logs"]
        assert logs[0]["resolved_backend"] == "vllm"
        assert logs[0]["fallback_used"] == 1

    # 流式请求同样支持 5xx 自动兜底
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Stream "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(500, text="boom")
        )
        mock.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )
        )
        stream_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "smart-coder",
                "stream": True,
                "messages": [{"role": "user", "content": "stream test"}],
            },
        )
        assert stream_resp.status_code == 200
        assert "Stream " in stream_resp.text
        assert "OK" in stream_resp.text


def test_anthropic_error_envelope_and_non_json_upstream_safety(client: TestClient) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(502, text="<html>Bad Gateway</html>")
        )
        resp = client.post(
            "/v1/messages",
            json={
                "model": "ollama/missing-model",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "hello"}],
            },
        )
        assert resp.status_code == 502
        body = resp.json()
        assert body["type"] == "error"
        assert "Bad Gateway" in body["error"]["message"]


def test_replay_and_curl_export_workflow(client: TestClient) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "qwen2.5:7b",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Answer from Ollama"},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8},
                },
            )
        )
        mock.post("http://127.0.0.1:8000/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "llama-3.3-70b",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Answer from vLLM"},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 9},
                },
            )
        )

        # 1. 发送一次 Anthropic 请求
        first = client.post(
            "/v1/messages",
            json={
                "model": "ollama/qwen2.5:7b",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Explain GIL in one sentence."}],
            },
        )
        assert first.status_code == 200
        orig_log_id = client.get("/api/logs").json()["logs"][0]["id"]

        # 2. 导出 cURL
        curl_resp = client.get(f"/api/logs/{orig_log_id}/curl")
        assert curl_resp.status_code == 200
        assert "/v1/messages" in curl_resp.json()["curl"]

        # 3. 一键回放到 vLLM 并对比
        replay = client.post(
            "/api/replay",
            json={"log_id": orig_log_id, "target_model": "vllm/llama-3.3-70b"},
        )
        assert replay.status_code == 200
        cmp_data = replay.json()
        assert cmp_data["original"]["text"] == "Answer from Ollama"
        assert cmp_data["replay"]["text"] == "Answer from vLLM"
        assert cmp_data["replay"]["model"] == "vllm/llama-3.3-70b"

        # 4. 数据库记录了回放血缘 replayed_from_id
        latest = client.get("/api/logs").json()["logs"][0]
        assert latest["replayed_from_id"] == orig_log_id


def test_gemini_streaming_endpoint(client: TestClient) -> None:
    sse_body = (
        'data: {"model":"qwen2.5:7b","choices":[{"delta":{"content":"Hello "},"finish_reason":null}]}\n\n'
        'data: {"model":"qwen2.5:7b","choices":[{"delta":{"content":"Gemini"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_body.encode("utf-8"),
            )
        )
        resp = client.post(
            "/v1beta/models/ollama/qwen2.5:7b:streamGenerateContent",
            json={"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]},
        )
        assert resp.status_code == 200
        assert "Hello " in resp.text
        assert "Gemini" in resp.text


def test_export_logs_as_jsonl_and_markdown(client: TestClient) -> None:
    with respx.mock(assert_all_called=False) as mock:
        mock.post("http://127.0.0.1:11434/v1/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json={
                    "model": "qwen2.5-coder:14b",
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Export check OK"},
                        }
                    ],
                    "usage": {"prompt_tokens": 14, "completion_tokens": 6},
                },
            )
        )
        r = client.post(
            "/v1/messages",
            json={
                "model": "ollama/qwen2.5-coder:14b",
                "max_tokens": 128,
                "messages": [{"role": "user", "content": "Test export trace"}],
            },
        )
        assert r.status_code == 200

    # JSONL 导出
    jsonl_resp = client.get("/api/logs/export?format=jsonl&protocol=anthropic")
    assert jsonl_resp.status_code == 200
    assert "wirellm-traces.jsonl" in jsonl_resp.headers["content-disposition"]
    lines = [ln for ln in jsonl_resp.text.splitlines() if ln.strip()]
    assert len(lines) == 1
    assert '"protocol": "anthropic"' in lines[0]
    assert "Export check OK" in lines[0]

    # Markdown 导出
    md_resp = client.get("/api/logs/export?format=markdown")
    assert md_resp.status_code == 200
    assert "wirellm-traces.md" in md_resp.headers["content-disposition"]
    assert "# WireLLM Traffic Export (1 requests)" in md_resp.text
    assert "ollama/qwen2.5-coder:14b" in md_resp.text

    # 非法格式报错 400
    bad = client.get("/api/logs/export?format=xml")
    assert bad.status_code == 400

