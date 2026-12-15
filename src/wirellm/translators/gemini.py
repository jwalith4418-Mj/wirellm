"""Gemini generateContent / streamGenerateContent <-> OpenAI Chat Completions 双向协议转换器。"""

from __future__ import annotations

import json
import uuid
from typing import Any


def gemini_to_openai_request(
    model: str, body: dict[str, Any], *, stream: bool = False
) -> dict[str, Any]:
    """将 Gemini 请求转换为 OpenAI Chat Completions 格式（支持 Function Calling）。"""
    messages: list[dict[str, Any]] = []

    sys_inst = body.get("systemInstruction") or body.get("system_instruction")
    if isinstance(sys_inst, dict):
        sys_txt = "\n".join(
            str(p.get("text", ""))
            for p in sys_inst.get("parts", [])
            if isinstance(p, dict) and p.get("text")
        )
        if sys_txt:
            messages.append({"role": "system", "content": sys_txt})

    for item in body.get("contents", []):
        if not isinstance(item, dict):
            continue
        role = "assistant" if item.get("role") == "model" else "user"
        parts = item.get("parts") or []
        texts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        tool_responses: list[dict[str, Any]] = []

        for part in parts:
            if not isinstance(part, dict):
                continue
            if "text" in part and part["text"] is not None:
                texts.append(str(part["text"]))
            elif "functionCall" in part:
                fc = part["functionCall"] or {}
                tool_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {
                            "name": str(fc.get("name", "")),
                            "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                )
            elif "functionResponse" in part:
                fr = part["functionResponse"] or {}
                tool_responses.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(fr.get("name", "function_response")),
                        "content": json.dumps(fr.get("response") or {}, ensure_ascii=False),
                    }
                )

        if tool_responses:
            messages.extend(tool_responses)
        if role == "assistant" and tool_calls:
            messages.append(
                {
                    "role": "assistant",
                    "content": "\n".join(texts) if texts else None,
                    "tool_calls": tool_calls,
                }
            )
        elif texts:
            messages.append({"role": role, "content": "\n".join(texts)})

    req: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": stream,
    }

    gen_cfg = body.get("generationConfig") or body.get("generation_config") or {}
    if isinstance(gen_cfg, dict):
        if "temperature" in gen_cfg:
            req["temperature"] = gen_cfg["temperature"]
        if "topP" in gen_cfg:
            req["top_p"] = gen_cfg["topP"]
        if "maxOutputTokens" in gen_cfg:
            req["max_tokens"] = gen_cfg["maxOutputTokens"]
        if gen_cfg.get("stopSequences"):
            req["stop"] = gen_cfg["stopSequences"]

    # 工具声明转换
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list):
        oai_tools: list[dict[str, Any]] = []
        for tool_group in raw_tools:
            if not isinstance(tool_group, dict):
                continue
            decls = (
                tool_group.get("functionDeclarations")
                or tool_group.get("function_declarations")
                or []
            )
            for decl in decls:
                if not isinstance(decl, dict) or not decl.get("name"):
                    continue
                fn: dict[str, Any] = {
                    "name": decl["name"],
                    "parameters": decl.get("parameters") or {"type": "object", "properties": {}},
                }
                if decl.get("description"):
                    fn["description"] = decl["description"]
                oai_tools.append({"type": "function", "function": fn})
        if oai_tools:
            req["tools"] = oai_tools

    return req


def _map_gemini_finish_reason(finish_reason: str | None) -> str:
    if finish_reason == "length":
        return "MAX_TOKENS"
    return "STOP"


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": raw}


def openai_to_gemini_response(resp: dict[str, Any]) -> dict[str, Any]:
    """将 OpenAI 响应转换为 Gemini generateContent 响应格式。"""
    first = (resp.get("choices") or [{}])[0]
    message = first.get("message") or {}
    parts: list[dict[str, Any]] = []

    text = message.get("content")
    if isinstance(text, str) and text:
        parts.append({"text": text})

    for tc in message.get("tool_calls") or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        parts.append(
            {
                "functionCall": {
                    "name": str(fn.get("name", "")),
                    "args": _parse_args(fn.get("arguments")),
                }
            }
        )

    if not parts:
        parts.append({"text": ""})

    usage = resp.get("usage") or {}
    pt = int(usage.get("prompt_tokens", 0))
    ct = int(usage.get("completion_tokens", 0))
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": parts},
                "finishReason": _map_gemini_finish_reason(first.get("finish_reason")),
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": pt,
            "candidatesTokenCount": ct,
            "totalTokenCount": pt + ct,
        },
        "modelVersion": resp.get("model", "local"),
    }


def openai_sse_line_to_gemini_chunk(
    line: str, model: str
) -> tuple[str | None, str]:
    """将单行 OpenAI SSE 增量转换为 Gemini SSE 数据块，并返回 (sse_str, text_delta)。"""
    if not line.startswith("data:"):
        return None, ""
    raw = line[5:].strip()
    if not raw or raw == "[DONE]":
        return None, ""
    try:
        chunk = json.loads(raw)
    except json.JSONDecodeError:
        return None, ""

    choices = chunk.get("choices") or []
    if not choices:
        return None, ""

    choice = choices[0]
    delta = choice.get("delta") or {}
    text = delta.get("content") or ""
    finish = choice.get("finish_reason")
    if not text and not finish:
        return None, ""

    candidate: dict[str, Any] = {
        "content": {"role": "model", "parts": [{"text": text}]},
        "index": 0,
    }
    if finish:
        candidate["finishReason"] = _map_gemini_finish_reason(finish)

    payload = {
        "candidates": [candidate],
        "modelVersion": chunk.get("model") or model,
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n", text


def gemini_error_response(status_code: int, message: str) -> dict[str, Any]:
    """构造符合 Gemini REST 规范的错误响应体。"""
    status_name = {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        429: "RESOURCE_EXHAUSTED",
        503: "UNAVAILABLE",
    }.get(status_code, "INTERNAL")
    return {
        "error": {
            "code": status_code,
            "message": message,
            "status": status_name,
        }
    }
