"""Anthropic Messages API <-> OpenAI Chat Completions 双向协议转换器（支持 Tool Calling 与流式 SSE）。"""

from __future__ import annotations

import json
import uuid
from typing import Any


def _extract_text_from_blocks(content: Any) -> str:
    """从 Anthropic 字符串或内容块列表中提取纯文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif "text" in block and block.get("type") != "thinking":
                    parts.append(str(block["text"]))
        return "\n".join(p for p in parts if p)
    return str(content) if content is not None else ""


def _convert_tool_result_content(content: Any) -> str:
    """将 Anthropic tool_result 的 content 字段转为字符串。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text = _extract_text_from_blocks(content)
        if text:
            return text
        return json.dumps(content, ensure_ascii=False)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def anthropic_to_openai_request(body: dict[str, Any]) -> dict[str, Any]:
    """将 Anthropic /v1/messages 请求转换为 OpenAI /v1/chat/completions 格式。"""
    messages: list[dict[str, Any]] = []

    system_prompt = body.get("system")
    if isinstance(system_prompt, str) and system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    elif isinstance(system_prompt, list):
        sys_text = _extract_text_from_blocks(system_prompt)
        if sys_text:
            messages.append({"role": "system", "content": sys_text})

    for msg in body.get("messages", []):
        role = msg.get("role", "user")
        raw_content = msg.get("content", "")

        if isinstance(raw_content, str):
            messages.append({"role": role, "content": raw_content})
            continue

        if not isinstance(raw_content, list):
            messages.append({"role": role, "content": str(raw_content)})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in raw_content:
                if not isinstance(block, dict):
                    text_parts.append(str(block))
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "tool_use":
                    tool_input = block.get("input", {})
                    args_str = (
                        tool_input
                        if isinstance(tool_input, str)
                        else json.dumps(tool_input, ensure_ascii=False)
                    )
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or f"call_{uuid.uuid4().hex[:12]}"),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name", "")),
                                "arguments": args_str,
                            },
                        }
                    )
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": "\n".join(text_parts) if text_parts else (None if tool_calls else ""),
            }
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)
            continue

        # user 消息：可能包含 tool_result、text、image 等混合块
        user_content_parts: list[dict[str, Any]] = []
        plain_texts: list[str] = []
        has_image = False

        for block in raw_content:
            if not isinstance(block, dict):
                plain_texts.append(str(block))
                user_content_parts.append({"type": "text", "text": str(block)})
                continue
            btype = block.get("type")
            if btype == "tool_result":
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(block.get("tool_use_id", "")),
                        "content": _convert_tool_result_content(block.get("content")),
                    }
                )
            elif btype == "text":
                txt = str(block.get("text", ""))
                plain_texts.append(txt)
                user_content_parts.append({"type": "text", "text": txt})
            elif btype == "image":
                source = block.get("source") or {}
                if source.get("type") == "base64":
                    media_type = source.get("media_type", "image/png")
                    data = source.get("data", "")
                    user_content_parts.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{media_type};base64,{data}"},
                        }
                    )
                    has_image = True
                elif source.get("type") == "url" and source.get("url"):
                    user_content_parts.append(
                        {"type": "image_url", "image_url": {"url": source["url"]}}
                    )
                    has_image = True

        if has_image:
            messages.append({"role": role, "content": user_content_parts})
        elif plain_texts:
            messages.append({"role": role, "content": "\n".join(plain_texts)})

    req: dict[str, Any] = {
        "model": body.get("model", ""),
        "messages": messages,
        "stream": bool(body.get("stream", False)),
    }

    for key in ("max_tokens", "temperature", "top_p"):
        if key in body and body[key] is not None:
            req[key] = body[key]
    if body.get("stop_sequences"):
        req["stop"] = body["stop_sequences"]

    # 工具定义转换
    raw_tools = body.get("tools")
    if isinstance(raw_tools, list) and raw_tools:
        oai_tools: list[dict[str, Any]] = []
        for tool in raw_tools:
            if not isinstance(tool, dict) or not tool.get("name"):
                continue
            fn: dict[str, Any] = {
                "name": tool["name"],
                "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
            }
            if tool.get("description"):
                fn["description"] = tool["description"]
            oai_tools.append({"type": "function", "function": fn})
        if oai_tools:
            req["tools"] = oai_tools

    # tool_choice 转换
    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        tc_type = tc.get("type")
        if tc_type == "auto":
            req["tool_choice"] = "auto"
        elif tc_type == "none":
            req["tool_choice"] = "none"
        elif tc_type == "any":
            req["tool_choice"] = "required"
        elif tc_type == "tool" and tc.get("name"):
            req["tool_choice"] = {
                "type": "function",
                "function": {"name": tc["name"]},
            }

    return req


def _map_finish_reason(finish_reason: str | None, has_tools: bool) -> str:
    """将 OpenAI finish_reason 映射为 Anthropic stop_reason。"""
    if has_tools or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    return "end_turn"


def _parse_json_args(raw_args: Any) -> dict[str, Any]:
    """安全解析工具参数 JSON 字符串。"""
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str) or not raw_args.strip():
        return {}
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {"raw": raw_args}


def openai_to_anthropic_response(resp: dict[str, Any], req_model: str) -> dict[str, Any]:
    """将 OpenAI 同步响应转换为 Anthropic Messages 响应（含 thinking 与 tool_use）。"""
    first = (resp.get("choices") or [{}])[0]
    message = first.get("message") or {}
    content_blocks: list[dict[str, Any]] = []

    reasoning = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(reasoning, str) and reasoning:
        content_blocks.append({"type": "thinking", "thinking": reasoning})

    text = message.get("content")
    if isinstance(text, str) and text:
        content_blocks.append({"type": "text", "text": text})

    tool_calls = message.get("tool_calls") or []
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        content_blocks.append(
            {
                "type": "tool_use",
                "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:16]}"),
                "name": str(fn.get("name", "")),
                "input": _parse_json_args(fn.get("arguments")),
            }
        )

    if not content_blocks:
        content_blocks.append({"type": "text", "text": ""})

    usage = resp.get("usage") or {}
    return {
        "id": f"msg_{uuid.uuid4().hex[:20]}",
        "type": "message",
        "role": "assistant",
        "model": req_model or resp.get("model", "local"),
        "content": content_blocks,
        "stop_reason": _map_finish_reason(first.get("finish_reason"), bool(tool_calls)),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens", 0)),
            "output_tokens": int(usage.get("completion_tokens", 0)),
        },
    }


def anthropic_error_response(status_code: int, message: str) -> dict[str, Any]:
    """构造符合 Anthropic 规范的错误响应体。"""
    err_type = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        429: "rate_limit_error",
        529: "overloaded_error",
    }.get(status_code, "api_error")
    return {
        "type": "error",
        "error": {
            "type": err_type,
            "message": message,
        },
    }


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class AnthropicStreamTranslator:
    """有状态的 OpenAI SSE -> Anthropic Messages SSE 流式转换器。

    支持 reasoning_content (thinking_delta)、正文 (text_delta) 及 tool_calls (input_json_delta)
    的多内容块平滑切换，并汇总输出用于抓包日志。
    """

    def __init__(self, model: str, msg_id: str | None = None) -> None:
        self.model = model
        self.msg_id = msg_id or f"msg_{uuid.uuid4().hex[:20]}"
        self.started = False
        self.finished = False
        self._next_block_index = 0
        self._active_block_type: str | None = None
        self._active_block_index: int | None = None
        self._active_tool_oai_index: int | None = None
        self._tool_blocks: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.text_parts: list[str] = []
        self.thinking_parts: list[str] = []

    @property
    def has_tool_calls(self) -> bool:
        """本次流式输出是否包含工具调用。"""
        return bool(self._tool_blocks)

    def _ensure_started(self, events: list[str]) -> None:
        if not self.started:
            self.started = True
            events.append(
                _sse_event(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": self.msg_id,
                            "type": "message",
                            "role": "assistant",
                            "model": self.model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {
                                "input_tokens": self.prompt_tokens,
                                "output_tokens": 0,
                            },
                        },
                    },
                )
            )

    def _close_active_block(self, events: list[str]) -> None:
        if self._active_block_index is not None:
            events.append(
                _sse_event(
                    "content_block_stop",
                    {"type": "content_block_stop", "index": self._active_block_index},
                )
            )
            self._active_block_index = None
            self._active_block_type = None
            self._active_tool_oai_index = None

    def _open_block(self, events: list[str], block_type: str, content_block: dict[str, Any]) -> int:
        self._close_active_block(events)
        idx = self._next_block_index
        self._next_block_index += 1
        self._active_block_index = idx
        self._active_block_type = block_type
        events.append(
            _sse_event(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": content_block,
                },
            )
        )
        return idx

    def feed_line(self, line: str) -> list[str]:
        """消费一行 OpenAI SSE 数据并返回对应的 Anthropic SSE 事件列表。"""
        if not line.startswith("data:"):
            return []
        raw = line[5:].strip()
        if not raw:
            return []
        if raw == "[DONE]":
            return self.finalize()

        try:
            chunk = json.loads(raw)
        except json.JSONDecodeError:
            return []

        usage = chunk.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens"):
                self.prompt_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens"):
                self.completion_tokens = int(usage["completion_tokens"])

        choices = chunk.get("choices") or []
        if not choices:
            return []

        choice = choices[0]
        delta = choice.get("delta") or {}
        if choice.get("finish_reason"):
            self.finish_reason = choice["finish_reason"]

        events: list[str] = []

        # 1. Thinking / Reasoning 增量
        reasoning = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reasoning, str) and reasoning:
            self._ensure_started(events)
            if self._active_block_type != "thinking":
                self._open_block(events, "thinking", {"type": "thinking", "thinking": ""})
            self.thinking_parts.append(reasoning)
            events.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._active_block_index,
                        "delta": {"type": "thinking_delta", "thinking": reasoning},
                    },
                )
            )

        # 2. 正文文本增量
        text = delta.get("content")
        if isinstance(text, str) and text:
            self._ensure_started(events)
            if self._active_block_type != "text":
                self._open_block(events, "text", {"type": "text", "text": ""})
            self.text_parts.append(text)
            events.append(
                _sse_event(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._active_block_index,
                        "delta": {"type": "text_delta", "text": text},
                    },
                )
            )

        # 3. Tool Calls 流式增量
        tool_deltas = delta.get("tool_calls") or []
        for td in tool_deltas:
            if not isinstance(td, dict):
                continue
            self._ensure_started(events)
            oai_idx = int(td.get("index", 0))
            fn = td.get("function") or {}

            if oai_idx not in self._tool_blocks:
                tool_id = str(td.get("id") or f"toolu_{uuid.uuid4().hex[:16]}")
                tool_name = str(fn.get("name", ""))
                block_idx = self._open_block(
                    events,
                    "tool_use",
                    {"type": "tool_use", "id": tool_id, "name": tool_name, "input": {}},
                )
                self._active_tool_oai_index = oai_idx
                self._tool_blocks[oai_idx] = {
                    "block_index": block_idx,
                    "id": tool_id,
                    "name": tool_name,
                    "arguments": [],
                }
            elif self._active_tool_oai_index != oai_idx:
                # 同一工具块继续收到增量（理论上按 index 顺序到达）
                self._active_block_index = self._tool_blocks[oai_idx]["block_index"]
                self._active_block_type = "tool_use"
                self._active_tool_oai_index = oai_idx

            arg_piece = fn.get("arguments")
            if isinstance(arg_piece, str) and arg_piece:
                self._tool_blocks[oai_idx]["arguments"].append(arg_piece)
                events.append(
                    _sse_event(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": self._tool_blocks[oai_idx]["block_index"],
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": arg_piece,
                            },
                        },
                    )
                )

        return events

    def finalize(self) -> list[str]:
        """结束流并输出收尾事件（幂等）。"""
        if self.finished:
            return []
        self.finished = True
        events: list[str] = []
        if not self.started:
            self._ensure_started(events)
        self._close_active_block(events)

        output_tokens = self.estimated_output_tokens()
        stop_reason = _map_finish_reason(self.finish_reason, self.has_tool_calls)
        events.append(
            _sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": output_tokens},
                },
            )
        )
        events.append(_sse_event("message_stop", {"type": "message_stop"}))
        return events

    def estimated_output_tokens(self) -> int:
        """返回上游上报的输出 token 数，若上游未返回则按字符数估算。"""
        if self.completion_tokens > 0:
            return self.completion_tokens
        total_chars = sum(len(s) for s in self.text_parts) + sum(
            len(s) for s in self.thinking_parts
        )
        for tb in self._tool_blocks.values():
            total_chars += len(tb["name"]) + sum(len(a) for a in tb["arguments"])
        return max(1, total_chars // 4) if total_chars > 0 else 0

    def summary_payload(self) -> dict[str, Any]:
        """构造写入抓包日志的结构化响应摘要。"""
        content_blocks: list[dict[str, Any]] = []
        if self.thinking_parts:
            content_blocks.append({"type": "thinking", "thinking": "".join(self.thinking_parts)})
        if self.text_parts:
            content_blocks.append({"type": "text", "text": "".join(self.text_parts)})
        for tb in self._tool_blocks.values():
            content_blocks.append(
                {
                    "type": "tool_use",
                    "id": tb["id"],
                    "name": tb["name"],
                    "input": _parse_json_args("".join(tb["arguments"])),
                }
            )
        return {
            "id": self.msg_id,
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content_blocks,
            "stop_reason": _map_finish_reason(self.finish_reason, self.has_tool_calls),
            "streamed": True,
        }
