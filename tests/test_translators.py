"""Anthropic / Gemini 协议转换器与流式状态机契约测试。"""

from __future__ import annotations

import json

from wirellm.translators import (
    AnthropicStreamTranslator,
    anthropic_to_openai_request,
    gemini_to_openai_request,
    openai_sse_line_to_gemini_chunk,
    openai_to_anthropic_response,
    openai_to_gemini_response,
)


def test_anthropic_request_with_tools_and_tool_results() -> None:
    body = {
        "model": "claude-sonnet-4-20250514",
        "system": [{"type": "text", "text": "You are a coding assistant."}],
        "max_tokens": 512,
        "stop_sequences": ["DONE"],
        "tools": [
            {
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            }
        ],
        "tool_choice": {"type": "tool", "name": "read_file"},
        "messages": [
            {"role": "user", "content": "Inspect README.md"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Sure, reading now."},
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "read_file",
                        "input": {"path": "README.md"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": "# WireLLM",
                    },
                    {"type": "text", "text": "Summarize it."},
                ],
            },
        ],
    }

    req = anthropic_to_openai_request(body)
    assert req["messages"][0] == {"role": "system", "content": "You are a coding assistant."}
    assert req["messages"][2]["role"] == "assistant"
    assert req["messages"][2]["tool_calls"][0]["id"] == "toolu_01"
    assert json.loads(req["messages"][2]["tool_calls"][0]["function"]["arguments"]) == {
        "path": "README.md"
    }
    assert req["messages"][3] == {
        "role": "tool",
        "tool_call_id": "toolu_01",
        "content": "# WireLLM",
    }
    assert req["messages"][4] == {"role": "user", "content": "Summarize it."}
    assert req["tools"][0]["function"]["name"] == "read_file"
    assert req["tool_choice"] == {"type": "function", "function": {"name": "read_file"}}
    assert req["stop"] == ["DONE"]


def test_openai_to_anthropic_response_with_thinking_and_tools() -> None:
    oai_resp = {
        "model": "qwen2.5-coder:14b",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "reasoning_content": "Need to check tests first.",
                    "content": "Let me inspect the test suite.",
                    "tool_calls": [
                        {
                            "id": "call_abc",
                            "type": "function",
                            "function": {
                                "name": "run_tests",
                                "arguments": '{"path": "tests/"}',
                            },
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 120, "completion_tokens": 45},
    }

    anth = openai_to_anthropic_response(oai_resp, "claude-sonnet-4-20250514")
    assert anth["stop_reason"] == "tool_use"
    assert anth["usage"] == {"input_tokens": 120, "output_tokens": 45}
    assert anth["content"][0] == {"type": "thinking", "thinking": "Need to check tests first."}
    assert anth["content"][1] == {"type": "text", "text": "Let me inspect the test suite."}
    assert anth["content"][2] == {
        "type": "tool_use",
        "id": "call_abc",
        "name": "run_tests",
        "input": {"path": "tests/"},
    }


def test_anthropic_stream_translator_thinking_text_and_tool_use() -> None:
    tr = AnthropicStreamTranslator(model="claude-test", msg_id="msg_test123")
    lines = [
        'data: {"choices":[{"delta":{"reasoning_content":"Plan..."},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"content":"Running tool"},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"bash","arguments":"{\\"cmd\\":"}}]},"finish_reason":null}]}',
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"ls\\"}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":22}}',
        "data: [DONE]",
    ]

    emitted: list[str] = []
    for line in lines:
        emitted.extend(tr.feed_line(line))

    joined = "".join(emitted)
    assert "event: message_start" in joined
    assert '"type": "thinking_delta"' in joined
    assert '"type": "text_delta"' in joined
    assert '"type": "input_json_delta"' in joined
    assert '"stop_reason": "tool_use"' in joined
    assert '"output_tokens": 22' in joined
    assert "event: message_stop" in joined
    assert tr.has_tool_calls is True

    summary = tr.summary_payload()
    assert summary["content"][0]["type"] == "thinking"
    assert summary["content"][1]["text"] == "Running tool"
    assert summary["content"][2]["input"] == {"cmd": "ls"}


def test_gemini_roundtrip_with_function_calling_and_stream() -> None:
    gem_req = {
        "systemInstruction": {"parts": [{"text": "Be concise."}]},
        "contents": [{"role": "user", "parts": [{"text": "Weather in Tokyo?"}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 256},
        "tools": [
            {
                "functionDeclarations": [
                    {
                        "name": "get_weather",
                        "description": "Lookup city weather",
                        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                    }
                ]
            }
        ],
    }

    oai_req = gemini_to_openai_request("gemini-2.5-flash", gem_req, stream=True)
    assert oai_req["stream"] is True
    assert oai_req["temperature"] == 0.2
    assert oai_req["max_tokens"] == 256
    assert oai_req["tools"][0]["function"]["name"] == "get_weather"

    oai_resp = {
        "model": "qwen2.5:7b",
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_w1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 30, "completion_tokens": 12},
    }
    gem_resp = openai_to_gemini_response(oai_resp)
    part = gem_resp["candidates"][0]["content"]["parts"][0]
    assert part == {"functionCall": {"name": "get_weather", "args": {"city": "Tokyo"}}}
    assert gem_resp["usageMetadata"]["totalTokenCount"] == 42

    sse, delta_txt = openai_sse_line_to_gemini_chunk(
        'data: {"model":"qwen2.5:7b","choices":[{"delta":{"content":"Sunny"},"finish_reason":null}]}',
        "gemini-2.5-flash",
    )
    assert sse is not None
    assert delta_txt == "Sunny"
    assert '"text": "Sunny"' in sse
