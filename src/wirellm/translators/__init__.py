"""多协议请求与响应转换器（Anthropic Messages / Gemini <-> OpenAI Chat Completions）。"""

from wirellm.translators.anthropic import (
    AnthropicStreamTranslator,
    anthropic_error_response,
    anthropic_to_openai_request,
    openai_to_anthropic_response,
)
from wirellm.translators.gemini import (
    gemini_error_response,
    gemini_to_openai_request,
    openai_sse_line_to_gemini_chunk,
    openai_to_gemini_response,
)

__all__ = [
    "AnthropicStreamTranslator",
    "anthropic_error_response",
    "anthropic_to_openai_request",
    "gemini_error_response",
    "gemini_to_openai_request",
    "openai_sse_line_to_gemini_chunk",
    "openai_to_anthropic_response",
    "openai_to_gemini_response",
]
