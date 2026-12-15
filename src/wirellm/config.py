"""WireLLM 运行时配置管理模块。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class EnginePreset:
    """内置本地推理引擎探测预设。"""

    name: str
    engine_type: str
    port: int

    def base_url(self, host: str) -> str:
        """生成引擎基础地址。"""
        return f"http://{host}:{self.port}"


DEFAULT_ENGINE_PRESETS: tuple[EnginePreset, ...] = (
    EnginePreset(name="ollama", engine_type="ollama", port=11434),
    EnginePreset(name="lmstudio", engine_type="openai_compatible", port=1234),
    EnginePreset(name="llamacpp", engine_type="openai_compatible", port=8080),
    EnginePreset(name="vllm", engine_type="openai_compatible", port=8000),
    EnginePreset(name="sglang", engine_type="openai_compatible", port=30000),
    EnginePreset(name="tabbyapi", engine_type="openai_compatible", port=5000),
    EnginePreset(name="localai", engine_type="openai_compatible", port=8080),
    EnginePreset(name="mlx", engine_type="openai_compatible", port=8081),
)


@dataclass
class Settings:
    """网关运行配置。"""

    host: str = "127.0.0.1"
    port: int = 8787
    db_path: str = str(Path.home() / ".wirellm" / "wirellm.db")
    api_key: str = ""
    backend_host: str = "127.0.0.1"
    request_timeout: float = 120.0
    probe_timeout: float = 1.5
    auto_discover: bool = True

    @classmethod
    def from_env(cls) -> Settings:
        """从环境变量加载配置。"""
        return cls(
            host=os.environ.get("WIRELLM_HOST", "127.0.0.1"),
            port=int(os.environ.get("WIRELLM_PORT", "8787")),
            db_path=os.environ.get(
                "WIRELLM_DB_PATH",
                str(Path.home() / ".wirellm" / "wirellm.db"),
            ),
            api_key=os.environ.get("WIRELLM_API_KEY", "").strip(),
            backend_host=os.environ.get("WIRELLM_BACKEND_HOST", "127.0.0.1"),
            request_timeout=float(os.environ.get("WIRELLM_REQUEST_TIMEOUT", "120.0")),
            probe_timeout=float(os.environ.get("WIRELLM_PROBE_TIMEOUT", "1.5")),
        )

    def default_engines(self) -> list[tuple[str, str, str]]:
        """返回带宿主地址的默认引擎清单。"""
        return [
            (preset.name, preset.engine_type, preset.base_url(self.backend_host))
            for preset in DEFAULT_ENGINE_PRESETS
        ]
