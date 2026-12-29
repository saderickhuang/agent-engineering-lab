"""Environment-based configuration for the DeepSeek Agent Engineering Lab."""

from __future__ import annotations

import os
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PLACEHOLDER_API_KEY = "sk-your-deepseek-api-key-here"

ThinkingMode = Literal["enabled", "disabled"]
ReasoningEffort = Literal["low", "high", "max"]


class Settings(BaseModel):
    """Typed runtime settings loaded from environment variables or .env."""

    api_key: str = Field(default="")
    base_url: str = Field(default="https://api.deepseek.com")
    model: str = Field(default="deepseek-flash")
    pro_model: str = Field(default="deepseek-v4-pro")
    thinking: ThinkingMode = Field(default="enabled")
    reasoning_effort: ReasoningEffort = Field(default="high")

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> Settings:
        """Load settings from process environment (optionally loading .env first)."""
        if load_dotenv_file:
            load_dotenv()

        thinking_raw = os.getenv("DEEPSEEK_THINKING", "enabled").strip().lower()
        effort_raw = os.getenv("DEEPSEEK_REASONING_EFFORT", "high").strip().lower()

        return cls(
            api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").strip(),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash").strip(),
            pro_model=os.getenv("DEEPSEEK_PRO_MODEL", "deepseek-v4-pro").strip(),
            thinking=thinking_raw,  # type: ignore[arg-type]
            reasoning_effort=effort_raw,  # type: ignore[arg-type]
        )

    @property
    def thinking_enabled(self) -> bool:
        """Return True when DeepSeek thinking mode is enabled."""
        return self.thinking == "enabled"

    def require_api_key(self) -> str:
        """Return the configured API key or raise an actionable ValueError."""
        if not self.api_key or self.api_key == PLACEHOLDER_API_KEY:
            raise ValueError(
                "未配置有效的 DEEPSEEK_API_KEY。请先复制 .env.example 为 .env，"
                "并在 https://platform.deepseek.com/api_keys 申请后填入真实密钥。"
            )
        return self.api_key
