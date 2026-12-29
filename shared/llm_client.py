"""Shared OpenAI-compatible client factories and usage helpers for DeepSeek."""

from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

from shared.config import Settings


class UsageStats(BaseModel):
    """Token, cache, latency, and estimated cost metrics for a single turn."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    estimated_cost_usd: float = 0.0
    is_peak_rate: bool = False
    ttft_ms: float | None = None
    total_latency_ms: float = 0.0


class StreamResult(BaseModel):
    """Aggregated response and telemetry produced by a streaming LLM turn."""

    model: str
    thinking_enabled: bool
    reasoning_content: str = ""
    content: str = ""
    usage: UsageStats


def create_deepseek_client(settings: Settings | None = None) -> OpenAI:
    """Create a synchronous OpenAI-compatible client configured for DeepSeek."""
    cfg = settings or Settings.from_env()
    return OpenAI(
        api_key=cfg.require_api_key(),
        base_url=cfg.base_url,
    )


def create_async_deepseek_client(settings: Settings | None = None) -> AsyncOpenAI:
    """Create an asynchronous OpenAI-compatible client configured for DeepSeek."""
    cfg = settings or Settings.from_env()
    return AsyncOpenAI(
        api_key=cfg.require_api_key(),
        base_url=cfg.base_url,
    )


def build_thinking_kwargs(
    *,
    thinking: bool | None = None,
    reasoning_effort: str | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Build request kwargs for DeepSeek thinking mode toggle and effort."""
    cfg = settings or Settings.from_env(load_dotenv_file=False)
    use_thinking = cfg.thinking_enabled if thinking is None else thinking
    if use_thinking:
        effort = reasoning_effort or cfg.reasoning_effort
        return {
            "extra_body": {"thinking": {"type": "enabled"}},
            "reasoning_effort": effort,
        }
    return {
        "extra_body": {"thinking": {"type": "disabled"}},
    }


def extract_usage(usage_obj: Any) -> tuple[int, int, int, int]:
    """Extract (prompt, completion, total, cache_hit) tokens from an SDK usage object."""
    if usage_obj is None:
        return (0, 0, 0, 0)

    prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage_obj, "total_tokens", 0) or 0)

    cache_hit = getattr(usage_obj, "prompt_cache_hit_tokens", None)
    if cache_hit is None:
        details = getattr(usage_obj, "prompt_tokens_details", None)
        cache_hit = getattr(details, "cached_tokens", 0) if details is not None else 0

    return (prompt_tokens, completion_tokens, total_tokens, int(cache_hit or 0))
