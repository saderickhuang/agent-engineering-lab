"""Official DeepSeek pricing estimator with peak/off-peak and cache hit support."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel


class ModelPrice(BaseModel):
    """Pricing in USD per 1M tokens."""

    input_cache_hit: float
    input_cache_miss: float
    output: float


# Source: https://api-docs.deepseek.com/quick_start/pricing/
DEEPSEEK_PRICING: dict[str, dict[str, ModelPrice]] = {
    "deepseek-flash": {
        "off_peak": ModelPrice(input_cache_hit=0.003, input_cache_miss=0.15, output=0.60),
        "peak": ModelPrice(input_cache_hit=0.006, input_cache_miss=0.30, output=1.20),
    },
    "deepseek-v4-pro": {
        "off_peak": ModelPrice(input_cache_hit=0.022, input_cache_miss=0.66, output=1.98),
        "peak": ModelPrice(input_cache_hit=0.044, input_cache_miss=1.32, output=3.96),
    },
}

_PEAK_UTC_HOURS = frozenset({1, 2, 3, 6, 7, 8, 9})


def is_peak_hour(now_utc: datetime | None = None) -> bool:
    """Return True during DeepSeek peak billing hours.

    Peak hours are Monday-Friday 01:00-04:00 and 06:00-10:00 UTC
    (09:00-12:00 and 14:00-18:00 UTC+8).
    Note: Chinese public holidays are billed at off-peak rates even on weekdays;
    pass ``peak=False`` explicitly to ``estimate_cost_usd`` when desired.
    """
    current = now_utc or datetime.now(UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)
    else:
        current = current.astimezone(UTC)

    return current.weekday() < 5 and current.hour in _PEAK_UTC_HOURS


def estimate_cost_usd(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_hit_tokens: int = 0,
    *,
    peak: bool | None = None,
) -> float:
    """Estimate request cost in USD. Returns 0.0 for unknown models."""
    tiers = DEEPSEEK_PRICING.get(model)
    if tiers is None:
        return 0.0

    use_peak = is_peak_hour() if peak is None else peak
    price = tiers["peak" if use_peak else "off_peak"]

    clamped_prompt = max(prompt_tokens, 0)
    clamped_cache_hit = min(max(cache_hit_tokens, 0), clamped_prompt)
    cache_miss_tokens = clamped_prompt - clamped_cache_hit
    clamped_completion = max(completion_tokens, 0)

    return (
        clamped_cache_hit * price.input_cache_hit
        + cache_miss_tokens * price.input_cache_miss
        + clamped_completion * price.output
    ) / 1_000_000
