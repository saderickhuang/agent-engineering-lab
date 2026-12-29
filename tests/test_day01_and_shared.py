"""Offline unit tests for shared DeepSeek utilities and Week 1 Day 1 CLI."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from shared.config import PLACEHOLDER_API_KEY, Settings
from shared.llm_client import build_thinking_kwargs, extract_usage
from shared.pricing import estimate_cost_usd, is_peak_hour
from week01_llm_basics.day01_stream_cli import stream_chat_turn


class TestSettings:
    def test_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for key in (
            "DEEPSEEK_API_KEY",
            "DEEPSEEK_BASE_URL",
            "DEEPSEEK_MODEL",
            "DEEPSEEK_PRO_MODEL",
            "DEEPSEEK_THINKING",
            "DEEPSEEK_REASONING_EFFORT",
        ):
            monkeypatch.delenv(key, raising=False)

        cfg = Settings.from_env(load_dotenv_file=False)
        assert cfg.base_url == "https://api.deepseek.com"
        assert cfg.model == "deepseek-flash"
        assert cfg.pro_model == "deepseek-v4-pro"
        assert cfg.thinking == "enabled"
        assert cfg.thinking_enabled is True
        assert cfg.reasoning_effort == "high"

    def test_env_overrides(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-real-test-key")
        monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://custom.example/v1")
        monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4-pro")
        monkeypatch.setenv("DEEPSEEK_THINKING", "disabled")
        monkeypatch.setenv("DEEPSEEK_REASONING_EFFORT", "max")

        cfg = Settings.from_env(load_dotenv_file=False)
        assert cfg.require_api_key() == "sk-real-test-key"
        assert cfg.base_url == "https://custom.example/v1"
        assert cfg.model == "deepseek-v4-pro"
        assert cfg.thinking_enabled is False
        assert cfg.reasoning_effort == "max"

    @pytest.mark.parametrize("bad_key", ["", PLACEHOLDER_API_KEY])
    def test_require_api_key_rejects_missing_or_placeholder(self, bad_key: str) -> None:
        cfg = Settings(api_key=bad_key)
        with pytest.raises(ValueError, match="DEEPSEEK_API_KEY"):
            cfg.require_api_key()


class TestThinkingKwargs:
    def test_enabled_includes_effort_and_extra_body(self) -> None:
        kwargs = build_thinking_kwargs(thinking=True, reasoning_effort="max")
        assert kwargs == {
            "extra_body": {"thinking": {"type": "enabled"}},
            "reasoning_effort": "max",
        }

    def test_disabled_omits_reasoning_effort(self) -> None:
        kwargs = build_thinking_kwargs(thinking=False, reasoning_effort="max")
        assert kwargs == {"extra_body": {"thinking": {"type": "disabled"}}}
        assert "reasoning_effort" not in kwargs


class TestPricing:
    @pytest.mark.parametrize(
        ("dt", "expected"),
        [
            # Wednesday 02:00 UTC (10:00 UTC+8) -> peak
            (datetime(2026, 12, 30, 2, 0, tzinfo=UTC), True),
            # Wednesday 08:00 UTC (16:00 UTC+8) -> peak
            (datetime(2026, 12, 30, 8, 0, tzinfo=UTC), True),
            # Wednesday 04:30 UTC (12:30 UTC+8 lunch) -> off-peak
            (datetime(2026, 12, 30, 4, 30, tzinfo=UTC), False),
            # Wednesday 12:00 UTC (20:00 UTC+8 evening) -> off-peak
            (datetime(2026, 12, 30, 12, 0, tzinfo=UTC), False),
            # Saturday 02:00 UTC -> off-peak
            (datetime(2026, 12, 26, 2, 0, tzinfo=UTC), False),
        ],
    )
    def test_is_peak_hour(self, dt: datetime, expected: bool) -> None:
        assert is_peak_hour(dt) is expected

    def test_estimate_cost_usd_flash_off_peak_with_cache(self) -> None:
        # 1M prompt (500k cache hit + 500k miss) + 1M completion on deepseek-flash off-peak
        # (500k*0.003 + 500k*0.15 + 1M*0.60) / 1M = 0.0015 + 0.075 + 0.60 = 0.6765
        cost = estimate_cost_usd(
            "deepseek-flash",
            prompt_tokens=1_000_000,
            completion_tokens=1_000_000,
            cache_hit_tokens=500_000,
            peak=False,
        )
        assert cost == pytest.approx(0.6765)

    def test_estimate_cost_usd_pro_peak_with_cache(self) -> None:
        # 1M prompt (250k hit + 750k miss) + 500k completion on deepseek-v4-pro peak
        # (250k*0.044 + 750k*1.32 + 500k*3.96) / 1M = 0.011 + 0.99 + 1.98 = 2.981
        cost = estimate_cost_usd(
            "deepseek-v4-pro",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            cache_hit_tokens=250_000,
            peak=True,
        )
        assert cost == pytest.approx(2.981)

    def test_estimate_cost_usd_unknown_model_returns_zero(self) -> None:
        assert estimate_cost_usd("unknown-model", 1000, 1000, peak=False) == 0.0


class TestExtractUsage:
    def test_prefers_prompt_cache_hit_tokens(self) -> None:
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            prompt_cache_hit_tokens=60,
            prompt_tokens_details=SimpleNamespace(cached_tokens=10),
        )
        assert extract_usage(usage) == (100, 40, 140, 60)

    def test_falls_back_to_prompt_tokens_details(self) -> None:
        usage = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=40,
            total_tokens=140,
            prompt_tokens_details=SimpleNamespace(cached_tokens=25),
        )
        assert extract_usage(usage) == (100, 40, 140, 25)


class TestStreamChatTurn:
    def test_streams_reasoning_content_and_final_usage_chunk(self) -> None:
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(reasoning_content="先思考一下", content=None)
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(reasoning_content="。", content="")
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(reasoning_content=None, content="你好")
                    )
                ],
                usage=None,
            ),
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(reasoning_content=None, content="世界！")
                    )
                ],
                usage=None,
            ),
            # Final OpenAI-compatible usage-only chunk has empty choices
            SimpleNamespace(
                choices=[],
                usage=SimpleNamespace(
                    prompt_tokens=1000,
                    completion_tokens=200,
                    total_tokens=1200,
                    prompt_cache_hit_tokens=400,
                ),
            ),
        ]

        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = iter(chunks)

        seen_reasoning: list[str] = []
        seen_content: list[str] = []

        result = stream_chat_turn(
            mock_client,
            [{"role": "user", "content": "hi"}],
            model="deepseek-flash",
            thinking=True,
            reasoning_effort="high",
            on_reasoning=seen_reasoning.append,
            on_content=seen_content.append,
            peak_rate=False,
        )

        mock_client.chat.completions.create.assert_called_once_with(
            model="deepseek-flash",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"thinking": {"type": "enabled"}},
            reasoning_effort="high",
        )

        assert result.reasoning_content == "先思考一下。"
        assert result.content == "你好世界！"
        assert seen_reasoning == ["先思考一下", "。"]
        assert seen_content == ["你好", "世界！"]
        assert result.usage.ttft_ms is not None
        assert result.usage.total_latency_ms >= result.usage.ttft_ms
        assert result.usage.prompt_tokens == 1000
        assert result.usage.completion_tokens == 200
        assert result.usage.total_tokens == 1200
        assert result.usage.cache_hit_tokens == 400
        assert result.usage.cache_miss_tokens == 600
        expected_cost = (400 * 0.003 + 600 * 0.15 + 200 * 0.60) / 1_000_000
        assert result.usage.estimated_cost_usd == pytest.approx(expected_cost)
