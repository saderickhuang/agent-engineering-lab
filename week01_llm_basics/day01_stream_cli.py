"""Week 1 Day 1: DeepSeek Streaming Chat CLI with TTFT, Cache & Cost Telemetry.

Examples:
    # Single prompt (default deepseek-flash + thinking enabled)
    uv run python week01_llm_basics/day01_stream_cli.py "用 3 句话解释什么是 AI Agent"

    # Interactive multi-turn REPL (/clear, /exit)
    uv run python week01_llm_basics/day01_stream_cli.py

    # Disable thinking mode or switch to deepseek-v4-pro
    uv run python week01_llm_basics/day01_stream_cli.py --no-thinking "asyncio 限流示例"
    uv run python week01_llm_basics/day01_stream_cli.py --model deepseek-v4-pro "ReAct vs Workflow"
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from typing import Any

from openai import APIStatusError, OpenAI
from rich.console import Console

from shared import (
    Settings,
    StreamResult,
    UsageStats,
    build_thinking_kwargs,
    create_deepseek_client,
    estimate_cost_usd,
    extract_usage,
    is_peak_hour,
)

DEFAULT_SYSTEM_PROMPT = "You are a helpful AI engineering assistant. Answer concisely and clearly."


def stream_chat_turn(
    client: OpenAI,
    messages: list[dict[str, Any]],
    *,
    model: str,
    thinking: bool,
    reasoning_effort: str = "high",
    on_reasoning: Callable[[str], None] | None = None,
    on_content: Callable[[str], None] | None = None,
    peak_rate: bool | None = None,
) -> StreamResult:
    """Execute one streaming chat completion turn and return aggregated content & telemetry."""
    start = time.perf_counter()
    ttft_ms: float | None = None
    reasoning_parts: list[str] = []
    content_parts: list[str] = []

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    cache_hit_tokens = 0

    request_kwargs = build_thinking_kwargs(
        thinking=thinking,
        reasoning_effort=reasoning_effort,
    )
    stream = client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore[arg-type]
        stream=True,
        stream_options={"include_usage": True},
        **request_kwargs,
    )

    for chunk in stream:
        # Check usage BEFORE skipping chunks with empty choices:
        # OpenAI-compatible streams emit usage on the final chunk with choices=[].
        usage_obj = getattr(chunk, "usage", None)
        if usage_obj is not None:
            prompt_tokens, completion_tokens, total_tokens, cache_hit_tokens = extract_usage(
                usage_obj
            )

        if not getattr(chunk, "choices", None):
            continue

        delta = chunk.choices[0].delta
        reasoning_delta = getattr(delta, "reasoning_content", None) or ""
        if reasoning_delta:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start) * 1000
            reasoning_parts.append(reasoning_delta)
            if on_reasoning is not None:
                on_reasoning(reasoning_delta)

        content_delta = getattr(delta, "content", None) or ""
        if content_delta:
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - start) * 1000
            content_parts.append(content_delta)
            if on_content is not None:
                on_content(content_delta)

    total_latency_ms = (time.perf_counter() - start) * 1000
    use_peak = is_peak_hour() if peak_rate is None else peak_rate
    cache_miss_tokens = max(prompt_tokens - cache_hit_tokens, 0)
    cost_usd = estimate_cost_usd(
        model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_hit_tokens=cache_hit_tokens,
        peak=use_peak,
    )

    return StreamResult(
        model=model,
        thinking_enabled=thinking,
        reasoning_content="".join(reasoning_parts),
        content="".join(content_parts),
        usage=UsageStats(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens or (prompt_tokens + completion_tokens),
            cache_hit_tokens=cache_hit_tokens,
            cache_miss_tokens=cache_miss_tokens,
            estimated_cost_usd=cost_usd,
            is_peak_rate=use_peak,
            ttft_ms=ttft_ms,
            total_latency_ms=total_latency_ms,
        ),
    )


def _format_metrics_footer(result: StreamResult) -> str:
    usage = result.usage
    mode_label = "thinking" if result.thinking_enabled else "non-thinking"
    rate_label = "peak" if usage.is_peak_rate else "off-peak 50% off"
    ttft_str = f"{usage.ttft_ms:.0f}ms" if usage.ttft_ms is not None else "n/a"
    return (
        f"[model={result.model} | mode={mode_label} | TTFT={ttft_str} | "
        f"total={usage.total_latency_ms:.0f}ms | tokens: in={usage.prompt_tokens} "
        f"(cache_hit={usage.cache_hit_tokens}), out={usage.completion_tokens} | "
        f"est_cost=${usage.estimated_cost_usd:.6f} ({rate_label})]"
    )


def _run_and_render_turn(
    client: OpenAI,
    console: Console,
    messages: list[dict[str, Any]],
    *,
    model: str,
    thinking: bool,
    reasoning_effort: str,
    hide_thinking: bool,
) -> StreamResult:
    reasoning_started = False
    content_started = False

    def on_reasoning(text: str) -> None:
        nonlocal reasoning_started
        if hide_thinking:
            return
        if not reasoning_started:
            console.print("[Thinking]", style="dim cyan", end="\n")
            reasoning_started = True
        console.print(text, style="dim cyan", end="", markup=False, soft_wrap=True)

    def on_content(text: str) -> None:
        nonlocal content_started
        if not content_started:
            if reasoning_started:
                console.print("\n", end="")
            content_started = True
        console.print(text, end="", markup=False, soft_wrap=True)

    result = stream_chat_turn(
        client,
        messages,
        model=model,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        on_reasoning=on_reasoning,
        on_content=on_content,
    )
    console.print()
    console.print(_format_metrics_footer(result), style="dim green", markup=False)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="DeepSeek streaming chat CLI with thinking display and cost metrics."
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Single prompt to run. Omit to enter interactive multi-turn mode.",
    )
    parser.add_argument(
        "--model",
        help="Override DEEPSEEK_MODEL (e.g. deepseek-flash, deepseek-v4-pro).",
    )
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Disable DeepSeek thinking mode for lower latency or parameter experiments.",
    )
    parser.add_argument(
        "--effort",
        choices=["low", "high", "max"],
        help="Override DEEPSEEK_REASONING_EFFORT when thinking mode is enabled.",
    )
    parser.add_argument(
        "--system",
        default=DEFAULT_SYSTEM_PROMPT,
        help="Custom system prompt.",
    )
    parser.add_argument(
        "--hide-thinking",
        action="store_true",
        help="Hide reasoning_content tokens while keeping thinking mode enabled.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console()

    try:
        settings = Settings.from_env()
        client = create_deepseek_client(settings)
    except ValueError as exc:
        console.print(f"[配置错误] {exc}", style="bold red", markup=False)
        return 1

    model = args.model or settings.model
    thinking = False if args.no_thinking else settings.thinking_enabled
    effort = args.effort or settings.reasoning_effort
    messages: list[dict[str, Any]] = [{"role": "system", "content": args.system}]

    def handle_api_error(exc: APIStatusError) -> int:
        if exc.status_code == 401:
            console.print(
                "[认证失败 HTTP 401] DEEPSEEK_API_KEY 无效或已失效，请检查 .env 配置。",
                style="bold red",
                markup=False,
            )
        elif exc.status_code == 402:
            console.print(
                "[余额不足 HTTP 402] 请前往 https://platform.deepseek.com/ 检查账户余额。",
                style="bold red",
                markup=False,
            )
        else:
            console.print(
                f"[API 错误 HTTP {exc.status_code}] {exc.message}",
                style="bold red",
                markup=False,
            )
        return 1

    if args.prompt:
        messages.append({"role": "user", "content": args.prompt})
        try:
            _run_and_render_turn(
                client,
                console,
                messages,
                model=model,
                thinking=thinking,
                reasoning_effort=effort,
                hide_thinking=args.hide_thinking,
            )
        except APIStatusError as exc:
            return handle_api_error(exc)
        return 0

    console.print(
        f"DeepSeek Stream CLI ({model}, thinking={'on' if thinking else 'off'}). "
        "输入 /clear 清空历史，输入 /exit 退出。",
        style="bold",
        markup=False,
    )
    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\nBye!", style="dim")
            break

        if not user_text:
            continue
        if user_text in {"/exit", "/quit"}:
            console.print("Bye!", style="dim")
            break
        if user_text == "/clear":
            messages = [{"role": "system", "content": args.system}]
            console.print("已清空对话历史。", style="dim")
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            result = _run_and_render_turn(
                client,
                console,
                messages,
                model=model,
                thinking=thinking,
                reasoning_effort=effort,
                hide_thinking=args.hide_thinking,
            )
        except APIStatusError as exc:
            messages.pop()
            handle_api_error(exc)
            continue

        messages.append({"role": "assistant", "content": result.content})

    return 0


if __name__ == "__main__":
    sys.exit(main())
