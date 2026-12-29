# Week 1：LLM 工程基础与结构化输出

**本周目标**：把 DeepSeek 当作可控、强类型、可观测的工程组件，而非聊天框。
**周产出 Demo**：CLI 智能代码/Commit 审查与结构化报告生成器（读取 `git diff`，并发评审并输出 JSON 报告）。

## 每日任务清单

- [x] **Day 1**：仓库骨架 + [`day01_stream_cli.py`](./day01_stream_cli.py)（流式思考/正文输出 + TTFT + 缓存命中 + 峰谷估算成本）
- [ ] **Day 2**：`day02_param_lab.py` — 对比 `temperature` / `top_p` / `system prompt` 与思考模式差异
- [ ] **Day 3**：`day03_structured_output.py` — DeepSeek JSON Output + Pydantic v2 `BugReport` + 自动重试
- [ ] **Day 4**：`shared/prompt_loader.py` — Jinja2 Prompt 模板与版本管理
- [ ] **Day 5**：升级 `shared/llm_client.py` — `AsyncOpenAI` + 并发限流 + `tenacity` 重试（跳过 401/402）
- [ ] **Day 6**：`code_reviewer/` — 周项目集成（读取 `git diff` 输出终端报告 + JSON）
- [ ] **Day 7**：补全 Mock 单测、边界处理并打标签 `git tag v0.1-week1`

## DeepSeek 本周避坑提示

- **Day 2 参数实验**：DeepSeek 思考模式下 `temperature` / `presence_penalty` / `frequency_penalty` 会被忽略。测试采样参数时务必传 `--no-thinking` 或 `extra_body={"thinking": {"type": "disabled"}}`。
- **Day 3 结构化输出**：使用 `response_format={"type": "json_object"}` 时，Prompt 中必须出现 `"json"` 字样并给出示例 Schema；若返回空白或校验失败，把错误信息回传重试。
- **闲时省钱**：北京时间工作日 18:00–09:00 / 12:00–14:00 及全天周末/节假日为 50% 闲时折扣，本 CLI 底部会自动提示当前费率档位。
