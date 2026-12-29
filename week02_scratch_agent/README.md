# Week 2：Tool Use 与从零手写 Agent Loop

**本周目标**：不依赖任何 Agent 框架，吃透 `LLM 决策 → 工具执行 → 观察结果 → 循环` 的第一性原理。
**周产出 Demo**：**Mini Coding Assistant CLI Agent**（探索仓库、读取代码、精准编辑、跑 `pytest` 并根据报错自动修复）。

完整任务见 [`../ROADMAP.md`](../ROADMAP.md#week-2tool-use-与从零手写你的第一个-agent-loop不依赖框架)。

> **DeepSeek 关键规则（必读）**：
> 在开启思考模式且请求包含 `tools` 参数时，**每一轮 assistant 消息的 `reasoning_content` 都必须原样回传到后续请求的 `messages` 列表中**（例如 `messages.append(response.choices[0].message)`，或手动保留 `reasoning_content` 字段），否则 DeepSeek API 会返回 **HTTP 400**。
