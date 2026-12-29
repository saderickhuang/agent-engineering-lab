# Week 6：生产级编排框架 — LangGraph

**本周目标**：掌握 `StateGraph` 状态机、Checkpointer 断点持久化与 Time-Travel、Human-in-the-Loop 审批流（HITL）以及 FastAPI SSE 流式接口。
**周产出 Demo**：**带人工审批流的智能数据分析 / 工单处理 Agent 服务**。

完整任务见 [`../ROADMAP.md`](../ROADMAP.md#week-6生产级编排框架实战--langgraph状态机持久化与-hitl)。

> **安装本周依赖**：`uv sync --extra langgraph --group dev`
>
> **DeepSeek 提示**：使用 `ChatOpenAI(base_url="https://api.deepseek.com", ...)` 接入时，务必验证工具调用多轮消息中 `reasoning_content` 是否正确透传；若版本不透传，可在工具节点关闭思考模式或使用自定义消息序列化。
