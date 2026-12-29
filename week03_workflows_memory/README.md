# Week 3：Workflow 编排模式与上下文工程

**本周目标**：掌握 5 种核心 Workflow 编排模式、SQLite 会话持久化、上下文压缩与跨会话长期记忆。
**周产出 Demo**：**Deep Research Writer（深度研究与技术写作助手）**。

完整任务见 [`../ROADMAP.md`](../ROADMAP.md#week-3workflow-编排模式与上下文工程context-engineering--memory)。

> **DeepSeek 省钱技巧**：
> 保持 System Prompt 与工具定义前缀完全稳定（不要在系统提示词开头塞入当前时间戳），可以最大化触发 DeepSeek Context Caching（缓存命中输入低至 `$0.003 / 1M tokens`）。同时可在 Routing 模式中将简单分类交给 `deepseek-flash`、复杂终审交给 `deepseek-v4-pro`。
