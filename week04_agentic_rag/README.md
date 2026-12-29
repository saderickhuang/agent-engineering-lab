# Week 4：混合检索、RAG 与 Agentic Search

**本周目标**：掌握代码/文档分块、向量检索 + BM25 + RRF 融合、重排以及让 Agent 主动多跳检索的 Agentic RAG。
**周产出 Demo**：**代码库与技术文档智能问答 Agent**（附带可验证的 `file:line` 引用溯源）。

完整任务见 [`../ROADMAP.md`](../ROADMAP.md#week-4知识库检索混合-rag-与-agentic-search)。

> **安装本周依赖**：`uv sync --extra rag --group dev`
>
> **Embedding 说明**：DeepSeek API 不提供 `/embeddings` 接口。推荐使用已加入 `rag` extra 的 `fastembed`（本地运行 `BAAI/bge-small-zh-v1.5`，零 API 成本），或配置其他 OpenAI 兼容的 Embedding 服务。
