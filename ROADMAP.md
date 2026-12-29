# Python AI Agent 开发 8 周实战学习计划（56 天每日产出 · DeepSeek 定制版）

> **画像定制**：有软件开发经验、刚入门大模型与 AI 开发｜**主力模型**：DeepSeek（`deepseek-flash` / `deepseek-v4-pro`）｜**节奏**：每天业余 1–1.5 小时，持续 8 周｜**技术栈**：Python（原生 SDK → MCP → LangGraph → 评测与可观测性）｜**核心产出**：每日 GitHub Commit + 每周 1 个可运行 Demo + 最终 1 个作品集级 Capstone 项目。

---

## 零、DeepSeek 实战配置与关键避坑指南

在开始 8 周实战前，请先牢记以下 6 条基于 **DeepSeek 官方最新 API** 的工程要点，能帮你少踩 90% 的坑：

1. **官方模型名称与 Endpoint（OpenAI SDK 兼容）**
   - `BASE_URL`：`https://api.deepseek.com`
   - **日常高频调试首选**：`deepseek-flash`（当前对应 DeepSeek-V4.1-Flash，1M 上下文，支持 Tool Calls、JSON Output、Vision，性价比极高）。
   - **复杂推理与周末对照首选**：`deepseek-v4-pro`（DeepSeek-V4-Pro，1M 上下文，支持 Tool Calls 与 JSON Output）。
   - 注意：早期教程常见的 `deepseek-chat` 和 `deepseek-reasoner` 已于 2026-07-24 退役，新代码统一使用 `deepseek-flash` / `deepseek-v4-pro`。

2. **闲时 50% 折扣福利（与业余学习完美重合）**
   - DeepSeek 高峰时段为 **周一至周五 UTC 01:00–04:00 & 06:00–10:00**（即北京时间工作日 **09:00–12:00** 与 **14:00–18:00**，中国法定节假日除外）。
   - **工作日晚上、午休以及全部周末与法定节假日均为闲时半价**（例如 `deepseek-flash` 闲时缓存命中低至 `$0.003 / 1M tokens`，未命中 `$0.15 / 1M`，输出 `$0.60 / 1M`）。本仓库 `shared/pricing.py` 已内置峰谷与缓存命中自动计费估算。

3. **Thinking Mode（思考模式）开关与采样参数注意（Week 1 必看）**
   - `deepseek-flash` 和 `deepseek-v4-pro` **默认开启思考模式**，通过 `extra_body={"thinking": {"type": "enabled" | "disabled"}}` 开关，并用 `reasoning_effort="low" | "high" | "max"` 调节思考深度。
   - 思考模式下流式 chunk 的推理过程位于 `delta.reasoning_content`，最终回答位于 `delta.content`。
   - **关键坑点**：思考模式下 `temperature`、`presence_penalty`、`frequency_penalty` **不生效**（会被静默忽略）。因此在 **Day 2 做 `temperature` 对比实验** 时，务必显式传入 `extra_body={"thinking": {"type": "disabled"}}`！

4. **多轮 Tool Calls 必须回传 `reasoning_content`（Week 2 必看）**
   - 当请求携带 `tools` 参数且开启思考模式时，**每一轮 assistant 消息的 `reasoning_content` 都必须原样回传到后续请求的 `messages` 中**（最简写法是直接 `messages.append(response.choices[0].message)`，或流式拼装时显式保留 `reasoning_content` 字段），否则 DeepSeek API 会直接返回 **HTTP 400**。

5. **JSON Output 与 Pydantic 强类型校验（Week 1 Day 3 必看）**
   - DeepSeek 通过 `response_format={"type": "json_object"}` 开启 JSON 模式，且要求在 `system` 或 `user` prompt 中明确包含 `"json"` 字样并给出目标 JSON 示例。
   - 官方文档提示：若模型输出无法识别为合法 JSON，API 可能将其替换为空白字符。因此在 Day 3 中，最佳实践是 **`response_format={"type": "json_object"}` + 明确 Schema 示例 + Pydantic `model_validate_json()` + 空白/校验失败自动重试**。

6. **Week 4 RAG 的 Embedding 选型**
   - DeepSeek API 目前不提供 `/embeddings` 向量接口。Week 4 做知识库与代码检索时，推荐使用 **本地零成本模型** `fastembed`（如 `BAAI/bge-small-zh-v1.5`）或本地 Ollama Embedding，也可在 `.env` 配置任意 OpenAI 兼容的 Embedding 服务。

---

## 一、整体路线图与设计理念

对于已有软件工程背景的开发者，学习 Agent 最容易踩的两个坑是：
1. **过早依赖重型框架**：一上来套黑盒模板，遇到上下文溢出、工具调用幻觉或死循环时完全无法排错。
2. **只看教程不动手**：看懂概念但缺乏真实的调试手感（Prompt 边界、工具 Schema 设计、流式事件、失败恢复、评测指标）。

因此本计划采用 **“先底层手写 → 再工程模式 → 再标准协议与框架 → 最后评测与生产化”** 的四阶段递进路径：

```mermaid
flowchart LR
    W1["W1: LLM 工程基础\n结构化输出 & 异步流式"] --> W2["W2: 手写 Agent Loop\nTool Use & ReAct 闭环"]
    W2 --> W3["W3: Workflow & Context\n编排模式 & 长短期记忆"]
    W3 --> W4["W4: 混合检索 & RAG\nAgentic Search & 引用溯源"]
    W4 --> W5["W5: MCP & Skills\n标准协议 & 渐进式工具扩展"]
    W5 --> W6["W6: LangGraph 生产编排\n状态机 & 持久化 & HITL"]
    W6 --> W7["W7: Multi-Agent & Evals\n多智能体 & 沙箱 & 可观测性"]
    W7 --> W8["W8: 毕业实战 Capstone\n端到端发布 v1.0.0"]
```

---

## 二、每日执行节奏与 GitHub 产出规范

### 1. 每天 1–1.5 小时黄金分配（工作日 vs 周末）

| 时段 | 时长分配 | 具体动作 |
| :--- | :--- | :--- |
| **工作日（Day 1–5）** | **15–20 min** 输入 | 精读 1 篇官方文档 / 架构文章 / 核心源码（不刷冗长视频） |
| | **35–45 min** 编码 | 写 50–150 行聚焦单一职责的 Python 代码 + 最小可运行脚本 |
| | **10 min** 沉淀 | 跑通验证、`git commit`、在当日 `NOTES.md` 记录 3 条踩坑/收获 |
| **周六（Day 6）** | **1.5–2 h** 集成 | 把本周 5 天的模块组装成一个**端到端可运行的周项目 Demo** |
| **周日（Day 7）** | **1–1.5 h** 复盘 | 补测试、测边界 Case、对比 Token/耗时、写周报 README 并打 `git tag` |

> [!TIP]
> **防烂尾“20 分钟最低可交付承诺（MVC）”原则**：工作日难免加班或精力不足。如果某天实在只有 20 分钟，只完成 **写一个最小验证脚本（或写清接口设计 + 1 个单测）并提交 Commit**，绝不让连续提交中断超过 2 天；周末用额外 30 分钟补齐即可。

### 2. 仓库目录结构（Monorepo）

```text
agent-engineering-lab/
├── README.md                 # 总索引：快速启动指南、8 周进度表
├── ROADMAP.md                # 本文件：8 周 56 天逐日实战路线图
├── pyproject.toml            # 使用 uv 统一管理依赖与各周可选 extras
├── .env.example              # DeepSeek API Key 模板（严禁提交真实 .env）
├── shared/                   # 可复用的配置、计费、DeepSeek 客户端与工具基类
├── week01_llm_basics/        # W1: 结构化代码审查 CLI
├── week02_scratch_agent/     # W2: 从零手写 Mini Coding Agent
├── week03_workflows_memory/  # W3: 深度研究写作助手（Workflow + 记忆）
├── week04_agentic_rag/       # W4: 代码库与文档智能问答 Agent
├── week05_mcp_skills/        # W5: MCP Server/Client + DevOps 助手
├── week06_langgraph_hitl/    # W6: LangGraph 持久化与人工审批服务
├── week07_multi_agent_evals/ # W7: Multi-Agent + Docker 沙箱 + Langfuse & Evals
├── week08_capstone/          # W8: 毕业级综合实战项目（v1.0.0）
└── tests/                    # 离线 Mock 单元测试（不消耗真实 Token）
```

**Commit 规范示例**：`feat(w02-d10): implement parallel tool calling in react loop`、`docs(w02): add week 2 demo gif and token cost benchmark`。

### 3. 核心技术栈与成本控制建议

- **基础工程**：Python 3.12+、`uv`（极速包管理）、`pydantic` v2、`httpx` / `asyncio`、`rich`（终端美观输出）、`pytest`、`ruff`、`FastAPI`
- **模型策略（DeepSeek-first）**：
  - 全部通过 OpenAI 兼容 SDK + `shared/llm_client.py` 抽象层调用，日常默认 `deepseek-flash`，复杂任务或周末验收切换 `deepseek-v4-pro` 对比效果。
  - **单元测试务必 Mock LLM 响应**，避免每次跑 `pytest` 花钱或因网络抖动失败。

---

## 三、8 周 56 天逐日学习与产出详表

### Week 1：LLM 工程基础与结构化输出（把 LLM 当作“强类型组件”）

**本周目标**：跨越“聊天框思维”，掌握 LLM API 的工程化调用、流式处理、Pydantic 强校验结构化输出、异步并发与成本核算。
**周产出 Demo**：**CLI 智能代码/Commit 审查与结构化报告生成器**（读取 `git diff`，流式输出评审建议并生成可被 CI 消费的 JSON 报告）。

- [x] **Day 1｜环境搭建与第一个流式对话 CLI（已预置骨架与起步代码）**
  - **学什么**：用 `uv` 初始化项目、`python-dotenv` 管理密钥、理解 Chat Completions API 基本请求、DeepSeek Thinking Mode 与 SSE Streaming（含 `include_usage` 末包处理）。
  - **每日产出**：仓库骨架 + `week01_llm_basics/day01_stream_cli.py`（支持流式打印思考与正文 + 统计 TTFT、总耗时、缓存命中与估算费用）——本地配置 `.env` 跑通并记录当日笔记即可打卡！
- [ ] **Day 2｜深入消息协议、采样参数与 Token 计费**
  - **学什么**：`system` / `user` / `assistant` 角色边界、`temperature` / `top_p` / `max_tokens` 对输出稳定性的影响、DeepSeek 思考 vs 非思考模式差异与 Context Caching 计费。
  - **每日产出**：编写 `week01_llm_basics/day02_param_lab.py`（注意测试 `temperature` 时传入 `thinking={"type": "disabled"}`），对比不同参数与模式下的输出差异并记录耗时/成本表。
- [ ] **Day 3｜Structured Outputs（Pydantic v2 强类型输出）**
  - **学什么**：DeepSeek `response_format={"type": "json_object"}` 与 Prompt Schema 约束、用 Pydantic 定义复杂嵌套模型、处理空白返回或校验失败的自动重试与错误回传。
  - **每日产出**：实现 `week01_llm_basics/day03_structured_output.py`，输入一段 PR 描述或报错日志，稳定输出 `BugReport` Pydantic 对象（含严重级别、根因、修复步骤）。
- [ ] **Day 4｜工程化 Prompt 管理与复用模式**
  - **学什么**：Prompt 与业务代码解耦（独立 `.md`/`.j2` 模板 + 版本号）、XML 标签分隔数据防注入、Few-shot 示例设计、思考过程与最终输出分离。
  - **每日产出**：构建 `shared/prompt_loader.py`（Jinja2 模板加载器）+ 3 个带版本号的 Prompt 模板及对比测试。
- [ ] **Day 5｜异步并发、容错重试与成本监控中间件**
  - **学什么**：`AsyncOpenAI` / `asyncio.gather` 并发限流（`asyncio.Semaphore`）、`tenacity` 指数退避重试（跳过 `401`/`402` 不可重试错误）、`deepseek-flash` ↔ `deepseek-v4-pro` 切换与累计 Token 账单统计。
  - **每日产出**：升级 `shared/llm_client.py`，封装统一异步客户端（支持重试、并发上限、单次/累计费用统计）。
- [ ] **Day 6｜周项目集成：CLI 智能代码审查工具**
  - **做什么**：整合前 5 天代码，读取本地 `git diff`，并发分析改动文件，输出带颜色的终端评审报告 + 结构化 JSON（含 `score`、`issues[]`、`suggested_patch`）。
  - **每日产出**：可运行的 `week01_llm_basics/code_reviewer/` 工具 + 真实项目 diff 跑通截图/日志。
- [ ] **Day 7｜测试、重构与周复盘**
  - **做什么**：为 `llm_client` 和审查解析逻辑补齐 `pytest` Mock 单元测试；检查边界情况（超大 diff 截断、空 diff、API 超时）；完善 `week01_llm_basics/README.md`。
  - **每日产出**：CI 通过的测试套件 + 打标签 `git tag v0.1-week1`。

---

### Week 2：Tool Use 与从零手写你的第一个 Agent Loop（不依赖框架）

**本周目标**：彻底吃透 Agent 的第一性原理——本质上就是一个 `LLM 决策 → 执行工具 → 观察结果 → 继续循环` 的状态控制循环。
**周产出 Demo**：**Mini Coding Assistant CLI Agent**（可自主探索项目目录、读取代码、修改文件并运行 `pytest`，测试失败后自动读报错并循环修复）。

- [ ] **Day 8｜Function Calling / Tool Use 底层协议**
  - **学什么**：模型如何输出 `tool_calls`、开发者如何回传 `tool` 角色消息（匹配 `tool_call_id`）、DeepSeek 思考模式下必须回传 `reasoning_content` 的规则、写出清晰的 Tool Description。
  - **每日产出**：`week02_scratch_agent/day08_raw_tool_call.py`（纯手工写 JSON Schema 完成单轮查本地文件并总结）。
- [ ] **Day 9｜Python 函数自动注册为 Tool Schema**
  - **学什么**：用 Python `inspect`、类型注解与 Pydantic `TypeAdapter` 自动生成 JSON Schema；实现 `@tool` 装饰器与 `ToolRegistry` 分发器。
  - **每日产出**：`shared/tool_registry.py`（支持参数自动校验、自动生成文档 Schema、统一执行异常捕获）。
- [ ] **Day 10｜实现核心 ReAct Agent Loop 与并行工具调用**
  - **学什么**：编写完整的 `while step < max_steps` 自主循环；处理单轮返回多个 `tool_calls` 的并发执行（`asyncio.gather`）；确保每步完整保留 `reasoning_content` 与正确终止信号。
  - **每日产出**：`week02_scratch_agent/day10_agent_loop.py`，跑通一个需要连续调用 3 个以上工具才能完成的多步任务。
- [ ] **Day 11｜工具自愈、防死循环与护栏机制**
  - **学什么**：如何把异常/校验错误格式化为“可行动的错误提示”喂回 LLM 实现自我纠正；设置 `max_steps`、总 Token 上限、连续重复调用相同工具检测（Loop Breaker）。
  - **每日产出**：升级 Agent Loop 支持自愈重试与熔断告警，并构造故意报错的测试验证模型能自主改参数重试。
- [ ] **Day 12｜构建安全实用的本地开发者工具集**
  - **学什么**：实现 `list_files`、`read_file`（带行号与最大行数限制）、`search_text`（ripgrep/regex）、`edit_file`（精准 diff 替换）、`run_pytest`（目录限制 + 超时终止）。
  - **每日产出**：`week02_scratch_agent/tools/dev_tools.py` + 路径穿越攻击（`../../etc/passwd`）拦截单元测试。
- [ ] **Day 13｜周项目集成：从零手写 Mini Coding Agent**
  - **做什么**：将 `AgentLoop` 与 `dev_tools` 组装为交互式终端助手（用 `rich` 展示每步思考、工具入参、执行结果折叠预览）；设计一个带 3 个 Bug 的样例仓库让它自主定位并修复至 `pytest` 全绿。
  - **每日产出**：可运行的 `week02_scratch_agent/mini_coder/` + 完整自主修 Bug 终端录制/日志。
- [ ] **Day 14｜执行轨迹（Trace）日志与周复盘**
  - **做什么**：将每次运行的完整 Trajectory（每步消息、工具耗时、Token 消耗）保存为 JSONL 文件并写一个终端回放器；总结手写 Agent 的痛点。
  - **每日产出**：`week02_scratch_agent/trace_viewer.py` + `week02_scratch_agent/README.md` + `git tag v0.2-week2`。

---

### Week 3：Workflow 编排模式与上下文工程（Context Engineering & Memory）

**本周目标**：理解什么时候该用确定性 **Workflow**、什么时候该用自主 **Agent**；掌握决定 Agent 上限的核心能力——**上下文工程与记忆系统**。
**周产出 Demo**：**深度研究与技术写作助手（Deep Research Writer）**（规划子主题 → 并发调研 → 撰写初稿 → 评审打分迭代 → 跨会话记住你的写作风格偏好）。

> [!IMPORTANT]
> **工程核心认知**：生产系统中 70% 的可靠 AI 应用是“Workflow 骨架 + 局部 Agent 节点”，而不是把所有任务丢给一个无约束循环。同时，上下文窗口是有限的“工作内存”，塞得越满，模型注意力越分散；保持系统提示词前缀稳定还能最大化触发 DeepSeek Context Caching（缓存命中省 98% 输入费）。

- [ ] **Day 15｜三大基础 Workflow 模式实战**
  - **学什么**：Prompt Chaining（串行校验流水线）、Routing（意图分类路由到 `deepseek-flash` vs `deepseek-v4-pro`）、Parallelization（并发分片处理或多次生成投票）。
  - **每日产出**：`week03_workflows_memory/day15_basic_workflows.py`，实现 3 个清晰可复用的模式范例。
- [ ] **Day 16｜两大高阶编排模式：Orchestrator-Workers & Evaluator-Optimizer**
  - **学什么**：动态规划者拆解未知数量子任务并发派发给 Worker；Generator + Evaluator 循环按明确 Rubric 打分直到达标或达到最大迭代次数。
  - **每日产出**：`week03_workflows_memory/day16_advanced_patterns.py`，实现自动“大纲拆解 → 并发撰写 → 审稿打分改写”原型。
- [ ] **Day 17｜短期记忆与多会话状态持久化**
  - **学什么**：设计会话存储表结构（`sessions`、`messages`、`tool_events`），使用 `sqlite3` / `aiosqlite` 持久化多轮对话，实现进程退出后按 `session_id` 恢复上下文。
  - **每日产出**：`week03_workflows_memory/memory/session_store.py` + CLI 支持 `--resume <session_id>`。
- [ ] **Day 18｜上下文压缩（Compaction）与大工具输出裁剪**
  - **学什么**：实时估算上下文 Token 占比；当工具返回超长文本（如 50KB 日志）时自动落盘并只给模型返回摘要 + 文件路径引用；历史轮次触发增量摘要压缩；保持前缀稳定提升 DeepSeek Context Caching 命中率。
  - **每日产出**：`week03_workflows_memory/memory/context_manager.py`（含模拟长对话不超限且保留关键事实的压测脚本）。
- [ ] **Day 19｜长期记忆（Long-Term Memory）提取与注入**
  - **学什么**：区分短期会话记忆与长期用户画像/语义记忆（Episodic vs Semantic）；在会话结束或后台异步提取关键事实（如“用户偏好简洁代码、使用 Python 3.12”），支持去重更新并在新会话按需召回注入。
  - **每日产出**：`week03_workflows_memory/memory/long_term_memory.py` + 跨会话记忆生效演示。
- [ ] **Day 20｜周项目集成：Deep Research Writer**
  - **做什么**：集成网页抓取/搜索工具 + Orchestrator-Workers 并发调研 + Evaluator-Optimizer 质量打磨 + 上下文压缩 + 长期写作偏好记忆，输出带参考来源的结构化调研报告 Markdown。
  - **每日产出**：可运行的 `week03_workflows_memory/deep_research_writer/` + 一篇由它生成的真实技术调研报告样例。
- [ ] **Day 21｜架构对比实验与周复盘**
  - **做什么**：同一调研题目分别用“纯 Week 2 自由 Agent”与“Week 3 Workflow 编排版”各跑 3 次，对比成功率、耗时、Token 消耗（含 Cache Hit 比例）与报告质量并写入 Markdown 表格。
  - **每日产出**：实验对比报告 + `git tag v0.3-week3`。

---

### Week 4：知识库检索、混合 RAG 与 Agentic Search

**本周目标**：让 Agent 拥有准确、可溯源的私域知识能力；理解传统固定 Pipeline RAG 与现代 **Agentic RAG / Search** 的结合方式。
**周产出 Demo**：**代码库与技术文档智能问答 Agent**（一键索引任意本地 Git 仓库 + 文档，支持自然语言精准问答并附带可点击的文件路径与行号引用）。

> [!NOTE]
> 安装本周额外依赖：`uv sync --extra rag --group dev`。Embedding 推荐直接用 `fastembed` 本地运行 `BAAI/bge-small-zh-v1.5`（零额外 API 费用），LLM 问答与查询改写继续使用 DeepSeek。

- [ ] **Day 22｜文档解析与面向语义/代码的分块（Chunking）**
  - **学什么**：Markdown 按标题层级切分、代码文件按函数/类边界切分（Tree-sitter 或 Python `ast`）、Chunk 大小与重叠（Overlap）以及 Metadata（文件路径、行号、标题路径）保留。
  - **每日产出**：`week04_agentic_rag/ingestion/chunker.py`（支持 Markdown 与 Python 代码智能分块，保留精确起止行号）。
- [ ] **Day 23｜Embedding 与本地向量数据库实战**
  - **学什么**：Embedding 向量空间原理、批量向量化与增量更新（基于文件哈希跳过未改动文件）、使用 `fastembed` + 轻量级本地向量库 `LanceDB` 建库检索。
  - **每日产出**：`week04_agentic_rag/retrieval/vector_store.py`（支持对任意目录执行增量索引与 Top-K 语义查询）。
- [ ] **Day 24｜混合检索（Hybrid Search：BM25 + Vector + RRF）**
  - **学什么**：为什么纯向量检索在搜“精确变量名、错误码、专有名词”时很弱；使用 `rank_bm25` 实现关键词检索，并用 RRF（Reciprocal Rank Fusion）融合两路召回结果。
  - **每日产出**：`week04_agentic_rag/retrieval/hybrid_search.py` + 对比纯向量 vs 混合检索在搜特定函数名/报错码上的效果差异。
- [ ] **Day 25｜检索精排与查询优化（Query Rewrite & Rerank）**
  - **学什么**：多轮对话中的指代消解与 Query 改写、Cross-Encoder / DeepSeek Reranker 二次重排、命中 Chunk 后向前后扩展上下文窗口避免“断章取义”。
  - **每日产出**：`week04_agentic_rag/retrieval/reranker.py` 与检索流水线集成。
- [ ] **Day 26｜Agentic RAG：把检索变成 Agent 的主动工具**
  - **学什么**：对比“单次固定 RAG”与“Agentic RAG”——向 Agent 暴露 `semantic_search`、`grep_exact`、`read_file_lines`、`list_repo_tree` 四个工具，让模型自主多跳检索、查证假设，并强制输出 `[file:line]` 引用格式。
  - **每日产出**：`week04_agentic_rag/agent/rag_agent.py`，测试跨多个文件的复杂架构提问（例如“认证中间件在哪里注册并如何影响路由？”）。
- [ ] **Day 27｜周项目集成：代码库 & 文档智能问答 Agent**
  - **做什么**：打造支持 `index <repo_path>` 和 `ask` 两个子命令的 CLI 工具，支持增量索引、流式回答、引用高亮验证（验证模型引用的文件与行号真实存在，防止幻觉引用）。
  - **每日产出**：可运行的 `week04_agentic_rag/repo_qa_agent/` + 对某个知名开源小型 Python 仓库的问答演示。
- [ ] **Day 28｜检索质量量化评测与周复盘**
  - **做什么**：为你索引的仓库人工整理 15 个真实技术问答 + 对应目标文件清单，计算 `Recall@5`、`MRR` 与引用准确率，调优 Chunk Size 和融合权重。
  - **每日产出**：`week04_agentic_rag/eval_retrieval.py` 评测报告 + `git tag v0.4-week4`。

---

### Week 5：MCP（Model Context Protocol）与 Skills 可扩展生态

**本周目标**：掌握当前 Agent 领域最核心的工具互操作标准 **MCP**（服务端 + 客户端开发），并掌握 **Skills 渐进式披露** 架构，解决“工具一多就 Prompt 爆炸”的工程难题。
**周产出 Demo**：**可扩展个人 DevOps / GitHub 助手 Agent**（通过 MCP 动态接入多个外部服务，按任务动态加载专业 Skills）。

> [!NOTE]
> 安装本周额外依赖：`uv sync --extra mcp --group dev`。

- [ ] **Day 29｜深入理解 MCP 协议与接入现有 MCP Server**
  - **学什么**：MCP 的 Host / Client / Server 架构、三大原语（`Tools`、`Resources`、`Prompts`）、传输方式（`stdio` 本地进程 vs `Streamable HTTP` 远程服务）；用官方 Inspector 或脚本连接一个现成 MCP Server。
  - **每日产出**：`week05_mcp_skills/day29_mcp_explore.py`（通过官方 Python `mcp` SDK 连接并列举工具/调用一次工具）。
- [ ] **Day 30｜用 FastMCP 从零编写自定义 MCP Server**
  - **学什么**：使用官方 `mcp.server.fastmcp` 编写标准 MCP Server；定义清晰的类型注解、Docstring、结构化返回值、只读 Resource 与错误返回规范。
  - **每日产出**：`week05_mcp_skills/servers/github_ops_mcp.py`（或本地 Git/SQLite/看板 MCP Server，提供至少 4 个工具与 2 个 Resource，并通过 MCP Inspector 测试）。
- [ ] **Day 31｜编写 Agent 侧的 MCP Client 桥接层**
  - **学什么**：管理 MCP Server 生命周期（`AsyncExitStack`）、拉取 `list_tools()` 自动转换为 LLM Tool Schema、透明路由工具调用至对应 MCP Session。
  - **每日产出**：`week05_mcp_skills/client/mcp_bridge.py`，让你在 Week 2 手写的 Agent 无需改业务代码即可即插即用任意 MCP Server！
- [ ] **Day 32｜多 MCP Server 聚合与工具检索（Tool Search / Dynamic Loading）**
  - **学什么**：通过 JSON 配置文件同时挂载多个 MCP Server；解决重名工具命名空间冲突（`server__tool`）；当工具超过 30 个时，如何通过“按需激活工具集”或 Tool Search 降低上下文占用与误选率。
  - **每日产出**：`week05_mcp_skills/client/mcp_hub.py`（支持配置化多 Server 管理与按需工具加载）。
- [ ] **Day 33｜实现 Skills（渐进式上下文披露）机制**
  - **学什么**：借鉴现代 Coding Agent 的 Skill 架构——在 System Prompt 中只放简短的 Skill 名称与触发描述，当 Agent 判断命中某个场景（如“PR 审查”、“发布 Changelog”、“SQL 优化”）时，再调用 `load_skill(name)` 按需加载完整 SOP 与模板。
  - **每日产出**：`week05_mcp_skills/skills/` 目录（编写 3 个 Markdown Skill 文件）+ `skill_loader.py` 动态加载机制。
- [ ] **Day 34｜周项目集成：可扩展个人 DevOps / GitHub Assistant**
  - **做什么**：整合 MCP Hub（挂载 Git/GitHub MCP + 文件系统 MCP）+ Skills 引擎，跑通真实开发流（如：读取指定 Issue → 检索代码 → 生成修复建议或 Release Notes 草案）。
  - **每日产出**：可运行的 `week05_mcp_skills/devops_agent/` + 配置文件样例。
- [ ] **Day 35｜MCP 安全边界与周复盘**
  - **做什么**：梳理工具权限分级（只读 / 可写 / 破坏性操作）、最小权限环境变量传递、防恶意工具返回值携带间接 Prompt Injection（Indirect Prompt Injection）的基础防护。
  - **每日产出**：`week05_mcp_skills/SECURITY.md` 安全检查清单 + `git tag v0.5-week5`。

---

### Week 6：生产级编排框架实战 — LangGraph（状态机、持久化与 HITL）

**本周目标**：带着前 5 周的底层认知切入生产级框架 **LangGraph**，重点攻克手写循环最难做稳的四大能力：**复杂状态流转、断点持久化、人机协同审批（HITL）、全链路事件流式推送**。
**周产出 Demo**：**带人工审批流的智能数据分析 / 工单处理 Agent 服务**（FastAPI + LangGraph + SQLite Checkpointer + 流式实时状态推送 + 写操作人工审批/修改参数）。

> [!NOTE]
> 安装本周额外依赖：`uv sync --extra langgraph --group dev`。使用 `ChatOpenAI(base_url="https://api.deepseek.com", ...)` 或 `langchain-deepseek` 接入 DeepSeek 时，如开启 Thinking Mode + Tools，请验证多轮消息中 `reasoning_content` 是否透传（否则可先在工具节点使用非思考模式或自定义序列化保留）。

- [ ] **Day 36｜LangGraph 核心抽象：StateGraph、Reducer 与条件边**
  - **学什么**：`TypedDict`/`Pydantic` State 定义、`Annotated[list, add_messages]` Reducer 机制、Node/Edge/Conditional Edge；用 LangGraph 优雅重构 Week 2 的 ReAct Agent 并导出图结构可视化（Mermaid）。
  - **每日产出**：`week06_langgraph_hitl/day36_langgraph_react.py` + 自动生成的图结构 Mermaid 图。
- [ ] **Day 37｜Checkpointer 持久化与 Time-Travel（状态回溯）**
  - **学什么**：接入 `SqliteSaver`（理解生产如何无缝切 PostgresSaver）、`thread_id` 会话隔离、读取历史 `StateSnapshot`、从历史任意节点修改状态分叉重跑（Time Travel Debugging）。
  - **每日产出**：`week06_langgraph_hitl/day37_persistence_timetravel.py`（演示任务中途退出后重启续跑 + 从历史某步回滚改分支）。
- [ ] **Day 38｜Human-in-the-Loop（HITL 人工审批与介入）**
  - **学什么**：使用 LangGraph `interrupt()` 在高风险动作（如执行写 SQL、删除记录、发送外部通知）前挂起图执行，等待人工返回 `approve` / `reject` / `edit_args`，再通过 `Command(resume=...)` 无缝恢复。
  - **每日产出**：`week06_langgraph_hitl/day38_hitl_approval.py`（完整演示暂停、修改工具参数后继续执行、拒绝后让模型换方案）。
- [ ] **Day 39｜流式事件与 FastAPI SSE 后端集成**
  - **学什么**：掌握 LangGraph 多模式流式输出（`messages` Token 级流式 + `updates` 节点进度事件 + 自定义进度流）；用 FastAPI `StreamingResponse` 暴露标准 SSE 接口与审批恢复 API。
  - **每日产出**：`week06_langgraph_hitl/server/api.py`（`/chat/stream` + `/threads/{id}/approve` 完整后端接口 + 测试客户端）。
- [ ] **Day 40｜Subgraph 模块化与框架选型横评**
  - **学什么**：LangGraph Subgraph 封装复杂子流程；用 45 分钟快速用 **PydanticAI**（或 OpenAI Agents SDK）实现同一个小工具 Agent，对比“显式状态图（LangGraph）”与“轻量类型安全 SDK（PydanticAI）”的适用场景。
  - **每日产出**：`week06_langgraph_hitl/day40_framework_comparison.py` + 一页选型决策备忘录。
- [ ] **Day 41｜周项目集成：带审批流的智能 SQL/工单助手服务**
  - **做什么**：准备一个样例电商/业务 SQLite 数据库；Agent 可自由执行只读分析查询并输出洞察，但一旦涉及 `UPDATE/DELETE` 或外部动作自动触发 HITL 暂停，前端/CLI 展示待审批详情并支持一键批准/驳回。
  - **每日产出**：可运行的 `week06_langgraph_hitl/hitl_data_agent/`（含 FastAPI 服务 + 简易 CLI/HTML 交互端）。
- [ ] **Day 42｜故障注入演练与周复盘**
  - **做什么**：模拟工具超时、进程 Kill -9 后重启恢复、并发多 `thread_id` 隔离测试；整理 LangGraph 常见踩坑（状态膨胀、不可序列化对象进 State 等）。
  - **每日产出**：故障恢复测试脚本 + `git tag v0.6-week6`。

---

### Week 7：Multi-Agent 协作、代码沙箱与可观测性 / 评测体系（Evals）

**本周目标**：突破单 Agent 能力边界，掌握多智能体协作与安全代码执行沙箱；同时建立工程化 **Tracing（可观测性）+ Evals（自动化评测）** 体系，让 Agent 的每次改动都有量化依据而非“玄学体感”。
**周产出 Demo**：**可观测、可评测的多智能体数据分析与代码验证系统 + GitHub Actions 评测流水线**。

> [!NOTE]
> 安装本周额外依赖：`uv sync --extra evals --group dev`。

- [ ] **Day 43｜Multi-Agent 模式 1：Supervisor + 上下文隔离的 Subagents**
  - **学什么**：为什么需要 Multi-Agent（核心不是“角色扮演”，而是**上下文隔离**与**专业工具集解耦**）；在 LangGraph 中实现 Supervisor 派发任务给 Researcher / Coder / Reviewer 子图，子图只返回精炼结果。
  - **每日产出**：`week07_multi_agent_evals/multi_agent/supervisor_graph.py`。
- [ ] **Day 44｜Multi-Agent 模式 2：Handoffs（控制权移交）与防失控设计**
  - **学什么**：去中心化 Handoffs（如客服分诊 Agent 直接将对话接力给退款/技术专家 Agent）；设置全局跳数限制（Max Handoffs）、结构化交接协议防止“传话失真”。
  - **每日产出**：`week07_multi_agent_evals/multi_agent/handoff_graph.py` + 两种多智能体模式 Token 成本对比。
- [ ] **Day 45｜安全代码执行沙箱（Docker Sandbox Tool）**
  - **学什么**：让 Agent 通过写 Python 代码解决精确计算、CSV 处理与图表绘制（Code-as-Action 往往比堆几十个工具更强）；利用本地 Docker SDK 封装隔离沙箱（无网络 `--network none`、只读挂载/临时卷、内存与 CPU 限制、执行超时强杀）。
  - **每日产出**：`week07_multi_agent_evals/sandbox/docker_runner.py` + 安全逃逸防护基础测试。
- [ ] **Day 46｜全链路可观测性（Tracing）接入**
  - **学什么**：接入开源可观测平台 **Langfuse**（云免费版或 Docker 本地自托管）或 OpenTelemetry/Phoenix；记录每次请求的完整嵌套 Span（Trace → Generation → Tool Span）、延迟分布、Token 成本与用户反馈评分。
  - **每日产出**：为 Agent 接入 Langfuse 回调并在控制台跑出完整可追踪调用链截图。
- [ ] **Day 47｜构建 Golden Dataset 与确定性评测（Code-based Evals）**
  - **学什么**：Agent 评测三维度——**最终结果质量（Outcome）**、**轨迹与工具选择准确性（Trajectory / Tool Recall）**、**效率（Latency / Cost / Steps）**；准备 20 条覆盖正常、边界、拒答场景的测试用例并写自动化跑分脚本。
  - **每日产出**：`week07_multi_agent_evals/evals/dataset.jsonl`（20 条精选 Case）+ `week07_multi_agent_evals/evals/run_eval.py`。
- [ ] **Day 48｜LLM-as-a-Judge 与安全护栏（Guardrails）**
  - **学什么**：对开放式输出编写带严格评分标准（Rubric）的 LLM 裁判器（如用 `deepseek-v4-pro` 做 Judge 评审 `deepseek-flash` 输出并做人工校准）；加入输入/输出护栏（Prompt Injection 检测、敏感 PII 脱敏、输出 Schema 兜底）。
  - **每日产出**：`week07_multi_agent_evals/evals/judge.py` + `week07_multi_agent_evals/guardrails.py`，输出结构化评测总览表。
- [ ] **Day 49｜周项目集成：把 Evals 接入 GitHub Actions CI**
  - **做什么**：配置 PR/手动触发的评测工作流（支持低成本子集回归评测），每次修改 Prompt 或工具描述自动输出对比指标变化（Pass Rate / Avg Steps / Avg Cost）。
  - **每日产出**：`.github/workflows/agent-eval.yml` + 完整评测报告示例 + `git tag v0.7-week7`。

---

### Week 8：毕业级综合实战（Capstone Project）与开源发布

**本周目标**：将前 7 周的所有积木融会贯通，打造 1 个真正能解决实际问题、代码整洁、有界面、有评测、可一键部署的代表作，完成 `v1.0.0` 发布。

**三选一推荐选题（也可替换为你工作中的真实痛点）**：
1. **AI SWE / GitHub PR & Issue 协作者**：接入 GitHub MCP + 代码库混合检索 + Docker 沙箱跑单测 + LangGraph HITL 审批后提交 PR Comment/Patch + Langfuse 追踪 + 20 个真实 Bug 评测集。
2. **全栈智能数据分析师（Deep Data Analyst）**：上传 CSV/接数据库 → 多智能体规划拆解 → Docker 沙箱跑 Pandas/Matplotlib 绘图 → 流式 Web 界面展示思考过程、代码与图表 → 人工纠偏交互 → 引用溯源报告导出。
3. **个人工程知识库与研发效率中枢**：结合你日常高频文档/笔记/工单/Git 仓库，打造属于自己的可扩展多技能 Agent 工作台。

- [ ] **Day 50｜架构设计与技术规格书（Design Doc）**
  - **做什么**：明确核心用户场景、非目标边界、Mermaid 系统架构图、LangGraph State 设计、MCP 工具清单、安全与 HITL 触发点、验收评测标准。
  - **每日产出**：`week08_capstone/docs/architecture.md`。
- [ ] **Day 51｜核心状态图与 MCP 工具层落地**
  - **做什么**：搭建 Capstone 骨架、LangGraph 主图与子图、挂载 MCP Servers、跑通核心主路径的 CLI 冒烟测试。
  - **每日产出**：可运行的后端 Core Graph + 工具集成测试。
- [ ] **Day 52｜整合记忆/检索模块与安全执行沙箱**
  - **做什么**：接入混合检索/长期记忆、上下文压缩策略与 Docker 沙箱（或受控工具执行层），实现高风险动作 HITL 审批闭环。
  - **每日产出**：端到端全能力打通的后端服务。
- [ ] **Day 53｜构建交互式前端与实时流式体验**
  - **做什么**：用 FastAPI SSE + 轻量现代 Web 前端（或 Chainlit / Streamlit / React 极简界面），可视化展示：**思考与规划步骤、工具调用入参/出参折叠卡片、引用来源、人工审批确认按钮**。
  - **每日产出**：可直观演示的完整前后端应用。
- [ ] **Day 54｜可观测性、压力测试与安全加固**
  - **做什么**：全链路接入 Langfuse Tracing；做 5 类边界压测（超长输入、工具报错、API 限流、并发会话、Prompt 注入尝试）并逐项修复。
  - **每日产出**：问题清单与加固提交记录。
- [ ] **Day 55｜跑通 Eval 基准并做一轮“数据驱动迭代”**
  - **做什么**：跑完 Capstone 的 20+ 条评测集，分析 Trace 中失败率最高的 2–3 类 Case，针对性优化工具描述、上下文裁剪或子图拆分，重跑评测并记录 `v0 -> v1` 分数提升。
  - **每日产出**：`week08_capstone/docs/eval_report.md`（数据驱动优化实录——面试与开源项目最加分的部分）。
- [ ] **Day 56｜容器化部署、录制 Demo 与正式发布 `v1.0.0`**
  - **做什么**：补全 `Dockerfile` & `docker-compose.yml`（一键拉起服务）；录制 60 秒清晰 Demo GIF/视频；打磨高星风格 `README.md`（亮点、架构图、快速启动、评测结果、后续规划），发布 GitHub Release `v1.0.0`！
  - **每日产出**：正式发布 `v1.0.0` Release，完整收官！

---

## 四、8 周每周交付总览

| 周次 | 核心主题 | 关键技术关键词 | 周末可运行产出 |
| :--- | :--- | :--- | :--- |
| **W1** | LLM 工程基础 | Streaming, Structured Outputs, Pydantic v2, Async | CLI 智能代码审查与结构化报告工具 |
| **W2** | 原生 Agent Loop | Tool Use, ReAct, Parallel Calls, 自愈与熔断 | 从零手写 Mini Coding Assistant |
| **W3** | Workflow & Context | Orchestrator-Workers, Evaluator, Compaction, Memory | Deep Research Writer（带偏好记忆） |
| **W4** | 混合检索 & RAG | Hybrid Search, BM25+RRF, Rerank, Agentic Search | 代码库与文档智能问答 Agent（带行号溯源） |
| **W5** | MCP & Skills | FastMCP Server/Client, Tool Hub, Progressive Skills | 可扩展个人 DevOps / GitHub 助手 |
| **W6** | LangGraph 编排 | StateGraph, Checkpointer, Time-Travel, HITL, SSE | 带人工审批流的智能数据分析服务 |
| **W7** | Multi-Agent & Evals | Supervisor/Handoffs, Docker 沙箱, Langfuse, CI Eval | 多智能体系统 + 自动化回归评测流水线 |
| **W8** | Capstone 毕业实战 | 全栈集成、数据驱动迭代、Docker 一键部署 | 作品集级开源 Agent 项目 `v1.0.0` |

---

## 五、精选高信噪比参考资料（按周搭配阅读，拒绝资料囤积）

- **DeepSeek 官方文档（全程常备）**：
  - [DeepSeek API Docs](https://api-docs.deepseek.com/)（重点看 *Thinking Mode*、*Tool Calls*、*JSON Output*、*Models & Pricing*）
- **W1–W3（架构第一性原理）**：
  - Anthropic 工程博客：*Building Effective Agents* & *Effective Context Engineering for AI Agents*（必读，建立正确工程直觉）
  - OpenAI 官方 Python SDK 文档
- **W4（检索与 RAG）**：
  - LanceDB、FastEmbed、`rank_bm25` 官方文档、Anthropic *Contextual Retrieval* 工程文章
- **W5（MCP 与 Skills）**：
  - Model Context Protocol 官方规范与 Python SDK（`modelcontextprotocol/python-sdk`）文档
- **W6（状态图与编排）**：
  - LangGraph 官方 Conceptual Guides（重点看 Persistence、Human-in-the-Loop、Streaming、Multi-Agent 章节）
  - PydanticAI / OpenAI Agents SDK 快速入门文档（用于 W6 Day 40 横向对比）
- **W7（可观测性与评测）**：
  - Hamel Husain & Eugene Yan 关于 LLM/Agent Evals 的实战指南
  - Langfuse 官方文档（Tracing + Prompt Management + Datasets）
