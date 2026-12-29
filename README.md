# Agent Engineering Lab (DeepSeek + Python)

> 面向软件开发工程师的 **8 周（56 天）Python AI Agent 实战学习仓库**。从原生 LLM API 与零框架手写 ReAct 循环起步，逐步进阶至上下文工程、混合检索 Agentic RAG、MCP 协议、LangGraph 生产编排、Multi-Agent 与评测可观测性。

- **主力模型**：DeepSeek（默认 `deepseek-flash` / 复杂任务 `deepseek-v4-pro`，兼容 OpenAI SDK）
- **开发工具**：Python 3.12+ · `uv` · Pydantic v2 · `rich` · `pytest` · `ruff`
- **详细路线图**：查看 [ROADMAP.md](./ROADMAP.md)（含 56 天每日任务与 DeepSeek 避坑指南）

---

## 本地快速启动（macOS / Linux / Windows）

### 1. 安装前置工具（Git + `uv`）

如尚未安装 [`uv`](https://docs.astral.sh/uv/)（极速 Python 环境与依赖管理器），执行：

```bash
# macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### 2. 克隆仓库并安装依赖

```bash
git clone https://github.com/saderickhuang/agent-engineering-lab.git
cd agent-engineering-lab
uv sync --group dev
```

> 后续进入 Week 4–7 时，再按需安装对应扩展包即可（例如 `uv sync --extra rag --group dev`、`--extra mcp`、`--extra langgraph`、`--extra evals`）。

### 3. 配置 DeepSeek API Key

在 [DeepSeek 开放平台](https://platform.deepseek.com/api_keys) 创建 API Key 后：

```bash
# macOS / Linux
cp .env.example .env

# Windows (PowerShell)
Copy-Item .env.example .env
```

编辑 `.env`，将 `DEEPSEEK_API_KEY` 替换为你的真实密钥（`.env` 已在 `.gitignore` 中忽略，严禁提交到仓库）。

> **小贴士**：DeepSeek 在北京时间工作日 **18:00–次日 09:00、12:00–14:00** 以及 **全部周末与法定节假日** 提供 **50% 闲时折扣**，正好覆盖业余学习时段！

### 4. 运行离线测试 & 启动 Day 1 流式 CLI

```bash
# 1) 跑通离线 Mock 单元测试（不消耗 Token）
uv run pytest -v

# 2) 单次流式提问（默认 deepseek-flash + 思考模式）
uv run python week01_llm_basics/day01_stream_cli.py "用 3 句话解释什么是 AI Agent"

# 3) 进入交互式多轮对话（支持 /clear 清空历史，/exit 退出）
uv run python week01_llm_basics/day01_stream_cli.py

# 4) 关闭思考模式（低延迟 / 对比实验）或切换旗舰模型
uv run python week01_llm_basics/day01_stream_cli.py --no-thinking "给出一个 Python asyncio.Semaphore 限流示例"
uv run python week01_llm_basics/day01_stream_cli.py --model deepseek-v4-pro "对比 ReAct 和 Plan-and-Execute 架构"
```

---

## 8 周学习进度总览

完整逐日任务请见 [ROADMAP.md](./ROADMAP.md)。

| 周次 | 状态 | 目录 | 核心主题 | 周末可运行产出 |
| :--- | :---: | :--- | :--- | :--- |
| **Week 1** | 🚧 进行中 | [`week01_llm_basics/`](./week01_llm_basics/README.md) | LLM 工程基础、流式与结构化输出 | CLI 智能代码审查与结构化报告工具 |
| **Week 2** | ⬜ 待开始 | [`week02_scratch_agent/`](./week02_scratch_agent/README.md) | Tool Use 与从零手写 Agent Loop | Mini Coding Assistant CLI |
| **Week 3** | ⬜ 待开始 | [`week03_workflows_memory/`](./week03_workflows_memory/README.md) | Workflow 编排与上下文工程/记忆 | Deep Research Writer（带偏好记忆） |
| **Week 4** | ⬜ 待开始 | [`week04_agentic_rag/`](./week04_agentic_rag/README.md) | 混合检索、重排与 Agentic RAG | 代码库与技术文档智能问答 Agent |
| **Week 5** | ⬜ 待开始 | [`week05_mcp_skills/`](./week05_mcp_skills/README.md) | MCP 协议（Server/Client）与 Skills | 可扩展个人 DevOps / GitHub 助手 |
| **Week 6** | ⬜ 待开始 | [`week06_langgraph_hitl/`](./week06_langgraph_hitl/README.md) | LangGraph 状态机、持久化与 HITL | 带人工审批流的智能数据分析服务 |
| **Week 7** | ⬜ 待开始 | [`week07_multi_agent_evals/`](./week07_multi_agent_evals/README.md) | Multi-Agent、Docker 沙箱与 Evals | 多智能体系统 + 自动化回归评测 CI |
| **Week 8** | ⬜ 待开始 | [`week08_capstone/`](./week08_capstone/README.md) | 毕业级综合实战与容器化发布 | 作品集级开源 Agent 项目 `v1.0.0` |

---

## 每日业余工作流建议

1. **输入（15–20 min）**：对照 [ROADMAP.md](./ROADMAP.md) 阅读当日官方文档或核心概念。
2. **编码（35–45 min）**：在对应 `weekXX_*/` 目录下编写最小可运行脚本与 Mock 单测。
3. **验证与提交（10 min）**：
   ```bash
   uv run ruff check .
   uv run pytest
   git add .
   git commit -m "feat(w01-d02): add DeepSeek parameter and caching benchmark lab"
   git push
   ```
4. **防烂尾保底（MVC）**：若某天加班仅有 20 分钟，只提交接口骨架或 1 条测试 + `NOTES.md` 记录，周末再补齐集成。
