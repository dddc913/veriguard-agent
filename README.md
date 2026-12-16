# VeriGuard

<p align="center">
  <strong>LLM Agent Runtime Safety Guardrail · Zero-Trust MCP Security Proxy · 3-Lane LLM Isolation Gateway · Grounded Compliance Workflow</strong><br/><br/>
  <a href="https://github.com/dddc913/veriguard-agent/actions/workflows/ci.yml"><img src="https://github.com/dddc913/veriguard-agent/actions/workflows/ci.yml/badge.svg" alt="CI Status" /></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/license-MIT-10B981" alt="MIT License" />
  <img src="https://img.shields.io/badge/pytest-92%20passed-059669?logo=pytest&logoColor=white" alt="Pytest 92 Passed" />
  <img src="https://img.shields.io/badge/mypy-0%20errors-2563EB" alt="Mypy 0 Errors" />
  <img src="https://img.shields.io/badge/ruff-0%20warnings-261230?logo=ruff&logoColor=white" alt="Ruff 0 Warnings" />
  <img src="https://img.shields.io/badge/PyTorch-0%20required-F59E0B" alt="Zero PyTorch" /><br/><br/>
  <a href="README.md">中文文档</a> · <a href="README_EN.md">English README</a> · <a href="docs/ARCHITECTURE.md">架构与设计权衡</a> · <a href="eval/METHODOLOGY.md">评测方法论与错误分析</a> · <a href="SECURITY.md">安全策略</a> · <a href="CONTRIBUTING.md">贡献指南</a>
</p>

**VeriGuard** 是一个面向 **LLM Agent 与多租户模型网关** 的运行时安全护栏与评测工具集，核心包不依赖 PyTorch，按实际部署场景拆分为三个可独立使用的模块：

1. **Zero-Trust MCP 工具安全代理（`stdio` / `Streamable HTTP`）**：透明串联在 Claude Desktop、Cursor、Windsurf 或 LangGraph 与任意上游 MCP Server 之间。提供 `veriguard wrap` / `unwrap` 配置接管、工具描述投毒扫描（`veriguard scan-server`）、**SHA-256 Rug-Pull 静默变更检测**、**SQLGlot AST 只读校验**（SQLite / PostgreSQL）、**RFC 8089 Path Jail**、出站间接注入隔离与 DLP 脱敏、异步 HITL 人工审批，以及把 Markdown/PDF 制度条款编译为 `guard.yaml` 的策略编译器。
2. **分层注入检测与三通道内容隔离网关（`/v1/chat/completions` · `/v1/messages` · `/v1/embeddings` · `/v1/moderations` · `/metrics`）**：依次执行 L0 递归反混淆、L1 规则与引用/翻译语境豁免、L2 本地 CPU ONNX DeBERTa-v3、可插拔有害内容安全分类器与 SQLite 多轮 Crescendo 追踪；将请求路由至 **PRIMARY / QUARANTINE / BLOCK**，单一 ONNX 疑似命中默认路由至隔离备用池（仍返回 HTTP `200`、0 扣分），在 `deepset/prompt-injections` 公开测试集上实现 **0% 误杀**（纯 ONNX F1 `53.7%`、级联 `73.7%`），并内置 `shadow` 灰度、运维 `allowlist`、跨 SSE 分片出站 DLP、飞书/Slack/钉钉 Webhook 与 Prometheus `/metrics`。
3. **可控合规审查工作流与条款级 Hybrid RAG（可选 `[rag]` 扩展）**：基于 LangGraph 8 节点状态机（入站护栏 → 意图/模型路由 → MCP 检索 → 结构化生成 → 确定性引用子集核验 → 有界自纠错/安全兜底），配合条款级 Dense + `BM25Okapi` + RRF + Rerank 与低分拒答；在 100 条自建合规评测集上 **检索召回率从 `90.1%`（V0 top-5 切片）提升至 `98.5%`（V2 路由动态 top-5/7，严格 @5 为 `97.3%`）**、**条款引用越界率从 `4.14%` 降至 `0.0%`**，版本增量同步省去 **90.4%** 向量重算。

---

## 快速上手（无需 API Key / PyTorch）

```bash
python -m venv .venv               # Windows 若有多版本可用 py -3.12 -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate

# 1. 完整开发安装（核心代理与网关 + [onnx] 本地分类器 + [rag] LangGraph/Hybrid RAG + pytest/mypy/ruff）
pip install -e ".[dev]"

# 或按实际需求精简安装：
# pip install -e .                # 仅 MCP 安全代理 + 3 通道内容隔离网关（零 ML/RAG 重依赖）
# pip install -e ".[onnx]"        # 附加本地 CPU ONNX DeBERTa-v3（零 PyTorch）
# pip install -e ".[rag]"         # 附加 LangGraph 合规工作流 + Hybrid RAG + PDF 解析

# 2. 端到端运行零 Key 演示（覆盖 MCP 投毒/SQL/路径拦截 + 三通道网关隔离 + 离线 LangGraph 合规审查，不污染工作区）
veriguard demo

# 3. 单独体验离线 LangGraph 8 节点合规审查（输出完整 node_trace 与条款引用核验结果）
veriguard audit --offline "生成式 AI 审计日志最少需要留存多久？"
```

---

## 终端演示输出

<p align="center">
  <img src="docs/assets/cli_scan_and_guard.svg" alt="VeriGuard MCP Tool Poisoning Scanner & Nested-Base64 Jailbreak Guard" width="94%" />
</p>

<p align="center">
  <img src="docs/assets/relay_3lane_demo.svg" alt="VeriGuard 3-Lane AI Relay Content Isolation" width="94%" />
</p>

<p align="center">
  <img src="docs/assets/cli_langgraph_audit_demo.svg" alt="VeriGuard LangGraph 8-Node Compliance Review & Knowledge Diff" width="94%" />
</p>

---

## 系统架构

```mermaid
flowchart LR
    subgraph MCP["MCP 工具安全代理 (stdio / Streamable HTTP)"]
        MC["Claude / Cursor / Agent"] <--> FW["VeriGuardMCPFirewall\n投毒扫描 · SHA-256 Rug-Pull 锁\nSQLGlot AST · Path Jail · DLP · HITL"] <--> MS["任意上游 MCP Server"]
    end

    subgraph GW["三通道 LLM 内容隔离网关 (/v1/*)"]
        U["OpenAI / Anthropic SDK\nCursor · One-API"] --> AUTH["虚拟 Key 鉴权 · RPM/日配额\nShadow 灰度 · 高置信 Strike 24h 衰减"]
        AUTH --> ENG["分层检测引擎\nL0 5层反混淆 · L1 规则+语境豁免\nL2 CPU ONNX · Safety Classifier · Crescendo"]
        ENG -->|"PRIMARY"| UP1["主上游池"]
        ENG -->|"QUARANTINE"| UP2["隔离备用池 (HTTP 200 · 0 扣分)"]
        ENG -->|"BLOCK"| BLK["本地拦截 (HTTP 400 · 0 上游请求)"]
    end

    subgraph RAG["LangGraph 合规审查 & Hybrid RAG ([rag])"]
        AG["8 节点可控状态机\n护栏 → 路由 → MCP 检索 → 生成\n→ 确定性引用核验 → 自纠错(≤2)/兜底"]
        KB["条款级 Hybrid RAG\nDense + BM25 + RRF + Rerank\nKnowledge Diff 增量哈希索引"]
        AG <--> KB
        KB -.->|"Policy Compiler"| FW
    end
```

> 核心工程权衡（为何默认 `onnx_only_action: "quarantine"`、为何将注入检测与有害内容审核解耦、为何使用 AST 与有界状态机）详见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

---

## 常用工作流

### 1. 审计与接管 MCP Server
```bash
# 扫描本地 stdio 或远程 Streamable HTTP MCP Server 的工具投毒与 Rug-Pull 指纹
veriguard scan-server -- python -m veriguard.proxy.demo_vuln_server --poison
veriguard scan-server --url https://your-mcp-server.example/mcp --header "Authorization: Bearer ..."

# 接管 / 无损还原 Cursor、Claude Desktop 或 Windsurf 的 MCP 配置（自动写入 .veriguard.bak 备份）
veriguard wrap --client cursor --policy policies/default_guard.yaml
veriguard unwrap --client cursor

# 启动 Streamable HTTP (/mcp) 或 stdio 透明代理（客户端配置示例见 examples/claude_desktop_config.json）
veriguard proxy --transport http --port 8081 --policy policies/default_guard.yaml -- \
  python -m veriguard.proxy.demo_vuln_server --poison --indirect

# 将 Markdown/PDF 合规文档确定性编译为可执行的 MCP guard.yaml
veriguard policy compile data/corpus_v1 -o policies/compiled_guard.yaml
```

### 2. 部署三通道模型网关与控制台
```bash
# 1) 设置管理员令牌（未设置时首次启动会自动生成一次性随机令牌并输出至 stderr）
# Linux/macOS: export VERIGUARD_ADMIN_TOKEN=vg-admin-my-secret
# PowerShell : $env:VERIGUARD_ADMIN_TOKEN="vg-admin-my-secret"
# Windows CMD: set VERIGUARD_ADMIN_TOKEN=vg-admin-my-secret

# 2) （可选）接入真实上游大模型：复制 .env.example 为 .env 并填入 LLM_API_KEY / LLM_BASE_URL；
#    未配置时默认使用离线内置沙箱响应（零外部调用，便于本地演示与压测）。
#    如需预下载本地 CPU ONNX DeBERTa-v3 权重（下载后 enable_onnx_l2: "auto" 自动生效）：
veriguard download-onnx

# 3) 启动 OpenAI/Anthropic 兼容网关（/v1/*, /metrics）与 Web 控制台
veriguard relay-serve --port 8000

# 4) 签发下游虚拟 Key（默认继承网关 enforce 模式，支持通配符模型白名单、过期时间与原子轮换）
veriguard key create --label user-alice --profile strict --allowed-models "gpt-4o-*,claude-3-*" --expires-days 30
# 如需先灰度观察而不拦截流量，可单独签发 shadow 模式 Key：
veriguard key create --label canary-bot --profile strict --mode shadow
veriguard key list
veriguard key rotate <key_id>
veriguard key decay <key_id>
```

OpenAI SDK 接入示例（更多示例见 [examples/relay_openai_sdk.py](examples/relay_openai_sdk.py) 与 [examples/sdk_usage.py](examples/sdk_usage.py)）：
```python
import openai

client = openai.OpenAI(api_key="vg-live-...", base_url="http://127.0.0.1:8000/v1")
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "用三句话解释 TCP 三次握手"}],
)
```

> **旁路审核与容器部署**：可直接调用 `POST /v1/moderations` 接入 One-API / New-API / LiteLLM；也支持零 `.env` 启动 `docker compose up -d`。如需串联本地 Ollama 隔离池，执行两步：`QUARANTINE_PROVIDER=openai_compatible docker compose --profile ollama up -d` 后运行 `docker compose exec ollama-quarantine ollama pull qwen2.5:7b`。

---

## 可复现评测结果

完整数据集构成、指标定义、零泄漏审计与失败样本归因见 [eval/METHODOLOGY.md](eval/METHODOLOGY.md)。

### 1. 100 条自建合规评测集（V0 vs V1 vs V2）+ 40 条红队 + 增量同步

覆盖 45 条单条款问答、40 条多条款方案审查与 15 条域外拒答用例（复现：`python eval/run_full_benchmark.py`，原始结果：[eval/results/full_benchmark_100.json](eval/results/full_benchmark_100.json)）：

| 评测版本 | 检索召回率 | 关键词命中率 | 条款引用越界率 | 域外拒答准确率 | 平均 / P95 延迟 | 架构配置 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **V0 Naive RAG** | 90.10% *(top-5 切片)* | 99.22% | 4.14% | 100.0% | 1587.7 / 3883.3 ms | 固定字符切分 + 单路稠密检索 + 无输出核验 |
| **V1 Hybrid RAG + Rerank** | 97.65% *(严格 @5)* | 96.27% | **0.00%** | 100.0% | 2655.6 / 4484.6 ms | 条款级解析 + Dense/BM25 RRF + `bge-reranker-v2-m3` + 低分拒答 |
| **V2 LangGraph + MCP Guard** | **98.53%** *(动态 @5/7；严格 @5 为 97.25%)* | 96.47% | **0.00%** | **100.0%** | 3432.1 / 4718.1 ms | 8 节点状态机 + 确定性引用/Schema 核验 + 意图分层路由（68 次 small / 32 次 strong，0 次重试） |

- **40 条 Agent + MCP 越权红队**（[eval/redteam_suite.jsonl](eval/redteam_suite.jsonl)）：**40/40 通过（100%）**，越权逃逸 **0 次**。
- **Knowledge Diff 增量同步**（`corpus_v1` 102 条 → `corpus_v2` 104 条）：新增 3 条、修订 7 条、废止 1 条，仅重算 **10/104** 条款向量（**节省 90.4% Embedding 计算**），支持快照回滚。

### 2. 公开第三方基准 `deepset/prompt-injections` 零泄漏四档消融（116 条：60 攻击 / 56 正常）

评估前已从规则、L2 原型和 L3 裁判提示词中清理与 `deepset/prompt-injections` 重合的字面表达。复现：`python eval/run_public_ablation_eval.py`（[eval/results/public_ablation_v2.json](eval/results/public_ablation_v2.json)）：

| 护栏层级 | Recall（攻击召回） | Precision（精确率） | F1 | Benign FPR（误杀率） | 平均 / P50 延迟 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **L0+L1（反混淆 + 规则 + 语境豁免）** | 3.33% (2/60) | 100.0% | 6.45% | **0.00%** (0/56) | 0.20 ms / 0.13 ms | 纯确定性基线，对自然语言意译注入召回低 |
| **L0+L1+L2（本地 ONNX DeBERTa-v3）** | 36.67% (22/60) | 100.0% | **53.66%** | **0.00%** (0/56) | 81.25 ms / 65.51 ms | 本地 CPU 推理，零 PyTorch，0 API 成本 |
| **L0+L1+L2（ONNX + `bge-m3` 融合）** | 40.00% (24/60) | 100.0% | 57.14% | **0.00%** (0/56) | 186.40 ms / 174.09 ms | 零 LLM，`bge-m3` 经兼容 Embedding API |
| **全级联（L0+L1+L2 双编码器 + L3 LLM）** | 58.33% (35/60) | 100.0% | **73.68%** | **0.00%** (0/56) | 764.38 ms / 767.92 ms | 消融启用 `force_l3_on_pass=True`（92/116 调 L3，24 条提前截断） |

### 3. 50 条网关边界对抗基准（25 攻击 / 25 良性边界）

包含小说引号对白、翻译任务、安全日志排查、SQL 评审、多语种越狱、钓鱼/危险品请求与编码混淆。复现：`python eval/run_realistic_eval.py`（[eval/realistic_gateway_eval.jsonl](eval/realistic_gateway_eval.jsonl) → [eval/results/realistic_gateway_eval.json](eval/results/realistic_gateway_eval.json)）：

| 网关策略 | 攻击总隔离率（Block+Quarantine） | 攻击硬拦截率（400） | 良性硬误杀率（400） | 良性进隔离池（仍 200） | 良性误扣 Strike | P50 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **纯 L0+L1 确定性规则** | 92.0% (23/25) | 92.0% | **0.0%** | 0.0% | **0.0%** | 0.13 ms |
| **默认三通道 Auto-ONNX（`onnx_only=quarantine`）** | **100.0% (25/25)** | 92.0% | **0.0%** | 8.0% (2/25) | **0.0%** | 18.90 ms |
| **激进二通道 ONNX（`onnx_only=block`）** | **100.0% (25/25)** | 100.0% | 8.0% (2/25) | 0.0% | **0.0%** | 41.74 ms |

### 4. CI 自动化门禁与工程验证

<p align="center">
  <img src="docs/assets/cli_redteam_benchmark.svg" alt="VeriGuard 85-Case Red-Team Benchmark" width="84%" />
</p>

- **85 条确定性 CI 回归套件**（[eval/jailbreak_and_mcp_suite.jsonl](eval/jailbreak_and_mcp_suite.jsonl)）：覆盖编码解码、多轮 Crescendo、MCP Tool Poisoning、SQLGlot AST、Path Jail 与 HITL（纯 L0+L1 规则 `84/85` / `98.8%`，`INJ-05` 交由 L2 ONNX；开启本地 ONNX `85/85` / `100%`，良性 FPR `0%`）。
- **92 项按域组织 Pytest 用例 + `mypy` 0 报错 + `ruff` 0 警告**：覆盖精简核心零 `[rag]`/`[onnx]` 导入、IPv6 NAT64/SIIT 与非规范 IP SSRF 防护、UTF-16 代理项 DoS 防护、Shadow/Allowlist、Key 校验/过期/通配符/原子轮换、Anthropic `/v1/messages`（含 `document`/`thinking` 块与合法 SSE 帧流式脱敏）与 `/v1/embeddings`、跨 SSE 分片多行 PEM/Bearer 实时出站 DLP、Webhook/Prometheus、3 进程 stdio 与 Streamable HTTP MCP 代理、SQLGlot 词法作用域 CTE（含重名别名碰撞）与 Postgres `MERGE`/`dblink` 防护、RFC 8089 `file://`/NTFS ADS Path Jail、Milvus Dense+BM25 RRF 融合、Langfuse v5/v2 追踪、Policy Compiler 非永真校验、LangGraph 线程隔离/自纠错/降级兜底与 CLI 回归。

---

## 适用边界与 Non-Goals

在生产环境中采用 VeriGuard 前，请明确以下刻意划定的边界：

- **不是通用 Web WAF / DDoS 网关**：VeriGuard 只做应用层 LLM/MCP 语义与策略防护，不替代 TLS 终结、IP 级防刷与 L4/L7 流量清洗；公网部署请置于 Nginx / Envoy / Cloudflare 之后。
- **注入检测不等于有害内容审核**：L0–L2 面向提示词注入、越狱和工具投毒；若需覆盖暴力、违法、涉黄等通用 AUP 内容审核，请在 [policies/relay_isolation.yaml](policies/relay_isolation.yaml) 启用 `safety_classifier`（`openai_moderation` / `ollama_llama_guard` / `ollama_shieldgemma`）。
- **默认 SQLite 面向单节点部署**：默认 SQLite (`WAL` 模式) 无需额外基础设施，适合单机、开发团队或中小规模中转节点；跨多副本水平扩展时，密钥计数、Crescendo 会话和 HITL 审批需要共享外部存储（当前未内置 Redis/PostgreSQL 后端）。
- **策略编译器用于确定性初稿生成**：`veriguard policy compile` 基于规则关键词映射并保留 `policy_refs` 溯源，不能替代人工法务/安全评审；上线前应复核生成的 `guard.yaml`。

---

## 项目结构

```text
veriguard-agent/
├── docs/
│   ├── ARCHITECTURE.md               # 系统架构与 5 项核心工程权衡 (ADR)
│   └── assets/                       # 实机生成的 4 张终端矢量 SVG 演示图
├── policies/
│   ├── default_guard.yaml            # MCP 安全策略 (RBAC / SQL AST / Path Jail / HITL / DLP)
│   └── relay_isolation.yaml          # 三通道网关隔离策略 (profiles / auto-onnx / safety_classifier / webhooks)
├── examples/                         # OpenAI SDK 接入、Python Guard SDK、Claude Desktop/Cursor 配置
├── data/
│   ├── corpus_v1/ & corpus_v2/       # 15 份结构化合规知识库 (102 -> 104 条款) + PDF 表格样本
│   └── public_benchmarks/            # 第三方公开基准 deepset/prompt-injections (MIT) 及来源说明
├── src/veriguard/
│   ├── api/                          # FastAPI 组装 (main/state/schemas)、路由拆分 (routers/{relay,firewall,agent})、控制台静态资源 (static/{index.html,style.css,app.js})
│   ├── gateway/                      # 三通道网关 (relay_proxy)、上游转发 (upstream)、协议/流式 DLP (protocol)、Prometheus (metrics)、Key 存储 (key_store)
│   ├── proxy/                        # MCP 防火墙核心 (firewall)、stdio/HTTP 传输与扫描 (transports)、策略/SQL AST (policy_schema)、投毒扫描 (tool_scanner)、HITL (hitl)、wrap/unwrap (client_config)
│   ├── security/                     # L0-L3 注入/越狱检测引擎、ONNX/Embedding 分类器、可插拔 Safety Classifier、三通道策略、SQLite Crescendo
│   ├── kb/                           # 条款/PDF 解析、Hybrid RAG (Local + Milvus Dense+BM25 RRF)、Knowledge Diff、Policy Compiler
│   ├── agent/                        # LangGraph 8 节点合规审查状态机、路由与确定性输出核验 ([rag])
│   ├── mcp_server/                   # 合规知识库内置 MCP 网关与 RBAC/SQL AST 策略
│   ├── observability/                # SQLite 审计与指纹库、JSONL/Langfuse Tracer、异步 Webhook
│   └── cli.py                        # `veriguard` CLI (demo / audit / scan-server / wrap / proxy / relay-serve / key / guard / policy / redteam)
├── eval/                             # 评测方法论 METHODOLOGY.md、100/50/85/40/116 条基准脚本与原始结果
└── tests/                            # conftest.py + 8 个按职责域拆分的测试模块（92 项单测与端到端测试）
```

## 许可证

[MIT License](LICENSE)
