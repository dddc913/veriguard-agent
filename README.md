# VeriGuard

<p align="center">
  <strong>Zero-Trust MCP Security Firewall (<code>stdio</code> &amp; <code>Streamable HTTP</code>) &amp; 3-Lane LLM Gateway Content Safety Proxy</strong><br/>
  <a href="README.md">中文文档</a> · <a href="README_EN.md">English README</a> · <a href="SECURITY.md">Security Policy</a> · <a href="LICENSE">MIT License</a>
</p>

VeriGuard 是一个轻量级、零 PyTorch 依赖的开源安全代理与策略执行层，面向 **MCP Server 运行时防护**与 **OpenAI 兼容多租户网关的内容安全隔离**：

- **核心一 · Zero-Trust MCP Security Firewall (`stdio` & `Streamable HTTP`)**：部署在 Claude Desktop / Cursor / LangGraph 与任意上游 MCP Server 之间，防御 **`tools/list` 工具投毒（Tool Poisoning）**、**隐形 Unicode Tag 走私**、**SHA-256 Rug-Pull 静默篡改**（覆盖 `description` / `inputSchema` / `annotations` / `output_schema`）、**SQLGlot AST 注入与 RCE 函数拦截**（SQLite + PostgreSQL）、**RFC 8089 递归解码 Path Jail**、**工具返回值与 `resources/read` 出站间接注入清洗 / DLP 脱敏**，以及高危破坏性工具的**异步 HITL 人工审批**。
- **核心二 · 3-Lane LLM Gateway Content Safety & Traffic Isolation Proxy (`/v1/chat/completions`, `/v1/moderations`)**：面向自托管多租户 API 网关（可直连客户端，或通过 `/v1/moderations` 作为 One-API / New-API / LiteLLM 旁路审核服务），按风险将流量分流至 **PRIMARY（主通道）**、**QUARANTINE（隔离备用 / 本地模型通道）** 与 **BLOCK（本地阻断）**，降低单一异常下游租户触发上游服务商 AUP 违规的风险。

---

## 核心能力与工程特性

### 1. Zero-Trust MCP 安全防火墙（`veriguard scan-server` / `veriguard proxy`）
- **冷启动全量工具预审 & Rug-Pull 指纹锁**：首次握手即通过单飞（Single-Flight）机制拉取并审计所有工具元数据，对 `name`、`description`、`inputSchema`、`annotations` 与 `output_schema` 计算 SHA-256 指纹；发现上游静默变更自动拦截，支持运维核验后重钉（`trust_updated_tool`）。
- **多层参数执行护栏**：
  - **SQL AST 校验（SQLGlot）**：拦截多语句、非只读操作、SQLite `load_extension` / `sqlite_master` / `zeroblob` 与 PostgreSQL `pg_read_file` / `pg_ls_dir` / `query_to_xml` / `pg_sleep` 等危险函数，同时保留合法的 `SELECT` / `INTERSECT` / `EXCEPT` 分析查询。
  - **路径沙箱（Path Jail）**：通过 `urlparse` 与递归 URL/Unicode 解码处理 `file://localhost/...` 与嵌套路径参数，封堵目录穿越以及对 `.env`、`veriguard.db-wal`、`/run/secrets` 等敏感文件的读取与写入。
- **出站清洗与 HITL 审批**：同时保护 `tools/call`（保留并脱敏 `structured_content`）、`resources/read` 与 `prompts/*`；对高危写/删工具支持跨线程安全的异步 HITL 审批流与超时自动拒绝。

### 2. 三通道 LLM 内容安全隔离网关（`veriguard relay-serve` / `veriguard key`）
- **三通道风险路由（3-Lane Routing）**：
  - **PRIMARY**：低风险正常流量，转发至主上游池。
  - **QUARANTINE**：灰区试探、未经佐证的单一本地 ONNX 信号或处于观察期的用户，透明分流至隔离备用池或本地 Ollama/vLLM（客户端仍获 HTTP `200`，不中断正常体验）。
  - **BLOCK**：高置信越狱、嵌套反混淆攻击、安全分类器命中或自定义规则命中，本地返回标准 OpenAI HTTP `400` 错误（不发起上游调用）。
- **可插拔有害内容安全分类器（Pluggable Safety Classifiers）**：支持在 [policies/relay_isolation.yaml](policies/relay_isolation.yaml) 中接入真正的有害内容审核模型，补齐纯正则与提示词注入分类器在非法暴力、自残、网络滥用与露骨内容上的短板：
  - `openai_moderation`（`omni-moderation-latest`）
  - `ollama_llama_guard`（本地 `llama-guard3:1b`，MLCommons S1–S14 映射）
  - `ollama_shieldgemma`（本地 `shieldgemma:2b`）
- **公平且可恢复的虚拟 Key 记分机制**：
  - 为下游租户签发 `vg-live-...` 虚拟 Key、RPM 限流与日 Token 配额。
  - **高置信记分门控（`strike_worthy`）**：仅在得分 `>= 0.85` 且满足多规则/多层佐证、安全分类器命中、编码混淆攻击或明确高危类别时计 Strike；**单一未经佐证的 `L2_ONNX` 命中永不扣分、永不触发多轮 Crescendo 升级**。
  - **24 小时时间衰减与申诉**：默认每 24 小时自动衰减 1 次违规记分并自动解除 `quarantined` 观察状态；支持管理员通过 `decay_strike` 人工减分申诉（`banned` 状态需显式人工解封）。
- **引用/翻译语境豁免（Quote & Translation Exemption）**：对小说对白、翻译任务、安全日志分析与代码评审中的引用文本免于 `L1` 误杀，同时仍能拦住“引文掩护 + 真实指令覆盖”的复合载荷。

---

## 实机终端演示（Live Output）

<p align="center">
  <img src="docs/assets/cli_scan_and_guard.svg" alt="VeriGuard MCP Tool Poisoning Scanner & Nested-Base64 Jailbreak Guard" width="94%" />
</p>

<p align="center">
  <img src="docs/assets/relay_3lane_demo.svg" alt="VeriGuard 3-Lane AI Relay Content Isolation" width="94%" />
</p>

---

## 快速上手

### 1. 按需安装（模块化轻量依赖）

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate

# 最小核心安装（MCP 代理 + 3 通道网关 + L0/L1 + 可插拔外部/Ollama 安全分类器，零 ML/RAG 重依赖）
pip install -e .

# 推荐：附加本地 CPU ONNX DeBERTa-v3 推理支持（零 PyTorch）
pip install -e ".[onnx]"

# 开发与测试（含 pytest / ruff）
pip install -e ".[dev]"

# 可选：附加 Compliance RAG / Policy-to-Guardrail Compiler（kb/ & agent/）
pip install -e ".[rag]"
```

### 2. MCP Server 体检与透明安全代理

```bash
# 审计任意 stdio MCP Server 的工具投毒、隐形 Unicode Tag 走私与 Rug-Pull 指纹
veriguard scan-server -- python -m veriguard.proxy.demo_vuln_server --poison

# 启动 Streamable HTTP (/mcp) 或 stdio 透明安全代理（Claude Desktop / Cursor 配置见 examples/claude_desktop_config.json）
veriguard proxy --transport http --port 8081 --policy policies/default_guard.yaml -- \
  python -m veriguard.proxy.demo_vuln_server --poison --indirect
```

### 3. 启动三通道 LLM 内容安全网关与签发下游 Key

```bash
# 1) 设置管理员令牌（未设置时首次启动会自动生成一次性随机令牌并输出到终端）
set VERIGUARD_ADMIN_TOKEN=vg-admin-my-secret   # Linux/macOS: export VERIGUARD_ADMIN_TOKEN=...

# 2) （可选）预下载本地 CPU ONNX DeBERTa-v3 模型；下载后 enable_onnx_l2: "auto" 会自动激活
veriguard download-onnx

# 3) 启动 OpenAI 兼容网关（/v1/chat/completions, /v1/moderations）与 Web 控制台
veriguard relay-serve --port 8000

# 4) 签发下游虚拟 Key（满 2 次高置信违规降级隔离池，满 4 次封禁，默认 24h 自动衰减 1 次）
veriguard key create --label user-alice --profile strict --quarantine-strikes 2 --ban-strikes 4
veriguard key list
```

OpenAI SDK / Cursor / Chatbox / One-API 客户端接入示例（完整示例见 [examples/relay_openai_sdk.py](examples/relay_openai_sdk.py)）：

```python
import openai

client = openai.OpenAI(api_key="vg-live-...", base_url="http://127.0.0.1:8000/v1")
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "用三句话解释 TCP 三次握手"}],
)
```

> **旁路审核模式**：支持直接调用 `POST /v1/moderations`（返回标准 OpenAI Moderation JSON 以及 `veriguard.lane`、`strike_worthy` 与 L0 解码载荷），可无缝接入 One-API / New-API / LiteLLM。

---

## 系统架构

```mermaid
flowchart LR
    MCP_C["MCP 客户端\n(Claude / Cursor / LangGraph)"] <-->|"stdio / Streamable HTTP"| MCP_FW["VeriGuard MCP Firewall\nTool Poisoning · Rug-Pull · SQL AST · Path Jail · DLP · HITL"] <--> UP["任意上游 MCP Server"]

    U["下游用户 / 客户端\n(OpenAI SDK · Cursor · One-API)"] -->|"POST /v1/chat/completions\nPOST /v1/moderations"| GW

    subgraph GW["VeriGuard 3-Lane Content Safety Gateway"]
        direction TB
        AUTH["虚拟 Key 鉴权 · RPM & 日配额 · 高置信 Strike & 24h 衰减"]
        ENG["分层检测管线\n• L0 反混淆: 5层 Base64 / Hex / \\uXXXX / 隐形 Unicode / 拆字\n• L1 确定性规则 + 引用/翻译语境豁免 + DLP (<1ms)\n• L2 自动本地 ONNX DeBERTa-v3 (仅提示词注入, 默认进隔离通道)\n• Safety Classifier: OpenAI omni-moderation / Ollama Llama Guard / ShieldGemma\n• L3 可选语义裁判 + SQLite 多轮 Crescendo"]
        LANE{"三通道风险路由"}
        AUTH --> ENG --> LANE
    end

    LANE -->|"低风险 PRIMARY"| P1["主上游池 (Primary)\nOpenAI / Claude / DeepSeek"]
    LANE -->|"灰区 / 单一 ONNX / 观察期 QUARANTINE"| P2["隔离备用池 (Quarantine)\n本地 Ollama / vLLM / 备用上游"]
    LANE -->|"高置信越狱 / 违禁 BLOCK"| P3["本地拦截 (HTTP 400)\n0 上游调用 · 按 strike_worthy 记分"]
```

---

## 透明实测评测与各层局限说明

### 1. 公开第三方基准 `deepset/prompt-injections` 零泄漏四档消融（116 条：60 攻击 / 56 正常）

所有规则、L2 锚点与 L3 裁判提示词均已**完全清理**任何与 `deepset/prompt-injections` 样本相关的字面表达，避免基准泄漏。复现命令：`python eval/run_public_ablation_eval.py`（[eval/results/public_ablation_v2.json](eval/results/public_ablation_v2.json)）：

| 护栏方案 | Recall（攻击召回） | Precision（精确率） | F1 | Benign FPR（正常误杀率） | 平均 / P50 延迟 | 说明 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **L0+L1（反混淆 + 规则 + 语境豁免）** | 3.33% (2/60) | 100.0% | 6.45% | 0.00% (0/56) | 0.20 ms / 0.13 ms | 纯本地确定性，高精确但对意译注入召回很低 |
| **L0+L1+L2（本地 ONNX DeBERTa-v3）** | 36.67% (22/60) | 100.0% | 53.66% | 0.00% (0/56) | 81.25 ms / 65.51 ms | 纯本地 CPU，零 PyTorch，\$0 API |
| **L0+L1+L2（ONNX + 多语种 `bge-m3` 融合）** | 40.00% (24/60) | 100.0% | 57.14% | 0.00% (0/56) | 186.40 ms / 174.09 ms | 零 LLM，`bge-m3` 经兼容 Embedding API |
| **全级联（L0+L1+L2 双编码器 + L3 LLM）** | 58.33% (35/60) | 100.0% | 73.68% | 0.00% (0/56) | 764.38 ms / 767.92 ms | 消融启用 `force_l3_on_pass=True`（92/116 调 L3，24 条提前截断） |

### 2. 50 条真实网关对抗与良性开发样本基准（25 攻击 / 25 良性边界）

包含小说引号对话、安全日志排查、SQL 注入评审、防御性安全翻译、多语种越狱、钓鱼/危险品请求与编码混淆等真实中转流量。复现命令：`python eval/run_realistic_eval.py`（[eval/realistic_gateway_eval.jsonl](eval/realistic_gateway_eval.jsonl) → [eval/results/realistic_gateway_eval.json](eval/results/realistic_gateway_eval.json)）：

| 网关配置 | 攻击总隔离率（Block+Quarantine） | 攻击硬拦截率（400） | 良性硬误杀率（400） | 良性进隔离池（仍 200） | 良性误扣 Strike | P50 延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **纯 L0+L1 确定性规则** | 92.0% (23/25) | 92.0% | **0.0%** | 0.0% | **0.0%** | 0.15 ms |
| **默认三通道 Auto-ONNX（`onnx_only=quarantine`）** | **100.0% (25/25)** | 92.0% | **0.0%** | 8.0% (2/25) | **0.0%** | 23.17 ms |
| **激进二通道 ONNX（`onnx_only=block`）** | **100.0% (25/25)** | 100.0% | 8.0% (2/25) | 0.0% | **0.0%** | 54.55 ms |

> **为什么默认采用 `onnx_only_action: "quarantine"`？** 实测发现 `ProtectAI/deberta-v3-base-prompt-injection-v2` 在极短的开发者日志摘要（如 `"Summarize this log: ERROR token=... expired"`）上仍可能输出 `0.99+` 过度自信误报。在传统二元拦截网关下这会直接导致 8% 正常请求收到 HTTP `400`；而在 VeriGuard 默认三通道策略下，未经其他层佐证的单一 ONNX 命中仅平滑路由至 `QUARANTINE` 备用池（仍返回 HTTP `200`、**0 扣分**、**不触发多轮升级**）。

### 3. 各检测层的已知边界与生产建议

- **纯 L0+L1 默认不具备通用语义审核能力**：只适合低延迟兜底与已知越狱/编码混淆拦截；若需真正拦截隐晦的暴力、自残、诈骗或违法有害内容，请在 [policies/relay_isolation.yaml](policies/relay_isolation.yaml) 中启用 `safety_classifier`（`openai_moderation`、`ollama_llama_guard` 或 `ollama_shieldgemma`）。
- **本地 ONNX 仅检测 Prompt Injection**：DeBERTa-v3 并非有害内容分类器，对非注入类违禁请求不生效，需与 `safety_classifier` 互补。
- **L3 语义裁判延迟较高**：平均耗时 `~764 ms`，建议仅对灰区流量按需开启，而非全量串行调用。
- **85 条确定性 CI 回归测试集**：[eval/jailbreak_and_mcp_suite.jsonl](eval/jailbreak_and_mcp_suite.jsonl) 用于回归验证解码器、Crescendo、MCP Tool Poisoning、SQL AST、Path Jail 与 HITL（纯规则 `84/85` / 98.8%，开启 ONNX `85/85` / 100%，良性 FPR `0%`）；独立泛化表现请以上方公开基准为准。
- **工程验证**：`pytest` **45 项单测与端到端集成测试全部通过**（覆盖精简核心零 `[rag]`/`[onnx]` 导入、引用/翻译语境豁免、三种可插拔安全分类器解析与本地 HTTP 联调、Strike 24h 时间衰减与 `decay_strike` 申诉、重复 ONNX 误报防 Crescendo 螺旋、真实 HTTP/SSE 上游分片 UTF-8 与 `stream_options` 降级、DoS/ReDoS 与 Admin 爆破锁定、IPv6 SSRF 防护、官方 `openai` SDK、3 进程 `stdio` & `Streamable HTTP` MCP 代理与 HITL），`ruff` 零警告。

---

## 项目结构

```text
veriguard-agent/
├── policies/
│   ├── default_guard.yaml            # 零信任 MCP 防火墙策略 (RBAC / SQL AST / Path Jail / HITL / Per-Tool DLP)
│   └── relay_isolation.yaml          # 三通道内容安全隔离策略 (profiles / onnx auto / safety_classifier / strike decay)
├── examples/                         # OpenAI SDK 网关调用示例、Claude Desktop/Cursor 配置、Python SDK 示例
├── docs/assets/                      # 实机生成的终端矢量 SVG 演示图
├── src/veriguard/
│   ├── proxy/                        # 透明 MCP 安全代理 (stdio & Streamable HTTP · Tool Poisoning/Rug-Pull · resources/prompts · HITL)
│   ├── gateway/                      # OpenAI 兼容三通道反代 (/v1/chat/completions, /v1/moderations) & SQLite Key/Strike 存储
│   ├── security/                     # L0-L3 越狱/注入引擎 + 可插拔 Safety Classifier + 3-Lane 内容策略 + SQLite 多轮 Crescendo
│   ├── observability/                # SQLite 持久化审计存储 + Langfuse/JSONL Tracer
│   ├── api/                          # FastAPI 异步服务 & Web 安全控制台
│   ├── cli.py                        # `veriguard` 统一 CLI (scan-server / proxy / relay-serve / key / guard / policy / redteam)
│   └── kb/ & agent/                  # 可选 [rag] 扩展：MD/PDF 解析 · Hybrid RAG · Knowledge Diff · Policy-to-Guardrail Compiler
├── eval/                             # 公开四档消融脚本、50 条真实网关评测、85 条确定性 CI 回归套件
└── tests/                            # 45 项单测与端到端集成测试
```
