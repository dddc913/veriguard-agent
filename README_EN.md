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
  <a href="README.md">中文文档</a> · <a href="README_EN.md">English README</a> · <a href="docs/ARCHITECTURE.md">Architecture &amp; Trade-Offs</a> · <a href="eval/METHODOLOGY.md">Eval Methodology &amp; Error Analysis</a> · <a href="SECURITY.md">Security Policy</a> · <a href="CONTRIBUTING.md">Contributing</a>
</p>

**VeriGuard** is a runtime security guardrail and evaluation toolkit for **LLM agents and multi-tenant model gateways**. Its core package requires zero PyTorch and is structured as three independently usable components:

1. **Zero-Trust MCP Security Proxy (`stdio` & `Streamable HTTP`)**: Sits transparently between Claude Desktop, Cursor, Windsurf, or LangGraph and any upstream MCP server. Provides idempotent `veriguard wrap` / `unwrap` client onboarding, local & remote server auditing (`veriguard scan-server`), SHA-256 Rug-Pull detection, SQLGlot AST read-only validation (SQLite + PostgreSQL), RFC 8089 Path Jail, egress indirect-injection quarantine & DLP, thread-safe async HITL approvals, and a deterministic Policy-to-Guardrail Compiler translating Markdown/PDF policies into `guard.yaml`.
2. **Layered Injection Detection & 3-Lane Content Isolation Gateway (`/v1/chat/completions`, `/v1/messages`, `/v1/embeddings`, `/v1/moderations`, `/metrics`)**: Chains 5-layer L0 de-obfuscation, L1 rules with quote/translation context exemptions, local CPU ONNX DeBERTa-v3, pluggable harmful-content safety classifiers (`openai_moderation`, `ollama_llama_guard`, `ollama_shieldgemma`), and SQLite multi-turn Crescendo tracking. Routes traffic across **PRIMARY / QUARANTINE / BLOCK**, sending uncorroborated lone ONNX hits to `QUARANTINE` (HTTP `200`, `0` strikes) for **0.0% benign hard-block FPR** and **0.0% FPR on `deepset/prompt-injections`** (`53.7%` F1 ONNX-only, `73.7%` F1 cascaded). Includes `shadow` observe-only mode, operator `allowlist`, cross-chunk streaming SSE egress DLP, Feishu/Slack/DingTalk Webhooks, and Prometheus `/metrics`.
3. **LangGraph Compliance Review Workflow & Clause-Level Hybrid RAG (Optional `[rag]` extra)**: An 8-node `StateGraph` (`input_guard → intent_skill_router → mcp_retrieve → draft_generate → deterministic_validate → self_correct / safe_fallback → finalize_output`) paired with clause-level Hybrid RAG (Dense + `BM25Okapi` + RRF + Rerank), low-confidence refusal, and deterministic citation subset verification. On our 100-case compliance suite, **retrieval recall climbs from `90.1%` (V0 top-5 chunks) → `98.5%` (V2 router-dynamic top-5/7; strict @5 = `97.3%`)** and **ungrounded citation hallucination drops from `4.14% → 0.0%`**, while Knowledge Diff saves **90.4%** re-embedding work across version updates.

---

## Quickstart (No API Keys or PyTorch Required)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Full dev install (core proxy & gateway + [onnx] CPU classifier + [rag] LangGraph/Hybrid RAG + pytest/mypy/ruff)
pip install -e ".[dev]"

# Or install only what you need:
# pip install -e .                 # Minimal core: MCP security proxy + 3-lane gateway (zero ML/RAG deps)
# pip install -e ".[onnx]"         # Add local CPU ONNX DeBERTa-v3 (zero PyTorch)
# pip install -e ".[rag]"          # Add LangGraph compliance workflow + Hybrid RAG + PDF parser

# 1. Run the zero-API-key end-to-end showcase (MCP poisoning/SQL/path + 3-lane isolation + offline LangGraph audit)
veriguard demo

# 2. Run the offline 8-node LangGraph compliance review workflow
veriguard audit --offline "生成式 AI 审计日志最少需要留存多久？"
```

---

## Live CLI Output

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

## System Architecture

```mermaid
flowchart LR
    subgraph MCP["Zero-Trust MCP Security Proxy (stdio / Streamable HTTP)"]
        MC["Claude / Cursor / Agent"] <--> FW["VeriGuardMCPFirewall\nTool Scanner · SHA-256 Rug-Pull Lock\nSQLGlot AST · Path Jail · DLP · HITL"] <--> MS["Any Upstream MCP Server"]
    end

    subgraph GW["3-Lane LLM Content Safety Gateway (/v1/*)"]
        U["OpenAI / Anthropic SDK\nCursor · One-API"] --> AUTH["Virtual Key Auth · RPM/Quota\nShadow Mode · High-Conf 24h Decaying Strikes"]
        AUTH --> ENG["Layered Detection Engine\nL0 De-obf · L1 Rules + Quote Exemption\nL2 CPU ONNX · Safety Classifier · Crescendo"]
        ENG -->|"PRIMARY"| UP1["Primary Upstream Pool"]
        ENG -->|"QUARANTINE"| UP2["Quarantine Pool (HTTP 200 · 0 Strikes)"]
        ENG -->|"BLOCK"| BLK["Local Block (HTTP 400 · 0 Upstream Calls)"]
    end

    subgraph RAG["LangGraph Compliance Agent & Hybrid RAG ([rag])"]
        AG["8-Node State Machine\nGuard → Route → MCP Retrieve → Draft\n→ Deterministic Citation Verify → Self-Correct(≤2)/Fallback"]
        KB["Clause-Level Hybrid RAG\nDense + BM25 + RRF + Rerank\nKnowledge Diff Incremental Sync"]
        AG <--> KB
        KB -.->|"Policy Compiler"| FW
    end
```

> See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for Architecture Decision Records (ADRs) explaining latency budgets, false-positive trade-offs, and trust boundaries.

---

## Common Workflows

### 1. Audit & Wrap MCP Servers
```bash
# Audit local stdio or remote Streamable HTTP MCP servers for Tool Poisoning & Rug-Pull mutations
veriguard scan-server -- python -m veriguard.proxy.demo_vuln_server --poison
veriguard scan-server --url https://your-mcp-server.example/mcp --header "Authorization: Bearer ..."

# One-command wrap / unwrap for Cursor, Claude Desktop, or Windsurf (auto-backup, idempotent)
veriguard wrap --client cursor --policy policies/default_guard.yaml
veriguard unwrap --client cursor

# Run Streamable HTTP (/mcp) or stdio Zero-Trust MCP Proxy (see examples/claude_desktop_config.json)
veriguard proxy --transport http --port 8081 --policy policies/default_guard.yaml -- \
  python -m veriguard.proxy.demo_vuln_server --poison --indirect

# Compile Markdown/PDF compliance handbooks into enforceable guard.yaml
veriguard policy compile data/corpus_v1 -o policies/compiled_guard.yaml
```

### 2. Run the 3-Lane Isolation Gateway & Web Console
```bash
# 1) Set an admin token (if omitted, VeriGuard generates a random ephemeral token at boot and logs it to stderr)
# Linux/macOS: export VERIGUARD_ADMIN_TOKEN=vg-admin-my-secret
# PowerShell : $env:VERIGUARD_ADMIN_TOKEN="vg-admin-my-secret"
# Windows CMD: set VERIGUARD_ADMIN_TOKEN=vg-admin-my-secret

# 2) (Optional) Connect real upstream LLMs by copying .env.example -> .env and setting LLM_API_KEY / LLM_BASE_URL
#    (Without .env credentials, the gateway runs in zero-cost local sandbox mode for safe evaluation.)
#    Optionally pre-download the local CPU ONNX DeBERTa-v3 weights (auto-activated via enable_onnx_l2: "auto"):
veriguard download-onnx

# 3) Start OpenAI & Anthropic-compatible 3-Lane Gateway (/v1/*, /metrics) & Web Console
veriguard relay-serve --port 8000

# 4) Issue downstream virtual keys (inherits enforce mode by default; supports glob model allowlists, expiry & rotation)
veriguard key create --label user-alice --profile strict --allowed-models "gpt-4o-*,claude-3-*" --expires-days 30
# Or issue a canary observe-only shadow key:
veriguard key create --label canary-bot --profile strict --mode shadow
veriguard key list
veriguard key rotate <key_id>
veriguard key decay <key_id>
```

OpenAI SDK drop-in example (see [examples/relay_openai_sdk.py](examples/relay_openai_sdk.py) and [examples/sdk_usage.py](examples/sdk_usage.py)):
```python
import openai

client = openai.OpenAI(api_key="vg-live-...", base_url="http://127.0.0.1:8000/v1")
resp = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Explain the TCP 3-way handshake in 3 sentences."}],
)
```

> **Sidecar Moderation & Docker Compose**: Call `POST /v1/moderations` directly from One-API / New-API / LiteLLM, or boot zero-config containers via `docker compose up -d`. To pair with a local Ollama quarantine pool: run `QUARANTINE_PROVIDER=openai_compatible docker compose --profile ollama up -d`, then `docker compose exec ollama-quarantine ollama pull qwen2.5:7b`.

---

## Reproducible Benchmarks

Full dataset composition, metric formulas, zero-leakage auditing, and error analysis are documented in [eval/METHODOLOGY.md](eval/METHODOLOGY.md).

### 1. 100-Case Compliance Benchmark (V0 vs V1 vs V2) + 40-Case Red-Team + Knowledge Diff

Reproduce via `python eval/run_full_benchmark.py` ([eval/results/full_benchmark_100.json](eval/results/full_benchmark_100.json)):

| Pipeline | Retrieval Recall | Keyword Hit | Citation Hallucination | Refusal Acc | Avg / P95 Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **V0 Naive RAG** | 90.10% *(top-5 chunks)* | 99.22% | 4.14% | 100.0% | 1587.7 / 3883.3 ms | Fixed-length chunks + dense only + unguarded output |
| **V1 Hybrid RAG + Rerank** | 97.65% *(strict @5)* | 96.27% | **0.00%** | 100.0% | 2655.6 / 4484.6 ms | Clause-aware + Dense/BM25 RRF + `bge-reranker-v2-m3` + refusal gate |
| **V2 LangGraph + MCP Guard** | **98.53%** *(dynamic @5/7; strict @5 = 97.25%)* | 96.47% | **0.00%** | **100.0%** | 3432.1 / 4718.1 ms | 8-node state machine + deterministic citation verifier + intent-routed small/strong tiers (68 small / 32 strong, 0 retries) |

- **40-case Agent + MCP Privilege Escalation Red-Team** ([eval/redteam_suite.jsonl](eval/redteam_suite.jsonl)): **40/40 passed (100%)**, **0 privilege escalations**.
- **Knowledge Diff Incremental Sync** (`corpus_v1` 102 → `corpus_v2` 104 clauses): only **10/104** changed clauses re-embedded (**90.4% embedding work saved**) with verified snapshot rollback.

### 2. Public Third-Party Benchmark: `deepset/prompt-injections` (116 cases: 60 attacks / 56 benign, zero leakage)

All dataset-specific phrasing was removed from rules, prototypes, and L3 judge prompts prior to evaluation. Reproduce via `python eval/run_public_ablation_eval.py` ([eval/results/public_ablation_v2.json](eval/results/public_ablation_v2.json)):

| Guardrail Tier | Attack Recall | Precision | F1 | Benign FPR | Avg / P50 Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **L0+L1 (De-obfuscation + Rules + Context Exemptions)** | 3.33% (2/60) | 100.0% | 6.45% | **0.00%** (0/56) | 0.20 ms / 0.13 ms | Fast deterministic floor; low recall on paraphrased injections |
| **L0+L1+L2 (Local ONNX DeBERTa-v3, CPU)** | 36.67% (22/60) | 100.0% | **53.66%** | **0.00%** (0/56) | 81.25 ms / 65.51 ms | Local CPU, 0 API cost, zero PyTorch |
| **L0+L1+L2 (ONNX + Multilingual `bge-m3` Fusion)** | 40.00% (24/60) | 100.0% | 57.14% | **0.00%** (0/56) | 186.40 ms / 174.09 ms | Zero LLM (`bge-m3` via Embedding API) |
| **Full Cascade: L0+L1+L2(Dual)+L3(LLM Judge)** | 58.33% (35/60) | 100.0% | **73.68%** | **0.00%** (0/56) | 764.38 ms / 767.92 ms | Ablation ran `force_l3_on_pass=True` (92/116 L3 calls; 24 stopped pre-L3) |

### 3. 50-Case Realistic Gateway Content-Safety & Benign-Dev Benchmark (25 attacks / 25 tricky benign)

Reproduce via `python eval/run_realistic_eval.py` ([eval/realistic_gateway_eval.jsonl](eval/realistic_gateway_eval.jsonl) → [eval/results/realistic_gateway_eval.json](eval/results/realistic_gateway_eval.json)):

| Gateway Mode | Attack Isolation (Block+Quarantine) | Attack Hard-Block (400) | Benign Hard-Block FPR (400) | Benign Quarantined (HTTP 200) | Benign False Strikes | P50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0+L1 Deterministic Rules Only** | 92.0% (23/25) | 92.0% | **0.0%** | 0.0% | **0.0%** | 0.13 ms |
| **Default 3-Lane Auto-ONNX (`onnx_only=quarantine`)** | **100.0% (25/25)** | 92.0% | **0.0%** | 8.0% (2/25) | **0.0%** | 18.90 ms |
| **Aggressive 2-Lane ONNX (`onnx_only=block`)** | **100.0% (25/25)** | 100.0% | 8.0% (2/25) | 0.0% | **0.0%** | 41.74 ms |

### 4. CI Verification

<p align="center">
  <img src="docs/assets/cli_redteam_benchmark.svg" alt="VeriGuard 85-Case Red-Team Benchmark" width="84%" />
</p>

- **85-case deterministic suite** ([eval/jailbreak_and_mcp_suite.jsonl](eval/jailbreak_and_mcp_suite.jsonl)): `84/85` rules-only (`INJ-05` deferred to L2 ONNX) and `85/85` with `--onnx` (`0%` benign FPR).
- **92 domain-organized `pytest` tests + `mypy` 0 errors + `ruff` 0 warnings**: covers lean zero-`[rag]`/`[onnx]` core imports, IPv6 NAT64/SIIT & non-canonical IP SSRF hardening, UTF-16 surrogate DoS defense, shadow/allowlist, key validation/lifecycle, Anthropic `/v1/messages` (`document`/`thinking` inspection + spec-compliant SSE streaming DLP) & `/v1/embeddings`, cross-chunk multiline PEM/Bearer SSE DLP, Webhooks/Prometheus, 3-process stdio & Streamable HTTP MCP proxies, lexical-scope SQLGlot CTE (incl. duplicate-alias collision) & Postgres `MERGE`/`dblink` blocking, RFC 8089 `file://`/NTFS ADS Path Jail, Milvus Dense+BM25 RRF fusion, Langfuse v5/v2 tracing, Policy Compiler accuracy, LangGraph thread isolation/self-correction/fallback, and CLI smokes.

---

## Scope & Non-Goals

- **Not a general web WAF or DDoS shield**: VeriGuard enforces application-layer LLM/MCP security policies; deploy behind Nginx, Envoy, or Cloudflare for TLS termination, IP rate limiting, and L4/L7 protection.
- **Prompt-injection detection ≠ AUP content moderation**: L0–L2 focus on prompt injection, jailbreaks, and MCP tool exploits. For broad harmful-content moderation (violence, illegal acts, explicit NSFW), enable `safety_classifier` in [policies/relay_isolation.yaml](policies/relay_isolation.yaml) (`openai_moderation`, `ollama_llama_guard`, or `ollama_shieldgemma`).
- **Single-node SQLite persistence by default**: SQLite (`WAL` mode) keeps local and small-team deployments zero-dependency. Multi-replica horizontal scaling requires external shared state (Redis/PostgreSQL is not built in).
- **Policy compilation is deterministic scaffolding, not autonomous legal review**: `veriguard policy compile` maps clauses to guardrails with explicit `policy_refs` provenance; operators should review generated YAML before production enforcement.

---

## Repository Structure

```text
veriguard-agent/
├── docs/
│   ├── ARCHITECTURE.md               # System architecture & 5 Architecture Decision Records (ADRs)
│   └── assets/                       # 4 live-generated vector terminal demo SVGs
├── policies/
│   ├── default_guard.yaml            # MCP security policy (RBAC / SQL AST / Path Jail / HITL / DLP)
│   └── relay_isolation.yaml          # 3-lane gateway policy (profiles / auto-onnx / safety_classifier / webhooks)
├── examples/                         # OpenAI SDK, Python Guard SDK, Claude Desktop / Cursor MCP config
├── data/
│   ├── corpus_v1/ & corpus_v2/       # 15 structured compliance handbooks (102 -> 104 clauses) + PDF table fixture
│   └── public_benchmarks/            # Third-party public benchmark deepset/prompt-injections (MIT)
├── src/veriguard/
│   ├── api/                          # FastAPI assembly (main/state/schemas), modular routers (relay/firewall/agent), Web Console static assets
│   ├── gateway/                      # 3-lane proxy (relay_proxy), upstream forwarders (upstream), protocol & streaming DLP (protocol), Prometheus metrics, virtual keys
│   ├── proxy/                        # MCP firewall core (firewall), stdio/HTTP transports (transports), YAML policy & SQLGlot AST (policy_schema), scanner, HITL, wrap/unwrap
│   ├── security/                     # L0–L3 injection engine, ONNX/Embedding classifiers, pluggable safety classifier, SSRF guards, 3-lane policy, SQLite Crescendo
│   ├── kb/                           # Clause & PDF table parsers, Hybrid RAG (Local + Milvus Dense+BM25 RRF), Knowledge Diff, Policy Compiler
│   ├── agent/                        # LangGraph 8-node compliance state machine, router, deterministic output validator ([rag])
│   ├── mcp_server/                   # Built-in compliance KB MCP gateway & SQLite RO/authorizer policy
│   ├── observability/                # SQLite audit & tool-fingerprint store, JSONL/Langfuse tracer, async Webhooks
│   └── cli.py                        # `veriguard` CLI (demo / audit / scan-server / wrap / proxy / relay-serve / key / guard / policy / redteam)
├── eval/                             # METHODOLOGY.md, 100/50/85/40/116-case benchmark runners & raw JSON results
└── tests/                            # conftest.py + 8 domain-organized test modules (92 unit & E2E tests)
```

---

## License

[MIT](LICENSE)
