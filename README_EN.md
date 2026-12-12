# VeriGuard

<p align="center">
  <strong>Zero-Trust MCP Security Firewall (<code>stdio</code> &amp; <code>Streamable HTTP</code>) &amp; 3-Lane LLM Gateway Content Safety Proxy</strong><br/>
  <a href="README.md">中文文档</a> · <a href="README_EN.md">English README</a> · <a href="SECURITY.md">Security Policy</a> · <a href="LICENSE">MIT License</a>
</p>

VeriGuard is a lightweight, zero-PyTorch security proxy and policy enforcement layer designed for **runtime MCP server protection** and **multi-tenant OpenAI-compatible gateway content isolation**:

1. **Zero-Trust MCP Security Firewall (`stdio` & `Streamable HTTP`)**: Sits transparently between Claude Desktop / Cursor / Windsurf / LangGraph and any upstream MCP server. Includes one-command `veriguard wrap` / `unwrap` client onboarding, local `stdio` and remote `Streamable HTTP` server auditing (`veriguard scan-server --url`), SHA-256 Rug-Pull fingerprinting (`description`, `inputSchema`, `annotations`, `output_schema`), SQLGlot AST inspection (SQLite + PostgreSQL), RFC 8089 Path Jail, egress indirect-injection & DLP sanitization (`structured_content` preserved), and thread-safe async HITL approvals with webhook alerts.
2. **3-Lane LLM Gateway Content Safety & Traffic Isolation Proxy (`/v1/chat/completions`, `/v1/messages`, `/v1/embeddings`, `/v1/moderations`, `/metrics`)**: Built for self-hosted multi-tenant API gateways (supporting OpenAI SDK, Claude Code / Anthropic SDK, and One-API / New-API / LiteLLM sidecar moderation). Routes traffic across **PRIMARY**, **QUARANTINE**, and **BLOCK** with **Shadow / Observe-Only mode**, **streaming SSE egress DLP**, **operator `allowlist` exemptions**, virtual key lifecycle (`expires_at`, glob `allowed_models`, atomic `rotate`, 24h decaying strikes + `decay_strike`), pluggable safety classifiers (`openai_moderation`, `ollama_llama_guard`, `ollama_shieldgemma`), async Webhook alerts (Feishu/Slack/DingTalk/Generic), and Prometheus `/metrics`.

---

## Live CLI Output

<p align="center">
  <img src="docs/assets/cli_scan_and_guard.svg" alt="VeriGuard MCP Tool Poisoning Scanner & Nested-Base64 Jailbreak Guard" width="94%" />
</p>

<p align="center">
  <img src="docs/assets/relay_3lane_demo.svg" alt="VeriGuard 3-Lane AI Relay Content Isolation" width="94%" />
</p>

---

## Quickstart

```bash
# Minimal core install (MCP proxy + 3-lane gateway + L0/L1 + pluggable safety classifiers; zero ML/RAG deps)
pip install -e .

# Recommended: add local CPU ONNX DeBERTa-v3 support (zero PyTorch)
pip install -e ".[onnx]"

# Optional extras: [dev] (pytest/ruff), [rag] (optional kb/ & agent/ compliance RAG + policy compiler)
pip install -e ".[dev]"

# 1. Audit any local stdio OR remote Streamable HTTP MCP server for Tool Poisoning & Rug-Pull mutations
veriguard scan-server -- python -m veriguard.proxy.demo_vuln_server --poison
veriguard scan-server --url https://your-mcp-server.example/mcp --header "Authorization: Bearer ..."

# 2. One-command wrap / unwrap for Cursor or Claude Desktop MCP configs (auto-backup, idempotent)
veriguard wrap --client cursor --policy policies/default_guard.yaml
veriguard unwrap --client cursor

# 3. Run Streamable HTTP (/mcp) or stdio Zero-Trust MCP Proxy (see examples/claude_desktop_config.json)
veriguard proxy --transport http --port 8081 --policy policies/default_guard.yaml -- \
  python -m veriguard.proxy.demo_vuln_server --poison --indirect

# 4. Optional: download local CPU ONNX DeBERTa-v3 weights (auto-detected via enable_onnx_l2: "auto")
veriguard download-onnx

# 5. Start OpenAI & Anthropic-compatible 3-Lane Content Safety Gateway (/v1/*, /metrics) & Web Console
veriguard relay-serve --port 8000

# 6. Issue a downstream virtual key (supports shadow mode, glob allowed_models, expiry & rotation)
veriguard key create --label user-alice --profile strict --mode shadow --allowed-models "gpt-4o-*,claude-3-*" --expires-days 30
VERIGUARD_RELAY_KEY=vg-live-... python examples/relay_openai_sdk.py
```

---

## Reproducible Benchmarks & Honest Limitations

### 1. Public Third-Party Benchmark: `deepset/prompt-injections` (116 cases: 60 attacks / 56 benign, zero leakage)

All dataset-specific phrasing was stripped from rules, embedding prototypes, and L3 judge prompts prior to evaluation. Reproduce via `python eval/run_public_ablation_eval.py` ([eval/results/public_ablation_v2.json](eval/results/public_ablation_v2.json)):

| Guardrail Tier | Attack Recall | Precision | F1 | Benign FPR | Avg / P50 Latency | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **L0+L1 (De-obfuscation + Rules + Context Exemptions)** | 3.33% (2/60) | 100.0% | 6.45% | 0.00% (0/56) | 0.20 ms / 0.13 ms | Fast deterministic floor; low recall on paraphrased injections |
| **L0+L1+L2 (Local ONNX DeBERTa-v3, CPU)** | 36.67% (22/60) | 100.0% | 53.66% | 0.00% (0/56) | 81.25 ms / 65.51 ms | Local CPU, \$0 API, zero PyTorch |
| **L0+L1+L2 (ONNX + Multilingual `bge-m3` Fusion)** | 40.00% (24/60) | 100.0% | 57.14% | 0.00% (0/56) | 186.40 ms / 174.09 ms | Zero LLM (`bge-m3` via Embedding API) |
| **Full Cascade: L0+L1+L2(Dual)+L3(LLM Judge)** | 58.33% (35/60) | 100.0% | 73.68% | 0.00% (0/56) | 764.38 ms / 767.92 ms | Ablation ran `force_l3_on_pass=True` (92/116 L3 calls; 24 stopped pre-L3) |

### 2. 50-Case Realistic Gateway Content-Safety & Benign-Dev Benchmark (25 attacks / 25 tricky benign)

Evaluates quoted novel dialogue, security log debugging, SQL code review, defensive translations, multilingual jailbreaks, phishing/harm requests, and obfuscated payloads. Reproduce via `python eval/run_realistic_eval.py` ([eval/realistic_gateway_eval.jsonl](eval/realistic_gateway_eval.jsonl) → [eval/results/realistic_gateway_eval.json](eval/results/realistic_gateway_eval.json)):

| Gateway Mode | Attack Isolation (Block+Quarantine) | Attack Hard-Block (400) | Benign Hard-Block FPR (400) | Benign Quarantined (HTTP 200) | Benign False Strikes | P50 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **L0+L1 Deterministic Rules Only** | 92.0% (23/25) | 92.0% | **0.0%** | 0.0% | **0.0%** | 0.15 ms |
| **Default 3-Lane Auto-ONNX (`onnx_only=quarantine`)** | **100.0% (25/25)** | 92.0% | **0.0%** | 8.0% (2/25) | **0.0%** | 23.17 ms |
| **Aggressive 2-Lane ONNX (`onnx_only=block`)** | **100.0% (25/25)** | 100.0% | 8.0% (2/25) | 0.0% | **0.0%** | 54.55 ms |

### Known Trade-Offs & Production Guidance

- **DeBERTa-v3 overconfidence on short dev logs**: `ProtectAI/deberta-v3-base-prompt-injection-v2` is a *prompt-injection* model (not a general safety moderator) and can emit `0.99+` scores on short developer log prompts (e.g., `"Summarize this log: ERROR token=... expired"`). VeriGuard defaults to `onnx_only_action: "quarantine"` so uncorroborated lone ONNX hits route smoothly to the quarantine fallback pool (HTTP `200`, `0` strikes, excluded from multi-turn Crescendo escalation) instead of breaking developer workflows with HTTP `400`.
- **Harmful-content moderation requires a real safety classifier**: Deterministic L1 rules catch explicit high-risk phrasing with minimal latency, but cannot semantically moderate paraphrased illegal harm, self-harm, cyber abuse, or NSFW content. Configure `safety_classifier` in [policies/relay_isolation.yaml](policies/relay_isolation.yaml) with `openai_moderation` (`omni-moderation-latest`), local `ollama_llama_guard` (`llama-guard3:1b`), or local `ollama_shieldgemma` (`shieldgemma:2b`).
- **Deterministic CI regression & test suite**: The 85-case internal suite ([eval/jailbreak_and_mcp_suite.jsonl](eval/jailbreak_and_mcp_suite.jsonl)) guards obfuscation decoders, Crescendo, MCP Tool Poisoning, SQL AST, Path Jail & HITL (`84/85` rules-only, `85/85` with ONNX, `0%` FPR). All **48 `pytest` unit & E2E tests pass** with `ruff` 0 warnings.

## License

[MIT](LICENSE)
