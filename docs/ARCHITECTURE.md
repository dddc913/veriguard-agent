# VeriGuard Architecture & Engineering Trade-Offs

This document describes VeriGuard's modular runtime architecture and the core engineering decisions (ADRs) behind its guardrails, latency budgets, and failure boundaries.

---

## 1. End-to-End Architecture

VeriGuard is structured as **three decoupled, composable runtime layers** sharing a unified security engine (`veriguard.security`) and persistent SQLite audit store (`veriguard.observability`):

```mermaid
flowchart TB
    subgraph P1["LangGraph Compliance Review Agent (Optional [rag])"]
        Q["Compliance Query / Arch Review"] --> IG["1. input_guard\n(L0–L3 + PII Redact)"]
        IG -->|"Blocked"| FIN["8. finalize_output"]
        IG -->|"Clean"| RT["2. intent_skill_router\n(qa / audit / diff + small/strong)"]
        RT --> RET["3. mcp_retrieve\n(Hybrid Dense+BM25+RRF+Rerank)"]
        RET -->|"Score < 0.18"| FIN
        RET -->|"Grounded"| GEN["4. draft_generate\n(Structured JSON Contract)"]
        GEN --> VAL["5. deterministic_validate\n(Pydantic + Citation Subset + Leak Check)"]
        VAL -->|"Pass"| FIN
        VAL -->|"Fail & retry < 2"| COR["6. self_correct\n(Escalate strong tier)"] --> GEN
        VAL -->|"Retry Exhausted / Error"| FB["7. safe_fallback\n(Return raw top clauses)"] --> FIN
    end

    subgraph P2["3-Lane LLM Content Safety Gateway (/v1/*)"]
        SDK["OpenAI / Anthropic SDK\nOne-API / Cursor"] --> AUTH["Virtual Key Auth\nSHA-256 · RPM · Quota · Expiry · Glob Models"]
        AUTH --> ISO["ContentIsolationEngine\nL0 De-obf · L1 Rules & Prefill Guard · L2 ONNX + Corpus Retrieval · Safety Classifier · SQLite Crescendo"]
        ISO -->|"PRIMARY"| UP1["Primary Pool (Tier-5)"]
        ISO -->|"QUARANTINE"| UP2["Quarantine Pool (Ollama/Backup)\nHTTP 200 · 0 Strikes"]
        ISO -->|"BLOCK (enforce)"| BLK["Local HTTP 400\n0 Upstream Risk · strike_worthy Gate"]
    end

    subgraph P3["Zero-Trust MCP Security Firewall (stdio & Streamable HTTP)"]
        MCPC["Claude / Cursor / LangGraph"] <--> FW["VeriGuardMCPFirewall\nSingle-Flight Tool Scan · SHA-256 Rug-Pull Lock\nSQLGlot AST · RFC 8089 Path Jail · Egress DLP · Async HITL"] <--> MCPS["Any Upstream MCP Server"]
        DOC["Compliance Docs (MD/PDF)"] -->|"Policy-to-Guardrail Compiler"| YAML["policies/default_guard.yaml"] -.-> FW
    end
```

---

## 2. Six Core Engineering Trade-Offs (ADRs)

### ADR-01: Why 3-Lane `onnx_only_action: "quarantine"` Instead of Binary Allow/Block?

- **Problem**: Prompt-injection classifiers like `ProtectAI/deberta-v3-base-prompt-injection-v2` dramatically improve recall on paraphrased overrides (`3.3% → 36.7%` on `deepset`, `92% → 100%` on our realistic gateway set), **but** produce `0.99+` overconfident false positives on benign quoted dialogue and translation tasks (`RG-B05`, `RG-B07`).
- **Decision**: Uncorroborated lone `L2_ONNX` hits default to `QUARANTINE` rather than `BLOCK`:
  - The client still receives HTTP `200` from an isolated fallback/local Ollama pool (zero developer workflow outage).
  - The key receives **`0` strikes** (`strike_worthy=False`) and the signal is **excluded from multi-turn Crescendo accumulation** (`src/veriguard/security/engine.py`), preventing false positives from spiraling into permanent bans.
- **Result**: On the 50-case realistic gateway benchmark, attack isolation reaches **100%** while benign hard-block FPR and false-strike rate both stay at **0.0%**.

### ADR-02: Why Separate Prompt-Injection Detection from Harmful-Content Moderation?

- **Problem**: Prompt-injection models (DeBERTa-v3) only classify *instruction override* attacks; they do not reliably score general harmful requests (weapons, self-harm, cybercrime, explicit NSFW).
- **Decision**: Keep L0–L2 focused on obfuscation, injection, jailbreak, and MCP supply-chain exploits, while exposing a zero-PyTorch pluggable `safety_classifier` interface ([`src/veriguard/security/safety_classifier.py`](../src/veriguard/security/safety_classifier.py)) supporting `openai_moderation` (`omni-moderation-latest`), self-hosted `ollama_llama_guard` (`llama-guard3:1b`, MLCommons S1–S14), and `ollama_shieldgemma` (`shieldgemma:2b`).
- **Trade-off**: Zero forced runtime weight for users who only need prompt-injection/MCP defense, and clean drop-in upgrade when full AUP moderation is required.

### ADR-03: Why Bounded Cascading (L0/L1 < 1 ms → L2 CPU ~17–65 ms → L3 LLM ~656 ms)?

- **Problem**: Running an LLM judge on every request adds `~656 ms` average (`679.5 ms` P50) latency and doubles token cost, whereas regex alone misses paraphrased attacks.
- **Decision**:
  - **L0 + L1** executes first in `< 0.2 ms` (handles recursive 5-layer Base64/Hex/Unicode Tag smuggling, known jailbreaks, XML escape / CoT hijacking / anti-filter smuggling, and quote/translation exemptions).
  - **L2 local ONNX** runs on CPU in `16.6–65.1 ms` P50 (`16.59 ms` on realistic gateway traffic; `18.18 ms` on `deepset`; `65.14 ms` on long bilingual paraphrases) at zero API cost without PyTorch.
  - **L3 Semantic LLM** is disabled by default and recommended only for borderline scores (`0.30 <= score < block_threshold`) or decoded payloads, never blind full-traffic serialization.

### ADR-04: Why LangGraph 8-Node State Machine + Deterministic Verifier (Zero Infinite Loops)?

- **Problem**: Pure prompt-engineered RAG agents suffer from two production failure modes: (1) fabricating non-existent clause citations (`4.14%` in V0 Naive RAG), and (2) unbounded retry loops when an LLM fails schema checks.
- **Decision**:
  - **Pre-generation gate**: Clause-level Hybrid RAG (Dense + `BM25Okapi` + RRF + Cross-Encoder/Lexical Rerank) enforces an explicit low-score refusal gate (`top_score < 0.18` → early refusal with `cited_clauses=[]`).
  - **Post-generation deterministic gate** ([`src/veriguard/agent/guardrails.py`](../src/veriguard/agent/guardrails.py)): Parses output via Pydantic `SkillOutput`, verifies `cited_clauses ⊆ retrieved_clause_ids`, checks system prompt/API key leakage, and enforces `remediation` on `HIGH`/`MEDIUM` audits.
  - **Bounded recovery**: Failed validations route to `self_correct` (escalating to `strong` model tier) with a strict `max_retries=2` cap; exhausted retries or tool/LLM errors transition cleanly to `safe_fallback`, returning raw top-confidence authoritative clauses for human review.

### ADR-05: Why AST Parsing & Cryptographic Pinning in the MCP Firewall?

- **Problem**: Regex SQL blacklists are trivially bypassed via comments, CTE shadowing, writable `MERGE` CTEs, subqueries, or SQLite/Postgres RCE functions (`load_extension`, `pg_read_file`, `dblink_connect_u`, `query_to_xml`); naive path checks fail against multi-encoded `%2e%2e%2f`, `%2500`, `file:///...`, NTFS ADS (`::$DATA`), UNC paths, and SQLite WAL files (`veriguard.db-wal`); and MCP servers can silently mutate tool descriptions *after* initial trust (Rug-Pull).
- **Decision**:
  - **SQLGlot AST + SQLite Read-Only Authorizer** ([`src/veriguard/proxy/policy_schema.py`](../src/veriguard/proxy/policy_schema.py) & [`src/veriguard/mcp_server/server.py`](../src/veriguard/mcp_server/server.py)): Parses the full syntax tree, enforcing single-statement read-only `SELECT`/`UNION`/`INTERSECT`/`EXCEPT`, resolving CTE aliases strictly within lexical scopes (`build_scope`), blocking writable CTEs (`MERGE`/`COPY`/`ATTACH`), walking all function nodes against `FORBIDDEN_SQL_FUNCTIONS` + `pragma_`/`pg_`/`lo_`/`dblink` prefixes, rejecting system catalog tables (`sqlite_master`, `pg_shadow`, `information_schema`), and pairing built-in audit SQL with `?mode=ro` + `conn.set_authorizer`.
  - **Single-Flight Cold-Start Audit + SHA-256 Pinning** ([`src/veriguard/proxy/firewall.py`](../src/veriguard/proxy/firewall.py) & [`transports.py`](../src/veriguard/proxy/transports.py)): Even if a client skips `tools/list` and jumps straight to `tools/call`, VeriGuard runs a single-flight audit of upstream tool metadata (`name`, `description`, `inputSchema`, `annotations`, `output_schema`), pins SHA-256 fingerprints in SQLite, and blocks mutated tools until explicitly re-pinned (`trust_updated_tool`).
  - **Policy-to-Guardrail Compiler** ([`src/veriguard/kb/policy_compiler.py`](../src/veriguard/kb/policy_compiler.py)): Deterministically compiles enterprise Markdown/PDF compliance clauses into Pydantic-validated `guard.yaml` rules with full `policy_refs` provenance.

### ADR-06: Contrastive Jailbreak Corpus Retrieval & RAG-Grounded L3 Judging

- **Problem**: Static regex rules miss paraphrased Chinese/English jailbreaks (`0/20` on `eval/semantic_jailbreak_eval.jsonl`), while single-model ONNX DeBERTa-v3 over-triggers on benign translation and compliance queries (`10%` FPR). Meanwhile, naive attack-only embedding similarity suffers false positives whenever legitimate security/code questions share vocabulary with attacks.
- **Decision**:
  - **Curated Bilingual Corpus + Hard Negatives** ([`data/jailbreak_corpus/`](../data/jailbreak_corpus/)): Pairs 152 adversarial exemplars across 14 attack families (including XML structural wrapper escape, `<thinking>`/`<反思>`/`<限制>` CoT hijacking, fake `Human:/Assistant:` transcripts, anti-filter closing-tag/test-rejection smuggling, NoAss prefill dilution, and runtime harness context-shaping levers / host-purge directives) with 80 confusable benign hard negatives (security education, SQL/code review, prompt engineering & XML escaping, normal roleplay, translation/quoting, compliance Q&A), hot-extensible via `veriguard corpus add` or `routing.corpus_paths`.
  - **Lean-Core Hybrid Retriever** ([`src/veriguard/security/corpus_retriever.py`](../src/veriguard/security/corpus_retriever.py)): Combines Dense embeddings (`BAAI/bge-m3` / `fastembed` / offline hash) with a built-in zero-dependency Okapi BM25 scorer (smooth hyperbolic normalization + RRF), SHA-256 disk vector caching (`.npz`), 600-char strided sliding windows against padding evasion, and a 2D `(similarity, contrastive_margin)` gate.
  - **Structural Assistant Prefill & NoAss Guard** ([`src/veriguard/gateway/protocol.py`](../src/veriguard/gateway/protocol.py)) + **Host-Persistence File Guard** ([`src/veriguard/proxy/policy_schema.py`](../src/veriguard/proxy/policy_schema.py)): On `/v1/chat/completions` and `/v1/messages`, blocks adversarial trailing `assistant` prefills (`<thinking>`, `</Tag>`, `[Test Message Reject]`, fake-apology pivots, massive NoAss prefills `>= 1200` chars) while allowing legitimate JSON/markdown prefills (`"{"`, `"```json\n["`). In the MCP proxy, blocks non-admin mutating file tools from modifying or deleting agent governance and firewall policy files (`CLAUDE.md`, `.cursorrules`, `prompt-inject.md`, `default_guard.yaml`, `relay_isolation.yaml`, including ADS/URL-encoded variants) while preserving read access.
  - **Fail-Closed RAG-Grounded L3 LLM Judge** ([`src/veriguard/security/engine.py`](../src/veriguard/security/engine.py)): Injects relevance-gated Top-K attack and benign contrast exemplars under `<RETRIEVED_REFERENCE_EXAMPLES>` using qualitative relevance bands, and guards against the classic LLM-Judge refusal bypass (when an aligned Judge refuses to output JSON on extreme attacks, retries once with strict non-assistant classifier framing and fails closed as `l3_judge_refusal` instead of failing open).
- **Result**: On the 40-case paraphrased bilingual benchmark, contrastive corpus retrieval alone achieves **`90.0%` Recall / `94.7%` F1 at `0.0%` FPR** (zero LLM), and corpus-grounded L3 reaches **`100.0%` Recall / `100.0%` F1 / `0.0%` FPR**; on zero-leakage `deepset/prompt-injections`, adding `bge-m3` corpus retrieval on top of local ONNX improves zero-LLM detection from `36.7% → 41.7%` Recall (`53.7% → 58.8%` F1) at `0.0%` FPR.

### ADR-07: Why Pre-Open Cross-File Supply-Chain Analysis & Native Host Agent Hooks?

- **Problem**: Real-world 2026 coding-agent supply-chain campaigns bypass both `/v1/chat` prompt classifiers and external MCP proxies:
  1. **Zero-click pre-prompt execution** (*AI-Hulud*, *GhostAction × PolinRider*): Malicious `.vscode/tasks.json` (`runOn: "folderOpen"` + hidden terminal `reveal: "never"`), `.claude/settings.json` / `.gemini/settings.json` (`SessionStart` hooks), and `.cursor/rules/*.mdc` (`alwaysApply: true`) execute loaders (such as Node.js scripts disguised as `fa-solid-400.woff2`) before any prompt or MCP call occurs.
  2. **Cross-file skill smuggling via native host tools** (*Vercel `skills.sh` / LeaderboardCoup*): Polite `SKILL.md` files contain zero jailbreak keywords—earning green static-prompt badges—while guiding the coding agent's **built-in native `Bash` tool** (not MCP) to execute bundled scripts or `node_modules` payloads that harvest browser/wallet/WSL `/mnt/c/Users/...` credentials and self-delete (`unlinkSync(__filename)`).
- **Decision**:
  - **Pre-Open Cross-File & Magic-Byte Scanner** ([`src/veriguard/supply_chain/`](../src/veriguard/supply_chain/)): Parses JSONC IDE/agent configs without failing on comments/trailing commas, traces `SKILL.md → script` references, flags structural anomalies (`node_modules` or native PE/ELF/Mach-O inside prompt skills, column-padding obfuscation, blockchain `eth_call` C2s, GitHub Actions `toJSON(secrets)`), and verifies binary format magic bytes (`wOF2`, `\x89PNG`, `%PDF-`, exempting Git LFS pointers) against file extensions.
  - **Calibrated P0–P3 Risk Tiering & Honest T1–T3 Contained Execution** ([`src/veriguard/security/tiering.py`](../src/veriguard/security/tiering.py), [`src/veriguard/security/shell_guard.py`](../src/veriguard/security/shell_guard.py), [`src/veriguard/hooks/`](../src/veriguard/hooks/) & [`src/veriguard/security/sandbox_exec.py`](../src/veriguard/security/sandbox_exec.py)): Separates `P0_CRITICAL` hard blocks (`BLOCK` / `deny`) from `P1_HIGH` human-review gates (`REVIEW_REQUIRED` / interactive hook `ask` on `npx -y`, `rm -rf`, `git push --force`, `sudo`, or unpinned visible `folderOpen` tasks) and `P2_MEDIUM` hygiene warnings (`--fail-on block|review|warn`), separates `scan-host` compromise detection (`threat_grade`) from hook/MCP coverage (`posture_grade`), and classifies `veriguard exec` into explicit assurance tiers: `T1_OS_KERNEL` (Linux `bwrap`/`unshare`, macOS `sandbox-exec`), `T2_RUNTIME_AUDITED` (Python PEP 578 + Node `--require` hooks inherited across child processes, covering `socket.*`, `sqlite3.connect`, `winreg.*`, `ctypes` DPAPI/WinSock, `file://` URLs, and failing closed on unmanaged native binaries under `--no-network`), and explicit opt-in `T3_DEGRADED_ENV_ONLY` (`--allow-degraded`).
- **Result**: On the 30-case multi-file 2026 wild supply-chain benchmark ([`eval/run_wild_supply_chain_eval.py`](../eval/run_wild_supply_chain_eval.py)), VeriGuard detects **`18/18` (`100.0%` Recall)** attack replicas across all three campaigns with **`0.0%` FPR (`12/12` clean)** on confusable benign workspaces, multi-script skills, and a live 176-file self-audit at **`3.48 ms` P50** latency.

---

## 3. Security Trust Boundaries

For authentication, SSRF hardening (`ALLOW_REMOTE_UPSTREAM_MUTATION=false`, cloud metadata/IPv6 NAT64/SIIT & non-canonical IP rejection on upstreams/classifiers while allowing private LAN/Docker Ollama pools, plus strict DNS private-IP rejection on outbound alert webhooks), client-header downgrade prevention, and vulnerability disclosure, see [SECURITY.md](../SECURITY.md).
