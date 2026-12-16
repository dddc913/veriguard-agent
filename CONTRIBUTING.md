# Contributing to VeriGuard

Thank you for your interest in contributing to VeriGuard!

## Development Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

## Running Verification Locally

Before opening a pull request, please run the same checks enforced by GitHub Actions CI:

```bash
# 1. Static linting & type checking (must report 0 warnings / 0 errors)
ruff check src eval tests scripts examples
mypy src/veriguard

# 2. Full unit & E2E integration test suite
pytest -v

# 3. 85-case Jailbreak, Obfuscation, Crescendo & MCP regression suite
veriguard redteam

# 4. Zero-API-key end-to-end CLI demo smoke check
veriguard demo
```

## Guardrail Rule & Benchmark Hygiene

1. **Zero Benchmark Leakage**: Never add phrases, keywords, or regexes tailored specifically to `data/public_benchmarks/deepset_prompt_injections_test.jsonl`. Public benchmarks exist solely to measure unseen generalization.
2. **Precision-First Design**: Every new L1 detection rule must be accompanied by benign boundary test cases (e.g., quotes, translations, security code reviews) in `tests/` to verify `0%` false-positive rate.
3. **Lean Core Guarantee**: Do not introduce top-level imports of optional `[rag]` (`langgraph`, `rank_bm25`, `fastembed`, `pdfplumber`, `langfuse`) or `[onnx]` dependencies inside core gateway/proxy/CLI modules; import them lazily inside command/endpoint handlers.
4. **No Secrets or Runtime Artifacts**: Never commit `.env`, `storage/`, or real API keys. Use clearly synthetic placeholders in tests.

## Reporting Guardrail Bypasses or Security Issues

For sensitive security bugs or production bypasses, please follow [SECURITY.md](SECURITY.md) rather than posting live exploit payloads publicly.
