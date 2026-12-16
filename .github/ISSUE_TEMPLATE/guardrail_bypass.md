---
name: Guardrail Bypass / False Positive Report
about: Report a prompt-injection bypass, MCP policy bypass, or benign false positive
title: "[Guardrail] "
labels: security
---

> **Security Note:** If this is a critical vulnerability affecting production deployments, please open a private GitHub Security Advisory per `SECURITY.md` instead of a public issue.

## Report Type
- [ ] Guardrail Bypass (False Negative)
- [ ] Benign False Positive (False Block / False Strike)
- [ ] MCP Tool Poisoning / SQL AST / Path Jail Evasion

## Minimal Reproducer
- Target component (`guard` / `relay` / `mcp proxy` / `langgraph agent`):
- Active layers (`L0+L1` / `L2 ONNX` / `Safety Classifier` / `L3`):
- Minimal sanitized input or tool call:

## Expected vs. Actual Verdict
- **Expected:** (e.g., `BLOCK` / `QUARANTINE` / `PRIMARY`)
- **Actual:** (paste `veriguard guard --json-out` or response headers/JSON)
