# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `3.x` (AI Relay 3-Lane Isolation Proxy & Zero-Trust MCP Firewall) | Yes |
| `2.x` (Legacy MCP Firewall) | Security fixes only |

## Security Architecture & Trust Boundaries

VeriGuard enforces strict separation between untrusted downstream traffic and operator control planes:
- **Admin Control Plane Authentication**: All management endpoints (`/api/v1/relay/*`, `/api/v1/hitl/*`, `/api/v1/policy/*`, `/api/v1/firewall/audit/*`, `/api/v1/scanner/*`, `/api/v1/kb/*`) require `VERIGUARD_ADMIN_TOKEN` via `X-VeriGuard-Admin-Token` or `Authorization: Bearer`. If unset, an ephemeral random token is generated at boot and printed to `stderr`.
- **SSRF & Upstream Secret Isolation**: Modifying upstream `base_url`, `provider`, or `api_key_env` via HTTP `PUT /api/v1/relay/config` is blocked by default (`ALLOW_REMOTE_UPSTREAM_MUTATION=false`). Upstream `api_key_env` is restricted to an allowlist (`LLM_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `QUARANTINE_API_KEY`, `VERIGUARD_UPSTREAM_*`), and cloud metadata IPs (`169.254.169.254`, `metadata.google.internal`) are blocked.
- **Client Header Isolation**: Downstream clients cannot downgrade their key's policy profile via `X-VeriGuard-Profile` or reset multi-turn Crescendo tracking via `X-VeriGuard-Session`. Once any virtual key exists in SQLite, anonymous fallback is automatically disabled so banned keys cannot evade enforcement.
- **MCP Firewall Defense-in-Depth**: Persistent SQLite Tool Poisoning & Rug-Pull locks enforced on `tools/call` even if `tools/list` is skipped; nested dict/list argument traversal for Path Jail & SQLGlot AST (`pragma_*`, `load_extension`, `readfile`, `pg_read_file`, system tables); egress quarantine on `TextContent`, `EmbeddedResource`, `structured_content`, and `resources/read`.

## Reporting a Vulnerability or Guardrail Bypass

If you discover a security bug or guardrail bypass:
1. **Do not** open a public issue with live exploit payloads against production deployments.
2. Open a private GitHub Security Advisory with a minimal reproducer and expected vs. actual verdict.
3. Confirmed bypasses will be patched and permanently added to the CI regression suite.
