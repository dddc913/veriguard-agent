# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :---: |
| `3.x` (AI Relay 3-Lane Isolation Proxy & Zero-Trust MCP Firewall) | Yes |
| `2.x` (Legacy MCP Firewall) | Security fixes only |

## Security Architecture & Trust Boundaries

VeriGuard enforces strict separation between untrusted downstream traffic and operator control planes:
- **Admin Control Plane Authentication**: All management, diagnostic, and compliance endpoints (`/api/v1/relay/*`, `/api/v1/hitl/*`, `/api/v1/policy/*`, `/api/v1/firewall/audit/*`, `/api/v1/audit/mcp`, `/api/v1/scanner/*`, `/api/v1/kb/*`, `/api/v1/guard/*`, `/api/v1/proxy/*`, `/api/v1/chat*`) require `VERIGUARD_ADMIN_TOKEN` via `X-VeriGuard-Admin-Token` or `Authorization: Bearer`. If unset, an ephemeral random token is generated at boot and printed to `stderr`.
- **SSRF & Upstream Secret Isolation**: Modifying upstream OR `safety_classifier` `base_url`, `provider`, or `api_key_env` via HTTP `PUT /api/v1/relay/config` is blocked by default (`ALLOW_REMOTE_UPSTREAM_MUTATION=false`). Upstream & classifier `api_key_env` is restricted to an explicit allowlist (`LLM_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `SILICONFLOW_API_KEY`, `QUARANTINE_API_KEY`, `VERIGUARD_UPSTREAM_*`). Cloud metadata hosts (`169.254.169.254`, `100.100.100.200`, `metadata.google.internal`), trailing FQDN dots, non-canonical hex/octal/shorthand IPv4 representations, IPv6 NAT64/SIIT/IPv4-compatible translation prefixes (`64:ff9b::/96`, `64:ff9b:1::/48`, `::ffff:0:0:0/96`, `::/96`), and HTTP redirects on outbound classifier/webhook calls are rejected. Outbound alert webhooks additionally reject private/loopback DNS resolutions by default (`allow_private_url: false`), whereas upstream LLM/Ollama channels intentionally permit private LAN/Docker hostnames.
- **Client Header Isolation**: Downstream clients cannot downgrade their key's policy profile via `X-VeriGuard-Profile` or reset multi-turn Crescendo tracking via `X-VeriGuard-Session`. Once any virtual key exists in SQLite, anonymous fallback is automatically disabled so banned keys cannot evade enforcement.
- **MCP Firewall Defense-in-Depth**: Persistent SQLite Tool Poisoning & Rug-Pull locks enforced on `tools/call` even if `tools/list` is skipped; nested dict/list argument traversal for RFC 8089 `file://` / NTFS ADS Path Jail & SQLGlot AST (`build_scope` lexical CTE resolution, `MERGE`/`COPY`/`ATTACH`/`dblink`/`pragma_*`/`pg_*`/`lo_*`, system tables); SQLite `?mode=ro` + `set_authorizer` defense-in-depth on built-in audit SQL; egress quarantine on `TextContent`, `EmbeddedResource` (text & base64 blobs), `structured_content`, `resources/read`, and `prompts/get`.

## Reporting a Vulnerability or Guardrail Bypass

If you discover a security bug or guardrail bypass:
1. **Do not** open a public issue with live exploit payloads against production deployments.
2. Open a private GitHub Security Advisory with a minimal reproducer and expected vs. actual verdict.
3. Confirmed bypasses will be patched and permanently added to the CI regression suite.
