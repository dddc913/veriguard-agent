"""Backwards-compatible facade & module entrypoint for VeriGuard Zero-Trust MCP Proxy."""

from __future__ import annotations

import argparse
import asyncio
import sys

from veriguard.proxy.firewall import (
    UPSTREAM_MCP_TIMEOUT_SECONDS,
    VeriGuardMCPFirewall,
    _blocked_tool_result,
    _replace_strings,
    _walk_strings,
)
from veriguard.proxy.transports import (
    _isolate_stdio_logging,
    _open_upstream_session,
    audit_upstream_http_server,
    audit_upstream_stdio_server,
    build_proxy_mcp_server,
    connect_firewalled_stdio_proxy,
    run_http_proxy,
    run_stdio_proxy,
)

__all__ = [
    "UPSTREAM_MCP_TIMEOUT_SECONDS",
    "VeriGuardMCPFirewall",
    "_blocked_tool_result",
    "_isolate_stdio_logging",
    "_open_upstream_session",
    "_replace_strings",
    "_walk_strings",
    "audit_upstream_http_server",
    "audit_upstream_stdio_server",
    "build_proxy_mcp_server",
    "connect_firewalled_stdio_proxy",
    "run_http_proxy",
    "run_stdio_proxy",
]


def _cli_main(argv: list[str] | None = None) -> None:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        idx = raw.index("--")
        opts, cmd = raw[:idx], raw[idx + 1 :]
    else:
        opts, cmd = raw, []

    parser = argparse.ArgumentParser(description="VeriGuard Zero-Trust MCP Proxy")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--role", default="developer", choices=["read_only", "developer", "admin"])
    parser.add_argument("--db", default=None)
    parser.add_argument("--transport", default="stdio", choices=["stdio", "http"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--upstream-url", default=None)
    parser.add_argument("--onnx", action="store_true")
    parser.add_argument("--pass-env", action="append", default=[])
    parser.add_argument("--no-scrub-env", action="store_true")
    ns = parser.parse_args(opts)

    if ns.transport == "http":
        asyncio.run(
            run_http_proxy(
                cmd or None,
                upstream_url=ns.upstream_url,
                policy_path=ns.policy,
                role=ns.role,
                db_path=ns.db,
                enable_onnx=ns.onnx,
                host=ns.host,
                port=ns.port,
                pass_env=list(ns.pass_env),
                scrub_env=not ns.no_scrub_env,
            )
        )
    else:
        asyncio.run(
            run_stdio_proxy(
                cmd or None,
                upstream_url=ns.upstream_url,
                policy_path=ns.policy,
                role=ns.role,
                db_path=ns.db,
                enable_onnx=ns.onnx,
                pass_env=list(ns.pass_env),
                scrub_env=not ns.no_scrub_env,
            )
        )


if __name__ == "__main__":
    _cli_main()
