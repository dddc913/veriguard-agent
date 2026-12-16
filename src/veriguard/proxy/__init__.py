"""VeriGuard Zero-Trust MCP Security Proxy & Scanner (lazy exports to keep `python -m` stdio clean)."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ApprovalDecision",
    "FirewallPolicy",
    "FirewallPolicyEvaluator",
    "HITLApprovalBroker",
    "RolePolicy",
    "SecuritySettingsPolicy",
    "ServerAuditReport",
    "ToolFirewallDecision",
    "ToolRiskReport",
    "ToolRule",
    "VeriGuardMCPFirewall",
    "audit_upstream_http_server",
    "audit_upstream_stdio_server",
    "build_proxy_mcp_server",
    "classify_privilege",
    "connect_firewalled_stdio_proxy",
    "run_http_proxy",
    "run_stdio_proxy",
    "scan_server_tools",
    "scan_tool_definition",
    "validate_sql_ast_readonly",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "ApprovalDecision": ("veriguard.proxy.hitl", "ApprovalDecision"),
    "HITLApprovalBroker": ("veriguard.proxy.hitl", "HITLApprovalBroker"),
    "FirewallPolicy": ("veriguard.proxy.policy_schema", "FirewallPolicy"),
    "FirewallPolicyEvaluator": ("veriguard.proxy.policy_schema", "FirewallPolicyEvaluator"),
    "RolePolicy": ("veriguard.proxy.policy_schema", "RolePolicy"),
    "SecuritySettingsPolicy": ("veriguard.proxy.policy_schema", "SecuritySettingsPolicy"),
    "ToolFirewallDecision": ("veriguard.proxy.policy_schema", "ToolFirewallDecision"),
    "ToolRule": ("veriguard.proxy.policy_schema", "ToolRule"),
    "validate_sql_ast_readonly": ("veriguard.proxy.policy_schema", "validate_sql_ast_readonly"),
    "ServerAuditReport": ("veriguard.proxy.tool_scanner", "ServerAuditReport"),
    "ToolRiskReport": ("veriguard.proxy.tool_scanner", "ToolRiskReport"),
    "classify_privilege": ("veriguard.proxy.tool_scanner", "classify_privilege"),
    "scan_server_tools": ("veriguard.proxy.tool_scanner", "scan_server_tools"),
    "scan_tool_definition": ("veriguard.proxy.tool_scanner", "scan_tool_definition"),
    "VeriGuardMCPFirewall": ("veriguard.proxy.firewall", "VeriGuardMCPFirewall"),
    "audit_upstream_http_server": ("veriguard.proxy.transports", "audit_upstream_http_server"),
    "audit_upstream_stdio_server": ("veriguard.proxy.transports", "audit_upstream_stdio_server"),
    "build_proxy_mcp_server": ("veriguard.proxy.transports", "build_proxy_mcp_server"),
    "connect_firewalled_stdio_proxy": ("veriguard.proxy.transports", "connect_firewalled_stdio_proxy"),
    "run_http_proxy": ("veriguard.proxy.transports", "run_http_proxy"),
    "run_stdio_proxy": ("veriguard.proxy.transports", "run_stdio_proxy"),
}


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = __import__(mod_name, fromlist=[attr])
        return getattr(mod, attr)
    raise AttributeError(f"module 'veriguard.proxy' has no attribute {name!r}")
