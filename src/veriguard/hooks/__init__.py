"""Native Host Coding Agent Hook Adapter & Installer (Claude Code, Cursor, Gemini CLI)."""

from __future__ import annotations

from veriguard.hooks.adapter import HookEvaluation, evaluate_hook_payload, format_client_hook_response
from veriguard.hooks.installer import (
    HookInstallSummary,
    install_native_hooks,
    resolve_hook_config_path,
    uninstall_native_hooks,
)

__all__ = [
    "HookEvaluation",
    "HookInstallSummary",
    "evaluate_hook_payload",
    "format_client_hook_response",
    "install_native_hooks",
    "resolve_hook_config_path",
    "uninstall_native_hooks",
]
