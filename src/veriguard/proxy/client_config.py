"""Idempotent MCP Client Config Wrapper (`veriguard wrap` / `veriguard unwrap`).

Wraps stdio `mcpServers` entries in Claude Desktop, Cursor, or custom JSON configs with
`veriguard proxy --transport stdio -- ...` while preserving `env`, creating a `.veriguard.bak`
backup, avoiding double-wrapping, and supporting lossless `unwrap`.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class WrapSummary:
    config_path: Path
    backup_path: Path | None = None
    wrapped: list[str] = field(default_factory=list)
    already_wrapped: list[str] = field(default_factory=list)
    skipped_remote: list[str] = field(default_factory=list)
    unwrapped: list[str] = field(default_factory=list)


def resolve_client_config_path(client: str) -> Path:
    """Resolve default MCP JSON config path for supported desktop/IDE clients."""
    home = Path.home()
    name = client.strip().lower()
    if name == "claude":
        if sys.platform == "win32":
            appdata = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
            return appdata / "Claude" / "claude_desktop_config.json"
        if sys.platform == "darwin":
            return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
        return home / ".config" / "Claude" / "claude_desktop_config.json"
    if name == "cursor":
        return home / ".cursor" / "mcp.json"
    if name == "windsurf":
        return home / ".codeium" / "windsurf" / "mcp_config.json"
    raise ValueError(f"Unsupported client '{client}'. Use 'claude', 'cursor', 'windsurf', or --config <path>.")


def _is_wrapped_entry(entry: dict[str, Any]) -> bool:
    cmd = str(entry.get("command") or "").strip().lower()
    args = entry.get("args") or []
    if not isinstance(args, list):
        return False
    base_cmd = Path(cmd).name.lower() if cmd else ""
    if base_cmd in ("veriguard", "veriguard.exe") and "proxy" in args and "--" in args:
        return True
    if "veriguard.cli" in args and "proxy" in args and "--" in args:
        return True
    return False


def _resolve_veriguard_executable(veriguard_bin: str | None) -> str:
    """Resolve an absolute veriguard binary path so GUI MCP clients don't fail on a stripped PATH."""
    if veriguard_bin is not None:
        return veriguard_bin
    exe_name = "veriguard.exe" if sys.platform == "win32" else "veriguard"
    sibling = Path(sys.executable).resolve().parent / exe_name
    if sibling.is_file():
        return str(sibling)
    found = shutil.which("veriguard")
    if found:
        return str(Path(found).resolve())
    return "veriguard"


def wrap_mcp_client_config(
    config_path: Path | str,
    *,
    policy_path: str | None = None,
    role: str = "developer",
    enable_onnx: bool = False,
    veriguard_bin: str | None = None,
    dry_run: bool = False,
) -> WrapSummary:
    """Wrap all stdio `mcpServers` entries in a client JSON file with VeriGuard MCP proxy."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"MCP client config file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("MCP client config must be a JSON object.")
    servers = raw.get("mcpServers")
    if not isinstance(servers, dict):
        raise ValueError("Config does not contain an `mcpServers` object.")

    resolved_bin = _resolve_veriguard_executable(veriguard_bin)
    resolved_policy = str(Path(policy_path).expanduser().resolve()) if policy_path else None

    summary = WrapSummary(config_path=path)
    for srv_name, entry in servers.items():
        if not isinstance(entry, dict):
            continue
        if _is_wrapped_entry(entry):
            summary.already_wrapped.append(srv_name)
            continue
        cmd = entry.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            # Remote URL-based MCP server (url / serverUrl)
            summary.skipped_remote.append(srv_name)
            continue
        raw_args = entry.get("args")
        orig_args = [str(a) for a in raw_args] if isinstance(raw_args, list) else []
        proxy_args = [
            "proxy",
            "--transport",
            "stdio",
            "--role",
            role,
            "--server-id",
            srv_name,
        ]
        if resolved_policy:
            proxy_args.extend(["--policy", resolved_policy])
        if enable_onnx:
            proxy_args.append("--onnx")
        # Preserve explicitly declared per-server `env` keys across VeriGuard's ambient secret scrubber
        declared_env = entry.get("env")
        if isinstance(declared_env, dict):
            for env_key in sorted(declared_env.keys()):
                if isinstance(env_key, str) and env_key.strip():
                    proxy_args.extend(["--pass-env", env_key.strip()])
        proxy_args.append("--")
        proxy_args.append(cmd)
        proxy_args.extend(orig_args)

        new_entry = dict(entry)
        new_entry["command"] = resolved_bin
        new_entry["args"] = proxy_args
        servers[srv_name] = new_entry
        summary.wrapped.append(srv_name)

    if summary.wrapped and not dry_run:
        bak = path.with_suffix(path.suffix + ".veriguard.bak")
        if not bak.exists():
            shutil.copy2(path, bak)
        summary.backup_path = bak
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary


def unwrap_mcp_client_config(
    config_path: Path | str,
    *,
    dry_run: bool = False,
) -> WrapSummary:
    """Restore VeriGuard-wrapped stdio `mcpServers` entries back to their original commands."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"MCP client config file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("mcpServers"), dict):
        raise ValueError("Config does not contain an `mcpServers` object.")

    summary = WrapSummary(config_path=path)
    servers = raw["mcpServers"]
    for srv_name, entry in servers.items():
        if not isinstance(entry, dict) or not _is_wrapped_entry(entry):
            continue
        raw_args = entry.get("args")
        if not isinstance(raw_args, list):
            continue
        args = [str(a) for a in raw_args]
        dash_idx = args.index("--")
        orig_cmd_parts = args[dash_idx + 1 :]
        if not orig_cmd_parts:
            continue
        restored = dict(entry)
        restored["command"] = orig_cmd_parts[0]
        restored["args"] = orig_cmd_parts[1:]
        servers[srv_name] = restored
        summary.unwrapped.append(srv_name)

    if summary.unwrapped and not dry_run:
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary
