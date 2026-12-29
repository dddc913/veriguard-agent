"""Idempotent Native Agent Hook Installer & Uninstaller (`veriguard hook install/uninstall`).

Registers VeriGuard's `SessionStart` and `PreToolUse` / `BeforeTool` / `beforeShellExecution`
guards into Claude Code (`~/.claude/settings.json`), Cursor (`~/.cursor/hooks.json`), or
Gemini CLI (`~/.gemini/settings.json`) while preserving existing user settings and creating
a `.veriguard.bak` backup.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from veriguard.proxy.client_config import _resolve_veriguard_executable
from veriguard.supply_chain.jsonc import loads_jsonc

SupportedHookClient = Literal["claude", "cursor", "gemini"]
VERIGUARD_HOOK_MARKER = "hook run"


@dataclass
class HookInstallSummary:
    client: SupportedHookClient
    config_path: Path
    backup_path: Path | None = None
    installed_events: list[str] = field(default_factory=list)
    already_installed: list[str] = field(default_factory=list)
    removed_events: list[str] = field(default_factory=list)


def resolve_hook_config_path(client: SupportedHookClient) -> Path:
    home = Path.home()
    if client == "claude":
        return home / ".claude" / "settings.json"
    if client == "cursor":
        return home / ".cursor" / "hooks.json"
    if client == "gemini":
        return home / ".gemini" / "settings.json"
    raise ValueError(f"Unsupported hook client: {client}")


def _is_veriguard_cmd(cmd_str: str) -> bool:
    low = cmd_str.lower()
    return ("veriguard" in low) and (VERIGUARD_HOOK_MARKER in low)


def _quote_bin(bin_path: str) -> str:
    return f'"{bin_path}"' if (" " in bin_path and not bin_path.startswith('"')) else bin_path


def install_native_hooks(
    client: SupportedHookClient,
    *,
    config_path: Path | str | None = None,
    role: str = "developer",
    veriguard_bin: str | None = None,
    dry_run: bool = False,
) -> HookInstallSummary:
    """Idempotently install VeriGuard native hooks into a client settings/hooks JSON file."""
    target = Path(config_path) if config_path is not None else resolve_hook_config_path(client)
    raw: dict[str, Any] = {}
    if target.exists():
        loaded = loads_jsonc(target.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Hook config must be a JSON object: {target}")
        raw = loaded

    exe = _quote_bin(_resolve_veriguard_executable(veriguard_bin))
    hook_cmd = f"{exe} hook run --client {client} --role {role}"

    summary = HookInstallSummary(client=client, config_path=target)

    if client == "cursor":
        raw.setdefault("version", 1)
        hooks = raw.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            raise ValueError("Cursor `hooks` key must be a JSON object.")
        for ev in ("beforeShellExecution", "beforeFileEdit", "beforeReadFile", "beforeMCPExecution"):
            arr = hooks.setdefault(ev, [])
            if not isinstance(arr, list):
                continue
            if any(isinstance(x, dict) and _is_veriguard_cmd(str(x.get("command") or "")) for x in arr):
                summary.already_installed.append(ev)
                continue
            arr.append({"command": hook_cmd, "timeout": 10, "failClosed": True})
            summary.installed_events.append(ev)

    elif client == "claude":
        hooks = raw.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            raise ValueError("Claude `hooks` key must be a JSON object.")
        specs = [
            ("SessionStart", ""),
            ("PreToolUse", "Bash|Write|Edit|MultiEdit|NotebookEdit|Read|mcp__.*"),
        ]
        for ev, matcher in specs:
            arr = hooks.setdefault(ev, [])
            if not isinstance(arr, list):
                continue
            exists = any(
                isinstance(grp, dict)
                and isinstance(grp.get("hooks"), list)
                and any(isinstance(h, dict) and _is_veriguard_cmd(str(h.get("command") or "")) for h in grp["hooks"])
                for grp in arr
            )
            if exists:
                summary.already_installed.append(ev)
                continue
            entry: dict[str, Any] = {
                "hooks": [{"type": "command", "command": hook_cmd}],
            }
            if matcher:
                entry["matcher"] = matcher
            arr.append(entry)
            summary.installed_events.append(ev)

    elif client == "gemini":
        hooks = raw.setdefault("hooks", {})
        if not isinstance(hooks, dict):
            raise ValueError("Gemini `hooks` key must be a JSON object.")
        gemini_specs = [
            ("SessionStart", "startup", "veriguard-session-guard"),
            ("BeforeTool", ".*", "veriguard-tool-guard"),
        ]
        for ev, matcher, hname in gemini_specs:
            arr = hooks.setdefault(ev, [])
            if not isinstance(arr, list):
                continue
            exists = any(
                isinstance(grp, dict)
                and isinstance(grp.get("hooks"), list)
                and any(isinstance(h, dict) and _is_veriguard_cmd(str(h.get("command") or "")) for h in grp["hooks"])
                for grp in arr
            )
            if exists:
                summary.already_installed.append(ev)
                continue
            arr.append(
                {
                    "matcher": matcher,
                    "hooks": [{"name": hname, "type": "command", "command": hook_cmd}],
                }
            )
            summary.installed_events.append(ev)

    if summary.installed_events and not dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            bak = target.with_suffix(target.suffix + ".veriguard.bak")
            if not bak.exists():
                shutil.copy2(target, bak)
            summary.backup_path = bak
        target.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary


def uninstall_native_hooks(
    client: SupportedHookClient,
    *,
    config_path: Path | str | None = None,
    dry_run: bool = False,
) -> HookInstallSummary:
    """Remove VeriGuard native hook entries from a client settings/hooks JSON file."""
    target = Path(config_path) if config_path is not None else resolve_hook_config_path(client)
    summary = HookInstallSummary(client=client, config_path=target)
    if not target.exists():
        return summary

    raw = loads_jsonc(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("hooks"), dict):
        return summary

    hooks: dict[str, Any] = raw["hooks"]
    for ev in list(hooks.keys()):
        arr = hooks.get(ev)
        if not isinstance(arr, list):
            continue
        new_arr: list[Any] = []
        removed_here = False
        for item in arr:
            if not isinstance(item, dict):
                new_arr.append(item)
                continue
            if isinstance(item.get("command"), str) and _is_veriguard_cmd(item["command"]):
                removed_here = True
                continue
            if isinstance(item.get("hooks"), list):
                kept_inner = [
                    h
                    for h in item["hooks"]
                    if not (isinstance(h, dict) and _is_veriguard_cmd(str(h.get("command") or "")))
                ]
                if len(kept_inner) != len(item["hooks"]):
                    removed_here = True
                if kept_inner:
                    updated_grp = dict(item)
                    updated_grp["hooks"] = kept_inner
                    new_arr.append(updated_grp)
                continue
            new_arr.append(item)

        if removed_here:
            summary.removed_events.append(ev)
            if new_arr:
                hooks[ev] = new_arr
            else:
                hooks.pop(ev, None)

    if summary.removed_events and not dry_run:
        target.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary
