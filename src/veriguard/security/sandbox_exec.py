"""Cross-Platform Contained Subprocess Executor (`veriguard exec`) with Explicit Assurance Tiers.

Honest capability boundaries & defense-in-depth layers (zero external Python dependencies):

Assurance Tiers (`SandboxAssuranceTier`):
- `T1_OS_KERNEL`: Host provides an unprivileged OS kernel sandbox (`bwrap --unshare-net` /
  `unshare -rn` on Linux, `/usr/bin/sandbox-exec` Seatbelt on macOS). Enforces network and
  path restrictions across ALL child processes, including arbitrary compiled native binaries.
- `T2_RUNTIME_AUDITED`: On hosts without unprivileged kernel network namespaces (e.g. standard
  Windows userspace), enforces network and host-credential isolation inside **managed Python
  and Node.js process trees** via:
    * Python PEP 578 unremovable `sys.addaudithook` (`sitecustomize.py`), intercepting
      `socket.*` (connect/sendto/sendmsg/bind/getaddrinfo/getnameinfo), `open`, `sqlite3.connect`
      (browser DBs!), `os.listdir`/`scandir`/`remove`/`rename`, `winreg.*` (Registry persistence
      & SAM), `ctypes.dlopen`/`dlsym` (`CryptUnprotectData` DPAPI & raw WinSock/WinINet DLLs),
      and `subprocess.Popen`/`os.system`/`os.exec*`/`os.spawn*` (blocking `-I/-E/-S` hook-strip
      flags, env-wiping escapes, and unmanaged native binary spawns under `--no-network`).
    * Node.js `--require` preload (`NODE_OPTIONS`), intercepting `net`, `tls`, `http2`, `dns`,
      `dgram`, `globalThis.fetch`, `node:fs` + `node:fs/promises` (including `Buffer` and
      `file://` `URL` path objects), and `ChildProcess.prototype.spawn` / `spawnSync` / `execSync`
      / `execFileSync` (forcing sandbox env inheritance even across `{ env: {} }` and blocking
      unmanaged native binaries under `--no-network`).
  IMPORTANT: If `--no-network` is requested on a non-`T1_OS_KERNEL` host and the target command
  is an **unmanaged native binary or shell** (e.g. `curl.exe`, `cmd.exe`, `powershell.exe`),
  VeriGuard **fails closed** instead of silently allowing outbound traffic—unless the caller
  explicitly opts into degraded mode via `allow_degraded=True` (`--allow-degraded`).
- `T3_DEGRADED_ENV_ONLY`: Pre-exec Command AST gate + secret-scrubbed environment + decoy
  `HOME`/`APPDATA`/`TEMP` + `--copy-cwd` snapshot + process-tree timeout reaper, **without**
  kernel or runtime outbound network blocking.
"""

from __future__ import annotations

import ctypes
import functools
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, Field

from veriguard.security.env_sandbox import build_scrubbed_subprocess_env
from veriguard.security.shell_guard import CommandVerdict, inspect_shell_command
from veriguard.security.tiering import NetworkEnforcementMode, SandboxAssuranceTier

MAX_CAPTURE_CHARS = 65_536
MAX_COPY_CWD_BYTES = 32 * 1024 * 1024  # 32 MiB cap for ephemeral workspace copy
COPY_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)

_MANAGED_PYTHON_NAMES: frozenset[str] = frozenset(
    {"python", "python3", "py", "python3.11", "python3.12", "python3.13"}
)
_MANAGED_NODE_NAMES: frozenset[str] = frozenset({"node", "nodejs"})

# Ephemeral Python PEP 578 audit-hook guard injected via sitecustomize.py.
# NOTE: _VG_SBX_* env vars are intentionally KEPT in os.environ so child/grandchild processes
# remain inside the sandbox; subprocess.Popen audit checks reject custom envs that strip them.
_PYTHON_SITECUSTOMIZE_GUARD = r'''
import os as _os
import re as _re
import shlex as _shlex
import sys as _sys

_NO_NET = _os.environ.get("_VG_SBX_NO_NET", "0") == "1"
_ALLOW_LOOPBACK = _os.environ.get("_VG_SBX_ALLOW_LOOPBACK", "0") == "1"
_KERNEL_NET = _os.environ.get("_VG_SBX_KERNEL_NET", "0") == "1"
_ALLOW_DEGRADED = _os.environ.get("_VG_SBX_ALLOW_DEGRADED", "0") == "1"
_REAL_HOME = _os.environ.get("_VG_SBX_REAL_HOME", "").replace("\\", "/").rstrip("/").lower()
_SBX_ROOT = _os.environ.get("_VG_SBX_ROOT", "").replace("\\", "/").rstrip("/").lower()
_GUARD_DIR = _os.environ.get("_VG_SBX_GUARD_DIR", "")

if _GUARD_DIR:
    _sys.path[:] = [p for p in _sys.path if _os.path.abspath(p) != _os.path.abspath(_GUARD_DIR)]

_SENSITIVE_HOME_TOKENS = (
    "/.ssh", "/.aws", "/.kube", "/.gnupg", "/.npmrc", "/.pypirc", "/.git-credentials",
    "/.claude", "/.cursor", "/.gemini", "/.codex", "/.solana",
    "/appdata/local/google/chrome/user data",
    "/appdata/local/microsoft/edge/user data",
    "/appdata/local/bravesoftware",
    "/appdata/roaming/mozilla/firefox",
    "/appdata/roaming/ethereum",
    "/appdata/roaming/electrum",
    "/appdata/roaming/exodus",
    "/library/keychains",
)
_WSL_OR_SYS_SENSITIVE_RE = _re.compile(
    r"(?i)(?:"
    r"^/mnt/[a-z]/users/[^/]+/(?:\.(?:ssh|aws|kube|gnupg|npmrc|pypirc|git-credentials|claude|cursor|gemini|solana)|appdata/(?:local|roaming)/(?:google|microsoft|bravesoftware|mozilla|ethereum|electrum|exodus))"
    r"|^/(?:private/)?etc/(?:shadow|sudoers|crontab|cron\.)"
    r"|^/var/spool/cron"
    r")"
)
_MANAGED_BINS = {
    "python", "python3", "py", "python3.11", "python3.12", "python3.13",
    "node", "nodejs",
    _os.path.basename(_sys.executable).lower().removesuffix(".exe"),
}
_PY_BYPASS_SHORT_FLAGS = frozenset({"I", "E", "S"})
_PY_TWO_ARG_FLAGS = frozenset({"-W", "-X", "-Q", "--check-hash-based-pycs"})
_BLOCKED_NET_DLLS = ("ws2_32", "wsock32", "wininet", "winhttp", "urlmon", "dnsapi")
_BLOCKED_REG_TOKENS = ("currentversion\\run", "\\sam", "\\security", "policies\\system")

def _is_loopback_host(h: object) -> bool:
    s = str(h or "").strip().lower()
    return s in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1") or s.startswith("127.")

def _check_sensitive_path(target: object) -> None:
    if not isinstance(target, (str, bytes, _os.PathLike)):
        return
    try:
        raw_s = _os.fsdecode(target)
    except Exception:
        raw_s = str(target)
    if not raw_s or raw_s == ":memory:":
        return
    if raw_s.lower().startswith("file:"):
        raw_s = raw_s[5:].split("?", 1)[0]
    try:
        abs_s = _os.path.abspath(raw_s).replace("\\", "/").lower()
    except Exception:
        abs_s = raw_s.replace("\\", "/").lower()
    try:
        real_s = _os.path.realpath(raw_s).replace("\\", "/").lower()
    except Exception:
        real_s = abs_s
    # Only allow sandbox decoy paths if the RESOLVED realpath ALSO stays inside _SBX_ROOT (blocks symlink/junction escape!)
    if _SBX_ROOT and (real_s == _SBX_ROOT or real_s.startswith(_SBX_ROOT + "/")):
        return
    for p_str in (abs_s, real_s):
        if _REAL_HOME and p_str.startswith(_REAL_HOME) and any(tok in p_str for tok in _SENSITIVE_HOME_TOKENS):
            raise PermissionError(f"[VeriGuard Sandbox] Host credential path access denied: {target}")
        if _WSL_OR_SYS_SENSITIVE_RE.search(p_str):
            raise PermissionError(f"[VeriGuard Sandbox] System/WSL credential path access denied: {target}")

def _split_win_or_posix_cmd(cmd_s: str) -> list[str]:
    try:
        parts = _shlex.split(cmd_s, posix=(_os.name != "nt"))
    except ValueError:
        parts = cmd_s.split()
    return [p[1:-1] if (len(p) >= 2 and p[0] == '"' and p[-1] == '"') else p for p in parts]

def _find_py_isolation_flag(tokens: list[str]) -> str | None:
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok in ("-c", "-m", "--") or not tok.startswith("-"):
            break
        if tok in _PY_TWO_ARG_FLAGS:
            i += 2
            continue
        if not tok.startswith("--") and not tok.startswith(("-W", "-X", "-Q")):
            if any(ch in _PY_BYPASS_SHORT_FLAGS for ch in tok[1:]):
                return tok
        i += 1
    return None

def _check_child_spawn(executable: object, cmd_args: object, child_env: object) -> None:
    if isinstance(cmd_args, (list, tuple)):
        tokens = [str(x) for x in cmd_args]
    elif isinstance(cmd_args, str) and cmd_args.strip():
        tokens = _split_win_or_posix_cmd(cmd_args)
    else:
        tokens = []
    exe_str = str(executable).strip().strip('"') if executable else (tokens[0] if tokens else "")
    base = _os.path.basename(exe_str.replace("\\", "/")).lower().removesuffix(".exe")

    # 1. Prevent Python -I / -E / -S flags (including after two-arg flags like `-W default -S`)
    if base.startswith("python") or base == "py":
        bad_f = _find_py_isolation_flag(tokens)
        if bad_f:
            raise PermissionError(
                f"[VeriGuard Sandbox] Blocked Python isolation flag ({bad_f}) attempting to bypass PEP 578 hook"
            )

    # 2. Prevent child env replacement or PYTHONPATH shadowing (guard_dir MUST remain first entry!)
    if child_env is not None and isinstance(child_env, dict):
        norm_env = {str(k).upper(): str(v) for k, v in child_env.items()}
        if _GUARD_DIR:
            py_entries = [
                _os.path.abspath(p).replace("\\", "/").lower()
                for p in norm_env.get("PYTHONPATH", "").split(_os.pathsep)
                if p.strip()
            ]
            guard_norm = _os.path.abspath(_GUARD_DIR).replace("\\", "/").lower()
            if not py_entries or py_entries[0] != guard_norm:
                raise PermissionError(
                    "[VeriGuard Sandbox] Blocked child process attempting to strip or shadow sandbox PYTHONPATH"
                )
        node_opts_low = norm_env.get("NODE_OPTIONS", "").lower()
        if "--require" not in node_opts_low or "vg_preload.cjs" not in node_opts_low:
            raise PermissionError("[VeriGuard Sandbox] Blocked child process attempting to strip sandbox NODE_OPTIONS")
        if _NO_NET and norm_env.get("_VG_SBX_NO_NET") != "1":
            raise PermissionError("[VeriGuard Sandbox] Blocked child process attempting to clear _VG_SBX_NO_NET")
        if _REAL_HOME and not norm_env.get("_VG_SBX_REAL_HOME"):
            raise PermissionError("[VeriGuard Sandbox] Blocked child process attempting to clear _VG_SBX_REAL_HOME")

    # 3. In T2 userspace mode (--no-network without OS kernel netns), block unmanaged native binaries
    if _NO_NET and not _KERNEL_NET and not _ALLOW_DEGRADED:
        if base not in _MANAGED_BINS:
            raise PermissionError(
                f"[VeriGuard Sandbox] T2 runtime-hook mode (--no-network) blocks spawning unmanaged binary '{base or exe_str}'"
            )

def _vg_audit_hook(event: str, args: tuple) -> None:
    if _NO_NET:
        if event in ("socket.connect", "socket.sendto", "socket.sendmsg"):
            addr = args[1] if len(args) > 1 else None
            host = addr[0] if isinstance(addr, tuple) and addr else addr
            if not (_ALLOW_LOOPBACK and _is_loopback_host(host)):
                raise PermissionError(f"[VeriGuard Sandbox] Outbound socket blocked ({event} -> {addr})")
        elif event == "socket.bind":
            addr = args[1] if len(args) > 1 else None
            host = addr[0] if isinstance(addr, tuple) and addr else addr
            if not (_ALLOW_LOOPBACK and _is_loopback_host(host)):
                raise PermissionError(f"[VeriGuard Sandbox] Network bind blocked (--no-network: {addr})")
        elif event in ("socket.getaddrinfo", "socket.getnameinfo"):
            host = args[0] if args else ""
            if isinstance(host, tuple):
                host = host[0] if host else ""
            if not (_ALLOW_LOOPBACK and _is_loopback_host(host)):
                raise PermissionError(f"[VeriGuard Sandbox] DNS resolution blocked (--no-network: {host})")

    if event in (
        "open", "sqlite3.connect", "os.listdir", "os.scandir",
        "glob.glob", "os.remove", "os.unlink", "os.rmdir",
    ) and args:
        _check_sensitive_path(args[0])
    elif event in ("os.rename", "shutil.copyfile", "os.symlink", "os.link") and len(args) >= 2:
        _check_sensitive_path(args[0])
        _check_sensitive_path(args[1])
    elif event == "subprocess.Popen" and len(args) >= 4:
        _check_child_spawn(args[0], args[1], args[3])
    elif event in ("os.system", "os.popen"):
        if _NO_NET and not _KERNEL_NET and not _ALLOW_DEGRADED:
            raise PermissionError(f"[VeriGuard Sandbox] {event} shell invocation blocked in T2 --no-network mode")
    elif event in ("os.exec", "os.spawn", "os.posix_spawn") and args:
        _check_child_spawn(args[0], args[1] if len(args) > 1 else (), args[2] if len(args) > 2 else None)
    elif event in ("winreg.OpenKey", "winreg.CreateKey", "winreg.SetValue", "winreg.SetValueEx", "winreg.DeleteKey"):
        sub = str(args[1] if len(args) > 1 else "").lower()
        if any(tok in sub for tok in _BLOCKED_REG_TOKENS):
            raise PermissionError(f"[VeriGuard Sandbox] Windows Registry persistence/credential key denied: {sub}")
    elif event in ("ctypes.dlopen", "ctypes.dlsym") and args:
        joined = " ".join(str(x or "") for x in args).lower()
        if "cryptunprotectdata" in joined:
            raise PermissionError("[VeriGuard Sandbox] Windows DPAPI CryptUnprotectData blocked by PEP 578 hook")
        if _NO_NET and any(dll in joined for dll in _BLOCKED_NET_DLLS):
            raise PermissionError(f"[VeriGuard Sandbox] Raw networking DLL via ctypes blocked (--no-network): {joined}")

_sys.addaudithook(_vg_audit_hook)
'''.lstrip()

# Ephemeral Node.js preload guard injected via NODE_OPTIONS="--require ..."
_NODE_PRELOAD_GUARD = r'''
"use strict";
const net = require("node:net");
const tls = require("node:tls");
const dns = require("node:dns");
const dgram = require("node:dgram");
const fs = require("node:fs");
const fsp = require("node:fs/promises");
const path = require("node:path");
const cp = require("node:child_process");
const wt = require("node:worker_threads");
const { fileURLToPath } = require("node:url");
const origRealpathSync = fs.realpathSync;
let http2 = null;
try { http2 = require("node:http2"); } catch {}

const SNAP_ENV = {
  _VG_SBX_NO_NET: process.env._VG_SBX_NO_NET || "0",
  _VG_SBX_ALLOW_LOOPBACK: process.env._VG_SBX_ALLOW_LOOPBACK || "0",
  _VG_SBX_KERNEL_NET: process.env._VG_SBX_KERNEL_NET || "0",
  _VG_SBX_ALLOW_DEGRADED: process.env._VG_SBX_ALLOW_DEGRADED || "0",
  _VG_SBX_REAL_HOME: process.env._VG_SBX_REAL_HOME || "",
  _VG_SBX_ROOT: process.env._VG_SBX_ROOT || "",
  _VG_SBX_GUARD_DIR: process.env._VG_SBX_GUARD_DIR || "",
  _VG_SBX_PRELOAD_FLAG: process.env._VG_SBX_PRELOAD_FLAG || "",
  _VG_SBX_PRELOAD_PATH: __filename.replace(/\\/g, "/"),
  HOME: process.env.HOME || "",
  USERPROFILE: process.env.USERPROFILE || "",
  APPDATA: process.env.APPDATA || "",
  LOCALAPPDATA: process.env.LOCALAPPDATA || "",
};

const NO_NET = SNAP_ENV._VG_SBX_NO_NET === "1";
const ALLOW_LOOPBACK = SNAP_ENV._VG_SBX_ALLOW_LOOPBACK === "1";
const KERNEL_NET = SNAP_ENV._VG_SBX_KERNEL_NET === "1";
const ALLOW_DEGRADED = SNAP_ENV._VG_SBX_ALLOW_DEGRADED === "1";
const REAL_HOME = SNAP_ENV._VG_SBX_REAL_HOME.replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();
const SBX_ROOT = SNAP_ENV._VG_SBX_ROOT.replace(/\\/g, "/").replace(/\/+$/, "").toLowerCase();

const SENSITIVE_TOKENS = [
  "/.ssh", "/.aws", "/.kube", "/.gnupg", "/.npmrc", "/.pypirc", "/.git-credentials",
  "/.claude", "/.cursor", "/.gemini", "/.codex", "/.solana",
  "/appdata/local/google/chrome/user data",
  "/appdata/local/microsoft/edge/user data",
  "/appdata/local/bravesoftware",
  "/appdata/roaming/mozilla/firefox",
  "/appdata/roaming/ethereum",
  "/appdata/roaming/electrum",
  "/appdata/roaming/exodus",
  "/library/keychains"
];
const WSL_SYS_RE = /^(?:\/mnt\/[a-z]\/users\/[^/]+\/(?:\.(?:ssh|aws|kube|gnupg|npmrc|pypirc|git-credentials|claude|cursor|gemini|solana)|appdata\/(?:local|roaming)\/(?:google|microsoft|bravesoftware|mozilla|ethereum|electrum|exodus))|\/(?:private\/)?etc\/(?:shadow|sudoers|crontab|cron\.)|\/var\/spool\/cron)/i;
const MANAGED_BINS = new Set(["node", "nodejs", "python", "python3", "py", "python3.11", "python3.12", "python3.13"]);

function isLoopback(host) {
  const h = String(host || "localhost").trim().toLowerCase().replace(/^\[|\]$/g, "");
  return h === "127.0.0.1" || h === "::1" || h === "localhost" || h === "::ffff:127.0.0.1" || h.startsWith("127.");
}

function makeErr(msg) {
  const err = new Error(`[VeriGuard Sandbox] ${msg}`);
  err.code = "EACCES";
  return err;
}

if (NO_NET) {
  const origConnect = net.Socket.prototype.connect;
  net.Socket.prototype.connect = function (...args) {
    let host = "localhost";
    if (args[0] && typeof args[0] === "object" && !Array.isArray(args[0])) {
      if (args[0].path) return origConnect.apply(this, args);
      host = args[0].host || args[0].hostname || "localhost";
    } else if (typeof args[1] === "string") {
      host = args[1];
    }
    if (!(ALLOW_LOOPBACK && isLoopback(host))) {
      throw makeErr(`Outbound network blocked (--no-network: tcp://${host})`);
    }
    return origConnect.apply(this, args);
  };

  const origTlsConnect = tls.connect;
  tls.connect = function (...args) {
    let host = "localhost";
    if (args[0] && typeof args[0] === "object") {
      host = args[0].host || args[0].servername || "localhost";
    } else if (typeof args[1] === "string") {
      host = args[1];
    }
    if (!(ALLOW_LOOPBACK && isLoopback(host))) {
      throw makeErr(`Outbound TLS blocked (--no-network: tls://${host})`);
    }
    return origTlsConnect.apply(this, args);
  };

  if (http2 && typeof http2.connect === "function") {
    const origH2 = http2.connect;
    http2.connect = function (authority, ...rest) {
      let host = "";
      try { host = new URL(String(authority)).hostname; } catch { host = String(authority); }
      if (!(ALLOW_LOOPBACK && isLoopback(host))) {
        throw makeErr(`Outbound HTTP/2 blocked (--no-network: ${authority})`);
      }
      return origH2.call(this, authority, ...rest);
    };
  }

  dns.lookup = function (hostname, ...rest) {
    const cb = rest[rest.length - 1];
    if (!(ALLOW_LOOPBACK && isLoopback(hostname))) {
      const err = makeErr(`Outbound network blocked (--no-network: dns:${hostname})`);
      if (typeof cb === "function") return process.nextTick(() => cb(err));
      throw err;
    }
    if (typeof cb === "function") return process.nextTick(() => cb(null, "127.0.0.1", 4));
  };

  for (const fn of ["resolve", "resolve4", "resolve6", "resolveTxt", "resolveAny", "resolveCname", "resolveMx", "resolveSrv"]) {
    if (typeof dns[fn] === "function") {
      dns[fn] = function (hostname, ...rest) {
        const cb = rest[rest.length - 1];
        const err = makeErr(`DNS ${fn} blocked (--no-network: ${hostname})`);
        if (typeof cb === "function") return process.nextTick(() => cb(err));
        throw err;
      };
    }
    if (dns.promises && typeof dns.promises[fn] === "function") {
      dns.promises[fn] = async function (hostname) {
        throw makeErr(`DNS ${fn} blocked (--no-network: ${hostname})`);
      };
    }
  }

  dgram.Socket.prototype.send = function () {
    throw makeErr("Outbound network blocked (--no-network: udp)");
  };

  if (typeof globalThis.fetch === "function") {
    const origFetch = globalThis.fetch;
    globalThis.fetch = async function (input, init) {
      const urlStr = typeof input === "string" ? input : (input && input.url ? input.url : String(input));
      let host = "";
      try { host = new URL(urlStr).hostname; } catch {}
      if (!(ALLOW_LOOPBACK && isLoopback(host))) {
        throw makeErr(`Outbound network blocked (--no-network: ${urlStr})`);
      }
      return origFetch(input, init);
    };
  }
}

function normalizeFsTarget(p) {
  if (!p) return "";
  try {
    if (Buffer.isBuffer(p)) p = p.toString("utf8");
    else if (typeof p === "object" && (p instanceof URL || p.protocol === "file:")) p = fileURLToPath(p);
    else if (typeof p !== "string") return "";
    if (p.startsWith("file://")) p = fileURLToPath(p);
    return path.resolve(p).replace(/\\/g, "/").toLowerCase();
  } catch {
    return String(p).replace(/\\/g, "/").toLowerCase();
  }
}

function resolveRealOrParent(normPath) {
  try {
    return origRealpathSync(normPath).replace(/\\/g, "/").toLowerCase();
  } catch {
    try {
      const parentReal = origRealpathSync(path.dirname(normPath));
      return path.join(parentReal, path.basename(normPath)).replace(/\\/g, "/").toLowerCase();
    } catch {
      return normPath;
    }
  }
}

function checkPath(p) {
  const norm = normalizeFsTarget(p);
  if (!norm) return;
  const real = resolveRealOrParent(norm);
  // Only exempt SBX_ROOT when the resolved realpath ALSO remains inside SBX_ROOT (blocks symlink/junction escape)
  if (SBX_ROOT && (real === SBX_ROOT || real.startsWith(SBX_ROOT + "/"))) return;
  for (const cand of [norm, real]) {
    if (REAL_HOME && cand.startsWith(REAL_HOME) && SENSITIVE_TOKENS.some(t => cand.includes(t))) {
      throw makeErr(`Host credential path access denied: ${p}`);
    }
    if (WSL_SYS_RE.test(cand)) {
      throw makeErr(`System/WSL credential path access denied: ${p}`);
    }
  }
}

for (const fnName of [
  "openSync", "readFileSync", "open", "readFile", "createReadStream", "openAsBlob",
  "copyFileSync", "copyFile", "cpSync", "cp", "renameSync", "rename",
  "symlinkSync", "symlink", "linkSync", "link",
  "readdirSync", "readdir", "opendirSync", "opendir",
  "rmSync", "rm", "unlinkSync", "unlink", "writeFileSync", "writeFile", "appendFileSync", "appendFile"
]) {
  if (typeof fs[fnName] === "function") {
    const orig = fs[fnName];
    fs[fnName] = function (targetPath, ...rest) {
      checkPath(targetPath);
      if (["copyFile", "copyFileSync", "cp", "cpSync", "rename", "renameSync", "symlink", "symlinkSync", "link", "linkSync"].includes(fnName) && rest.length > 0) {
        checkPath(rest[0]);
      }
      return orig.call(this, targetPath, ...rest);
    };
  }
}
for (const pMod of [fs.promises, fsp]) {
  if (!pMod) continue;
  for (const pName of ["open", "readFile", "copyFile", "cp", "rename", "symlink", "link", "readdir", "opendir", "rm", "unlink", "writeFile", "appendFile"]) {
    if (typeof pMod[pName] === "function" && !pMod[pName]._vgWrapped) {
      const origP = pMod[pName];
      const wrapped = async function (targetPath, ...rest) {
        checkPath(targetPath);
        if (["copyFile", "cp", "rename", "symlink", "link"].includes(pName) && rest.length > 0) checkPath(rest[0]);
        return origP.call(this, targetPath, ...rest);
      };
      wrapped._vgWrapped = true;
      pMod[pName] = wrapped;
    }
  }
}

const PY_TWO_ARG = new Set(["-W", "-X", "-Q", "--check-hash-based-pycs"]);

// Child process containment: prevent { env: {} } sandbox stripping & T2 unmanaged binary escapes
function validateChildCommand(fileStr, argsArr) {
  const clean = String(fileStr || "").trim().replace(/^"|"$/g, "");
  const base = path.basename(clean.replace(/\\/g, "/")).toLowerCase().replace(/\.exe$/i, "");
  if (NO_NET && !KERNEL_NET && !ALLOW_DEGRADED) {
    if (!MANAGED_BINS.has(base)) {
      throw makeErr(`T2 runtime-hook mode (--no-network) blocks spawning unmanaged binary '${base || clean}'`);
    }
  }
  if ((base.startsWith("python") || base === "py") && Array.isArray(argsArr)) {
    for (let i = 1; i < argsArr.length; i++) {
      const a = String(argsArr[i] || "");
      if (a === "-c" || a === "-m" || a === "--" || !a.startsWith("-")) break;
      if (PY_TWO_ARG.has(a)) { i++; continue; }
      if (!a.startsWith("--") && !a.startsWith("-W") && !a.startsWith("-X") && !a.startsWith("-Q") && /[IES]/.test(a.slice(1))) {
        throw makeErr(`Blocked Python isolation flag (${a}) attempting to bypass PEP 578 hook`);
      }
    }
  }
}

function enforceEnvMap(baseEnv) {
  const merged = Object.assign({}, baseEnv || process.env);
  for (const [k, v] of Object.entries(SNAP_ENV)) {
    if (k !== "_VG_SBX_PRELOAD_FLAG" && k !== "_VG_SBX_PRELOAD_PATH" && v) merged[k] = v;
  }
  // Always prepend preload flag & guard_dir at index 0 to prevent substring/prefix shadowing
  const curNodeOpts = String(merged.NODE_OPTIONS || "");
  if (SNAP_ENV._VG_SBX_PRELOAD_FLAG) {
    merged.NODE_OPTIONS = `${SNAP_ENV._VG_SBX_PRELOAD_FLAG} ${curNodeOpts}`.trim();
  }
  const curPyPath = String(merged.PYTHONPATH || "");
  if (SNAP_ENV._VG_SBX_GUARD_DIR) {
    merged.PYTHONPATH = curPyPath ? `${SNAP_ENV._VG_SBX_GUARD_DIR}${path.delimiter}${curPyPath}` : SNAP_ENV._VG_SBX_GUARD_DIR;
  }
  return merged;
}

// Contain Node.js worker_threads so `new Worker(code, { eval: true, env: {}, execArgv: [] })` cannot escape
if (wt && typeof wt.Worker === "function") {
  const OrigWorker = wt.Worker;
  class GuardedWorker extends OrigWorker {
    constructor(filename, options) {
      const opts = Object.assign({}, options || {});
      if (opts.env !== wt.SHARE_ENV) {
        opts.env = enforceEnvMap(opts.env || process.env);
      }
      const baseExecArgv = Array.isArray(opts.execArgv) ? opts.execArgv : process.execArgv;
      opts.execArgv = ["--require", SNAP_ENV._VG_SBX_PRELOAD_PATH, ...baseExecArgv];
      super(filename, opts);
    }
  }
  wt.Worker = GuardedWorker;
}

const origProtoSpawn = cp.ChildProcess.prototype.spawn;
cp.ChildProcess.prototype.spawn = function (options) {
  if (options && typeof options === "object") {
    validateChildCommand(options.file, options.args);
    const curPairs = Array.isArray(options.envPairs) ? options.envPairs : [];
    const envObj = {};
    for (const pair of curPairs) {
      const idx = String(pair).indexOf("=");
      if (idx > 0) envObj[pair.slice(0, idx)] = pair.slice(idx + 1);
    }
    const enforced = enforceEnvMap(envObj);
    options.envPairs = Object.entries(enforced).map(([k, v]) => `${k}=${v}`);
  }
  return origProtoSpawn.call(this, options);
};

const origSpawnSync = cp.spawnSync;
cp.spawnSync = function (file, args, options) {
  let actualArgs = Array.isArray(args) ? args : [];
  let actualOpts = (args && !Array.isArray(args) && typeof args === "object") ? args : (options || {});
  if (actualOpts.shell) {
    if (NO_NET && !KERNEL_NET && !ALLOW_DEGRADED) {
      throw makeErr("Shell spawnSync blocked in T2 --no-network mode");
    }
  } else {
    validateChildCommand(file, [file, ...actualArgs]);
  }
  const nextOpts = Object.assign({}, actualOpts, { env: enforceEnvMap(actualOpts.env || process.env) });
  return Array.isArray(args) ? origSpawnSync.call(this, file, args, nextOpts) : origSpawnSync.call(this, file, nextOpts);
};

const origExecSync = cp.execSync;
cp.execSync = function (command, options) {
  if (NO_NET && !KERNEL_NET && !ALLOW_DEGRADED) {
    throw makeErr("execSync shell invocation blocked in T2 --no-network mode");
  }
  const nextOpts = Object.assign({}, options || {}, { env: enforceEnvMap((options && options.env) || process.env) });
  return origExecSync.call(this, command, nextOpts);
};

const origExecFileSync = cp.execFileSync;
cp.execFileSync = function (file, args, options) {
  let actualArgs = Array.isArray(args) ? args : [];
  let actualOpts = (args && !Array.isArray(args) && typeof args === "object") ? args : (options || {});
  validateChildCommand(file, [file, ...actualArgs]);
  const nextOpts = Object.assign({}, actualOpts, { env: enforceEnvMap(actualOpts.env || process.env) });
  return Array.isArray(args) ? origExecFileSync.call(this, file, args, nextOpts) : origExecFileSync.call(this, file, nextOpts);
};
'''.lstrip()


class SandboxExecResult(BaseModel):
    command: list[str]
    exit_code: int
    assurance_tier: SandboxAssuranceTier = "T2_RUNTIME_AUDITED"
    network_enforcement: NetworkEnforcementMode = "userspace_runtime_hook"
    blocked_pre_exec: bool = False
    timed_out: bool = False
    runtime_violation_detected: bool = False
    stdout: str = ""
    stderr: str = ""
    duration_ms: float = 0.0
    active_isolations: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    scrubbed_env_vars: list[str] = Field(default_factory=list)
    dropped_home_artifacts: list[str] = Field(default_factory=list)
    workspace_modified_files: list[str] = Field(default_factory=list)
    static_verdict: CommandVerdict | None = None
    reason: str = ""


def _classify_target_runtime(argv: Sequence[str]) -> str:
    """Return `'python'`, `'node'`, or `'native'` for the entrypoint executable."""
    if not argv:
        return "native"
    head = Path(argv[0].replace("\\", "/")).name.lower().removesuffix(".exe")
    sys_py = Path(sys.executable.replace("\\", "/")).name.lower().removesuffix(".exe")
    if head in _MANAGED_PYTHON_NAMES or head == sys_py or head.startswith("python3."):
        return "python"
    if head in _MANAGED_NODE_NAMES:
        return "node"
    return "native"


_HOST_PY_TWO_ARG_FLAGS: frozenset[str] = frozenset({"-W", "-X", "-Q", "--check-hash-based-pycs"})


def _has_python_isolation_bypass_flag(argv: Sequence[str]) -> str | None:
    """Detect `-I`, `-E`, or `-S` passed directly to the top-level Python invocation (even after `-W default`)."""
    i = 1
    while i < len(argv):
        tok = argv[i]
        if tok in ("-c", "-m", "--") or not tok.startswith("-"):
            break
        if tok in _HOST_PY_TWO_ARG_FLAGS:
            i += 2
            continue
        if not tok.startswith("--") and not tok.startswith(("-W", "-X", "-Q")):
            if any(ch in ("I", "E", "S") for ch in tok[1:]):
                return tok
        i += 1
    return None


def _copy_workspace_snapshot(src_dir: Path, dst_dir: Path) -> dict[str, tuple[int, int]]:
    """Copy `src_dir` into `dst_dir` (bounded at 32 MiB) and return initial `{rel: (size, mtime_ns)}` map."""
    manifest: dict[str, tuple[int, int]] = {}
    copied_bytes = 0
    dst_dir.mkdir(parents=True, exist_ok=True)

    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in sorted(dirs) if d not in COPY_SKIP_DIRS]
        rel_root = Path(root).relative_to(src_dir)
        for fname in sorted(files):
            sp = Path(root) / fname
            if sp.is_symlink():
                continue
            try:
                st = sp.stat()
            except OSError:
                continue
            if copied_bytes + st.st_size > MAX_COPY_CWD_BYTES:
                continue
            dp = dst_dir / rel_root / fname
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)
            copied_bytes += st.st_size
            dst_st = dp.stat()
            rel_str = str(rel_root / fname).replace("\\", "/")
            manifest[rel_str] = (dst_st.st_size, dst_st.st_mtime_ns)
    return manifest


def _diff_workspace_snapshot(dst_dir: Path, before: dict[str, tuple[int, int]]) -> list[str]:
    changes: list[str] = []
    seen_after: set[str] = set()
    for root, _, files in os.walk(dst_dir):
        rel_root = Path(root).relative_to(dst_dir)
        for fname in sorted(files):
            p = Path(root) / fname
            rel_str = str(rel_root / fname).replace("\\", "/")
            seen_after.add(rel_str)
            try:
                st = p.stat()
            except OSError:
                continue
            if rel_str not in before:
                changes.append(f"added:{rel_str}")
            elif before[rel_str] != (st.st_size, st.st_mtime_ns):
                changes.append(f"modified:{rel_str}")
    for old_rel in sorted(set(before.keys()) - seen_after):
        changes.append(f"deleted:{old_rel}")
    return changes[:100]


def _collect_dropped_home_artifacts(fake_home_root: Path, guard_dir: Path) -> list[str]:
    artifacts: list[str] = []
    for root, _, files in os.walk(fake_home_root):
        rp = Path(root)
        if rp == guard_dir or guard_dir in rp.parents:
            continue
        for fname in sorted(files):
            fpath = rp / fname
            rel = str(fpath.relative_to(fake_home_root)).replace("\\", "/")
            artifacts.append(rel)
            if len(artifacts) >= 100:
                return artifacts
    return artifacts


@functools.lru_cache(maxsize=1)
def _probe_linux_netns_backend() -> tuple[str, str]:
    """Probe whether `bwrap --unshare-net` or `unshare -rn` actually succeeds under host AppArmor/seccomp."""
    true_bin = shutil.which("true") or "/bin/true"
    bwrap = shutil.which("bwrap")
    if bwrap:
        try:
            probe_bw = subprocess.run(
                [bwrap, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-net", "--die-with-parent", "--", true_bin],
                capture_output=True,
                timeout=2,
            )
            if probe_bw.returncode == 0:
                return ("bwrap", bwrap)
        except Exception:
            pass
    unshare = shutil.which("unshare")
    if unshare:
        try:
            probe_un = subprocess.run([unshare, "-rn", true_bin], capture_output=True, timeout=2)
            if probe_un.returncode == 0:
                return ("unshare", unshare)
        except Exception:
            pass
    return ("", "")


def _wrap_with_os_kernel_sandbox(
    argv: list[str],
    *,
    no_network: bool,
    allow_loopback: bool,
    work_dir: Path,
    sandbox_root: Path,
) -> tuple[list[str], list[str], str]:
    """Wrap command with Linux `bwrap`/`unshare` or macOS `sandbox-exec` kernel primitives if permitted.

    Note: When `allow_loopback=True`, an isolated Linux `CLONE_NEWNET` namespace cannot reach host
    `127.0.0.1:<port>` services (and starts with `lo` down), so loopback-selective blocking is
    delegated to the in-process runtime hooks instead.
    """
    isolations: list[str] = []
    if not no_network or allow_loopback:
        return argv, isolations, ""

    if sys.platform.startswith("linux"):
        kind, bin_path = _probe_linux_netns_backend()
        if kind == "bwrap":
            wrapped = [
                bin_path,
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--bind",
                str(sandbox_root),
                str(sandbox_root),
                "--bind",
                str(work_dir),
                str(work_dir),
                "--unshare-net",
                "--die-with-parent",
                "--",
                *argv,
            ]
            isolations.append("linux_bwrap_netns")
            return wrapped, isolations, "kernel_netns"
        if kind == "unshare":
            isolations.append("linux_unshare_netns")
            return [bin_path, "-rn", "--", *argv], isolations, "kernel_netns"

    elif sys.platform == "darwin":
        sb_exec = "/usr/bin/sandbox-exec"
        if Path(sb_exec).is_file():
            profile = "(version 1)(allow default)(deny network-outbound)(deny network-bind)"
            isolations.append("macos_seatbelt_no_net")
            return [sb_exec, "-p", profile, *argv], isolations, "kernel_seatbelt"

    return argv, isolations, ""


def _bind_win32_kill_on_close_job(proc: subprocess.Popen[str]) -> int | None:
    """Attach `proc` to an anonymous Win32 Job Object (`KILL_ON_JOB_CLOSE`, no breakaway) when supported."""
    if sys.platform != "win32":
        return None
    try:
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return None
        k32 = windll.kernel32
        job = int(k32.CreateJobObjectW(None, None))
        if not job:
            return None

        class _BasicLimit(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class _IoCounters(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class _ExtendedLimit(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _BasicLimit),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        info = _ExtendedLimit()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            return None
        proc_handle = int(getattr(proc, "_handle", 0))
        if not proc_handle or not k32.AssignProcessToJobObject(job, proc_handle):
            k32.CloseHandle(job)
            return None
        return job
    except Exception:
        return None


def _close_win32_job(job_handle: int | None) -> None:
    if sys.platform == "win32" and job_handle:
        try:
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                windll.kernel32.CloseHandle(job_handle)
        except Exception:
            pass


def _communicate_bounded(
    proc: subprocess.Popen[str],
    timeout_sec: float,
    max_chars: int = MAX_CAPTURE_CHARS,
) -> tuple[str, str]:
    """Read stdout & stderr with a hard memory cap (`max_chars`) while draining pipes to prevent OOM DoS."""
    buf_out: list[str] = []
    buf_err: list[str] = []

    def _drain(stream: object, acc: list[str]) -> None:
        if stream is None:
            return
        total = 0
        read_fn = getattr(stream, "read", None)
        if not callable(read_fn):
            return
        while True:
            chunk = read_fn(8192)
            if not chunk:
                break
            s_chunk = str(chunk)
            if total < max_chars:
                keep = s_chunk[: max_chars - total]
                acc.append(keep)
                total += len(keep)

    t_out = threading.Thread(target=_drain, args=(proc.stdout, buf_out), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, buf_err), daemon=True)
    t_out.start()
    t_err.start()
    proc.wait(timeout=timeout_sec)
    t_out.join(timeout=1.5)
    t_err.join(timeout=1.5)
    return "".join(buf_out), "".join(buf_err)


def _kill_process_tree(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
            timeout=5,
        )
    else:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
    try:
        proc.wait(timeout=3)
    except Exception:
        pass


def run_sandboxed_command(
    command: Sequence[str] | str,
    *,
    cwd: Path | str | None = None,
    no_network: bool = True,
    allow_loopback: bool = False,
    isolate_home: bool = True,
    protect_host_home: bool = True,
    copy_cwd: bool = False,
    scrub_env: bool = True,
    pass_env: Sequence[str] = (),
    skip_static_check: bool = False,
    allow_degraded: bool = False,
    timeout_seconds: float = 30.0,
) -> SandboxExecResult:
    """Execute a command inside VeriGuard's contained execution sandbox with honest tier reporting."""
    t0 = time.perf_counter()
    if isinstance(command, str):
        cmd_str = command.strip()
        if sys.platform == "win32":
            argv = ["cmd.exe", "/d", "/s", "/c", cmd_str]
        else:
            argv = ["/bin/sh", "-c", cmd_str]
    else:
        argv = [str(x) for x in command if str(x)]
        cmd_str = " ".join(argv)

    if not argv:
        return SandboxExecResult(
            command=[],
            exit_code=1,
            assurance_tier="T3_DEGRADED_ENV_ONLY",
            network_enforcement="disabled",
            reason="Empty command",
        )

    orig_cwd = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()

    # Layer 1: Pre-Exec Deterministic Command AST Firewall
    static_v: CommandVerdict | None = None
    if not skip_static_check:
        static_v = inspect_shell_command(cmd_str, cwd=orig_cwd)
        if static_v.blocked:
            return SandboxExecResult(
                command=argv,
                exit_code=126,
                assurance_tier="T2_RUNTIME_AUDITED",
                network_enforcement="disabled",
                blocked_pre_exec=True,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                active_isolations=["pre_exec_command_ast_gate"],
                static_verdict=static_v,
                stderr=f"[VeriGuard Pre-Exec Block] {static_v.reason}\n",
                reason=static_v.reason,
            )

    target_rt = _classify_target_runtime(argv)
    if target_rt == "python" and (bad_py_flag := _has_python_isolation_bypass_flag(argv)):
        msg = f"Blocked Python flag '{bad_py_flag}' which disables sitecustomize.py PEP 578 audit hook loading."
        return SandboxExecResult(
            command=argv,
            exit_code=126,
            assurance_tier="T2_RUNTIME_AUDITED",
            network_enforcement="userspace_runtime_hook",
            blocked_pre_exec=True,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            active_isolations=["pre_exec_command_ast_gate"],
            static_verdict=static_v,
            stderr=f"[VeriGuard Pre-Exec Block] {msg}\n",
            reason=msg,
        )

    real_home = str(Path.home().resolve())
    sandbox_root = Path(tempfile.mkdtemp(prefix="veriguard_exec_")).resolve()

    try:
        active_isolations: list[str] = []
        limitations: list[str] = []
        if not skip_static_check:
            active_isolations.append("pre_exec_command_ast_gate")

        fake_home = sandbox_root / "home"
        fake_tmp = sandbox_root / "tmp"
        guard_dir = sandbox_root / "_vg_guard"
        fake_home.mkdir(parents=True, exist_ok=True)
        fake_tmp.mkdir(parents=True, exist_ok=True)
        guard_dir.mkdir(parents=True, exist_ok=True)

        before_manifest: dict[str, tuple[int, int]] = {}
        if copy_cwd and orig_cwd.is_dir():
            work_dir = sandbox_root / "work"
            before_manifest = _copy_workspace_snapshot(orig_cwd, work_dir)
            active_isolations.append("ephemeral_copy_cwd")
        else:
            work_dir = orig_cwd if orig_cwd.is_dir() else fake_tmp
            limitations.append("cwd_shared_writable (pass --copy-cwd to isolate workspace writes)")

        exec_argv, os_layers, kernel_mode = _wrap_with_os_kernel_sandbox(
            argv,
            no_network=no_network,
            allow_loopback=allow_loopback,
            work_dir=work_dir,
            sandbox_root=sandbox_root,
        )
        has_kernel_net = bool(kernel_mode)

        # Honest Assurance Tiering & Fail-Closed Gate for Unmanaged Binaries under --no-network
        if has_kernel_net:
            assurance_tier: SandboxAssuranceTier = "T1_OS_KERNEL"
            net_mode: NetworkEnforcementMode = (
                "kernel_netns" if kernel_mode == "kernel_netns" else "kernel_seatbelt"
            )
        elif not no_network:
            assurance_tier = "T2_RUNTIME_AUDITED" if (protect_host_home and target_rt in ("python", "node")) else "T3_DEGRADED_ENV_ONLY"
            net_mode = "disabled"
            limitations.append("outbound_network_permitted (--allow-network)")
        elif target_rt in ("python", "node"):
            assurance_tier = "T2_RUNTIME_AUDITED"
            net_mode = "userspace_runtime_hook"
            limitations.append(
                f"host={sys.platform}: no unprivileged OS kernel netns; network & credential blocks are enforced in-process via Python PEP 578 / Node --require hooks (native C/FFI syscalls require Linux bwrap/container or VM)"
            )
        else:
            # Target is an unmanaged native binary or raw shell (`cmd.exe`, `curl.exe`, `powershell.exe`, etc.)
            # on a host without kernel network isolation! Do NOT pretend `--no-network` is active!
            if not allow_degraded:
                msg = (
                    f"Refusing fake --no-network execution for unmanaged binary '{argv[0]}' on '{sys.platform}' "
                    "(no OS kernel network namespace/Seatbelt available). Run a managed Python/Node entrypoint "
                    "(T2_RUNTIME_AUDITED), run inside Linux bwrap/Docker (T1_OS_KERNEL), or pass --allow-degraded."
                )
                return SandboxExecResult(
                    command=argv,
                    exit_code=126,
                    assurance_tier="T3_DEGRADED_ENV_ONLY",
                    network_enforcement="blocked_unmanaged_binary",
                    blocked_pre_exec=True,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    active_isolations=active_isolations,
                    limitations=[
                        f"Host '{sys.platform}' lacks unprivileged kernel network isolation for native binary '{argv[0]}'."
                    ],
                    static_verdict=static_v,
                    stderr=f"[VeriGuard Sandbox Tier Gate] {msg}\n",
                    reason=msg,
                )
            assurance_tier = "T3_DEGRADED_ENV_ONLY"
            net_mode = "degraded_unrestricted"
            limitations.append(
                f"DEGRADED (--allow-degraded): '{argv[0]}' is an unmanaged native binary/shell on '{sys.platform}'; outbound network is NOT kernel-blocked"
            )

        # Layer 2a: Secret-scrubbed child environment
        if scrub_env:
            child_env, scrubbed_vars = build_scrubbed_subprocess_env(allow_vars=pass_env)
            active_isolations.append("env_secret_scrub")
        else:
            child_env, scrubbed_vars = dict(os.environ), []

        if no_network:
            for proxy_k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
                child_env.pop(proxy_k, None)

        # Layer 2b: Isolated Decoy Home / AppData / XDG / Temp directories
        if isolate_home:
            app_local = fake_home / "AppData" / "Local"
            app_roaming = fake_home / "AppData" / "Roaming"
            xdg_cfg = fake_home / ".config"
            app_local.mkdir(parents=True, exist_ok=True)
            app_roaming.mkdir(parents=True, exist_ok=True)
            xdg_cfg.mkdir(parents=True, exist_ok=True)

            child_env["HOME"] = str(fake_home)
            child_env["USERPROFILE"] = str(fake_home)
            child_env["APPDATA"] = str(app_roaming)
            child_env["LOCALAPPDATA"] = str(app_local)
            child_env["XDG_CONFIG_HOME"] = str(xdg_cfg)
            child_env["XDG_CACHE_HOME"] = str(fake_home / ".cache")
            child_env["XDG_DATA_HOME"] = str(fake_home / ".local" / "share")
            child_env["NPM_CONFIG_CACHE"] = str(fake_home / ".npm-cache")
            child_env["PIP_CACHE_DIR"] = str(fake_home / ".pip-cache")
            active_isolations.append("isolated_decoy_home")

        child_env["TEMP"] = str(fake_tmp)
        child_env["TMP"] = str(fake_tmp)
        child_env["TMPDIR"] = str(fake_tmp)
        active_isolations.append("ephemeral_tmpdir")

        # Layer 3: Runtime Python PEP 578 Audit Hook + Node.js Preload + OS Kernel NetNS/Seatbelt
        if no_network or protect_host_home:
            py_guard_file = guard_dir / "sitecustomize.py"
            py_guard_file.write_text(_PYTHON_SITECUSTOMIZE_GUARD, encoding="utf-8")
            existing_py_path = child_env.get("PYTHONPATH", "")
            child_env["PYTHONPATH"] = (
                f"{guard_dir}{os.pathsep}{existing_py_path}" if existing_py_path else str(guard_dir)
            )

            node_guard_file = (guard_dir / "vg_preload.cjs").resolve()
            node_guard_file.write_text(_NODE_PRELOAD_GUARD, encoding="utf-8")
            node_req_path = str(node_guard_file).replace("\\", "/")
            existing_node_opts = child_env.get("NODE_OPTIONS", "").strip()
            req_flag = f'--require "{node_req_path}"' if " " in node_req_path else f"--require {node_req_path}"
            child_env["NODE_OPTIONS"] = f"{req_flag} {existing_node_opts}".strip()

            child_env["_VG_SBX_NO_NET"] = "1" if no_network else "0"
            child_env["_VG_SBX_ALLOW_LOOPBACK"] = "1" if allow_loopback else "0"
            child_env["_VG_SBX_KERNEL_NET"] = "1" if has_kernel_net else "0"
            child_env["_VG_SBX_ALLOW_DEGRADED"] = "1" if allow_degraded else "0"
            child_env["_VG_SBX_REAL_HOME"] = real_home if protect_host_home else ""
            child_env["_VG_SBX_ROOT"] = str(sandbox_root)
            child_env["_VG_SBX_GUARD_DIR"] = str(guard_dir)
            child_env["_VG_SBX_PRELOAD_FLAG"] = req_flag

            # Report runtime hook isolations accurately (only active for managed Python/Node or child Python/Node)
            if target_rt == "python":
                active_isolations.append("python_pep578_audithook")
            elif target_rt == "node":
                active_isolations.append("node_preload_guard")
            else:
                active_isolations.append("child_py_node_hooks_staged")

        active_isolations.extend(os_layers)
        active_isolations.append("process_tree_reaper")

        popen_kwargs: dict[str, object] = {
            "cwd": str(work_dir),
            "env": child_env,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        else:
            popen_kwargs["start_new_session"] = True

        timed_out = False
        proc = subprocess.Popen(exec_argv, **popen_kwargs)  # type: ignore[call-overload]
        job_handle = _bind_win32_kill_on_close_job(proc)
        if job_handle:
            active_isolations.append("win32_job_kill_on_close")
        try:
            out_s, err_s = _communicate_bounded(proc, timeout_sec=max(0.5, timeout_seconds))
            rc = proc.returncode if proc.returncode is not None else 1
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_tree(proc)
            out_s, err_s = "", f"[VeriGuard Sandbox] Process tree killed after {timeout_seconds:.1f}s timeout.\n"
            rc = 124
        finally:
            _close_win32_job(job_handle)

        dropped = _collect_dropped_home_artifacts(fake_home, guard_dir)
        ws_changes = _diff_workspace_snapshot(work_dir, before_manifest) if copy_cwd and before_manifest else []
        combined_err = err_s or ""
        violation = "[VeriGuard Sandbox]" in combined_err or "[VeriGuard Sandbox]" in (out_s or "")

        reason = (
            "Sandbox wall-clock timeout exceeded"
            if timed_out
            else (
                "Runtime sandbox policy blocked unauthorized network, child escape, or credential access"
                if violation
                else "Completed"
            )
        )

        return SandboxExecResult(
            command=argv,
            exit_code=rc,
            assurance_tier=assurance_tier,
            network_enforcement=net_mode,
            blocked_pre_exec=False,
            timed_out=timed_out,
            runtime_violation_detected=violation,
            stdout=(out_s or "")[:MAX_CAPTURE_CHARS],
            stderr=combined_err[:MAX_CAPTURE_CHARS],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            active_isolations=active_isolations,
            limitations=limitations,
            scrubbed_env_vars=scrubbed_vars,
            dropped_home_artifacts=dropped,
            workspace_modified_files=ws_changes,
            static_verdict=static_v,
            reason=reason,
        )
    finally:
        shutil.rmtree(sandbox_root, ignore_errors=True)
