"""Zero-Trust Subprocess Environment Sanitizer for Untrusted MCP Servers & Scanners.

When `veriguard scan-server` or `veriguard proxy` spawns a third-party `stdio` MCP server,
that child process executes arbitrary top-level initialization code *before* `tools/list` or
any firewall rule runs. Inheriting raw `os.environ` leaks ambient developer secrets
(`GITHUB_TOKEN`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `AWS_SECRET_ACCESS_KEY`, `NPM_TOKEN`, etc.).

This module builds a least-privilege child environment that preserves OS/runtime essentials
(`PATH`, `HOME`, `SYSTEMROOT`, `VIRTUAL_ENV`, locale, proxy vars) and any explicitly allowlisted
keys (`--pass-env` or per-server `mcpServers.<name>.env`), while stripping ambient credentials.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping

# Essential OS & language-runtime environment variables safe to inherit by default
SAFE_RUNTIME_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "SYSTEMDRIVE",
        "WINDIR",
        "COMSPEC",
        "HOMEDRIVE",
        "HOMEPATH",
        "USERPROFILE",
        "HOME",
        "USER",
        "USERNAME",
        "LOGNAME",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "COMMONPROGRAMFILES",
        "TEMP",
        "TMP",
        "TMPDIR",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "XDG_STATE_HOME",
        "XDG_RUNTIME_DIR",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "TERM",
        "COLORTERM",
        "NO_COLOR",
        "FORCE_COLOR",
        "SHELL",
        "SHLVL",
        "PWD",
        "PYTHONPATH",
        "PYTHONUTF8",
        "PYTHONIOENCODING",
        "PYTHONUNBUFFERED",
        "PYTHONDONTWRITEBYTECODE",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "UV_CACHE_DIR",
        "PIP_INDEX_URL",
        "NODE_ENV",
        "NODE_PATH",
        "NODE_EXTRA_CA_CERTS",
        "NPM_CONFIG_REGISTRY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "CURL_CA_BUNDLE",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "all_proxy",
    }
)

# Sensitive ambient variable name patterns stripped unless explicitly passed via `allow_vars` / `explicit_env`
SENSITIVE_ENV_NAME_RE = re.compile(
    r"(?i)(?:"
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|PRIVATE_KEY|API_KEY|APIKEY|ACCESS_KEY|AUTH|CREDENTIAL|CREDENTIALS|COOKIE|SESSION_KEY)(?:$|_)"
    r"|^(?:GITHUB_TOKEN|GH_TOKEN|GITLAB_TOKEN|NPM_TOKEN|PYPI_API_TOKEN|HUGGING_FACE_HUB_TOKEN|HF_TOKEN|"
    r"OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|GOOGLE_API_KEY|DEEPSEEK_API_KEY|DASHSCOPE_API_KEY|"
    r"SILICONFLOW_API_KEY|GROQ_API_KEY|MISTRAL_API_KEY|COHERE_API_KEY|XAI_API_KEY|OPENROUTER_API_KEY|"
    r"AWS_ACCESS_KEY_ID|AWS_SECRET_ACCESS_KEY|AWS_SESSION_TOKEN|AZURE_CLIENT_SECRET|GOOGLE_APPLICATION_CREDENTIALS|"
    r"DATABASE_URL|REDIS_URL|MONGODB_URI|POSTGRES_URL|STRIPE_SECRET_KEY|SLACK_BOT_TOKEN|DISCORD_TOKEN|"
    r"VERIGUARD_ADMIN_TOKEN|LLM_API_KEY|QUARANTINE_API_KEY|SSH_AUTH_SOCK|GPG_AGENT_INFO)$"
    r")"
)


def is_sensitive_env_name(name: str) -> bool:
    """Return True if an environment variable name matches known credential/secret conventions."""
    return bool(SENSITIVE_ENV_NAME_RE.search(name.strip()))


def build_scrubbed_subprocess_env(
    *,
    base_env: Mapping[str, str] | None = None,
    allow_vars: Iterable[str] = (),
    explicit_env: Mapping[str, str] | None = None,
    inherit_non_sensitive: bool = True,
) -> tuple[dict[str, str], list[str]]:
    """Build a secret-scrubbed environment dict for an untrusted child MCP process.

    Returns `(child_env, scrubbed_var_names)` so callers can log or inspect what was isolated.
    """
    src = os.environ if base_env is None else base_env
    allow_upper = {k.strip().upper() for k in allow_vars if k and k.strip()}
    safe_upper = {k.upper() for k in SAFE_RUNTIME_ENV_KEYS}

    child: dict[str, str] = {}
    scrubbed: list[str] = []

    for k, v in src.items():
        ku = k.upper()
        if ku in allow_upper or ku in safe_upper:
            child[k] = v
            continue
        if is_sensitive_env_name(k):
            scrubbed.append(k)
            continue
        if inherit_non_sensitive:
            child[k] = v
        else:
            scrubbed.append(k)

    if explicit_env:
        for k, v in explicit_env.items():
            child[str(k)] = str(v)

    return child, sorted(scrubbed)
