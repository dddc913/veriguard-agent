"""String-aware JSONC (JSON with Comments & Trailing Commas) Parser.

VS Code / Cursor configuration files (`.vscode/tasks.json`, `settings.json`, `*.code-workspace`,
`hooks.json`) natively permit `//` line comments, `/* ... */` block comments, and trailing commas.
Attackers routinely embed comments or trailing commas so naive `json.loads()` scanners fail open.
"""

from __future__ import annotations

import json
import re
from typing import Any

_TRAILING_COMMA_RE = re.compile(r",\s*([\]}])")


def strip_jsonc_comments(text: str) -> str:
    """Strip `//` and `/* ... */` comments outside JSON string literals without corrupting URLs."""
    # Strip UTF-8 BOM if present
    src = text.lstrip("\ufeff")
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    n = len(src)

    while i < n:
        ch = src[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        # Single-line comment //
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] not in "\r\n":
                i += 1
            continue

        # Multi-line block comment /* ... */
        if ch == "/" and i + 1 < n and src[i + 1] == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                if src[i] in "\r\n":
                    out.append(src[i])
                i += 1
            i += 2
            continue

        out.append(ch)
        i += 1

    cleaned = "".join(out)
    # Iteratively remove trailing commas before `]` or `}` outside strings (safe post-comment pass)
    return _strip_trailing_commas_safe(cleaned)


def _strip_trailing_commas_safe(src: str) -> str:
    """Remove commas immediately preceding `]` or `}` (ignoring whitespace) outside JSON strings."""
    out: list[str] = []
    in_string = False
    escape = False
    i = 0
    n = len(src)

    while i < n:
        ch = src[i]
        if in_string:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and src[j] in " \t\r\n":
                j += 1
            if j < n and src[j] in "]}":
                i += 1
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def loads_jsonc(text: str) -> Any:
    """Parse a JSON or JSONC document into Python objects."""
    cleaned = strip_jsonc_comments(text)
    if not cleaned.strip():
        return {}
    return json.loads(cleaned)
