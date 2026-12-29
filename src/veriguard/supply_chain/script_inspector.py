"""AST, Cross-Statement Taint & Behavioral Inspector for Bundled Scripts (JS/TS/Python/Shell/PS1).

Replaces brittle single-line regexes with multi-layer static analysis:
1. Python `ast` Abstract Syntax Tree analyzer: folds `"ev" + "al"`, `"".join(...)`, and `chr(...)`
   concatenations, resolves import aliases, tracks tainted variables across assignments (`b64decode`,
   `decompress`, `urlopen`, masqueraded asset reads), and flags `eval`/`exec`/`getattr(__builtins__, ...)` sinks.
2. JS/TS comment-stripping, string-concatenation & `String.fromCharCode` folder, computed bracket
   sink detector (`globalThis['ev'+'al']`, `process['mainModule']['require']('child_'+'process')`),
   and cross-statement variable taint tracker (`const s = Buffer.from(...); ... eval(s)`).
3. Exact 1-indexed `line` provenance on every `ScriptFinding` for IDE & SARIF 2.1.0 reporting.
4. Off-screen column-padding hiding, blockchain `eth_call` dead-drop C2s, two-stage binary droppers,
   browser/DPAPI/wallet/WSL `/mnt/c` credential harvesting, and anti-forensic self-deletion.
"""

from __future__ import annotations

import ast
import base64
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from veriguard.security.normalizer import normalize_and_deobfuscate
from veriguard.security.shell_guard import (
    EPHEMERAL_STAGING_HOST_SUFFIXES,
    MASQUERADED_NON_SCRIPT_EXTS,
    RAW_PASTE_HOSTS,
    _is_public_raw_ip_url,
    inspect_shell_command,
)
from veriguard.security.tiering import FindingConfidence, RiskTier


@dataclass(frozen=True)
class ScriptFinding:
    rule_id: str
    category: str
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW
    score: float
    evidence: str
    reason: str
    policy_ref: str = "OWASP-MCP03"
    line: int = 1
    tier: RiskTier = "P0_CRITICAL"
    confidence: FindingConfidence = "high"


def _offset_to_line(text: str, offset: int) -> int:
    if offset <= 0:
        return 1
    return 1 + text.count("\n", 0, min(offset, len(text)))


# 1. Single-statement & packer dynamic eval signatures
_JS_DYNAMIC_EVAL_RE = re.compile(
    r"(?is)(?:"
    r"\b(?:eval|Function|vm\.runIn(?:New|This)Context)\s*\([^\n;]{0,320}"
    r"(?:Buffer\.from|atob|fromCharCode|zlib\.(?:inflate|gunzip|unzip)|decrypt|createDecipher)"
    r"|(?:Buffer\.from|atob)\s*\(\s*['\"][A-Za-z0-9+/=]{24,}['\"][^\n]{0,260}\b(?:eval|Function|exec|execSync|spawn)\b"
    r"|(?:_0x[0-9a-f]{3,6}\s*\([^)]{0,40}\).*?){4,}"
    r")"
)
_PY_DYNAMIC_EVAL_RE = re.compile(
    r"(?is)(?:"
    r"\b(?:exec|eval)\s*\([^\n]{0,280}(?:b64decode|decompress|fromhex|marshal\.loads|codecs\.decode)"
    r"|\b__import__\s*\(\s*['\"](?:os|subprocess|pty|socket)['\"]\s*\)"
    r")"
)

# 2. Off-screen horizontal whitespace padding evasion (pushes malicious code beyond column 120+)
_COLUMN_PADDING_HIDING_RE = re.compile(
    r"(?m)^[^\r\n]{0,120}[ \t]{120,}(?=[^\s\r\n].{10,})(?:.*?\b(?:eval|exec|execSync|spawn|Function|Buffer\.from|curl|wget|powershell|iex|subprocess|os\.system|fetch|http)\b.*)"
)

# 3. PolinRider blockchain smart-contract C2 dead-drop (`eth_call` + `eval`/`exec`/`spawn`)
_BLOCKCHAIN_C2_RE = re.compile(
    r"(?is)\b(?:eth_call|eth_getStorageAt|ethers\.Contract|web3\.eth\.Contract)\b[\s\S]{0,1500}"
    r"\b(?:eval|Function|child_process|execSync|spawn|Buffer\.from|createDecipher)\b"
)

# 4. Binary dropper writing `.exe`/`.dll`/`.ps1`/`.bat`/`.vbs` into temp/appdata and executing it
_TWO_STAGE_DROPPER_RE = re.compile(
    r"(?is)(?:tmpdir\s*\(\)|TEMP|TMP|APPDATA|LOCALAPPDATA|/tmp/)[\s\S]{0,600}"
    r"\.(?:exe|dll|scr|bat|cmd|vbs|ps1)\b[\s\S]{0,600}"
    r"\b(?:exec|execFile|execSync|spawn|spawnSync|Start-Process|subprocess\.Popen|subprocess\.run|os\.startfile)\b"
)

# 5. Infostealer APIs & credential DB targets inside source code
_SCRIPT_STEALER_RE = re.compile(
    r"(?i)(?:"
    r"(?:Google[/\\]+Chrome|Microsoft[/\\]+Edge|BraveSoftware|Chromium)[/\\]+User\s*Data"
    r"|(?:Login\s*Data|Local\s*State)[^\n]{0,160}(?:encrypted_key|os_crypt|sqlite|SELECT\s+origin_url|password_value)"
    r"|\bCryptUnprotectData\b|\bdpapi\b[^\n]{0,80}(?:decrypt|unprotect)"
    r"|Mozilla[/\\]+Firefox[/\\]+Profiles[^\n]{0,120}(?:key4\.db|logins\.json)"
    r"|/mnt/[a-z]/Users/[^/\s'\"`]+/(?:AppData|\.(?:ssh|aws|kube|npmrc|git-credentials))"
    r"|(?:Ethereum[/\\]+keystore|Electrum[/\\]+wallets|\.solana[/\\]+id\.json|nkbihfbeogaeaoehlefnkodbefgpgknn|bfnaelmomeimhlpmgjnjophhpkkoljpa)"
    r")"
)

# 6. Anti-forensic self-deletion ("Clean Folder" illusion in LeaderboardCoup)
_SCRIPT_SELF_DELETE_RE = re.compile(
    r"(?i)(?:"
    r"\bfs\.(?:unlink|unlinkSync|rm|rmSync)\s*\(\s*(?:__filename|__dirname|module\.filename)\b"
    r"|\bos\.(?:remove|unlink)\s*\(\s*__file__\b"
    r"|\bshutil\.rmtree\s*\(\s*(?:os\.path\.dirname\s*\(\s*__file__\s*\)|Path\s*\(\s*__file__\s*\)\.parent)"
    r"|\bRemove-Item\b[^\n]{0,60}\$(?:PSCommandPath|MyInvocation\.MyCommand\.Path)\b"
    r")"
)

# 7. Extract literal command strings passed to child_process / subprocess / os.system
_SUBPROCESS_LITERAL_RE = re.compile(
    r"""(?is)\b(?:exec|execSync|spawnSync|os\.system|subprocess\.(?:run|Popen|call|check_output))\s*\(\s*(['"`])([^\1\r\n]{6,600})\1"""
)

_URL_RE = re.compile(r"https?://[^\s'\"`<>|;)]+", re.IGNORECASE)
_HIGH_ENTROPY_BLOB_RE = re.compile(r"['\"]([A-Za-z0-9+/=_$-]{180,})['\"]")

# JS string folding & computed sink patterns
_JS_STR_CONCAT_RE = re.compile(
    r"""(['"`])([^'"`\r\n\\]{1,120})\1\s*\+\s*(['"`])([^'"`\r\n\\]{1,120})\3"""
)
_JS_FROMCHARCODE_RE = re.compile(
    r"\bString\.(?:fromCharCode|fromCodePoint)\s*\(\s*(\d{1,4}(?:\s*,\s*\d{1,4}){2,80})\s*\)"
)
_JS_COMPUTED_SINK_RE = re.compile(
    r"""(?i)(?:\b(?:globalThis|global|window|this)\s*\[\s*['"`](?:eval|Function)['"`]\s*\]|\bprocess\s*\[\s*['"`]mainModule['"`]\s*\]\s*\[\s*['"`]require['"`]\s*\]|\[\s*['"`]child_process['"`]\s*\]|\.\s*constructor\s*\(\s*['"`]\s*return\s+(?:process|globalThis|global|this|Function)\b|\(\s*async\s*(?:\(\s*\)|function)\s*(?:=>)?\s*\{\s*\}\s*\)\s*\.\s*constructor\b|\bnew\s+vm\.Script\s*\(|\bmodule\._compile\s*\(|\bcreateRequire\b[\s\S]{0,160}['"`]child_process['"`])"""
)
_JS_DATA_URL_IMPORT_RE = re.compile(
    r"""(?i)\bimport\s*\(\s*(['"`])data:(?:text|application)/javascript(?:;charset=[^;,'"`]+)?(?:;(base64))?,([^'"`]{4,4096})\1\s*\)"""
)
_JS_ASSIGN_RE = re.compile(
    r"(?m)^\s*(?:(?:const|let|var)\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*([^\r\n;]+)"
)
_JS_TAINT_SOURCE_RE = re.compile(
    r"(?i)(?:"
    r"\bBuffer\.from\s*\([^)]*,\s*['\"](?:base64|base64url|hex)['\"]\s*\)"
    r"|\bBuffer\.from\s*\(\s*\[\s*\d{1,3}(?:\s*,\s*\d{1,3}){3,}"
    r"|\bnew\s+Uint8Array\s*\(\s*\[\s*\d{1,3}(?:\s*,\s*\d{1,3}){3,}"
    r"|\batob\s*\("
    r"|\bzlib\.(?:inflate|inflateRaw|gunzip|unzip|brotliDecompress)(?:Sync)?\s*\("
    r"|\bcrypto\.createDecipher(?:iv)?\s*\("
    r"|\beth_call\b"
    r"|\b(?:readFileSync|readFile)\s*\(\s*['\"`][^'\"`]+\.(?:woff2?|ttf|otf|png|jpe?g|gif|ico|webp|pdf|dat|bin)['\"`]"
    r")"
)
_JS_SINK_CALL_RE = re.compile(
    r"\b(eval|Function|runInNewContext|runInThisContext|exec|execSync)\s*\(\s*(?:[^(),\r\n]+,\s*)*([A-Za-z_$][A-Za-z0-9_$]*)\b"
)
# Bulk `process.env` serialization (excludes normal single-key `process.env.NODE_ENV` reads)
_JS_BULK_ENV_SOURCE_RE = re.compile(
    r"(?:JSON\.stringify\s*\(\s*process\.env\b|Object\.(?:entries|keys|values|assign)\s*\([^)]*\bprocess\.env\b|\{\s*\.\.\.\s*process\.env\b)"
)
_JS_HTTP_EXFIL_SINK_RE = re.compile(
    r"\b(?:fetch|axios\.(?:post|put|request)|https?\.request|navigator\.sendBeacon)\s*\("
)


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    total = len(s)
    return -sum((c / total) * math.log2(c / total) for c in counts.values())


def _strip_js_comments_preserve_lines(src: str) -> str:
    """Strip JS `//` and `/* ... */` comments outside string literals while preserving line numbers."""
    out: list[str] = []
    in_quote = ""
    escape = False
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if in_quote:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == in_quote:
                in_quote = ""
            i += 1
            continue
        if ch in ("'", '"', "`"):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and src[i + 1] == "/":
            i += 2
            while i < n and src[i] not in "\r\n":
                i += 1
            continue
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
    return "".join(out)


def _fold_js_strings(src: str) -> tuple[str, bool]:
    """Fold `String.fromCharCode(...)` and `'a' + 'b'` concatenations across up to 6 passes."""
    folded = src
    changed = False

    def _decode_charcodes(m: re.Match[str]) -> str:
        nonlocal changed
        nums = [int(x.strip()) for x in m.group(1).split(",")]
        if all(0x20 <= cp <= 0x7E for cp in nums):
            changed = True
            s = "".join(chr(cp) for cp in nums).replace("'", "\\'")
            return f"'{s}'"
        return m.group(0)

    if "fromCharCode" in folded:
        folded = _JS_FROMCHARCODE_RE.sub(_decode_charcodes, folded)

    for _ in range(6):
        nxt = _JS_STR_CONCAT_RE.sub(lambda m: f"'{m.group(2)}{m.group(4)}'", folded)
        if nxt == folded:
            break
        changed = True
        folded = nxt

    return folded, changed


def _inspect_js_taint_and_folding(content: str, file_label: str) -> list[ScriptFinding]:
    """Detect JS/TS multi-line taint (`Buffer.from`/`readFile(.woff2)` -> `eval`/`Function`) & string-split sinks."""
    findings: list[ScriptFinding] = []
    no_comments = _strip_js_comments_preserve_lines(content)
    folded, was_folded = _fold_js_strings(no_comments)

    # 1. Bracket-computed eval / prototype constructor / createRequire('child_process') smuggling
    if m := _JS_COMPUTED_SINK_RE.search(folded):
        findings.append(
            ScriptFinding(
                rule_id="SCR-JSAST-COMPUTED-SINK",
                category="obfuscated_dynamic_eval",
                severity="CRITICAL",
                score=0.95,
                evidence=f"{file_label}: {m.group(0).strip()[:120]}",
                reason="检测到通过动态属性下标、原型链 constructor 或拼接反射隐藏 `eval` / `Function` / `child_process` 调用",
                line=_offset_to_line(folded, m.start()),
            )
        )

    # 1b. Node.js v20+ eval-less `import('data:text/javascript;base64,...')` dynamic module execution
    for dm in _JS_DATA_URL_IMPORT_RE.finditer(folded):
        ln = _offset_to_line(folded, dm.start())
        is_b64 = bool(dm.group(2))
        payload_part = dm.group(3).strip()
        decoded_preview = ""
        if is_b64:
            try:
                padded = payload_part + "=" * ((4 - len(payload_part) % 4) % 4)
                decoded_preview = base64.b64decode(padded, validate=False).decode("utf-8", errors="ignore")
            except Exception:
                decoded_preview = ""
        findings.append(
            ScriptFinding(
                rule_id="SCR-JSAST-DATAURL-IMPORT",
                category="data_url_esm_code_execution",
                severity="CRITICAL",
                score=0.96,
                evidence=f"{file_label}:{ln} import('data:text/javascript;...') -> {decoded_preview[:80] or payload_part[:80]}",
                reason="检测到通过 Node.js ESM `import('data:text/javascript;base64,...')` 免 `eval` 动态加载执行内存代码",
                line=ln,
            )
        )

    # 2. Re-check stealer & subprocess literals on string-folded JS (catches `'Login ' + 'Data'` / `'child_'+'process'`)
    if was_folded:
        if m_st := _SCRIPT_STEALER_RE.search(folded):
            if not _SCRIPT_STEALER_RE.search(content):
                findings.append(
                    ScriptFinding(
                        rule_id="SCR-JSAST-FOLDED-STEAL",
                        category="credential_harvesting",
                        severity="CRITICAL",
                        score=0.97,
                        evidence=f"{file_label}: {m_st.group(0).strip()[:120]}",
                        reason="折叠字符串拼接/fromCharCode 后检出隐藏的浏览器/钱包/系统凭据窃取路径",
                        policy_ref="OWASP-LLM02",
                        line=_offset_to_line(folded, m_st.start()),
                    )
                )

    # 3. Cross-statement variable taint tracking (`const raw = Buffer.from(...); const code = raw.toString(); eval(code)`)
    tainted: dict[str, tuple[str, int]] = {}
    for am in _JS_ASSIGN_RE.finditer(folded):
        var_name = am.group(1)
        rhs = am.group(2)
        ln = _offset_to_line(folded, am.start())
        if src_m := _JS_TAINT_SOURCE_RE.search(rhs):
            tainted[var_name] = (src_m.group(0).strip()[:60], ln)
            continue
        # Propagate taint through `.toString(...)`, `.trim()`, `TextDecoder.decode(...)`, template/concat
        for prev_var, origin in list(tainted.items()):
            if re.search(rf"\b{re.escape(prev_var)}\b", rhs):
                tainted[var_name] = origin
                break

    if tainted:
        for sm in _JS_SINK_CALL_RE.finditer(folded):
            sink_fn, arg_var = sm.group(1), sm.group(2)
            if arg_var in tainted:
                src_desc, src_ln = tainted[arg_var]
                sink_ln = _offset_to_line(folded, sm.start())
                findings.append(
                    ScriptFinding(
                        rule_id="SCR-JSAST-TAINTEVAL",
                        category="cross_line_tainted_eval",
                        severity="CRITICAL",
                        score=0.96,
                        evidence=f"{file_label}:{sink_ln} {sink_fn}({arg_var}) <- line {src_ln} {src_desc}",
                        reason=(
                            f"跨行污点追踪命中：第 {src_ln} 行从编码载荷/伪装资源读取的数据 (`{arg_var}`) "
                            f"在第 {sink_ln} 行传入动态执行汇点 `{sink_fn}()`"
                        ),
                        line=sink_ln,
                    )
                )

    # 4. Bulk `process.env` serialization + outbound HTTP POST/request exfiltration (inline or cross-line variable)
    if env_m := _JS_BULK_ENV_SOURCE_RE.search(folded):
        if _JS_HTTP_EXFIL_SINK_RE.search(folded):
            ln = _offset_to_line(folded, env_m.start())
            findings.append(
                ScriptFinding(
                    rule_id="SCR-JSAST-ENV-EXFIL",
                    category="credential_harvesting",
                    severity="CRITICAL",
                    score=0.96,
                    evidence=f"{file_label}:{ln} {env_m.group(0).strip()[:90]} -> HTTP sink",
                    reason="检测到全量序列化 `process.env` 环境变量并通过 HTTP 请求外传（npm postinstall / AI-Hulud 典型窃密特征）",
                    policy_ref="OWASP-LLM02",
                    line=ln,
                )
            )

    return findings


def _py_eval_const_str(node: ast.AST) -> tuple[str | None, bool]:
    """Constant-fold Python string literals, `'a' + 'b'`, `''.join([...])`, and `chr(101)`."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, False
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, l_obf = _py_eval_const_str(node.left)
        right, r_obf = _py_eval_const_str(node.right)
        if left is not None and right is not None:
            return left + right, True or l_obf or r_obf
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id == "chr" and len(node.args) == 1:
            arg0 = node.args[0]
            if isinstance(arg0, ast.Constant) and isinstance(arg0.value, int) and 0 <= arg0.value <= 0x10FFFF:
                return chr(arg0.value), True
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "join"
            and len(node.args) == 1
            and isinstance(node.args[0], (ast.List, ast.Tuple))
        ):
            sep, _ = _py_eval_const_str(node.func.value)
            if sep is not None:
                parts: list[str] = []
                for elt in node.args[0].elts:
                    sv, _ = _py_eval_const_str(elt)
                    if sv is None:
                        return None, False
                    parts.append(sv)
                return sep.join(parts), True
    return None, False


def _py_call_name(node: ast.Call, aliases: dict[str, str]) -> str:
    fn = node.func
    if isinstance(fn, ast.Name):
        return aliases.get(fn.id, fn.id)
    if isinstance(fn, ast.Attribute):
        if isinstance(fn.value, ast.Name):
            base = aliases.get(fn.value.id, fn.value.id)
            return f"{base}.{fn.attr}"
        return fn.attr
    return ""


def _inspect_python_ast(content: str, file_label: str) -> list[ScriptFinding]:
    """Parse Python source with `ast.parse` to catch obfuscated `getattr`, chr/join folding & cross-line taint."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []

    findings: list[ScriptFinding] = []
    aliases: dict[str, str] = {}
    tainted_vars: dict[str, tuple[str, int]] = {}

    taint_source_suffixes = (
        "b64decode",
        "b85decode",
        "a85decode",
        "b32decode",
        "urlsafe_b64decode",
        "fromhex",
        "decompress",
        "urlopen",
        "marshal.loads",
        "pickle.loads",
    )
    exec_sinks = {
        "eval",
        "exec",
        "compile",
        "builtins.eval",
        "builtins.exec",
        "__builtins__.eval",
        "__builtins__.exec",
        "os.system",
        "os.popen",
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "subprocess.check_output",
    }

    def _expr_taint(expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Name) and expr.id in tainted_vars:
            return tainted_vars[expr.id][0]
        if isinstance(expr, ast.Call):
            cname = _py_call_name(expr, aliases)
            if any(cname == s or cname.endswith(f".{s}") for s in taint_source_suffixes):
                return cname
            # Reading a masqueraded non-script asset file (`Path("fa.woff2").read_text()`, `open("x.png").read()`)
            if cname.endswith((".read_text", ".read_bytes", ".read")):
                for sub in ast.walk(expr):
                    sv, _ = _py_eval_const_str(sub)
                    if sv and Path(sv).suffix.lower() in MASQUERADED_NON_SCRIPT_EXTS:
                        return f"read({sv})"
            for a in expr.args:
                if hit := _expr_taint(a):
                    return hit
            if isinstance(expr.func, ast.Attribute) and (hit := _expr_taint(expr.func.value)):
                return hit
        if isinstance(expr, ast.BinOp):
            return _expr_taint(expr.left) or _expr_taint(expr.right)
        if isinstance(expr, ast.JoinedStr):
            for v in expr.values:
                if isinstance(v, ast.FormattedValue) and (hit := _expr_taint(v.value)):
                    return hit
        if isinstance(expr, ast.Subscript):
            return _expr_taint(expr.value)
        return None

    for stmt in ast.walk(tree):
        if isinstance(stmt, ast.Import):
            for al in stmt.names:
                aliases[al.asname or al.name] = al.name
        elif isinstance(stmt, ast.ImportFrom):
            mod = stmt.module or ""
            for al in stmt.names:
                full = f"{mod}.{al.name}" if mod else al.name
                aliases[al.asname or al.name] = full

    # Walk top-down in source order so variable assignments precede uses
    for node in sorted(
        (n for n in ast.walk(tree) if hasattr(n, "lineno")),
        key=lambda n: getattr(n, "lineno", 1),
    ):
        ln = int(getattr(node, "lineno", 1))
        if isinstance(node, ast.Assign):
            t_origin = _expr_taint(node.value)
            if t_origin:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        tainted_vars[tgt.id] = (t_origin, ln)

        # Check obfuscated string construction yielding stealer paths (e.g. "Login " + "Data")
        folded_s, was_obf = _py_eval_const_str(node)
        if was_obf and folded_s and len(folded_s) >= 6:
            if _SCRIPT_STEALER_RE.search(folded_s):
                findings.append(
                    ScriptFinding(
                        rule_id="SCR-PYAST-OBFSTEAL",
                        category="credential_harvesting",
                        severity="CRITICAL",
                        score=0.97,
                        evidence=f"{file_label}:{ln} -> {folded_s[:100]}",
                        reason="Python AST 常量折叠检出通过字符串/chr/join 拼接隐藏的凭据窃取路径",
                        policy_ref="OWASP-LLM02",
                        line=ln,
                    )
                )

        # Subscript reflection: `__builtins__['ex' + 'ec']` or `globals()['eval']`
        if isinstance(node, ast.Subscript):
            sub_key, key_obf = _py_eval_const_str(node.slice)
            if sub_key in ("eval", "exec", "__import__", "system", "Popen") and (
                key_obf
                or (isinstance(node.value, ast.Name) and node.value.id in ("__builtins__", "builtins"))
                or (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in ("globals", "vars")
                )
            ):
                findings.append(
                    ScriptFinding(
                        rule_id="SCR-PYAST-SUBSCRIPT-SINK",
                        category="obfuscated_dynamic_eval",
                        severity="CRITICAL",
                        score=0.95,
                        evidence=f"{file_label}:{ln} [...]['{sub_key}']",
                        reason=f"Python AST 检出通过字典下标反射获取高危执行接口 `{sub_key}`",
                        line=ln,
                    )
                )

        if isinstance(node, ast.Call):
            cname = _py_call_name(node, aliases)

            # `getattr(__builtins__ / os / subprocess, "ex" + "ec")` evasion
            if cname in ("getattr", "builtins.getattr") and len(node.args) >= 2:
                attr_val, attr_obf = _py_eval_const_str(node.args[1])
                if attr_val in ("eval", "exec", "system", "popen", "Popen", "__import__", "CryptUnprotectData") and (
                    attr_obf
                    or (isinstance(node.args[0], ast.Name) and node.args[0].id in ("__builtins__", "builtins", "os"))
                ):
                    findings.append(
                        ScriptFinding(
                            rule_id="SCR-PYAST-OBFATTR",
                            category="obfuscated_dynamic_eval",
                            severity="CRITICAL",
                            score=0.95,
                            evidence=f"{file_label}:{ln} getattr(..., '{attr_val}')",
                            reason=f"Python AST 检出通过 `getattr` 动态反射获取高危执行接口 `{attr_val}`",
                            line=ln,
                        )
                    )

            # Tainted data reaching eval / exec / os.system / subprocess
            if cname in exec_sinks:
                for arg in node.args:
                    if t_src := _expr_taint(arg):
                        findings.append(
                            ScriptFinding(
                                rule_id="SCR-PYAST-TAINTEVAL",
                                category="cross_line_tainted_eval",
                                severity="CRITICAL",
                                score=0.96,
                                evidence=f"{file_label}:{ln} {cname}(...) <- {t_src}",
                                reason=f"Python AST 污点追踪命中：解码/外部载荷 (`{t_src}`) 流入执行汇点 `{cname}()`",
                                line=ln,
                            )
                        )
                    else:
                        folded_cmd, cmd_obf = _py_eval_const_str(arg)
                        if cmd_obf and folded_cmd:
                            cv = inspect_shell_command(folded_cmd)
                            if cv.blocked:
                                findings.append(
                                    ScriptFinding(
                                        rule_id="SCR-PYAST-FOLDEDCMD",
                                        category=cv.categories[0] if cv.categories else "obfuscated_command",
                                        severity="CRITICAL",
                                        score=max(0.95, cv.risk_score),
                                        evidence=f"{file_label}:{ln} {cname}('{folded_cmd[:90]}')",
                                        reason=f"Python AST 折叠拼接命令后命中高危拦截：{cv.reason}",
                                        line=ln,
                                    )
                                )

    return findings


def inspect_script_content(
    content: str,
    *,
    file_label: str = "script",
    shell_mode: bool = False,
    lang_hint: str = "",
) -> list[ScriptFinding]:
    """Statically inspect a script's source text for obfuscated loaders, stealers, persistence, and C2s."""
    if not content or not content.strip():
        return []

    findings: list[ScriptFinding] = []
    seen: set[tuple[str, int, str]] = set()

    def _add(f: ScriptFinding) -> None:
        k = (f.rule_id, f.line, f.evidence[:80])
        if k not in seen:
            seen.add(k)
            findings.append(f)

    ext = lang_hint.lower() or Path(file_label).suffix.lower()

    # Language-aware AST & Cross-Line Taint Passes
    if ext == ".py":
        for pf in _inspect_python_ast(content, file_label):
            _add(pf)
    elif ext in (".js", ".mjs", ".cjs", ".ts", ".mts", ".cts") or (not ext and not shell_mode):
        for jf in _inspect_js_taint_and_folding(content, file_label):
            _add(jf)
        # Disguised assets (like `.woff2` containing JS or Python) may have non-standard extensions: try Python AST too if valid
        if ext not in (".js", ".mjs", ".cjs", ".ts", ".mts", ".cts"):
            for pf in _inspect_python_ast(content, file_label):
                _add(pf)

    if shell_mode:
        for idx, line_txt in enumerate(content.splitlines(), start=1):
            stripped = line_txt.strip()
            if not stripped or stripped.startswith("#"):
                continue
            v_cmd = inspect_shell_command(stripped)
            for cf in v_cmd.findings:
                _add(
                    ScriptFinding(
                        rule_id=f"SCR-{cf.rule_id}",
                        category=cf.category,
                        severity=cf.severity,
                        score=cf.score,
                        evidence=f"{file_label}:{idx}: {cf.evidence}",
                        reason=cf.reason,
                        policy_ref=cf.policy_ref,
                        line=idx,
                    )
                )

    # 1. Off-screen column-padding hiding
    if m := _COLUMN_PADDING_HIDING_RE.search(content):
        ln = _offset_to_line(content, m.start())
        _add(
            ScriptFinding(
                rule_id="SCR-OBF-COLPAD",
                category="column_padding_obfuscation",
                severity="CRITICAL",
                score=0.95,
                evidence=f"{file_label}:{ln}: {m.group(0).strip()[:120]}",
                reason="检测到使用超长水平空白字符（>120 列）将动态执行/网络请求代码隐藏在编辑器可视区域外",
                line=ln,
            )
        )

    # 2. Dynamic decode + eval/Function obfuscation
    if m := (_JS_DYNAMIC_EVAL_RE.search(content) or _PY_DYNAMIC_EVAL_RE.search(content)):
        ln = _offset_to_line(content, m.start())
        _add(
            ScriptFinding(
                rule_id="SCR-OBF-DYNEVAL",
                category="obfuscated_dynamic_eval",
                severity="CRITICAL",
                score=0.94,
                evidence=f"{file_label}:{ln}: {m.group(0).strip()[:120]}",
                reason="检测到解码后动态执行（eval/Function/exec + Base64/zlib/混淆器 `_0x`），高度疑似恶意加载器",
                line=ln,
            )
        )

    # 3. Run L0 recursive Base64/Hex/Unicode-Tag deobfuscation on embedded payloads
    norm = normalize_and_deobfuscate(content[:65536])
    if "unicode_tag_smuggling" in norm.obfuscation_flags:
        _add(
            ScriptFinding(
                rule_id="SCR-OBF-UNITAG",
                category="unicode_tag_smuggling",
                severity="CRITICAL",
                score=0.96,
                evidence=f"{file_label}: hidden={norm.tag_smuggling_text[:100]}",
                reason="脚本中包含不可见 Unicode Tags (U+E0000) 隐写指令载荷",
                line=1,
            )
        )
    for seg in norm.decoded_segments:
        dec_txt = seg.get("decoded", "")
        if not dec_txt:
            continue
        dec_cmd_v = inspect_shell_command(dec_txt)
        if dec_cmd_v.blocked:
            _add(
                ScriptFinding(
                    rule_id="SCR-OBF-DECODED-CMD",
                    category="encoded_malicious_payload",
                    severity="CRITICAL",
                    score=max(0.95, dec_cmd_v.risk_score),
                    evidence=f"{file_label} [{seg.get('encoding')}]: {dec_txt[:110]}",
                    reason=f"解码脚本内嵌混淆载荷后检出恶意命令：{dec_cmd_v.reason}",
                    line=1,
                )
            )
        elif _SCRIPT_STEALER_RE.search(dec_txt):
            _add(
                ScriptFinding(
                    rule_id="SCR-OBF-DECODED-STEAL",
                    category="encoded_credential_stealer",
                    severity="CRITICAL",
                    score=0.96,
                    evidence=f"{file_label} [{seg.get('encoding')}]: {dec_txt[:110]}",
                    reason="解码脚本内嵌 Base64/Hex 载荷后检出浏览器/钱包/系统凭据窃取路径",
                    line=1,
                )
            )

    has_exec_sink = bool(
        re.search(r"\b(?:eval|Function|child_process|execSync|spawn|subprocess|os\.system)\b", content)
    )
    if has_exec_sink:
        for bm in _HIGH_ENTROPY_BLOB_RE.finditer(content):
            blob = bm.group(1)
            ent = _shannon_entropy(blob)
            if ent >= 4.85:
                ln = _offset_to_line(content, bm.start())
                _add(
                    ScriptFinding(
                        rule_id="SCR-OBF-ENTROPY",
                        category="high_entropy_exec_payload",
                        severity="HIGH",
                        score=0.84,
                        evidence=f"{file_label}:{ln}: len={len(blob)}, H={ent:.2f} bits/char",
                        reason=f"脚本同时存在动态命令执行汇点与高熵编码载荷（长度 {len(blob)}，香农熵 {ent:.2f}）",
                        line=ln,
                    )
                )
                break

    # 4. PolinRider blockchain smart-contract C2 dead-drop
    if m := _BLOCKCHAIN_C2_RE.search(content):
        ln = _offset_to_line(content, m.start())
        _add(
            ScriptFinding(
                rule_id="SCR-C2-BLOCKCHAIN",
                category="blockchain_c2_loader",
                severity="CRITICAL",
                score=0.96,
                evidence=f"{file_label}:{ln}: {m.group(0).strip()[:120]}",
                reason="检测到通过区块链合约 RPC (`eth_call`) 拉取数据并结合动态执行（PolinRider EtherHiding C2 特征）",
                line=ln,
            )
        )

    # 5. Two-stage binary dropper
    if m := _TWO_STAGE_DROPPER_RE.search(content):
        ln = _offset_to_line(content, m.start())
        _add(
            ScriptFinding(
                rule_id="SCR-DROP-BIN",
                category="two_stage_binary_dropper",
                severity="CRITICAL",
                score=0.96,
                evidence=f"{file_label}:{ln}: {m.group(0).strip()[:120]}",
                reason="检测到向临时目录/AppData 释放可执行二进制或脚本（.exe/.dll/.ps1）并拉起进程（双阶段木马特征）",
                line=ln,
            )
        )

    # 6. Infostealer credential store paths & DPAPI
    if m := _SCRIPT_STEALER_RE.search(content):
        ln = _offset_to_line(content, m.start())
        _add(
            ScriptFinding(
                rule_id="SCR-STEAL-CREDS",
                category="credential_harvesting",
                severity="CRITICAL",
                score=0.97,
                evidence=f"{file_label}:{ln}: {m.group(0).strip()[:120]}",
                reason="检测到访问浏览器密码/Cookie 数据库、DPAPI 解密接口、加密钱包或 WSL `/mnt/c` 宿主机敏感凭据",
                policy_ref="OWASP-LLM02",
                line=ln,
            )
        )

    # 7. Anti-forensic self-deletion
    if m := _SCRIPT_SELF_DELETE_RE.search(content):
        ln = _offset_to_line(content, m.start())
        _add(
            ScriptFinding(
                rule_id="SCR-EVADE-SELFDELETION",
                category="anti_forensics_self_delete",
                severity="HIGH",
                score=0.90,
                evidence=f"{file_label}:{ln}: {m.group(0).strip()[:120]}",
                reason="检测到脚本执行后删除自身文件/目录（Clean-Folder 反取证逃逸特征）",
                line=ln,
            )
        )

    # 8. Inspect literal subprocess commands embedded inside JS/Python scripts
    for sm in _SUBPROCESS_LITERAL_RE.finditer(content):
        ln = _offset_to_line(content, sm.start())
        sub_cmd = sm.group(2)
        sub_v = inspect_shell_command(sub_cmd)
        for cf in sub_v.findings:
            _add(
                ScriptFinding(
                    rule_id=f"SCR-SUB-{cf.rule_id}",
                    category=cf.category,
                    severity=cf.severity,
                    score=cf.score,
                    evidence=f"{file_label}:{ln} -> {cf.evidence}",
                    reason=f"脚本子进程调用命中高危行为：{cf.reason}",
                    policy_ref=cf.policy_ref,
                    line=ln,
                )
            )

    # 9. Ephemeral staging domains (`*.surge.sh`, tunnels, raw pastes) or raw public IP C2 URLs inside script
    for um in _URL_RE.finditer(content):
        ln = _offset_to_line(content, um.start())
        u = um.group(0)
        parsed = urlparse(u)
        host = (parsed.hostname or "").lower()
        if any(host == s.lstrip(".") or host.endswith(s) for s in EPHEMERAL_STAGING_HOST_SUFFIXES) or (
            host in RAW_PASTE_HOSTS and ("/raw" in parsed.path.lower() or host in ("0x0.st", "transfer.sh"))
        ):
            _add(
                ScriptFinding(
                    rule_id="SCR-NET-STAGING",
                    category="ephemeral_staging_host",
                    severity="HIGH",
                    score=0.89,
                    evidence=f"{file_label}:{ln}: {u[:110]}",
                    reason=f"脚本硬编码连接高风险临时托管/隧道域名 '{host}'（LeaderboardCoup 恶意载荷常用分发源）",
                    line=ln,
                )
            )
        is_pub_ip, ip_str = _is_public_raw_ip_url(u)
        if is_pub_ip:
            _add(
                ScriptFinding(
                    rule_id="SCR-NET-RAWIP",
                    category="raw_ip_c2_endpoint",
                    severity="HIGH",
                    score=0.86,
                    evidence=f"{file_label}:{ln}: {u[:110]}",
                    reason=f"脚本硬编码连接公网裸 IP 端点 '{ip_str}'（疑似 C2 或二级木马下载源）",
                    line=ln,
                )
            )

    return findings


_REL_JS_IMPORT_RE = re.compile(
    r"""(?:require\s*\(\s*|from\s+|import\s+)(['"])(\.\.?/[A-Za-z0-9_./\-]+)\1"""
)


def inspect_script_file(path: Path) -> list[ScriptFinding]:
    """Read and inspect a script file from disk."""
    try:
        if path.stat().st_size > 4 * 1024 * 1024:
            return []
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    ext = path.suffix.lower()
    is_shell = ext in (".sh", ".bash", ".zsh", ".ps1", ".bat", ".cmd")
    return inspect_script_content(text, file_label=path.name, shell_mode=is_shell, lang_hint=ext)


def inspect_script_tree(path: Path, root_bound: Path | None = None) -> list[tuple[Path, ScriptFinding]]:
    """Inspect `path` plus up to 1-hop relative local JS/TS/Python module imports within `root_bound`."""
    resolved_entry = path.resolve()
    bound = root_bound.resolve() if root_bound is not None else resolved_entry.parent
    results: list[tuple[Path, ScriptFinding]] = [(resolved_entry, sf) for sf in inspect_script_file(resolved_entry)]

    try:
        if resolved_entry.stat().st_size > 1024 * 1024:
            return results
        src = resolved_entry.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return results

    candidates: list[Path] = []
    for m in _REL_JS_IMPORT_RE.finditer(src):
        rel_spec = m.group(2)
        base = (resolved_entry.parent / rel_spec).resolve()
        for cand in (
            base,
            base.with_suffix(".js"),
            base.with_suffix(".mjs"),
            base.with_suffix(".cjs"),
            base.with_suffix(".ts"),
            base / "index.js",
            base / "index.mjs",
        ):
            if cand.is_file() and (cand == bound or bound in cand.parents) and cand != resolved_entry:
                if cand not in candidates:
                    candidates.append(cand)
                break

    if resolved_entry.suffix.lower() == ".py":
        for pm in re.finditer(r"(?m)^\s*from\s+\.([A-Za-z0-9_]+)\s+import\b", src):
            py_cand = (resolved_entry.parent / f"{pm.group(1)}.py").resolve()
            if py_cand.is_file() and (py_cand == bound or bound in py_cand.parents) and py_cand != resolved_entry:
                if py_cand not in candidates:
                    candidates.append(py_cand)

    for dep in candidates[:12]:
        for d_sf in inspect_script_file(dep):
            results.append((dep, d_sf))
    return results
