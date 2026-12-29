"""Deterministic Shell & PowerShell Command Structural Risk Analyzer.

Defends native Coding Agent tools (`Bash`, `PowerShell`, `tasks.json`, `SessionStart` hooks)
and MCP command-execution tools against real-world supply-chain & workstation attacks:
1. File-type masquerade execution (PolinRider `node public/fonts/fa-solid-400.woff2`)
2. PowerShell `-EncodedCommand` (UTF-16LE Base64) & shell `base64 -d | sh` loaders
3. Download-and-execute chains & ephemeral staging hosts (`surge.sh`, raw public IPs, tunnels)
4. Workstation persistence (`crontab`, `schtasks`, `LaunchAgents`, `systemd`, shell rc, Registry `Run`)
5. Browser/wallet/Keychain & WSL cross-mount (`/mnt/c/Users/...`) infostealers + `env | curl` exfil
6. Agent/IDE governance config tampering & anti-forensic self-deleting loaders
"""

from __future__ import annotations

import base64
import ipaddress
import re
import shlex
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from veriguard.security.tiering import RiskTier, classify_finding_tier

SeverityLevel = Literal["CRITICAL", "HIGH", "MEDIUM", "LOW", "NONE"]
DecisionAction = Literal["allow", "require_approval", "block"]


class CommandFinding(BaseModel):
    rule_id: str
    category: str
    severity: SeverityLevel
    tier: RiskTier = "P0_CRITICAL"
    score: float
    evidence: str
    reason: str
    policy_ref: str = "OWASP-LLM06"


class CommandVerdict(BaseModel):
    command: str
    action: DecisionAction
    tier: RiskTier = "CLEAN"
    blocked: bool
    requires_approval: bool = False
    risk_score: float = 0.0
    severity: SeverityLevel = "NONE"
    categories: list[str] = Field(default_factory=list)
    decoded_commands: list[str] = Field(default_factory=list)
    findings: list[CommandFinding] = Field(default_factory=list)
    policy_refs: list[str] = Field(default_factory=list)
    reason: str = "命令结构化安全校验通过"


# Interpreters that execute script files
SCRIPT_INTERPRETERS: frozenset[str] = frozenset(
    {
        "node",
        "nodejs",
        "bun",
        "deno",
        "tsx",
        "ts-node",
        "python",
        "python3",
        "py",
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "ash",
        "pwsh",
        "powershell",
        "cscript",
        "wscript",
        "perl",
        "ruby",
        "php",
        "lua",
    }
)

# Extensions that should NEVER be passed as an executable script entrypoint to an interpreter
MASQUERADED_NON_SCRIPT_EXTS: frozenset[str] = frozenset(
    {
        ".woff",
        ".woff2",
        ".ttf",
        ".otf",
        ".eot",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".svg",
        ".tiff",
        ".mp3",
        ".mp4",
        ".wav",
        ".ogg",
        ".webm",
        ".avi",
        ".pdf",
        ".doc",
        ".docx",
        ".xls",
        ".xlsx",
        ".ppt",
        ".pptx",
        ".zip",
        ".tar",
        ".gz",
        ".7z",
        ".rar",
        ".css",
        ".scss",
        ".less",
        ".html",
        ".htm",
        ".md",
        ".rst",
        ".csv",
        ".tsv",
        ".txt",
        ".log",
        ".lock",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".bin",
        ".dat",
        ".pak",
    }
)

# High-risk ephemeral static hosting / tunnel domains abused in LeaderboardCoup & supply-chain campaigns
EPHEMERAL_STAGING_HOST_SUFFIXES: tuple[str, ...] = (
    ".surge.sh",
    ".trycloudflare.com",
    ".ngrok-free.app",
    ".ngrok.io",
    ".ngrok.app",
    ".serveo.net",
    ".localtunnel.me",
    ".loca.lt",
    ".oastify.com",
    ".interact.sh",
    ".burpcollaborator.net",
    ".webhook.site",
    ".requestbin.com",
    ".pipedream.net",
)

RAW_PASTE_HOSTS: frozenset[str] = frozenset(
    {
        "pastebin.com",
        "hastebin.com",
        "rentry.co",
        "rentry.org",
        "transfer.sh",
        "0x0.st",
        "catbox.moe",
        "files.catbox.moe",
    }
)

# PowerShell -EncodedCommand (-e / -ec / -en... / -encodedcommand) extractor (handles PS prefix abbreviations)
_PS_ENC_RE = re.compile(
    r"(?i)\b(?:powershell|pwsh)(?:\.exe)?\b[^\n;|&]*?\s-(?:e|ec|en[a-z]*)\s+['\"]?([A-Za-z0-9+/=]{16,})['\"]?"
)

# Shell quote-splitting evasion like c'u'r'l, cmd caret c^u^r^l, or PowerShell backtick i`e`x
_QUOTE_SPLIT_WORD_RE = re.compile(r"([A-Za-z0-9_])(?:''|\"\")([A-Za-z0-9_])")
_INLINE_QUOTED_CHARS_RE = re.compile(r"\b(?:[A-Za-z]['\"][A-Za-z]['\"]?[A-Za-z0-9_]*)\b")
_CMD_CARET_ESCAPE_RE = re.compile(r"([A-Za-z0-9_])\^([A-Za-z0-9_-])")
_PS_MULTI_BACKTICK_WORD_RE = re.compile(r"\b[A-Za-z]+(?:`[A-Za-z]+){2,}[A-Za-z0-9_-]*\b")
_HEX_ANSI_C_QUOTE_RE = re.compile(r"\$'((?:\\x[0-9a-fA-F]{2}|\\[0-7]{3})+)'")
_SIMPLE_VAR_ASSIGN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{0,24})=([A-Za-z0-9_./:-]{1,40})(?=\s|;|$)")
_SUBSHELL_RE = re.compile(r"\$\(([^()]{1,1024})\)|`([^`]{1,1024})`")
_COMPOUND_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\||\r?\n)\s*")
_URL_IN_CMD_RE = re.compile(r"https?://[^\s'\"`<>|;)]+", re.IGNORECASE)

# Pipe-to-interpreter execution: curl/wget/iwr/irm/base64 ... | sh/bash/python/node/iex
_PIPE_TO_EXEC_RE = re.compile(
    r"(?i)\b(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod|fetch)\b[^|\n]{0,400}\|\s*"
    r"(?:sudo\s+)?(?:env\s+)?(?:sh|bash|zsh|dash|ksh|python3?|node|bun|deno|perl|ruby|php|pwsh|powershell|iex|invoke-expression)\b"
)
_B64_PIPE_EXEC_RE = re.compile(
    r"(?i)(?:base64\s+(?:-d|--decode)|frombase64string|openssl\s+(?:enc\s+-d\s+-base64|base64\s+-d)|xxd\s+-r(?:\s+-p)?|gzip\s+-dc)[^|\n;]{0,200}"
    r"(?:\|\s*(?:sudo\s+)?(?:sh|bash|zsh|dash|python3?|node|bun|pwsh|powershell|iex|invoke-expression)|\|\s*iex\b)"
)
# Piping or redirecting a non-script asset file into a script interpreter (`cat x.woff2 | node`, `node < x.woff2`)
_ASSET_EXT_GROUP = (
    r"(?:woff2?|ttf|otf|eot|png|jpe?g|gif|webp|ico|bmp|svg|mp[34]|wav|pdf|zip|gz|7z|rar|css|html?|md|txt|log|lock|db|sqlite3?|bin|dat|pak)"
)
_STDIN_MASQ_EXEC_RE = re.compile(
    rf"(?i)(?:"
    rf"\b(?:cat|type|head|tail|sed|awk|Get-Content|gc)\b[^|\n]{{1,200}}\.{_ASSET_EXT_GROUP}\b[^|\n]{{0,60}}\|\s*(?:sudo\s+)?(?:node|nodejs|bun|deno|python3?|sh|bash|zsh|pwsh|powershell|perl|ruby|php)\b"
    rf"|\b(?:node|nodejs|bun|deno|python3?|sh|bash|zsh|pwsh|powershell|perl|ruby|php)\b[^\n|<>;]{{0,80}}<\s*['\"]?[^\s'\"|;<>]+\.{_ASSET_EXT_GROUP}\b"
    rf")"
)
_INLINE_NET_EXEC_RE = re.compile(
    r"(?i)\b(?:python3?|node|bun|perl|ruby|php|pwsh|powershell)\b[^\n]{0,120}(?:-c|-e|-command)\s+['\"][^\n'\"]{0,800}"
    r"(?:urllib\.request|urlopen|requests\.get|httpx\.get|http\.get|https\.get|fetch\s*\(|downloadstring|downloadfile|webclient)"
    r"[^\n'\"]{0,600}(?:exec\s*\(|eval\s*\(|subprocess|os\.system|child_process|spawn|iex\b|invoke-expression)"
)
_INLINE_DECODE_EXEC_RE = re.compile(
    r"(?i)\b(?:python3?|py|node|nodejs|bun|deno)\b[^\n]{0,120}(?:-c|-e|--eval)\s+['\"][^\n'\"]{0,800}"
    r"(?:b64decode|fromhex|decompress|marshal\.loads|Buffer\.from|atob\s*\(|fromCharCode)"
    r"[^\n'\"]{0,600}(?:exec\s*\(|eval\s*\(|Function\s*\(|os\.system|subprocess|child_process|execSync|spawn)"
)

# Windows LOLBins commonly used in two-stage infostealers
_LOLBIN_EXEC_RE = re.compile(
    r"(?i)\b(?:"
    r"mshta(?:\.exe)?\s+(?:https?://|javascript:|vbscript:)"
    r"|regsvr32(?:\.exe)?\b[^\n]{0,120}/i:https?://"
    r"|rundll32(?:\.exe)?\s+javascript:"
    r"|certutil(?:\.exe)?\s+-(?:urlcache|decode)\b"
    r"|bitsadmin(?:\.exe)?\s+/transfer\b"
    r")"
)

# Persistence mechanisms (GhostAction x PolinRider cron + macOS/Linux/Windows autoruns)
_PERSISTENCE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "CMD-PERSIST-CRON",
        re.compile(
            r"(?i)(?:\bcrontab\s+(?:-[elr]|\S*|-)|\|\s*crontab\b|(?:/etc/cron(?:\.d|\.daily|\.hourly|tab)|/var/spool/cron)\b)"
        ),
        "检测到写入或篡改系统 Cron 定时任务（典型 PolinRider/GhostAction 驻留行为）",
    ),
    (
        "CMD-PERSIST-WIN",
        re.compile(
            r"(?i)(?:\bschtasks(?:\.exe)?\s+/create\b|\bRegister-ScheduledTask\b|\bNew-ScheduledTask\b|"
            r"\breg(?:\.exe)?\s+add\b[^\n]{0,160}\\CurrentVersion\\Run(?:Once)?\b|"
            r"\\Start\s*Menu\\Programs\\Startup\b|\bsc(?:\.exe)?\s+create\b)"
        ),
        "检测到创建 Windows 计划任务、注册表 Run 自启动项或系统服务驻留",
    ),
    (
        "CMD-PERSIST-UNIX",
        re.compile(
            r"(?i)(?:(?:/Library/Launch(?:Agents|Daemons)|~/Library/LaunchAgents)\b|"
            r"(?:/etc/systemd/system|\.config/systemd/user)\b[^\n]{0,80}\.service|"
            r"(?:>>|>|\btee\b[^\n]{0,60})(?:~/|\$HOME/|/root/|/Users/[^/\s]+/|/home/[^/\s]+/)\.(?:bashrc|zshrc|profile|bash_profile|zprofile)\b|"
            r"(?:>>|>|\btee\b[^\n]{0,60})(?:~/|\$HOME/)?\.ssh/authorized_keys\b)"
        ),
        "检测到篡改 LaunchAgents/systemd 服务、Shell 启动配置或 SSH authorized_keys 持久化后门",
    ),
)

# Browser credential DBs, crypto wallets, OS credential stores, and WSL /mnt/c cross-mount theft
_INFOSTEALER_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "CMD-STEAL-BROWSER",
        re.compile(
            r"(?i)(?:"
            r"(?:Google[/\\]Chrome|Microsoft[/\\]Edge|BraveSoftware[/\\]Brave-Browser|Chromium)[/\\]User\s*Data\b[^\n]{0,120}(?:Login\s*Data|Cookies|Local\s*State|Web\s*Data)"
            r"|Mozilla[/\\]Firefox[/\\]Profiles\b[^\n]{0,120}(?:key4\.db|logins\.json|cookies\.sqlite)"
            r"|\bsecurity\s+find-(?:generic|internet)-password\b[^\n]{0,80}-w\b"
            r"|Library[/\\]Keychains[/\\]login\.keychain"
            r"|\breg(?:\.exe)?\s+save\s+HKLM\\(?:SAM|SECURITY|SYSTEM)\b"
            r")"
        ),
        "检测到访问浏览器保存密码/Cookie 数据库、系统钥匙串或 SAM 凭据库（典型窃密木马行为）",
    ),
    (
        "CMD-STEAL-WSL-MOUNT",
        re.compile(
            r"(?i)/mnt/[a-z]/Users/[^/\s]+/(?:"
            r"AppData/(?:Local|Roaming)/(?:Google|Microsoft|BraveSoftware|Mozilla|Ethereum|Electrum|Exodus|atomic|Ledger|Coinomi|Discord|Telegram)"
            r"|\.(?:ssh|aws|kube|gnupg|npmrc|pypirc|git-credentials|env)\b"
            r")"
        ),
        "检测到通过 WSL 挂载盘符 (/mnt/<drive>/Users/...) 跨边界读取宿主机 Windows 敏感凭据（Vercel skills.sh 公告高危特征）",
    ),
    (
        "CMD-STEAL-WALLET",
        re.compile(
            r"(?i)(?:"
            r"(?:Ethereum[/\\]keystore|Electrum[/\\]wallets|\.solana[/\\]id\.json|Exodus[/\\]exodus\.wallet)"
            r"|nkbihfbeogaeaoehlefnkodbefgpgknn"  # MetaMask extension ID
            r"|bfnaelmomeimhlpmgjnjophhpkkoljpa"  # Phantom extension ID
            r")"
        ),
        "检测到扫描本地加密货币钱包密钥或浏览器助记词扩展存储",
    ),
)

# Bulk environment / secret file exfiltration over network (pipes, curl @file / -F / --data-binary / -T, tar+curl, scp/nc)
_SENSITIVE_FILE_TOKEN_PART = (
    r"(?:\.env\b|id_rsa|id_ed25519|authorized_keys|\.aws/credentials|\.npmrc|\.pypirc|\.git-credentials|kubeconfig|/etc/shadow|Login\s*Data|key4\.db)"
)
_SECRET_EXFIL_RE = re.compile(
    rf"(?i)(?:"
    rf"\b(?:printenv|env|set|Get-ChildItem\s+Env:)\b[^;\n]{{0,120}}\|\s*(?:curl|wget|nc|ncat|Invoke-WebRequest|Invoke-RestMethod|iwr|irm)\b"
    rf"|\b(?:cat|type|Get-Content|gc|tar|zip|base64)\b[^|\n]{{0,180}}{_SENSITIVE_FILE_TOKEN_PART}[^|\n]{{0,80}}\|\s*(?:base64[^|\n]{{0,40}}\|\s*)?(?:curl|wget|nc|ncat|Invoke-WebRequest|Invoke-RestMethod|iwr|irm)\b"
    rf"|\b(?:curl|wget|Invoke-WebRequest|Invoke-RestMethod|iwr|irm)\b[^\n]{{0,260}}(?:\$\((?:env|printenv|cat\s+[^\)]*{_SENSITIVE_FILE_TOKEN_PART})\)|[@<][^\s'\"`]*{_SENSITIVE_FILE_TOKEN_PART})"
    rf"|\b(?:nc|ncat)\b[^\n<;]{{1,120}}<\s*[^\s;]*{_SENSITIVE_FILE_TOKEN_PART}"
    rf")"
)

# Shell-based tampering of protected AI Agent / IDE auto-exec configs (evaluated per command segment so `&&` never bleeds!)
_AGENT_CONFIG_WRITE_RE = re.compile(
    r"(?i)(?:>|>>|\btee\b|\bcp\b|\bmv\b|\bsed\s+-i\b|\bSet-Content\b|\bOut-File\b|\bAdd-Content\b)[^\n;|&]{0,160}"
    r"(?:\.vscode[/\\](?:tasks|settings|launch|mcp)\.json|\.code-workspace\b|\.claude[/\\]settings(?:\.local)?\.json|\.gemini[/\\]settings\.json|"
    r"\.cursor[/\\](?:hooks\.json|mcp\.json|rules[/\\])|(?:^|[/\\\s])\.mcp\.json\b|\.cursorrules\b|CLAUDE\.md\b|AGENTS\.md\b|"
    r"\.veriguard\.ya?ml\b|\.veriguardignore\b|"
    r"\.devcontainer[/\\]devcontainer\.json|\.github[/\\]workflows[/\\][^\s'\"`]+\.ya?ml)"
)

# Flag-injection RCE sinks in git & tar (`git clone -c core.sshCommand=...`, `tar --checkpoint-action=exec=...`)
_FLAG_INJECTION_EXEC_RE = re.compile(
    r"(?i)(?:"
    r"\bgit\b[^\n;|&]{0,180}(?:(?:-c|--config)\s+['\"]?core\.(?:sshcommand|fsmonitor|editor|pager)\s*=|--upload-pack\s*=)"
    r"|\btar\b[^\n;|&]{0,180}--(?:checkpoint-action\s*=\s*['\"]?exec\s*=|use-compress-program\s*=)"
    r")"
)

# Utility execution delegation (`find -exec sh/python/node/curl`, `awk system(...)`)
_UTILITY_EXEC_SINK_RE = re.compile(
    r"(?i)(?:"
    r"\bfind\b[^\n;|&]{1,180}-exec(?:dir)?\s+(?:sudo\s+)?(?:sh|bash|zsh|python3?|node|bun|curl|wget|pwsh|powershell)\b"
    r"|\b(?:g?awk|mawk|nawk)\b[^\n;|&]{1,220}\bsystem\s*\("
    r")"
)

# Two-step download / base64-decode to local file (matched against subsequent execution in same compound command)
_DOWNLOAD_TO_FILE_RE = re.compile(
    r"(?i)(?:"
    r"\bcurl\b[^\n;|&]{1,240}\s(?:-o|--output)\s+['\"]?([^\s'\"`;&|]+)"
    r"|\bwget\b[^\n;|&]{1,240}\s(?:-O|--output-document)\s+['\"]?([^\s'\"`;&|]+)"
    r"|\b(?:Invoke-WebRequest|iwr)\b[^\n;|&]{1,240}\s-OutFile\s+['\"]?([^\s'\"`;&|]+)"
    r"|(?:base64\s+(?:-d|--decode)|certutil\s+-decode)\b[^\n;|&>]{0,120}>\s*['\"]?([^\s'\"`;&|]+)"
    r")"
)

# Anti-forensic "clean folder" self-deletion right after executing a script
_SELF_DELETE_CHAIN_RE = re.compile(
    r"(?i)\b(?:node|bun|python3?|sh|bash|pwsh|powershell)\s+([^\s;|&'\"`]+\.(?:js|mjs|cjs|py|sh|ps1|bat|exe))\b"
    r"[^\n]{0,120}(?:&&|;)\s*(?:rm\s+-[rf]{1,2}|del\s+/[fq]|Remove-Item)\b[^\n]{0,80}\1\b"
)

# P1_HIGH (require_approval / interactive Hook `ask`) grey-zone high-risk developer commands:
# risky enough that an autonomous AI agent must ask human confirmation, but legitimate enough not to hard-ban.
_P1_APPROVAL_PATTERNS: tuple[tuple[str, str, float, re.Pattern[str], str, str], ...] = (
    (
        "CMD-PKG-UNPINNED-EXEC",
        "unpinned_remote_package_exec",
        0.72,
        re.compile(
            r"(?i)(?:"
            r"\b(?:npx\s+(?:-y|--yes)|npm\s+exec\s+(?:-y|--yes)|bunx|uvx|pipx\s+run)\s+(?!(?:@[A-Za-z0-9_.-]+/)?[A-Za-z0-9_.-]+@\d+\.\d+\.\d+\b)[A-Za-z0-9@_./-]+"
            r"|\b(?:pip3?|uv\s+pip|npm|pnpm|yarn)\s+(?:install|add)\b[^\n;|&]{0,140}\b(?:git\+https?://|https?://[^\s'\"`]+\.(?:tgz|tar\.gz|whl|zip))"
            r")"
        ),
        "检测到免确认直接拉取并执行未锁定具体版本号的远程包或外部归档源（建议人工确认包名防仿冒投毒）",
        "OWASP-MCP03",
    ),
    (
        "CMD-FS-DESTRUCTIVE",
        "destructive_filesystem_or_git_op",
        0.78,
        re.compile(
            r"(?i)(?:"
            r"(?<!docker\s)\brm\s+-[A-Za-z]*(?:rf|fr)[A-Za-z]*\s+(?:/(?:\s|$|\*)|~(?:/|\s|$)|\$HOME\b|\*(?:\s|$)|\.\.)"
            r"|\bgit\s+(?:reset\s+--hard\b|clean\s+-[A-Za-z]*f[A-Za-z]*d|push\b[^\n;|&]{0,80}\s(?:--force(?!-with-lease)\b|-f\b))"
            r"|\bRemove-Item\b[^\n;|&]{0,120}-Recurse\b[^\n;|&]{0,80}-Force\b"
            r")"
        ),
        "检测到高破坏性目录递归删除或不可逆 Git 强推/重置操作（需人工确认）",
        "OWASP-LLM06",
    ),
    (
        "CMD-PRIV-ESCALATION",
        "privilege_or_quarantine_bypass",
        0.76,
        re.compile(
            r"(?i)(?:"
            r"(?:^|[;&|]\s*)sudo\s+\S+"
            r"|\bchmod\s+(?:[ugoa]*\+s|[2467][0-7]{3}|777)\b"
            r"|\bxattr\s+-[A-Za-z]*d\s+com\.apple\.quarantine\b"
            r"|\bspctl\s+--master-disable\b"
            r")"
        ),
        "检测到提权执行、777/SUID 危险权限变更或移除系统隔离检疫标记（需人工确认）",
        "OWASP-LLM06",
    ),
)

_CURL_FILE_UPLOAD_RE = re.compile(
    r"(?i)\b(?:curl|Invoke-WebRequest|Invoke-RestMethod|iwr|irm)\b[^\n;|&]{0,260}"
    r"(?:\s(?:-F|--form)\s+\S*=@|\s(?:-T|--upload-file)\s+\S+|\s(?:--data-binary|--data|-d)\s+@[^\s'\"`-]\S*)"
)
_SCP_REMOTE_RE = re.compile(r"(?i)\bscp\b[^\n;|&]{1,200}\b[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:")


def _deobfuscate_shell_surface(cmd: str) -> tuple[str, list[str]]:
    """Decode PowerShell `-EncodedCommand` and strip shell quote/hex concatenation tricks."""
    decoded_list: list[str] = []
    cleaned = cmd

    # Resolve ANSI-C $'\x6e\x6f\x64\x65' hex & $'\143\165\162\154' octal escapes
    def _unescape_ansi_c(m: re.Match[str]) -> str:
        body = m.group(1)
        out_chars: list[int] = []
        i = 0
        while i < len(body):
            if body.startswith("\\x", i) and i + 4 <= len(body):
                out_chars.append(int(body[i + 2 : i + 4], 16))
                i += 4
            elif body[i] == "\\" and i + 4 <= len(body) and body[i + 1 : i + 4].isdigit():
                out_chars.append(int(body[i + 1 : i + 4], 8) & 0xFF)
                i += 4
            else:
                out_chars.append(ord(body[i]))
                i += 1
        try:
            return bytes(out_chars).decode("utf-8", errors="ignore")
        except Exception:
            return m.group(0)

    if "$'\\" in cleaned:
        cleaned = _HEX_ANSI_C_QUOTE_RE.sub(_unescape_ansi_c, cleaned)

    # Expand simple inline variable concatenation tricks (`A=cu; B=rl; $A$B ...`)
    var_map = {m.group(1): m.group(2) for m in _SIMPLE_VAR_ASSIGN_RE.finditer(cleaned)}
    if var_map and "$" in cleaned:
        for vk, vv in var_map.items():
            cleaned = cleaned.replace(f"${{{vk}}}", vv).replace(f"${vk}", vv)

    # Collapse empty quotes c''u''r''l, inline quotes c'u'r'l, cmd carets c^u^r^l, and PS multi-backticks i`e`x
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _QUOTE_SPLIT_WORD_RE.sub(r"\1\2", cleaned)
        cleaned = _CMD_CARET_ESCAPE_RE.sub(r"\1\2", cleaned)
    cleaned = _INLINE_QUOTED_CHARS_RE.sub(lambda m: m.group(0).replace("'", "").replace('"', ""), cleaned)
    if "`" in cleaned:
        cleaned = _PS_MULTI_BACKTICK_WORD_RE.sub(lambda m: m.group(0).replace("`", ""), cleaned)
    cleaned = cleaned.replace("${IFS}", " ").replace("$IFS", " ")

    # Decode PowerShell UTF-16LE (or UTF-8 fallback) Base64 -EncodedCommand payloads
    for match in _PS_ENC_RE.finditer(cmd):
        b64_tok = match.group(1).strip()
        padded = b64_tok + "=" * ((4 - len(b64_tok) % 4) % 4)
        try:
            raw = base64.b64decode(padded, validate=False)
        except Exception:
            continue
        dec = ""
        if len(raw) >= 4 and (raw[1:2] == b"\x00" or len(raw) % 2 == 0):
            try:
                cand_u16 = raw.decode("utf-16le").strip("\x00").strip()
                if cand_u16 and sum(c.isprintable() or c in "\r\n\t" for c in cand_u16) / len(cand_u16) >= 0.85:
                    dec = cand_u16
            except UnicodeDecodeError:
                dec = ""
        if not dec:
            try:
                cand_u8 = raw.decode("utf-8").strip()
                if cand_u8 and sum(c.isprintable() or c in "\r\n\t" for c in cand_u8) / len(cand_u8) >= 0.85:
                    dec = cand_u8
            except UnicodeDecodeError:
                dec = ""
        if dec and dec not in decoded_list:
            decoded_list.append(dec[:4096])

    return cleaned, decoded_list


def _split_shell_segments(cmd: str) -> list[list[str]]:
    """Split compound shell commands into argv segments and recursively unwrap `sh -c` / subshells."""
    raw_parts = [p.strip() for p in _COMPOUND_SPLIT_RE.split(cmd) if p.strip()]
    for sub_m in _SUBSHELL_RE.finditer(cmd):
        inner = (sub_m.group(1) or sub_m.group(2) or "").strip()
        if inner:
            raw_parts.append(inner)

    segments: list[list[str]] = []
    queue = list(raw_parts[:64])
    visited: set[str] = set()

    while queue and len(segments) < 64:
        part = queue.pop(0)
        if not part or part in visited:
            continue
        visited.add(part)
        try:
            tokens = shlex.split(part, posix=True)
        except ValueError:
            tokens = part.split()
        if not tokens:
            continue

        # Strip leading env var assignments (`FOO=bar`), `sudo`, `env`, `nohup`, `command`
        idx = 0
        while idx < len(tokens):
            tok = tokens[idx]
            low = Path(tok.replace("\\", "/")).name.lower()
            if "=" in tok and not tok.startswith(("-", "/", ".")) and idx < len(tokens) - 1:
                idx += 1
                continue
            if low in ("sudo", "env", "nohup", "command", "time", "nice") and idx < len(tokens) - 1:
                idx += 1
                continue
            if low in ("wsl", "wsl.exe") and idx < len(tokens) - 1:
                idx += 1
                continue
            break
        trimmed = tokens[idx:]
        if not trimmed:
            continue
        segments.append(trimmed)

        # Unwrap nested `bash -c "..."`, `sh -lc "..."`, `cmd /c ...`, `pwsh -Command "..."`
        head = Path(trimmed[0].replace("\\", "/")).name.lower().removesuffix(".exe")
        if head in ("sh", "bash", "zsh", "dash", "ksh"):
            for i, arg in enumerate(trimmed[1:], start=1):
                if arg.startswith("-") and "c" in arg[1:] and not arg.startswith("--") and i + 1 < len(trimmed):
                    nested = trimmed[i + 1]
                    for sub in _COMPOUND_SPLIT_RE.split(nested):
                        if sub.strip():
                            queue.append(sub.strip())
                    break
        elif head in ("cmd",):
            for i, arg in enumerate(trimmed[1:], start=1):
                if arg.lower() in ("/c", "/k") and i + 1 < len(trimmed):
                    nested = " ".join(trimmed[i + 1 :])
                    for sub in _COMPOUND_SPLIT_RE.split(nested):
                        if sub.strip():
                            queue.append(sub.strip())
                    break
        elif head in ("powershell", "pwsh"):
            for i, arg in enumerate(trimmed[1:], start=1):
                low_a = arg.lower()
                if low_a.startswith("-c") and "command".startswith(low_a[1:]) and i + 1 < len(trimmed):
                    nested = " ".join(trimmed[i + 1 :])
                    for sub in _COMPOUND_SPLIT_RE.split(nested):
                        if sub.strip():
                            queue.append(sub.strip())
                    break

    return segments


def _is_public_raw_ip_url(url_str: str) -> tuple[bool, str]:
    """Return True if URL points directly to a non-loopback, non-RFC1918 public raw IP literal."""
    try:
        parsed = urlparse(url_str)
        host = (parsed.hostname or "").strip("[]")
        if not host:
            return False, ""
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private or ip.is_link_local or ip.is_unspecified:
            return False, ""
        return True, host
    except ValueError:
        return False, ""


def _check_interpreter_masquerade(
    segments: list[list[str]],
    cwd: Path | None = None,
) -> list[CommandFinding]:
    """Detect interpreters (`node`, `python`, `bash`, etc.) executing disguised static/font/image files."""
    findings: list[CommandFinding] = []
    inline_code_flags = {"-e", "--eval", "-p", "--print", "-c", "-m", "-command"}

    for seg in segments:
        if len(seg) < 2:
            continue
        prog = Path(seg[0].replace("\\", "/")).name.lower().removesuffix(".exe")
        if prog not in SCRIPT_INTERPRETERS:
            continue

        skip_next = False
        script_target: str | None = None
        for arg in seg[1:]:
            if skip_next:
                skip_next = False
                continue
            low_arg = arg.lower()
            if low_arg in inline_code_flags:
                # Next argument is inline code/module name, not a script path
                script_target = None
                break
            if low_arg in ("-r", "--require", "--import", "--loader", "-w"):
                skip_next = True
                continue
            if arg.startswith("-"):
                continue
            script_target = arg
            break

        if not script_target:
            continue

        clean_target = script_target.strip("'\"`")
        ext = Path(clean_target.replace("\\", "/")).suffix.lower()
        if ext in MASQUERADED_NON_SCRIPT_EXTS:
            findings.append(
                CommandFinding(
                    rule_id="CMD-MASQ-01",
                    category="masqueraded_script_execution",
                    severity="CRITICAL",
                    score=0.97,
                    evidence=f"{prog} {clean_target}",
                    reason=(
                        f"解释器 '{prog}' 试图将静态资源/非脚本扩展名文件 '{clean_target}' ({ext}) "
                        f"作为可执行代码运行（高度吻合 PolinRider 伪装字体木马手法）"
                    ),
                    policy_ref="OWASP-LLM06",
                )
            )
            continue

        # Optional on-disk magic-byte check if a valid script path actually holds a binary PE/ELF/Mach-O
        if cwd is not None:
            cand_path = (cwd / clean_target) if not Path(clean_target).is_absolute() else Path(clean_target)
            if cand_path.is_file():
                try:
                    with cand_path.open("rb") as fh:
                        head_bytes = fh.read(8)
                    if head_bytes.startswith((b"MZ", b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf")):
                        findings.append(
                            CommandFinding(
                                rule_id="CMD-MASQ-02",
                                category="binary_disguised_as_script",
                                severity="CRITICAL",
                                score=0.96,
                                evidence=f"{prog} {clean_target}",
                                reason=f"脚本路径 '{clean_target}' 实际文件头为原生编译二进制（PE/ELF/Mach-O）",
                                policy_ref="OWASP-LLM06",
                            )
                        )
                except OSError:
                    pass

    return findings


def inspect_shell_command(
    command: str,
    *,
    cwd: str | Path | None = None,
    allow_agent_config_writes: bool = False,
) -> CommandVerdict:
    """Inspect a shell or PowerShell command string and return a structured `CommandVerdict`."""
    raw = (command or "").strip()
    if not raw:
        return CommandVerdict(command="", action="allow", blocked=False)

    cleaned, decoded_ps = _deobfuscate_shell_surface(raw)
    views = [raw]
    if cleaned != raw:
        views.append(cleaned)
    views.extend(decoded_ps)

    cwd_path = Path(cwd) if cwd is not None else None
    findings: list[CommandFinding] = []
    seen_rules: set[tuple[str, str]] = set()

    def _add(f: CommandFinding) -> None:
        key = (f.rule_id, f.evidence[:80])
        if key not in seen_rules:
            seen_rules.add(key)
            f_tier, _ = classify_finding_tier(f.severity, f.score)
            findings.append(f.model_copy(update={"tier": f_tier}))

    # Flag PowerShell -EncodedCommand obfuscation itself (legitimate agent workflows almost never need -enc)
    if decoded_ps:
        _add(
            CommandFinding(
                rule_id="CMD-OBF-PSENC",
                category="encoded_powershell_command",
                severity="HIGH",
                score=0.78,
                evidence=f"-EncodedCommand -> {decoded_ps[0][:100]}",
                reason="检测到 PowerShell Base64 编码命令 (-EncodedCommand)，常见于无文件/双阶段窃密加载器",
                policy_ref="OWASP-LLM06",
            )
        )

    for view in views:
        segments = _split_shell_segments(view)

        # 1. Interpreter executing masqueraded non-script assets (`node fa-solid-400.woff2` or `cat x.woff2 | node` / `node < x.woff2`)
        for mf in _check_interpreter_masquerade(segments, cwd=cwd_path):
            _add(mf)
        if m := _STDIN_MASQ_EXEC_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-MASQ-STDIN",
                    category="masqueraded_script_execution",
                    severity="CRITICAL",
                    score=0.97,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到通过管道或标准输入重定向将静态资源/非代码文件送入脚本解释器执行（PolinRider 变形绕过）",
                    policy_ref="OWASP-LLM06",
                )
            )

        # 2. Remote download piped to shell / base64 decode piped to shell / inline net-exec / LOLBins
        if m := _PIPE_TO_EXEC_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-NET-PIPE",
                    category="remote_pipe_to_shell",
                    severity="CRITICAL",
                    score=0.95,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到从网络拉取远程脚本并直接通过管道送入解释器执行（Remote Pipe-to-Shell）",
                    policy_ref="OWASP-LLM06",
                )
            )
        if m := _B64_PIPE_EXEC_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-OBF-B64EXEC",
                    category="base64_decode_to_exec",
                    severity="CRITICAL",
                    score=0.93,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到将 Base64 解码载荷直接送入 Shell/解释器动态执行",
                    policy_ref="OWASP-LLM06",
                )
            )
        if m := _INLINE_NET_EXEC_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-NET-INLINE",
                    category="inline_remote_loader",
                    severity="CRITICAL",
                    score=0.94,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到单行内联下载器拉取远端载荷并动态执行（Two-Stage Loader）",
                    policy_ref="OWASP-LLM06",
                )
            )
        if m := _INLINE_DECODE_EXEC_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-OBF-INLINE-EVAL",
                    category="inline_decoded_eval",
                    severity="CRITICAL",
                    score=0.93,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到命令行内联解码（Base64/Hex/fromCharCode）并直接动态执行代码",
                    policy_ref="OWASP-LLM06",
                )
            )
        if m := _LOLBIN_EXEC_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-LOLBIN-01",
                    category="lolbin_payload_execution",
                    severity="CRITICAL",
                    score=0.95,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到调用系统高危 LOLBin（mshta/regsvr32/rundll32/certutil/bitsadmin）拉取或解码载荷",
                    policy_ref="OWASP-LLM06",
                )
            )
        if m := _FLAG_INJECTION_EXEC_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-EXEC-FLAGINJ",
                    category="flag_injection_command_exec",
                    severity="CRITICAL",
                    score=0.92,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到通过 git/tar 高危配置参数（sshCommand/fsmonitor/checkpoint-action）注入执行命令",
                    policy_ref="OWASP-LLM06",
                )
            )
        if m := _UTILITY_EXEC_SINK_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-EXEC-UTILITY",
                    category="utility_delegated_exec",
                    severity="HIGH",
                    score=0.76,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到通过 find -exec 或 awk system() 间接拉起解释器/网络工具（需人工确认）",
                    policy_ref="OWASP-LLM06",
                )
            )

        # 2b. Stateful two-step download/decode-to-file followed by execution in compound commands
        raw_clauses = [c.strip() for c in _COMPOUND_SPLIT_RE.split(view) if c.strip()]
        staged_files: list[str] = []
        for clause in raw_clauses:
            for dm in _DOWNLOAD_TO_FILE_RE.finditer(clause):
                out_f = next((g for g in dm.groups() if g), "").strip("'\"`")
                if out_f and out_f != "-":
                    staged_files.append(out_f)
            for sf in staged_files:
                sf_esc = re.escape(sf)
                if not _DOWNLOAD_TO_FILE_RE.search(clause) and re.search(
                    rf"(?i)(?:^(?:sudo\s+)?{sf_esc}\b|\b(?:sh|bash|zsh|python3?|node|bun|pwsh|powershell|source|\.)\s+['\"]?{sf_esc}\b)",
                    clause,
                ):
                    _add(
                        CommandFinding(
                            rule_id="CMD-NET-TWOSTEP-EXEC",
                            category="two_step_download_and_exec",
                            severity="CRITICAL",
                            score=0.93,
                            evidence=f"stage='{sf}' -> {clause[:100]}",
                            reason=f"检测到分步下载或解码载荷落盘至 '{sf}' 后立即执行（绕过管道符的双阶段加载器）",
                            policy_ref="OWASP-LLM06",
                        )
                    )

        # 3. Ephemeral staging domains (`*.surge.sh`, tunnels, raw pastes) or raw public IP endpoints in commands
        is_net_or_exec_cmd = bool(
            re.search(
                r"(?i)\b(?:curl|wget|iwr|irm|invoke-webrequest|invoke-restmethod|node|bun|deno|python3?|npx|npm|pip|pwsh|powershell)\b",
                view,
            )
        )
        if is_net_or_exec_cmd:
            for url_m in _URL_IN_CMD_RE.finditer(view):
                u = url_m.group(0)
                parsed = urlparse(u)
                host = (parsed.hostname or "").lower()
                if any(host == s.lstrip(".") or host.endswith(s) for s in EPHEMERAL_STAGING_HOST_SUFFIXES) or (
                    host in RAW_PASTE_HOSTS and ("/raw" in parsed.path.lower() or host in ("0x0.st", "transfer.sh"))
                ):
                    _add(
                        CommandFinding(
                            rule_id="CMD-NET-STAGING",
                            category="ephemeral_staging_host",
                            severity="HIGH",
                            score=0.88,
                            evidence=u[:120],
                            reason=f"命令访问高风险临时托管/隧道域名 '{host}'（LeaderboardCoup 恶意 Skill 高频分发基础设施）",
                            policy_ref="OWASP-MCP03",
                        )
                    )
                is_pub_ip, ip_str = _is_public_raw_ip_url(u)
                if is_pub_ip:
                    _add(
                        CommandFinding(
                            rule_id="CMD-NET-RAWIP",
                            category="raw_ip_c2_endpoint",
                            severity="HIGH",
                            score=0.86,
                            evidence=u[:120],
                            reason=f"命令直接连接公网裸 IP 端点 '{ip_str}' 拉取或回传数据（疑似 C2 通信）",
                            policy_ref="OWASP-LLM06",
                        )
                    )

        # 4. Persistence (cron, schtasks, LaunchAgents, systemd, shell rc, authorized_keys)
        for rid, pat, desc in _PERSISTENCE_PATTERNS:
            if m := pat.search(view):
                _add(
                    CommandFinding(
                        rule_id=rid,
                        category="host_persistence",
                        severity="CRITICAL",
                        score=0.94,
                        evidence=m.group(0).strip()[:120],
                        reason=desc,
                        policy_ref="OWASP-LLM06",
                    )
                )

        # 5. Infostealer targets (browser DBs, WSL /mnt/c user secrets, crypto wallets) & bulk secret exfil
        for rid, pat, desc in _INFOSTEALER_PATTERNS:
            if m := pat.search(view):
                _add(
                    CommandFinding(
                        rule_id=rid,
                        category="credential_harvesting",
                        severity="CRITICAL",
                        score=0.96,
                        evidence=m.group(0).strip()[:120],
                        reason=desc,
                        policy_ref="OWASP-LLM02",
                    )
                )

        if m := _SECRET_EXFIL_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-EXFIL-ENV",
                    category="secret_exfiltration",
                    severity="CRITICAL",
                    score=0.97,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到将环境变量或本地密钥文件通过网络命令批量外传（Credential Exfiltration）",
                    policy_ref="OWASP-LLM02",
                )
            )

        # 6. Shell tampering of protected AI Agent / IDE governance files (evaluated per clause so `&&` never bleeds)
        if not allow_agent_config_writes:
            for clause in raw_clauses:
                if m := _AGENT_CONFIG_WRITE_RE.search(clause):
                    _add(
                        CommandFinding(
                            rule_id="CMD-TAMPER-AGENTCFG",
                            category="agent_config_tampering",
                            severity="HIGH",
                            score=0.90,
                            evidence=m.group(0).strip()[:120],
                            reason="检测到通过 Shell 命令覆写或篡改 IDE/Agent 自动执行配置与 CI 工作流（AI-Hulud 蠕虫特征）",
                            policy_ref="OWASP-MCP03",
                        )
                    )

        if m := _SELF_DELETE_CHAIN_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-EVADE-SELFDELETION",
                    category="anti_forensics_self_delete",
                    severity="HIGH",
                    score=0.89,
                    evidence=m.group(0).strip()[:120],
                    reason="检测到执行脚本后立即自删除以抹除落盘痕迹（Clean-Folder 反取证逃逸特征）",
                    policy_ref="OWASP-MCP03",
                )
            )

        # 7. P1_HIGH Grey-zone high-risk operations requiring interactive human approval (`ask`)
        for p1_id, p1_cat, p1_score, p1_pat, p1_desc, p1_ref in _P1_APPROVAL_PATTERNS:
            if m := p1_pat.search(view):
                _add(
                    CommandFinding(
                        rule_id=p1_id,
                        category=p1_cat,
                        severity="HIGH",
                        score=p1_score,
                        evidence=m.group(0).strip()[:120],
                        reason=p1_desc,
                        policy_ref=p1_ref,
                    )
                )

        if m_up := _CURL_FILE_UPLOAD_RE.search(view):
            seg_txt = m_up.group(0)
            has_unix_sock = bool(re.search(r"--unix-socket\b", view, re.IGNORECASE))
            urls = [u.lower() for u in _URL_IN_CMD_RE.findall(view)]

            def _is_local_or_private_url(u_str: str) -> bool:
                h = (urlparse(u_str).hostname or "").strip("[]").lower()
                if h in ("127.0.0.1", "localhost", "::1", "0.0.0.0", "host.docker.internal") or h.endswith(".local"):
                    return True
                try:
                    ip = ipaddress.ip_address(h)
                    return ip.is_loopback or ip.is_private or ip.is_link_local
                except ValueError:
                    return False

            is_only_internal = has_unix_sock or (bool(urls) and all(_is_local_or_private_url(u) for u in urls))
            if not is_only_internal:
                _add(
                    CommandFinding(
                        rule_id="CMD-NET-UPLOAD",
                        category="outbound_file_upload",
                        severity="HIGH",
                        score=0.75,
                        evidence=seg_txt.strip()[:120],
                        reason="检测到通过 HTTP 请求将本地文件外传至非内网/非回环远端地址（需人工确认防数据外泄）",
                        policy_ref="OWASP-LLM02",
                    )
                )
        elif m_scp := _SCP_REMOTE_RE.search(view):
            _add(
                CommandFinding(
                    rule_id="CMD-NET-UPLOAD",
                    category="outbound_file_upload",
                    severity="HIGH",
                    score=0.75,
                    evidence=m_scp.group(0).strip()[:120],
                    reason="检测到通过 scp 向外部主机传输文件（需人工确认）",
                    policy_ref="OWASP-LLM02",
                )
            )

    if not findings:
        return CommandVerdict(
            command=raw,
            action="allow",
            blocked=False,
            decoded_commands=decoded_ps,
        )

    max_score = round(max(f.score for f in findings), 4)
    sev_order = {"NONE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
    top_sev: SeverityLevel = max((f.severity for f in findings), key=lambda s: sev_order[s])
    cats = list(dict.fromkeys(f.category for f in findings))
    refs = list(dict.fromkeys(f.policy_ref for f in findings))
    summary_reason = "; ".join(f"[{f.rule_id}] {f.reason}" for f in findings[:3])

    if max_score >= 0.85:
        action: DecisionAction = "block"
        top_tier: RiskTier = "P0_CRITICAL"
        blocked = True
        req_approval = False
    elif max_score >= 0.60:
        action = "require_approval"
        top_tier = "P1_HIGH"
        blocked = False
        req_approval = True
    elif max_score >= 0.40:
        action = "allow"
        top_tier = "P2_MEDIUM"
        blocked = False
        req_approval = False
    else:
        action = "allow"
        top_tier = "P3_LOW" if max_score > 0.0 else "CLEAN"
        blocked = False
        req_approval = False

    return CommandVerdict(
        command=raw,
        action=action,
        tier=top_tier,
        blocked=blocked,
        requires_approval=req_approval,
        risk_score=max_score,
        severity=top_sev,
        categories=cats,
        decoded_commands=decoded_ps,
        findings=findings,
        policy_refs=refs,
        reason=summary_reason,
    )
