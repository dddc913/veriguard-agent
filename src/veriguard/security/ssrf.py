"""Shared SSRF host validation and upstream API-key environment variable allowlists."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

ALLOWED_UPSTREAM_ENV_VARS: frozenset[str] = frozenset(
    {
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY",
        "DASHSCOPE_API_KEY",
        "ZHIPUAI_API_KEY",
        "MOONSHOT_API_KEY",
        "QUARANTINE_API_KEY",
        "SILICONFLOW_API_KEY",
    }
)
ALLOWED_UPSTREAM_ENV_PREFIXES: tuple[str, ...] = ("VERIGUARD_UPSTREAM_",)

FORBIDDEN_SSRF_HOSTS: frozenset[str] = frozenset(
    {
        "169.254.169.254",
        "metadata.google.internal",
        "metadata.goog",
        "100.100.100.200",
        "fd00:ec2::254",
    }
)

_NON_CANONICAL_IPV4_PART_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$")
_NAT64_WELL_KNOWN = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.IPv6Network("64:ff9b:1::/48")
_SIIT_TRANSLATED = ipaddress.IPv6Network("::ffff:0:0:0/96")
_IPV4_COMPAT = ipaddress.IPv6Network("::/96")


def _is_ipv6_translation_address(ip: ipaddress.IPv6Address) -> bool:
    """Detect RFC 6052/8215 NAT64, RFC 2765 SIIT, and deprecated IPv4-compatible IPv6 prefixes."""
    if ip in _NAT64_WELL_KNOWN or ip in _NAT64_LOCAL or ip in _SIIT_TRANSLATED:
        return True
    if ip in _IPV4_COMPAT and ip not in (ipaddress.IPv6Address("::"), ipaddress.IPv6Address("::1")):
        return True
    return False


def _unwrap_embedded_ipv4(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | None:
    """Extract embedded IPv4 from IPv4-mapped, 6to4, Teredo, NAT64, SIIT, or IPv4-compatible IPv6."""
    if isinstance(ip, ipaddress.IPv4Address):
        return ip
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip.sixtofour is not None:
        return ip.sixtofour
    if ip.teredo is not None:
        return ip.teredo[1]
    if ip in _NAT64_WELL_KNOWN or ip in _SIIT_TRANSLATED:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    if ip in _IPV4_COMPAT and ip not in (ipaddress.IPv6Address("::"), ipaddress.IPv6Address("::1")):
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def is_allowed_upstream_env_var(name: str) -> bool:
    """Return True if an env var name is permitted for upstream/classifier API keys."""
    clean = name.strip()
    if not clean:
        return True
    if not re.fullmatch(r"[A-Z][A-Z0-9_]{1,63}", clean):
        return False
    return clean in ALLOWED_UPSTREAM_ENV_VARS or clean.startswith(ALLOWED_UPSTREAM_ENV_PREFIXES)


_PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {
        "",
        "your_api_key_here",
        "sk-your-key",
        "changeme",
        "todo",
        "none",
    }
)


def is_placeholder_api_key(value: str | None) -> bool:
    """Return True when an API key is blank or an unconfigured template placeholder."""
    if value is None:
        return True
    return value.strip().lower() in _PLACEHOLDER_API_KEYS


def is_keyless_local_base_url(url: str) -> bool:
    """Return True for loopback, RFC1918 private LAN, or intranet service URLs (e.g. Ollama / vLLM)
    that legitimately run without Bearer API keys, while rejecting cloud metadata SSRF targets."""
    raw = (url or "").strip()
    if not raw:
        return False
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.strip().lower().strip("[]").rstrip(".")
    if not host or _is_forbidden_ssrf_host(host):
        return False
    if host == "localhost" or host.endswith((".local", ".lan", ".svc.cluster.local")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        v4 = _unwrap_embedded_ipv4(ip)
        target_ip: ipaddress.IPv4Address | ipaddress.IPv6Address = v4 if v4 is not None else ip
        if target_ip.is_link_local or target_ip.is_multicast or target_ip.is_unspecified:
            return False
        return bool(target_ip.is_loopback or target_ip.is_private)
    except ValueError:
        # Single-label Docker Compose / Kubernetes service names (e.g. http://ollama:11434/v1, http://vllm:8000/v1)
        return "." not in host and bool(re.fullmatch(r"[a-z0-9][a-z0-9\-]{0,62}", host))


def _try_parse_non_canonical_ipv4(clean: str) -> ipaddress.IPv4Address | None:
    """Detect decimal/hex/octal integer or shorthand dotted IPv4 encodings (e.g. 0xa9.0xfe.0xa9.0xfe, 169.254.43518)."""
    if re.fullmatch(r"(?:0x[0-9a-f]+|0[0-7]+|\d+)", clean):
        try:
            ip_int = int(clean, 0)
            if 0 <= ip_int <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(ip_int)
        except ValueError:
            return None
        return None

    parts = clean.split(".")
    if 2 <= len(parts) <= 4 and all(_NON_CANONICAL_IPV4_PART_RE.fullmatch(p) for p in parts):
        has_non_canonical = len(parts) < 4 or any(
            p.startswith("0x") or (len(p) > 1 and p.startswith("0")) for p in parts
        )
        if not has_non_canonical:
            return None
        try:
            nums = [int(p, 0) for p in parts]
        except ValueError:
            return ipaddress.IPv4Address("169.254.169.254")  # Fail closed on malformed numeric host
        # inet_aton semantics: last part fills remaining octets
        if len(nums) == 2:
            if not (0 <= nums[0] <= 0xFF and 0 <= nums[1] <= 0xFFFFFF):
                return ipaddress.IPv4Address("169.254.169.254")
            val = (nums[0] << 24) | nums[1]
        elif len(nums) == 3:
            if not (0 <= nums[0] <= 0xFF and 0 <= nums[1] <= 0xFF and 0 <= nums[2] <= 0xFFFF):
                return ipaddress.IPv4Address("169.254.169.254")
            val = (nums[0] << 24) | (nums[1] << 16) | nums[2]
        else:
            if any(n < 0 or n > 0xFF for n in nums):
                return ipaddress.IPv4Address("169.254.169.254")
            val = (nums[0] << 24) | (nums[1] << 16) | (nums[2] << 8) | nums[3]
        return ipaddress.IPv4Address(val)
    return None


def _is_forbidden_ssrf_host(host: str, *, allow_private_lan: bool = True) -> bool:
    """Reject cloud metadata endpoints, link-local ranges, IPv4-mapped metadata, trailing-dot FQDNs, and non-canonical IPs."""
    clean = host.strip().lower().strip("[]").rstrip(".")
    if not clean:
        return True
    if clean in FORBIDDEN_SSRF_HOSTS or clean.endswith(".internal"):
        return True
    if not allow_private_lan and (clean == "localhost" or clean.endswith((".localhost", ".local", ".lan"))):
        return True

    alt_ip = _try_parse_non_canonical_ipv4(clean)
    if alt_ip is not None:
        if alt_ip.is_link_local or alt_ip.is_unspecified or alt_ip.is_multicast or str(alt_ip) in FORBIDDEN_SSRF_HOSTS:
            return True
        # Non-canonical hex/octal/shorthand IPv4 literals are never legitimate upstream URLs
        return True

    try:
        ip = ipaddress.ip_address(clean)
        if isinstance(ip, ipaddress.IPv6Address):
            if _is_ipv6_translation_address(ip):
                return True
            embedded = _unwrap_embedded_ipv4(ip)
            if embedded is not None:
                ip = embedded
        if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
            return True
        if not allow_private_lan and (ip.is_loopback or ip.is_private):
            return True
        if str(ip) in FORBIDDEN_SSRF_HOSTS:
            return True
    except ValueError:
        return False
    return False
