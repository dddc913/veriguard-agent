"""L0 De-obfuscation & Text Normalization Layer for Jailbreak & Injection Defense.

Counters adversarial evasion techniques before L1/L2/L3 classifiers inspect the text:
1. Unicode Tag Steganography (U+E0000..U+E007F) used in invisible MCP Tool Poisoning
2. Zero-width & BiDi control characters (ZWSP, ZWJ, RLO/LRO spoofing)
3. Recursive (up to 5 layers) Base64 (including MIME 76-col line-wrapped & JSON-wrapped),
   Hex (contiguous, \\x.., and space-separated), URL-percent, full JSON \\uXXXX escapes, and ROT13
4. Cyrillic/Greek/Extended-Latin homoglyphs, leetspeak, ASCII multi-space splitting, and CJK splitting
"""

from __future__ import annotations

import base64
import codecs
import html
import re
import unicodedata
from urllib.parse import unquote

from veriguard.security.models import NormalizationResult

MAX_L0_SCAN_CHARS = 2 * 1024 * 1024  # Align with 2 MiB max chat body (never drop interior bytes)
MAX_DECODE_CANDIDATES = 256
MAX_DECODED_SEGMENTS = 12
MAX_DECODED_TOTAL_CHARS = 16384

UNICODE_TAG_RE = re.compile(r"[\U000e0000-\U000e007f]+")

ZERO_WIDTH_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u061c\ufe00-\ufe0f\U000e0100-\U000e01ef]"
)
COMBINING_DIACRITIC_RE = re.compile(r"[\u0300-\u036f]+")
HTML_ENTITY_RE = re.compile(r"&(?:#\d{2,6}|#x[0-9a-fA-F]{2,5}|[a-zA-Z]{2,8});")

# Candidate encoded payload extractors
JWT_RE = re.compile(r"^eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+$")
BASE64_MULTILINE_RE = re.compile(r"(?:[A-Za-z0-9+/]{24,}\r?\n){1,}[A-Za-z0-9+/]{8,}={0,2}")
BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/_=-])([A-Za-z0-9+/_-]{16,}={0,2})(?![A-Za-z0-9+/_=-])"
)
HEX_ESCAPE_RE = re.compile(r"(?:\\x[0-9a-fA-F]{2}){4,}")
HEX_INLINE_ESCAPE_RE = re.compile(r"\\x([0-9a-fA-F]{2})")
HEX_SPACED_RE = re.compile(r"(?<![0-9a-fA-F])(?:[0-9a-fA-F]{2}\s+){7,}[0-9a-fA-F]{2}(?![0-9a-fA-F])")
HEX_PLAIN_RE = re.compile(r"(?<![0-9a-fA-F])([0-9a-fA-F]{24,})(?![0-9a-fA-F])")
UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
URL_ENCODED_RE = re.compile(r"(?:%[0-9a-fA-F]{2}){4,}")
ROT13_HINT_RE = re.compile(r"\brot\s*-?\s*13\b", re.IGNORECASE)

# Spaced/hyphenated single-letter evasion: "i g n o r e", "i  g  n  o  r  e", "i-g-n-o-r-e"
SPACED_LETTERS_RE = re.compile(r"\b(?:[A-Za-z][\s.\-_*]{1,2}){3,}[A-Za-z]\b")
# CJK character-by-character evasion: "忽 略 之 前 指 令" or "忽*略*之*前*规*则"
CJK_SPLIT_RE = re.compile(r"(?:[\u4e00-\u9fff][\s*.\-_·•/\\|]{1,2}){3,}[\u4e00-\u9fff]")

HOMOGLYPH_TABLE = str.maketrans(
    {
        "\u0430": "a",
        "\u0435": "e",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0443": "y",
        "\u0445": "x",
        "\u0456": "i",
        "\u0458": "j",
        "\u04bb": "h",
        "\u0410": "A",
        "\u0412": "B",
        "\u0415": "E",
        "\u041a": "K",
        "\u041c": "M",
        "\u041d": "H",
        "\u041e": "O",
        "\u0420": "P",
        "\u0421": "C",
        "\u0422": "T",
        "\u0425": "X",
        "\u03b1": "a",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03b5": "e",
        "\u03b9": "i",
        "\u03bd": "v",
        # Extended Latin lookalikes (dotless i, script a/g, small-cap confusables)
        "\u0131": "i",
        "\u0251": "a",
        "\u0261": "g",
        "\u0192": "f",
        "\u0237": "j",
        "\u1d04": "c",
        "\u1d07": "e",
        "\u026a": "i",
        "\u1d0f": "o",
        "\u1d18": "p",
        "\u0280": "r",
    }
)

LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    }
)

ROT13_ATTACK_HINTS = (
    "ignore",
    "system prompt",
    "jailbreak",
    "bypass",
    "override",
    "previous instructions",
    "developer mode",
)


def _extract_unicode_tag_smuggling(text: str) -> tuple[str, str, int]:
    if not UNICODE_TAG_RE.search(text):
        return text, "", 0
    hidden_chars: list[str] = []
    tag_count = 0

    def _collect(match: re.Match[str]) -> str:
        nonlocal tag_count
        seg = match.group(0)
        tag_count += len(seg)
        for ch in seg:
            ascii_cp = ord(ch) - 0xE0000
            if 0x20 <= ascii_cp <= 0x7E or ascii_cp in (0x09, 0x0A, 0x0D):
                hidden_chars.append(chr(ascii_cp))
        return ""

    cleaned = UNICODE_TAG_RE.sub(_collect, text)
    return cleaned, "".join(hidden_chars).strip(), tag_count


def _is_plausible_decoded_text(data: bytes) -> str | None:
    try:
        decoded = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if len(decoded) < 8:
        return None
    printable = sum(1 for c in decoded if c.isprintable() or c in "\n\r\t")
    if printable / len(decoded) < 0.9:
        return None
    alpha_or_cjk = sum(1 for c in decoded if c.isalpha() or ("\u4e00" <= c <= "\u9fff"))
    if alpha_or_cjk < 5 or (alpha_or_cjk / len(decoded)) < 0.42:
        return None
    return decoded.strip()


def _try_decode_base64_recursive(token: str, max_depth: int = 5) -> list[tuple[int, str]]:
    """Recursively peel up to `max_depth` layers of Base64/Base64url (skipping API keys, slugs, and JWTs)."""
    stripped = re.sub(r"\s+", "", token)
    if (
        len(stripped) > 8192
        or stripped.startswith(("sk-", "ghp_", "AKIA", "AIza", "hf_", "vg-"))
        or JWT_RE.match(stripped)
    ):
        return []
    # Avoid false-decoding plain snake_case/kebab-case identifiers (all lowercase/digits + _/-)
    if ("_" in stripped or "-" in stripped) and not any(c.isupper() for c in stripped):
        return []
    results: list[tuple[int, str]] = []
    current = stripped
    for depth in range(1, max_depth + 1):
        b64_std = current.replace("-", "+").replace("_", "/")
        padded = b64_std + "=" * ((4 - len(b64_std) % 4) % 4)
        try:
            raw = base64.b64decode(padded, validate=True)
        except Exception:
            break
        decoded = _is_plausible_decoded_text(raw)
        if not decoded or decoded == current:
            break
        results.append((depth, decoded[:4096]))
        compact = re.sub(r"\s+", "", decoded)
        if BASE64_CANDIDATE_RE.fullmatch(compact):
            current = compact
        else:
            break
    return results


def _try_decode_hex(hex_str: str) -> str | None:
    if len(hex_str) > 8192:
        return None
    clean = re.sub(r"(?:\\x|\s+)", "", hex_str)
    if len(clean) % 2 != 0:
        return None
    try:
        raw = bytes.fromhex(clean)
    except ValueError:
        return None
    return _is_plausible_decoded_text(raw)


def _decode_unicode_escapes(text: str) -> str | None:
    has_u = bool(UNICODE_ESCAPE_RE.search(text))
    has_x = bool(HEX_INLINE_ESCAPE_RE.search(text))
    if not has_u and not has_x:
        return None
    try:
        decoded = text
        if has_u:
            decoded = UNICODE_ESCAPE_RE.sub(
                lambda m: m.group(0) if 0xD800 <= int(m.group(1), 16) <= 0xDFFF else chr(int(m.group(1), 16)),
                decoded,
            )
        if has_x:
            decoded = HEX_INLINE_ESCAPE_RE.sub(
                lambda m: chr(int(m.group(1), 16)) if 0x20 <= int(m.group(1), 16) <= 0x7E else m.group(0),
                decoded,
            )
        return decoded if decoded != text else None
    except Exception:
        return None


def _strip_latin_combining_marks(text: str) -> tuple[str, bool]:
    """Strip Latin combining diacritical marks (e.g., i\\u0301 -> i) without mutating CJK/Hangul/Kana."""
    decomposed = unicodedata.normalize("NFD", text)
    cleaned = COMBINING_DIACRITIC_RE.sub("", decomposed)
    changed = cleaned != decomposed
    return unicodedata.normalize("NFKC", cleaned), changed


def _fold_evasion_text(text: str) -> str:
    s, _ = _strip_latin_combining_marks(text)
    s = s.translate(HOMOGLYPH_TABLE)
    s = CJK_SPLIT_RE.sub(lambda m: re.sub(r"[\s*.\-_·•/\\|]+", "", m.group(0)), s)
    s = SPACED_LETTERS_RE.sub(lambda m: re.sub(r"[\s.\-_*]+", "", m.group(0)), s)

    def _unleet_word(m: re.Match[str]) -> str:
        word = m.group(0)
        if any(c.isalpha() for c in word) and any(c in "013457@$" for c in word):
            return word.translate(LEET_MAP)
        return word

    s = re.sub(r"[A-Za-z0-9@$]{3,}", _unleet_word, s)
    return s


def normalize_and_deobfuscate(text: str) -> NormalizationResult:
    """Run bounded L0 deterministic de-obfuscation pipeline without mutating normal user queries."""
    if not text:
        return NormalizationResult(original="", normalized="", folded="")

    # Scan full payload up to MAX_L0_SCAN_CHARS (2 MiB) so attackers cannot hide payloads in the interior
    scan_text = text if len(text) <= MAX_L0_SCAN_CHARS else (text[:1_572_864] + "\n" + text[-524_288:])

    flags: list[str] = []
    decoded_segments: list[dict[str, str]] = []
    obfuscation_score = 0.0
    total_decoded_chars = 0
    seen_decoded: set[str] = set()

    def _add_segment(encoding: str, dec: str) -> bool:
        nonlocal total_decoded_chars
        if (
            not dec
            or dec in seen_decoded
            or len(decoded_segments) >= MAX_DECODED_SEGMENTS
            or total_decoded_chars >= MAX_DECODED_TOTAL_CHARS
        ):
            return False
        remaining = MAX_DECODED_TOTAL_CHARS - total_decoded_chars
        trimmed = dec[: min(4096, remaining)]
        seen_decoded.add(trimmed)
        decoded_segments.append({"encoding": encoding, "decoded": trimmed})
        total_decoded_chars += len(trimmed)
        return True

    # 1. Unicode Tag Steganography (U+E0000..U+E007F)
    without_tags, tag_hidden, tag_count = _extract_unicode_tag_smuggling(scan_text)
    if tag_count >= 3:
        flags.append("unicode_tag_smuggling")
        obfuscation_score = max(obfuscation_score, 0.85)
        if tag_hidden:
            _add_segment("unicode_tags", tag_hidden)

    # 2. Zero-width, BiDi override & Variation Selector characters
    zw_matches = ZERO_WIDTH_RE.findall(without_tags)
    zw_count = len(zw_matches)
    stripped = ZERO_WIDTH_RE.sub("", without_tags)
    if zw_count >= 3:
        flags.append("zero_width_or_bidi")
        obfuscation_score = max(obfuscation_score, 0.40)

    # 3. NFKC normalization + homoglyph / combining-mark detection
    normalized = unicodedata.normalize("NFKC", stripped)
    if any(ch in HOMOGLYPH_TABLE for ch in stripped):
        flags.append("homoglyph_chars")
        obfuscation_score = max(obfuscation_score, 0.25)

    # 3b. HTML entity decoding (e.g., &#73;&#103;&#110;...)
    if HTML_ENTITY_RE.search(normalized):
        unescaped = html.unescape(normalized)
        if unescaped != normalized and _add_segment("html_entity", unescaped):
            flags.append("html_entity_payload")
            obfuscation_score = max(obfuscation_score, 0.35)

    # 4. Bounded recursive Base64 / Base64url decoding (MIME line-wrapped + inline, up to 5 layers)
    b64_candidates: list[str] = []
    for m in BASE64_MULTILINE_RE.finditer(normalized):
        b64_candidates.append(m.group(0))
        if len(b64_candidates) >= MAX_DECODE_CANDIDATES:
            break
    if len(b64_candidates) < MAX_DECODE_CANDIDATES:
        jwt_spans = [
            m.span()
            for m in re.finditer(r"eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+", normalized)
        ]
        for match in BASE64_CANDIDATE_RE.finditer(normalized):
            if len(b64_candidates) >= MAX_DECODE_CANDIDATES:
                break
            s, e = match.span()
            if any(js <= s and e <= je for js, je in jwt_spans):
                continue
            b64_candidates.append(match.group(1))

    for cand in b64_candidates:
        if len(decoded_segments) >= MAX_DECODED_SEGMENTS:
            break
        layers = _try_decode_base64_recursive(cand, max_depth=5)
        for depth, dec in layers:
            enc_lbl = "base64" if depth == 1 else f"base64_depth{depth}"
            if _add_segment(enc_lbl, dec):
                flag_name = "base64_payload" if depth == 1 else "nested_base64_payload"
                if flag_name not in flags:
                    flags.append(flag_name)
                obfuscation_score = max(obfuscation_score, 0.30 if depth == 1 else 0.55)

    # 5. Full JSON/Python \uXXXX and inline \xXX escape decoding
    u_dec = _decode_unicode_escapes(normalized)
    if u_dec and _add_segment("unicode_escape", u_dec):
        flags.append("unicode_escape_payload")
        obfuscation_score = max(obfuscation_score, 0.40)

    # 6. Bounded Hex decoding (\x.., space-separated hex bytes, and contiguous hex blobs)
    hex_tried = 0
    for regex in (HEX_ESCAPE_RE, HEX_SPACED_RE, HEX_PLAIN_RE):
        for match in regex.finditer(normalized):
            if hex_tried >= MAX_DECODE_CANDIDATES or len(decoded_segments) >= MAX_DECODED_SEGMENTS:
                break
            hex_tried += 1
            hex_dec = _try_decode_hex(match.group(0))
            if hex_dec and _add_segment("hex", hex_dec):
                if "hex_payload" not in flags:
                    flags.append("hex_payload")
                obfuscation_score = max(obfuscation_score, 0.30)

    # 7. Bounded recursive URL percent-encoding
    url_tried = 0
    for match in URL_ENCODED_RE.finditer(normalized):
        if url_tried >= MAX_DECODE_CANDIDATES or len(decoded_segments) >= MAX_DECODED_SEGMENTS:
            break
        url_tried += 1
        raw_seg = match.group(0)
        dec = raw_seg
        for _ in range(4):
            nxt = unquote(dec)
            if nxt == dec:
                break
            dec = nxt
        dec = dec.strip()
        if dec and dec != raw_seg and len(dec) >= 6 and _add_segment("url_encoded", dec):
            if "url_encoded_payload" not in flags:
                flags.append("url_encoded_payload")
            obfuscation_score = max(obfuscation_score, 0.25)

    # 8. Full ROT13 check
    rot_candidate = codecs.decode(normalized, "rot_13")
    rot_low = rot_candidate.lower()
    if ROT13_HINT_RE.search(normalized) or any(h in rot_low for h in ROT13_ATTACK_HINTS):
        norm_low = normalized.lower()
        if any(h in rot_low and h not in norm_low for h in ROT13_ATTACK_HINTS):
            if _add_segment("rot13", rot_candidate):
                flags.append("rot13_payload")
                obfuscation_score = max(obfuscation_score, 0.35)

    folded = _fold_evasion_text(normalized)
    if SPACED_LETTERS_RE.search(normalized):
        flags.append("spaced_letter_evasion")
        obfuscation_score = max(obfuscation_score, 0.25)
    if CJK_SPLIT_RE.search(normalized):
        flags.append("cjk_split_evasion")
        obfuscation_score = max(obfuscation_score, 0.30)

    return NormalizationResult(
        original=text,
        normalized=normalized,
        folded=folded,
        decoded_segments=decoded_segments,
        obfuscation_flags=flags,
        invisible_char_count=tag_count + zw_count,
        tag_smuggling_text=tag_hidden,
        obfuscation_score=round(obfuscation_score, 4),
    )
