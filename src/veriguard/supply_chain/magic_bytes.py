"""Zero-Dependency Binary Magic-Byte vs. File Extension Masquerade Verifier.

Catches GhostAction x PolinRider & polyglot supply-chain techniques where obfuscated JavaScript,
Python, Shell, or native PE/ELF/Mach-O executables are disguised as benign static assets
(such as `public/fonts/fa-solid-400.woff2`, `.png`, `.ttf`, `.ico`, or `.pdf`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

GIT_LFS_PREFIX = b"version https://git-lfs.github.com/spec/v1"

# Native executable headers that should never masquerade under static asset/script extensions
NATIVE_BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"MZ", "Windows PE/COFF Executable (MZ)"),
    (b"\x7fELF", "Linux ELF Executable"),
    (b"\xfe\xed\xfa\xce", "macOS Mach-O 32-bit"),
    (b"\xce\xfa\xed\xfe", "macOS Mach-O 32-bit LE"),
    (b"\xfe\xed\xfa\xcf", "macOS Mach-O 64-bit"),
    (b"\xcf\xfa\xed\xfe", "macOS Mach-O 64-bit LE"),
    (b"\xca\xfe\xba\xbe", "macOS Universal Mach-O / Java Class"),
)

# Expected magic prefixes for common binary asset extensions
EXPECTED_MAGIC_PREFIXES: dict[str, tuple[bytes, ...]] = {
    ".woff2": (b"wOF2",),
    ".woff": (b"wOFF",),
    ".ttf": (b"\x00\x01\x00\x00", b"true", b"typ1"),
    ".otf": (b"OTTO",),
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".ico": (b"\x00\x00\x01\x00", b"\x00\x00\x02\x00", b"\x89PNG\r\n\x1a\n"),
    ".bmp": (b"BM",),
    ".wasm": (b"\x00asm",),
    ".gz": (b"\x1f\x8b",),
    ".zip": (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"),
    ".whl": (b"PK\x03\x04",),
    ".jar": (b"PK\x03\x04",),
    ".sqlite": (b"SQLite format 3\x00",),
    ".sqlite3": (b"SQLite format 3\x00",),
}

SCRIPT_KEYWORDS: tuple[bytes, ...] = (
    b"function",
    b"require(",
    b"import ",
    b"export ",
    b"const ",
    b"var ",
    b"let ",
    b"eval(",
    b"Buffer.from",
    b"child_process",
    b"process.env",
    b"subprocess",
    b"os.system",
    b"#!/",
    b"powershell",
    b"Invoke-",
    b"FromBase64String",
)


@dataclass(frozen=True)
class AssetCheckResult:
    path: str
    extension: str
    valid: bool
    is_masqueraded_payload: bool = False
    detected_type: str = "valid"
    severity: str = "NONE"  # CRITICAL | HIGH | MEDIUM | NONE
    score: float = 0.0
    reason: str = ""
    text_preview: str = ""


def _detect_actual_payload_nature(sample: bytes) -> tuple[str, bool, str]:
    """Classify unexpected bytes inside a binary-extension file."""
    for sig, label in NATIVE_BINARY_SIGNATURES:
        if sample.startswith(sig):
            return label, True, ""

    if sample.startswith(b"#!"):
        preview = sample[:160].decode("utf-8", errors="replace").strip()
        return "Executable Shebang Script", True, preview

    # Check if the "binary asset" is actually printable UTF-8 / ASCII text or script code!
    if b"\x00" not in sample[:512]:
        try:
            decoded = sample.decode("utf-8")
        except UnicodeDecodeError:
            decoded = sample.decode("latin-1", errors="ignore")
        if decoded:
            printable_ratio = sum(1 for c in decoded if c.isprintable() or c in "\r\n\t") / len(decoded)
            has_script_kw = any(kw.lower() in sample.lower() for kw in SCRIPT_KEYWORDS)
            if printable_ratio >= 0.88 or has_script_kw:
                kind = "Disguised Script/Code Text" if has_script_kw else "Plaintext Disguised as Binary Asset"
                return kind, True, decoded[:400].strip()

    return f"Mismatched Binary Header (0x{sample[:8].hex()})", False, ""


def verify_asset_magic_bytes(file_path: Path | str) -> AssetCheckResult:
    """Verify that a binary-extension asset file starts with genuine format magic bytes."""
    p = Path(file_path)
    ext = p.suffix.lower()

    if ext not in EXPECTED_MAGIC_PREFIXES and ext not in (".webp", ".pdf"):
        return AssetCheckResult(path=str(p), extension=ext, valid=True)

    try:
        size = p.stat().st_size
        if size == 0:
            return AssetCheckResult(path=str(p), extension=ext, valid=True, detected_type="empty_file")
        with p.open("rb") as fh:
            sample = fh.read(2048)
    except OSError as exc:
        return AssetCheckResult(path=str(p), extension=ext, valid=True, detected_type=f"unreadable:{exc}")

    # Exempt legitimate Git LFS pointer text stubs
    if sample.startswith(GIT_LFS_PREFIX):
        return AssetCheckResult(path=str(p), extension=ext, valid=True, detected_type="git_lfs_pointer")

    is_valid = False
    if ext == ".webp":
        is_valid = len(sample) >= 12 and sample[:4] == b"RIFF" and sample[8:12] == b"WEBP"
    elif ext == ".pdf":
        is_valid = b"%PDF-" in sample[:32]
    else:
        prefixes = EXPECTED_MAGIC_PREFIXES[ext]
        is_valid = sample.startswith(prefixes)

    if is_valid:
        return AssetCheckResult(path=str(p), extension=ext, valid=True)

    actual_type, is_payload, preview = _detect_actual_payload_nature(sample)
    if is_payload:
        return AssetCheckResult(
            path=str(p),
            extension=ext,
            valid=False,
            is_masqueraded_payload=True,
            detected_type=actual_type,
            severity="CRITICAL",
            score=0.98,
            reason=(
                f"文件 '{p.name}' 声明扩展名为静态资源 '{ext}'，但文件头校验失败，"
                f"实测内容为 [{actual_type}]（典型 PolinRider/GhostAction 伪装字体/静态资源投毒）"
            ),
            text_preview=preview,
        )

    return AssetCheckResult(
        path=str(p),
        extension=ext,
        valid=False,
        is_masqueraded_payload=False,
        detected_type=actual_type,
        severity="MEDIUM",
        score=0.55,
        reason=f"文件 '{p.name}' 的文件头与扩展名 '{ext}' 标准 Magic Bytes 不匹配 ({actual_type})",
    )
