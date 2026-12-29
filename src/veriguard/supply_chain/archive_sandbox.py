"""Zero-Trust Archive Unpacker for Pre-Install Skill & Repository Scanning.

Allows `veriguard scan-skill` and `veriguard scan-repo` to audit `.zip`, `.whl`, `.tar.gz`,
`.tgz`, `.tar.bz2`, `.tar.xz`, and `.tar` bundles *before* a developer extracts or opens them,
while defending the scanner itself against archive exploits:
1. Zip-Slip / Tar-Slip path traversal (`../`, leading `/`, Windows drive letters)
2. Symlink / hardlink / device-node smuggling (blocks symlinking `SKILL.md` -> `~/.ssh/id_rsa`)
3. File-count bomb limit (`max_members=2000`)
4. Streaming decompression-bomb byte limit (`max_total_bytes=64 MiB`, independent of header claims)
"""

from __future__ import annotations

import shutil
import stat
import tarfile
import tempfile
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ARCHIVE_SUFFIXES: tuple[str, ...] = (
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tgz",
    ".tar",
    ".zip",
    ".whl",
)

DEFAULT_MAX_MEMBERS = 2000
DEFAULT_MAX_TOTAL_BYTES = 64 * 1024 * 1024  # 64 MiB
CHUNK_SIZE = 65536


class ArchiveSecurityError(ValueError):
    """Raised when an archive contains path traversal, symlinks, or a decompression bomb."""

    def __init__(self, rule_id: str, message: str) -> None:
        self.rule_id = rule_id
        super().__init__(message)


def is_supported_archive(path: Path | str) -> bool:
    p = Path(path)
    if not p.is_file():
        return False
    low = p.name.lower()
    return any(low.endswith(suf) for suf in ARCHIVE_SUFFIXES)


def _resolve_safe_dest(extract_root: Path, member_name: str) -> Path:
    norm_name = member_name.replace("\\", "/").strip()
    if not norm_name or norm_name.startswith("/") or ":" in norm_name.split("/")[0]:
        raise ArchiveSecurityError(
            "SC-ARCHIVE-PATH",
            f"压缩包成员包含非法绝对路径或盘符路径: '{member_name[:100]}'",
        )
    parts = [seg for seg in norm_name.split("/") if seg and seg != "."]
    if any(seg == ".." for seg in parts):
        raise ArchiveSecurityError(
            "SC-ARCHIVE-SLIP",
            f"检测到 Zip-Slip / Tar-Slip 目录穿越载荷: '{member_name[:100]}'",
        )
    dest = (extract_root / "/".join(parts)).resolve()
    if dest != extract_root and extract_root not in dest.parents:
        raise ArchiveSecurityError(
            "SC-ARCHIVE-SLIP",
            f"压缩包成员解压目标越出隔离沙箱: '{member_name[:100]}'",
        )
    return dest


def _extract_zip_safely(
    archive_path: Path,
    extract_root: Path,
    *,
    max_members: int,
    max_total_bytes: int,
) -> None:
    total_bytes = 0
    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_members:
            raise ArchiveSecurityError(
                "SC-ARCHIVE-BOMB",
                f"压缩包条目数 ({len(infos)}) 超过安全上限 ({max_members})",
            )
        for info in infos:
            # Check Unix symlink mode stored in external_attr upper 16 bits
            unix_mode = (info.external_attr >> 16) & 0xFFFF
            if unix_mode and stat.S_ISLNK(unix_mode):
                raise ArchiveSecurityError(
                    "SC-ARCHIVE-SYMLINK",
                    f"压缩包包含危险符号链接条目 '{info.filename[:100]}'（防软链接任意文件读取）",
                )
            if info.is_dir():
                dest_dir = _resolve_safe_dest(extract_root, info.filename)
                dest_dir.mkdir(parents=True, exist_ok=True)
                continue
            dest_file = _resolve_safe_dest(extract_root, info.filename)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest_file.open("wb") as dst:
                while True:
                    chunk = src.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_total_bytes:
                        raise ArchiveSecurityError(
                            "SC-ARCHIVE-BOMB",
                            f"压缩包实际解压体积超过 {max_total_bytes // (1024 * 1024)} MiB 上限（疑似解压炸弹）",
                        )
                    dst.write(chunk)


def _extract_tar_safely(
    archive_path: Path,
    extract_root: Path,
    *,
    max_members: int,
    max_total_bytes: int,
) -> None:
    total_bytes = 0
    count = 0
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf:
            count += 1
            if count > max_members:
                raise ArchiveSecurityError(
                    "SC-ARCHIVE-BOMB",
                    f"Tar 归档条目数超过安全上限 ({max_members})",
                )
            if member.issym() or member.islnk():
                raise ArchiveSecurityError(
                    "SC-ARCHIVE-SYMLINK",
                    f"Tar 归档包含危险符号链接/硬链接 '{member.name[:100]} -> {member.linkname[:80]}'",
                )
            if member.isdev() or member.isfifo():
                raise ArchiveSecurityError(
                    "SC-ARCHIVE-SPECIAL",
                    f"Tar 归档包含非法设备/FIFO 节点 '{member.name[:100]}'",
                )
            if member.isdir():
                dest_dir = _resolve_safe_dest(extract_root, member.name)
                dest_dir.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                continue
            dest_file = _resolve_safe_dest(extract_root, member.name)
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            extracted = tf.extractfile(member)
            if extracted is None:
                continue
            with extracted as src, dest_file.open("wb") as dst:
                while True:
                    chunk = src.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_total_bytes:
                        raise ArchiveSecurityError(
                            "SC-ARCHIVE-BOMB",
                            f"Tar 归档实际解压体积超过 {max_total_bytes // (1024 * 1024)} MiB 上限（疑似解压炸弹）",
                        )
                    dst.write(chunk)


@contextmanager
def open_scan_target(
    target_path: Path | str,
    *,
    max_members: int = DEFAULT_MAX_MEMBERS,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
) -> Iterator[tuple[Path, bool]]:
    """Yield `(resolved_scan_path, was_archive)` — safely unpacking archives into an isolated temp dir."""
    p = Path(target_path).resolve()
    if not is_supported_archive(p):
        yield p, False
        return

    tmpdir = Path(tempfile.mkdtemp(prefix="veriguard_scan_")).resolve()
    try:
        low = p.name.lower()
        if low.endswith((".zip", ".whl")):
            _extract_zip_safely(p, tmpdir, max_members=max_members, max_total_bytes=max_total_bytes)
        else:
            _extract_tar_safely(p, tmpdir, max_members=max_members, max_total_bytes=max_total_bytes)

        # If archive wraps a single top-level directory (like GitHub `repo-main.zip` or npm `package/`), unwrap it
        children = list(tmpdir.iterdir())
        if len(children) == 1 and children[0].is_dir():
            yield children[0], True
        else:
            yield tmpdir, True
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
