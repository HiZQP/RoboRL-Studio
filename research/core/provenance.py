"""Zero-dependency pure-Python Git provenance & run diff helper for RL-Lab v3.

Works seamlessly both on the host (with `/usr/bin/git`) and inside containers
without any `git` binary by reading `.git/HEAD`, loose refs, `packed-refs`,
loose zlib objects, packfiles (v2 `.idx`/`.pack` including OFS_DELTA &
REF_DELTA), and `.git/index` fallback directly in pure Python.
"""

from __future__ import annotations

import dataclasses
import difflib
import fnmatch
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
from typing import Any
import zlib

try:
    import yaml as _yaml
except Exception:  # pragma: no cover - fallback when PyYAML unavailable
    _yaml = None


DEFAULT_MAX_FILE_BYTES = 1_048_576  # 1 MiB
DEFAULT_MAX_PATCH_BYTES = 2 * 1_048_576  # 2 MiB
MAX_REPORTED_FILES = 50
ALWAYS_IGNORE_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache"}
ALWAYS_IGNORE_FILES = {".DS_Store", ".asset_hash"}
ALWAYS_IGNORE_SUFFIXES = (".pyc", ".pyo")
ALWAYS_IGNORE_ASSET_SUFFIXES = (
    ".usd",
    ".usdc",
    ".stl",
    ".obj",
    ".dae",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp4",
    ".zip",
    ".pt",
    ".onnx",
    ".ts",
)


def _is_ignored_binary_asset(rel_posix: str) -> bool:
    """Return True for generated binary 3D/media/checkpoint assets excluded from Git dirty noise."""
    parts = rel_posix.split("/")
    name = parts[-1]
    if name in ALWAYS_IGNORE_FILES:
        return True
    low = name.lower()
    return low.endswith(ALWAYS_IGNORE_SUFFIXES) or low.endswith(ALWAYS_IGNORE_ASSET_SUFFIXES)


def _finalize_git_info(
    *,
    commit: str,
    branch: str,
    source: str,
    diff: str,
    changed_files: list[str],
    added_files: list[str],
    deleted_files: list[str],
) -> dict[str, Any]:
    changed = sorted(set(changed_files))
    added = sorted(set(added_files))
    deleted = sorted(set(deleted_files))
    modified = sorted(set(changed) | set(deleted))
    untracked = list(added)
    dirty_count = len(modified) + len(untracked)
    return {
        "commit": commit,
        "branch": branch,
        "dirty": dirty_count > 0,
        "dirty_count": dirty_count,
        "source": source,
        "diff": diff,
        "changed_files": changed,
        "added_files": added,
        "deleted_files": deleted,
        "modified_files": modified[:MAX_REPORTED_FILES],
        "untracked_files": untracked[:MAX_REPORTED_FILES],
    }


# ---------------------------------------------------------------------------
# Serialization helpers (YAML + JSON with pure-Python YAML fallback)
# ---------------------------------------------------------------------------

def _to_plain(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, dict):
        return {str(k): _to_plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def _yaml_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return repr(val)
    s = str(val)
    if s == "" or s.lower() in ("null", "true", "false", "yes", "no", "on", "off", "~"):
        return json.dumps(s, ensure_ascii=False)
    if any(c in s for c in ":#{}[]&*!|>'\"%@`\n\r\t") or s[0] in "-? " or s[-1] == " ":
        return json.dumps(s, ensure_ascii=False)
    try:
        float(s)
        return json.dumps(s, ensure_ascii=False)
    except ValueError:
        return s


def _dump_yaml_fallback(data: Any, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(data, dict):
        if not data:
            return "{}"
        lines: list[str] = []
        for k, v in data.items():
            key = _yaml_scalar(str(k))
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{key}:")
                lines.append(_dump_yaml_fallback(v, indent + 1))
            elif isinstance(v, dict):
                lines.append(f"{pad}{key}: {{}}")
            elif isinstance(v, list):
                lines.append(f"{pad}{key}: []")
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(v)}")
        return "\n".join(lines)
    if isinstance(data, list):
        if not data:
            return "[]"
        lines = []
        for item in data:
            if isinstance(item, (dict, list)) and item:
                sub = _dump_yaml_fallback(item, indent + 1)
                first, *rest = sub.splitlines()
                lines.append(f"{pad}- {first.lstrip()}")
                lines.extend(rest)
            else:
                lines.append(f"{pad}- {_yaml_scalar(item)}")
        return "\n".join(lines)
    return f"{pad}{_yaml_scalar(data)}"


def dump_yaml(data: Any) -> str:
    plain = _to_plain(data)
    if _yaml is not None:
        return _yaml.safe_dump(plain, sort_keys=False, allow_unicode=True)
    return _dump_yaml_fallback(plain) + "\n"


def load_yaml_or_json(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    if _yaml is not None:
        return _yaml.safe_load(text)
    return json.loads(text)


# ---------------------------------------------------------------------------
# Pure-Python Git reader (refs, loose objects, packfiles v2, index fallback)
# ---------------------------------------------------------------------------

def _find_git_root(start: Path) -> tuple[Path, Path] | None:
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        dot_git = cand / ".git"
        if dot_git.is_dir():
            return cand, dot_git
        if dot_git.is_file():
            content = dot_git.read_text(encoding="utf-8", errors="replace").strip()
            if content.startswith("gitdir:"):
                raw = content.split(":", 1)[1].strip()
                gd = Path(raw)
                if not gd.is_absolute():
                    gd = (cand / gd).resolve()
                if gd.is_dir():
                    return cand, gd
    return None


def _resolve_ref(git_dir: Path, ref_name: str, depth: int = 0) -> str | None:
    if depth > 8:
        return None
    ref_path = git_dir / ref_name
    if ref_path.is_file():
        val = ref_path.read_text(encoding="utf-8", errors="replace").strip()
        if val.startswith("ref:"):
            return _resolve_ref(git_dir, val.split(":", 1)[1].strip(), depth + 1)
        if len(val) == 40 and all(c in "0123456789abcdefABCDEF" for c in val):
            return val.lower()
        return None
    packed = git_dir / "packed-refs"
    if packed.is_file():
        for line in packed.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("^"):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2 and parts[1].strip() == ref_name:
                return parts[0].strip().lower()
    return None


def _read_head(git_dir: Path) -> tuple[str | None, str]:
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None, ""
    head = head_file.read_text(encoding="utf-8", errors="replace").strip()
    if head.startswith("ref:"):
        ref_name = head.split(":", 1)[1].strip()
        branch = ref_name[len("refs/heads/"):] if ref_name.startswith("refs/heads/") else ref_name
        sha = _resolve_ref(git_dir, ref_name)
        return sha, branch
    if len(head) == 40 and all(c in "0123456789abcdefABCDEF" for c in head):
        return head.lower(), "HEAD"
    return None, ""


class _GitObjectStore:
    """Reads loose zlib objects and v2 packfiles (including OFS/REF deltas)."""

    _PACK_TYPES = {1: "commit", 2: "tree", 3: "blob", 4: "tag"}

    def __init__(self, git_dir: Path) -> None:
        self.git_dir = git_dir
        self.objects_dir = git_dir / "objects"
        self._packs: list[tuple[Path, Path, bytes, list[int], int]] | None = None
        self._cache: dict[str, tuple[str, bytes]] = {}

    def _load_packs(self) -> list[tuple[Path, Path, bytes, list[int], int]]:
        if self._packs is not None:
            return self._packs
        packs: list[tuple[Path, Path, bytes, list[int], int]] = []
        pack_dir = self.objects_dir / "pack"
        if pack_dir.is_dir():
            for idx_path in sorted(pack_dir.glob("*.idx")):
                pack_path = idx_path.with_suffix(".pack")
                if not pack_path.is_file():
                    continue
                idx_data = idx_path.read_bytes()
                if len(idx_data) < 1032 or idx_data[:4] != b"\xfftOc":
                    continue
                version = struct.unpack(">I", idx_data[4:8])[0]
                if version != 2:
                    continue
                fanout = list(struct.unpack(">256I", idx_data[8:1032]))
                total = fanout[255]
                packs.append((idx_path, pack_path, idx_data, fanout, total))
        self._packs = packs
        return packs

    def read(self, sha_hex: str) -> tuple[str, bytes]:
        sha_hex = sha_hex.lower()
        if sha_hex in self._cache:
            return self._cache[sha_hex]

        # 1. Loose object
        loose = self.objects_dir / sha_hex[:2] / sha_hex[2:]
        if loose.is_file():
            raw = zlib.decompress(loose.read_bytes())
            nul = raw.index(b"\x00")
            header = raw[:nul].decode("ascii")
            obj_type = header.split(" ", 1)[0]
            payload = raw[nul + 1:]
            res = (obj_type, payload)
            self._cache[sha_hex] = res
            return res

        # 2. Packfiles
        sha_bytes = bytes.fromhex(sha_hex)
        first_byte = sha_bytes[0]
        for _idx_path, pack_path, idx_data, fanout, total in self._load_packs():
            lo = 0 if first_byte == 0 else fanout[first_byte - 1]
            hi = fanout[first_byte]
            sha_table_off = 1032
            while lo < hi:
                mid = (lo + hi) // 2
                pos = sha_table_off + mid * 20
                cand = idx_data[pos:pos + 20]
                if cand == sha_bytes:
                    off4_table = sha_table_off + total * 24
                    off4 = struct.unpack(">I", idx_data[off4_table + mid * 4:off4_table + mid * 4 + 4])[0]
                    if off4 & 0x80000000:
                        off8_idx = off4 & 0x7FFFFFFF
                        off8_table = sha_table_off + total * 28
                        pack_offset = struct.unpack(
                            ">Q", idx_data[off8_table + off8_idx * 8:off8_table + off8_idx * 8 + 8]
                        )[0]
                    else:
                        pack_offset = off4
                    res = self._read_from_pack(pack_path, pack_offset)
                    self._cache[sha_hex] = res
                    return res
                if cand < sha_bytes:
                    lo = mid + 1
                else:
                    hi = mid

        raise KeyError(f"Git object not found: {sha_hex}")

    def _read_from_pack(self, pack_path: Path, offset: int) -> tuple[str, bytes]:
        with pack_path.open("rb") as f:
            return self._read_pack_entry(f, pack_path, offset)

    def _read_pack_entry(self, f: Any, pack_path: Path, offset: int) -> tuple[str, bytes]:
        f.seek(offset)
        b = f.read(1)[0]
        obj_type_id = (b >> 4) & 0x07
        # Size varint
        while b & 0x80:
            b = f.read(1)[0]

        if obj_type_id in self._PACK_TYPES:
            data = self._decompress_stream(f)
            return self._PACK_TYPES[obj_type_id], data

        if obj_type_id == 6:  # OFS_DELTA
            c = f.read(1)[0]
            rel = c & 0x7F
            while c & 0x80:
                c = f.read(1)[0]
                rel = ((rel + 1) << 7) | (c & 0x7F)
            delta = self._decompress_stream(f)
            base_type, base_data = self._read_pack_entry(f, pack_path, offset - rel)
            return base_type, self._apply_delta(base_data, delta)

        if obj_type_id == 7:  # REF_DELTA
            base_sha = f.read(20).hex()
            delta = self._decompress_stream(f)
            base_type, base_data = self.read(base_sha)
            return base_type, self._apply_delta(base_data, delta)

        raise ValueError(f"Unsupported pack object type: {obj_type_id}")

    @staticmethod
    def _decompress_stream(f: Any) -> bytes:
        dobj = zlib.decompressobj()
        chunks: list[bytes] = []
        while not dobj.eof:
            buf = f.read(16384)
            if not buf:
                break
            chunks.append(dobj.decompress(buf))
        chunks.append(dobj.flush())
        return b"".join(chunks)

    @staticmethod
    def _apply_delta(base: bytes, delta: bytes) -> bytes:
        pos = 0
        n = len(delta)

        def read_varint() -> int:
            nonlocal pos
            val = 0
            shift = 0
            while pos < n:
                b = delta[pos]
                pos += 1
                val |= (b & 0x7F) << shift
                if not (b & 0x80):
                    break
                shift += 7
            return val

        _src_size = read_varint()
        dst_size = read_varint()
        out = bytearray()
        while pos < n:
            cmd = delta[pos]
            pos += 1
            if cmd & 0x80:
                cp_off = 0
                cp_size = 0
                if cmd & 0x01:
                    cp_off |= delta[pos]; pos += 1
                if cmd & 0x02:
                    cp_off |= delta[pos] << 8; pos += 1
                if cmd & 0x04:
                    cp_off |= delta[pos] << 16; pos += 1
                if cmd & 0x08:
                    cp_off |= delta[pos] << 24; pos += 1
                if cmd & 0x10:
                    cp_size |= delta[pos]; pos += 1
                if cmd & 0x20:
                    cp_size |= delta[pos] << 8; pos += 1
                if cmd & 0x40:
                    cp_size |= delta[pos] << 16; pos += 1
                if cp_size == 0:
                    cp_size = 0x10000
                out.extend(base[cp_off:cp_off + cp_size])
            elif cmd > 0:
                out.extend(delta[pos:pos + cmd])
                pos += cmd
            else:
                raise ValueError("Invalid delta instruction 0")
        if len(out) != dst_size:
            raise ValueError(f"Delta size mismatch: expected {dst_size}, got {len(out)}")
        return bytes(out)


def _read_commit_tree_sha(store: _GitObjectStore, commit_sha: str) -> str | None:
    obj_type, payload = store.read(commit_sha)
    if obj_type != "commit":
        return None
    for line in payload.decode("utf-8", errors="replace").splitlines():
        if line == "":
            break
        if line.startswith("tree "):
            return line.split(" ", 1)[1].strip().lower()
    return None


def _walk_tree(store: _GitObjectStore, tree_sha: str, prefix: str = "") -> dict[str, str]:
    """Return mapping of posix relative path -> blob SHA hex."""
    obj_type, payload = store.read(tree_sha)
    if obj_type != "tree":
        return {}
    result: dict[str, str] = {}
    i = 0
    n = len(payload)
    while i < n:
        sp = payload.index(b" ", i)
        mode = payload[i:sp].decode("ascii")
        nul = payload.index(b"\x00", sp + 1)
        name = payload[sp + 1:nul].decode("utf-8", errors="surrogateescape")
        sha_hex = payload[nul + 1:nul + 21].hex()
        i = nul + 21
        rel = f"{prefix}/{name}" if prefix else name
        if mode in ("40000", "040000"):
            result.update(_walk_tree(store, sha_hex, rel))
        elif mode == "160000":
            continue  # gitlink/submodule
        else:
            result[rel] = sha_hex
    return result


def _read_index_fallback(git_dir: Path) -> dict[str, str]:
    """Read `.git/index` (v2/v3) entries as a fallback path -> blob SHA map."""
    idx_file = git_dir / "index"
    if not idx_file.is_file():
        return {}
    data = idx_file.read_bytes()
    if len(data) < 12 or data[:4] != b"DIRC":
        return {}
    version, count = struct.unpack(">II", data[4:12])
    if version not in (2, 3):
        return {}
    entries: dict[str, str] = {}
    pos = 12
    for _ in range(count):
        if pos + 62 > len(data):
            break
        entry_start = pos
        sha_hex = data[pos + 40:pos + 60].hex()
        flags = struct.unpack(">H", data[pos + 60:pos + 62])[0]
        pos += 62
        if version == 3 and (flags & 0x4000):
            pos += 2
        nul = data.index(b"\x00", pos)
        name = data[pos:nul].decode("utf-8", errors="surrogateescape")
        entries[name] = sha_hex
        # Entries are padded to 8-byte boundary relative to entry_start with at least 1 NUL
        entry_len = (nul - entry_start) + 1
        pad = (8 - (entry_len % 8)) % 8
        pos = nul + 1 + pad
    return entries


# ---------------------------------------------------------------------------
# .gitignore matcher & binary detection
# ---------------------------------------------------------------------------

def _load_ignore_rules(repo_root: Path, git_dir: Path) -> list[tuple[bool, bool, str]]:
    """Return list of (negated, dir_only, pattern) from .gitignore & info/exclude."""
    rules: list[tuple[bool, bool, str]] = []
    for path in (git_dir / "info" / "exclude", repo_root / ".gitignore"):
        if not path.is_file():
            continue
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            negated = False
            if line.startswith("!"):
                negated = True
                line = line[1:]
            dir_only = line.endswith("/")
            if dir_only:
                line = line.rstrip("/")
            if line:
                rules.append((negated, dir_only, line))
    return rules


def _is_ignored(rel_posix: str, is_dir: bool, rules: list[tuple[bool, bool, str]]) -> bool:
    parts = rel_posix.split("/")
    name = parts[-1]
    if is_dir and name in ALWAYS_IGNORE_DIRS:
        return True
    if not is_dir and _is_ignored_binary_asset(rel_posix):
        return True
    if any(p in ALWAYS_IGNORE_DIRS for p in parts[:-1]):
        return True

    ignored = False
    for negated, dir_only, pat in rules:
        if dir_only and not is_dir:
            # Also match any file inside an ignored directory
            matched = any(fnmatch.fnmatch(p, pat.lstrip("/")) for p in parts[:-1])
        else:
            anchored = pat.startswith("/")
            clean_pat = pat.lstrip("/")
            if anchored or "/" in clean_pat:
                matched = fnmatch.fnmatch(rel_posix, clean_pat)
            else:
                matched = fnmatch.fnmatch(name, clean_pat) or fnmatch.fnmatch(rel_posix, clean_pat)
        if matched:
            ignored = not negated
    return ignored


def _is_binary(data: bytes) -> bool:
    if not data:
        return False
    sample = data[:8192]
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        # Allow a partial UTF-8 sequence at the 8192 boundary
        try:
            sample[:-4].decode("utf-8")
            return False
        except UnicodeDecodeError:
            return True


def _diff_blobs(rel_path: str, old_bytes: bytes | None, new_bytes: bytes | None) -> str:
    if old_bytes == new_bytes:
        return ""
    header = f"diff --git a/{rel_path} b/{rel_path}\n"
    if old_bytes is None:
        header += "new file mode 100644\n"
    elif new_bytes is None:
        header += "deleted file mode 100644\n"
    if (old_bytes is not None and _is_binary(old_bytes)) or (new_bytes is not None and _is_binary(new_bytes)):
        a_lbl = "/dev/null" if old_bytes is None else f"a/{rel_path}"
        b_lbl = "/dev/null" if new_bytes is None else f"b/{rel_path}"
        return f"{header}Binary files {a_lbl} and {b_lbl} differ\n"
    old_lines = [] if old_bytes is None else old_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
    new_lines = [] if new_bytes is None else new_bytes.decode("utf-8", errors="replace").splitlines(keepends=True)
    # Ensure trailing newline for clean unified diff formatting if needed
    if old_lines and not old_lines[-1].endswith("\n"):
        old_lines[-1] += "\n"
    if new_lines and not new_lines[-1].endswith("\n"):
        new_lines[-1] += "\n"
    fromfile = "/dev/null" if old_bytes is None else f"a/{rel_path}"
    tofile = "/dev/null" if new_bytes is None else f"b/{rel_path}"
    diff_lines = list(difflib.unified_diff(old_lines, new_lines, fromfile=fromfile, tofile=tofile, n=3))
    if not diff_lines:
        if old_bytes is None or new_bytes is None:
            return f"{header}--- {fromfile}\n+++ {tofile}\n"
        return ""
    return header + "".join(diff_lines)


def _scan_worktree(
    repo_root: Path,
    rules: list[tuple[bool, bool, str]],
    tracked_paths: set[str],
    max_file_bytes: int,
) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for root, dirs, filenames in os.walk(repo_root):
        root_path = Path(root)
        rel_root = root_path.relative_to(repo_root).as_posix()
        rel_prefix = "" if rel_root == "." else rel_root

        kept_dirs: list[str] = []
        for d in sorted(dirs):
            rel_d = f"{rel_prefix}/{d}" if rel_prefix else d
            if d in ALWAYS_IGNORE_DIRS:
                continue
            if _is_ignored(rel_d, True, rules) and not any(
                tp.startswith(rel_d + "/") for tp in tracked_paths
            ):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fn in sorted(filenames):
            rel_f = f"{rel_prefix}/{fn}" if rel_prefix else fn
            p = root_path / fn
            if p.is_symlink():
                continue
            if _is_ignored_binary_asset(rel_f):
                continue
            if rel_f not in tracked_paths and _is_ignored(rel_f, False, rules):
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > max_file_bytes:
                # Skip huge binary / artifact files unless tracked
                if rel_f not in tracked_paths:
                    continue
                try:
                    with p.open("rb") as fh:
                        if _is_binary(fh.read(8192)):
                            continue
                except OSError:
                    continue
            files[rel_f] = p
    return files


def _git_info_pure_python(
    repo_dir: Path,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES,
) -> dict[str, Any]:
    found = _find_git_root(repo_dir)
    if found is None:
        return _finalize_git_info(
            commit="",
            branch="",
            source="none",
            diff="",
            changed_files=[],
            added_files=[],
            deleted_files=[],
        )

    repo_root, git_dir = found
    commit_sha, branch = _read_head(git_dir)
    store = _GitObjectStore(git_dir)

    head_tree: dict[str, str] = {}
    if commit_sha:
        try:
            tree_sha = _read_commit_tree_sha(store, commit_sha)
            if tree_sha:
                head_tree = _walk_tree(store, tree_sha)
        except Exception:
            head_tree = _read_index_fallback(git_dir)

    rules = _load_ignore_rules(repo_root, git_dir)
    tracked_paths = {p for p in head_tree.keys() if not _is_ignored_binary_asset(p)}
    work_files = _scan_worktree(repo_root, rules, tracked_paths, max_file_bytes)

    patch_chunks: list[str] = []
    patch_bytes = 0
    truncated = False
    changed_files: list[str] = []
    added_files: list[str] = []
    deleted_files: list[str] = []

    all_paths = sorted(tracked_paths | set(work_files.keys()))
    for rel in all_paths:
        if _is_ignored_binary_asset(rel):
            continue
        in_head = rel in head_tree
        in_work = rel in work_files
        old_bytes: bytes | None = None
        new_bytes: bytes | None = None

        if in_head:
            try:
                _t, old_bytes = store.read(head_tree[rel])
            except Exception:
                old_bytes = b""
        if in_work:
            try:
                new_bytes = work_files[rel].read_bytes()
            except OSError:
                continue

        if in_head and not in_work:
            deleted_files.append(rel)
            chunk = _diff_blobs(rel, old_bytes, None)
        elif not in_head and in_work:
            added_files.append(rel)
            chunk = _diff_blobs(rel, None, new_bytes)
        else:
            if old_bytes == new_bytes:
                continue
            changed_files.append(rel)
            chunk = _diff_blobs(rel, old_bytes, new_bytes)

        if chunk and not truncated:
            encoded_len = len(chunk.encode("utf-8", errors="replace"))
            if patch_bytes + encoded_len > max_patch_bytes:
                patch_chunks.append("\n... [git_diff.patch truncated due to size limit] ...\n")
                truncated = True
            else:
                patch_chunks.append(chunk)
                patch_bytes += encoded_len

    return _finalize_git_info(
        commit=commit_sha or "",
        branch=branch,
        source="pure_python",
        diff="".join(patch_chunks),
        changed_files=changed_files,
        added_files=added_files,
        deleted_files=deleted_files,
    )


def _git_info_cli(
    repo_dir: Path,
    git_bin: str,
    *,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES,
) -> dict[str, Any] | None:
    def _run(args: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [git_bin, *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )

    top = _run(["rev-parse", "--show-toplevel"])
    if top.returncode != 0:
        return None
    repo_root = Path(top.stdout.strip())

    head = _run(["rev-parse", "HEAD"])
    commit_sha = head.stdout.strip().lower() if head.returncode == 0 else ""

    br = _run(["symbolic-ref", "--short", "HEAD"])
    if br.returncode == 0:
        branch = br.stdout.strip()
    else:
        br2 = _run(["rev-parse", "--abbrev-ref", "HEAD"])
        branch = br2.stdout.strip() if br2.returncode == 0 else ""

    changed_files: list[str] = []
    added_files: list[str] = []
    deleted_files: list[str] = []
    patch_chunks: list[str] = []
    patch_bytes = 0
    truncated = False

    if commit_sha:
        ns = _run(["diff", "--no-renames", "--name-status", "HEAD"])
        tracked_diff_paths: list[str] = []
        for line in ns.stdout.splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            status = parts[0]
            rel = parts[-1]
            if any(part in ALWAYS_IGNORE_DIRS for part in rel.split("/")):
                continue
            if _is_ignored_binary_asset(rel):
                continue
            tracked_diff_paths.append(rel)
            if status.startswith("D"):
                deleted_files.append(rel)
            elif status.startswith("A"):
                added_files.append(rel)
            else:
                changed_files.append(rel)
        for i in range(0, len(tracked_diff_paths), 200):
            if truncated:
                break
            batch = tracked_diff_paths[i:i + 200]
            diff_res = _run(["diff", "--no-renames", "HEAD", "--", *batch])
            if diff_res.returncode == 0 and diff_res.stdout:
                out = diff_res.stdout
                out_len = len(out.encode("utf-8", errors="replace"))
                if patch_bytes + out_len > max_patch_bytes:
                    remain = max(0, max_patch_bytes - patch_bytes)
                    patch_chunks.append(out[:remain] + "\n... [git_diff.patch truncated] ...\n")
                    truncated = True
                else:
                    patch_chunks.append(out)
                    patch_bytes += out_len

    # Untracked non-ignored files
    untracked = _run(["ls-files", "--others", "--exclude-standard"])
    if untracked.returncode == 0:
        for rel in sorted(x.strip() for x in untracked.stdout.splitlines() if x.strip()):
            p = repo_root / rel
            if not p.is_file() or p.is_symlink():
                continue
            parts = rel.split("/")
            if any(part in ALWAYS_IGNORE_DIRS for part in parts):
                continue
            if _is_ignored_binary_asset(rel):
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            if size > max_file_bytes:
                continue
            added_files.append(rel)
            if not truncated:
                try:
                    raw = p.read_bytes()
                    chunk = _diff_blobs(rel, None, raw)
                except OSError:
                    continue
                if chunk:
                    clen = len(chunk.encode("utf-8", errors="replace"))
                    if patch_bytes + clen > max_patch_bytes:
                        patch_chunks.append("\n... [git_diff.patch truncated] ...\n")
                        truncated = True
                    else:
                        patch_chunks.append(chunk)
                        patch_bytes += clen

    return _finalize_git_info(
        commit=commit_sha,
        branch=branch,
        source="git_cli",
        diff="".join(patch_chunks),
        changed_files=changed_files,
        added_files=added_files,
        deleted_files=deleted_files,
    )


def get_git_info(
    repo_dir: str | Path,
    *,
    prefer_cli: bool = True,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
    max_patch_bytes: int = DEFAULT_MAX_PATCH_BYTES,
) -> dict[str, Any]:
    """Inspect repository commit, branch, dirty status, and unified diff.

    Uses `git` CLI when available and `prefer_cli=True`; transparently falls
    back to the pure-Python Git reader when `git` is absent (e.g. inside the
    container).
    """
    repo_path = Path(repo_dir)
    if prefer_cli:
        git_bin = shutil.which("git")
        if git_bin:
            try:
                res = _git_info_cli(
                    repo_path,
                    git_bin,
                    max_file_bytes=max_file_bytes,
                    max_patch_bytes=max_patch_bytes,
                )
                if res is not None:
                    return res
            except Exception:
                pass
    return _git_info_pure_python(
        repo_path,
        max_file_bytes=max_file_bytes,
        max_patch_bytes=max_patch_bytes,
    )


def _diff_commits_pure_python(repo_dir: Path, sha_a: str, sha_b: str) -> str:
    found = _find_git_root(repo_dir)
    if found is None:
        return ""
    _root, git_dir = found
    store = _GitObjectStore(git_dir)
    try:
        ta = _read_commit_tree_sha(store, sha_a)
        tb = _read_commit_tree_sha(store, sha_b)
        if not ta or not tb:
            return ""
        files_a = _walk_tree(store, ta)
        files_b = _walk_tree(store, tb)
    except Exception:
        return ""
    chunks: list[str] = []
    for rel in sorted(set(files_a) | set(files_b)):
        if _is_ignored_binary_asset(rel):
            continue
        sa = files_a.get(rel)
        sb = files_b.get(rel)
        if sa == sb:
            continue
        ba = store.read(sa)[1] if sa else None
        bb = store.read(sb)[1] if sb else None
        chunk = _diff_blobs(rel, ba, bb)
        if chunk:
            chunks.append(chunk)
    return "".join(chunks)


# ---------------------------------------------------------------------------
# Public API: capture_provenance & compute_run_diff
# ---------------------------------------------------------------------------

def capture_provenance(
    repo_dir: str | Path,
    out_dir: str | Path,
    resolved_cfg: Any,
    *,
    prefer_cli: bool = True,
) -> dict[str, Any]:
    """Capture Git provenance + resolved config snapshots into `out_dir`.

    Writes:
      - `git_commit.txt`  (JSON: `{"commit", "branch", "dirty", "source"}`)
      - `git_diff.patch`  (unified diff vs HEAD, incl. untracked non-ignored files)
      - `config_resolved.yaml`
      - `config_resolved.json`
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    info = get_git_info(repo_dir, prefer_cli=prefer_cli)
    commit_meta = {
        "commit": info["commit"],
        "branch": info["branch"],
        "dirty": bool(info["dirty"]),
        "source": info["source"],
    }

    plain_cfg = _to_plain(resolved_cfg)

    (out_path / "git_commit.txt").write_text(
        json.dumps(commit_meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_path / "git_diff.patch").write_text(info["diff"], encoding="utf-8")
    (out_path / "config_resolved.json").write_text(
        json.dumps(plain_cfg, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (out_path / "config_resolved.yaml").write_text(
        dump_yaml(plain_cfg),
        encoding="utf-8",
    )

    return {
        **commit_meta,
        "dirty_count": info["dirty_count"],
        "changed_files": info["changed_files"],
        "added_files": info["added_files"],
        "deleted_files": info["deleted_files"],
        "modified_files": info["modified_files"],
        "untracked_files": info["untracked_files"],
        "diff_lines": len(info["diff"].splitlines()),
        "files_written": [
            str(out_path / "git_commit.txt"),
            str(out_path / "git_diff.patch"),
            str(out_path / "config_resolved.yaml"),
            str(out_path / "config_resolved.json"),
        ],
    }


def _flatten_dict(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict) and v:
                out.update(_flatten_dict(v, key))
            else:
                out[key] = v
    else:
        out[prefix] = d
    return out


def _read_run_config(run_dir: Path) -> tuple[dict[str, Any], str]:
    yaml_p = run_dir / "config_resolved.yaml"
    json_p = run_dir / "config_resolved.json"
    cfg: dict[str, Any] = {}
    text = ""
    if json_p.is_file():
        try:
            cfg = json.loads(json_p.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    if yaml_p.is_file():
        text = yaml_p.read_text(encoding="utf-8", errors="replace")
        if not cfg:
            try:
                loaded = load_yaml_or_json(yaml_p)
                if isinstance(loaded, dict):
                    cfg = loaded
            except Exception:
                pass
    elif cfg:
        text = dump_yaml(cfg)
    return cfg, text


def _read_run_git(run_dir: Path) -> tuple[dict[str, Any], str]:
    meta: dict[str, Any] = {}
    commit_p = run_dir / "git_commit.txt"
    if commit_p.is_file():
        raw = commit_p.read_text(encoding="utf-8", errors="replace").strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                meta = parsed
        except Exception:
            meta = {"commit": raw, "branch": "", "dirty": False, "source": "raw"}
    patch_p = run_dir / "git_diff.patch"
    patch = patch_p.read_text(encoding="utf-8", errors="replace") if patch_p.is_file() else ""
    return meta, patch


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def _classify_file_category(rel_path: str) -> str:
    if rel_path == "config_resolved.yaml":
        return "config"
    if rel_path == "interface_schema.json":
        return "schema"
    top = rel_path.split("/", 1)[0]
    if top in ("algos", "experiments", "robots", "tasks", "core", "eval"):
        return top
    return "other"


def _count_diff_lines(diff_text: str) -> tuple[int, int]:
    adds = 0
    dels = 0
    in_hunk = False
    for line in diff_text.splitlines():
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if line.startswith("diff --git "):
            in_hunk = False
            continue
        if not in_hunk:
            continue
        if line.startswith("+"):
            adds += 1
        elif line.startswith("-"):
            dels += 1
    return adds, dels


def _clean_patch_path(raw: str) -> str:
    s = raw.split("\t", 1)[0].strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1]
    if s in ("/dev/null", "dev/null"):
        return "/dev/null"
    if s.startswith(("a/", "b/")):
        return s[2:]
    return s


def _parse_unified_patch(patch_text: str) -> dict[str, dict[str, Any]]:
    """Parse a multi-file git unified diff patch into per-path structured hunks."""
    if not patch_text or not patch_text.strip():
        return {}

    lines = patch_text.splitlines(keepends=True)
    sections: list[list[str]] = []
    cur: list[str] = []
    for line in lines:
        if line.startswith("diff --git "):
            if cur:
                sections.append(cur)
            cur = [line]
        elif cur:
            if line.strip().startswith("... [git_diff.patch truncated"):
                break
            cur.append(line)
    if cur:
        sections.append(cur)

    parsed: dict[str, dict[str, Any]] = {}
    for sec in sections:
        header = sec[0].rstrip("\r\n")
        # Fallback path extraction from `diff --git a/<p> b/<p>`
        fallback_path = ""
        rest = header[len("diff --git "):].strip()
        if " b/" in rest:
            fallback_path = rest.rsplit(" b/", 1)[1].strip().strip('"')
        elif rest.startswith("a/"):
            fallback_path = rest[2:].split(" ", 1)[0].strip().strip('"')

        from_path = ""
        to_path = ""
        status = "modified"
        is_binary = False
        hunks: list[dict[str, Any]] = []

        i = 1
        n = len(sec)
        while i < n:
            line = sec[i]
            if line.startswith("new file mode"):
                status = "added"
                i += 1
                continue
            if line.startswith("deleted file mode"):
                status = "deleted"
                i += 1
                continue
            if line.startswith("Binary files ") or line.startswith("GIT binary patch"):
                is_binary = True
                i += 1
                continue
            if line.startswith("--- "):
                from_path = _clean_patch_path(line[4:])
                if from_path == "/dev/null":
                    status = "added"
                i += 1
                continue
            if line.startswith("+++ "):
                to_path = _clean_patch_path(line[4:])
                if to_path == "/dev/null":
                    status = "deleted"
                i += 1
                continue
            m = _HUNK_RE.match(line.rstrip("\r\n"))
            if m:
                old_start = int(m.group(1))
                old_count = int(m.group(2)) if m.group(2) is not None else 1
                new_start = int(m.group(3))
                new_count = int(m.group(4)) if m.group(4) is not None else 1
                ops: list[tuple[str, str]] = []
                old_seen = 0
                new_seen = 0
                i += 1
                while i < n:
                    hl = sec[i]
                    if hl.startswith("@@ ") or hl.startswith("diff --git "):
                        break
                    if hl.startswith("\\ No newline at end of file"):
                        if ops and ops[-1][1].endswith("\n"):
                            ops[-1] = (ops[-1][0], ops[-1][1][:-1])
                        i += 1
                        continue
                    if old_seen >= old_count and new_seen >= new_count:
                        break
                    if hl.startswith(" "):
                        ops.append((" ", hl[1:]))
                        old_seen += 1
                        new_seen += 1
                    elif hl.startswith("-"):
                        ops.append(("-", hl[1:]))
                        old_seen += 1
                    elif hl.startswith("+"):
                        ops.append(("+", hl[1:]))
                        new_seen += 1
                    elif hl in ("\n", "\r\n"):
                        # Empty context line where leading space was stripped
                        ops.append((" ", hl))
                        old_seen += 1
                        new_seen += 1
                    else:
                        break
                    i += 1
                hunks.append({
                    "old_start": old_start,
                    "old_count": old_count,
                    "new_start": new_start,
                    "new_count": new_count,
                    "ops": ops,
                })
                continue
            i += 1

        rel_path = to_path if (to_path and to_path != "/dev/null") else (
            from_path if (from_path and from_path != "/dev/null") else fallback_path
        )
        if not rel_path or rel_path == "/dev/null":
            continue
        parsed[rel_path] = {
            "path": rel_path,
            "status": status,
            "is_binary": is_binary,
            "hunks": hunks,
            "raw": "".join(sec),
        }
    return parsed


def _apply_file_patch(base_text: str | None, fp: dict[str, Any] | None) -> tuple[bool, str | None]:
    """Apply parsed file patch `fp` to `base_text`.

    Returns `(ok, resulting_text_or_None)`. `ok=False` means base was required
    for a `modified` patch but unavailable.
    """
    if fp is None:
        return True, base_text
    status = fp["status"]
    if status == "deleted":
        return True, None
    if status == "added":
        out: list[str] = []
        for h in fp["hunks"]:
            for tag, text in h["ops"]:
                if tag in ("+", " "):
                    out.append(text)
        return True, "".join(out)

    # status == "modified"
    if base_text is None:
        return False, None

    base_lines = base_text.splitlines(keepends=True)
    out_lines: list[str] = []
    src_idx = 0
    for h in fp["hunks"]:
        target = max(0, h["old_start"] - 1) if h["old_start"] > 0 else 0
        expected_old = [t for tag, t in h["ops"] if tag in (" ", "-")]
        # Gentle offset search if line numbers drifted slightly
        if expected_old and target < len(base_lines):
            def _matches(idx: int) -> bool:
                if idx < src_idx or idx + len(expected_old) > len(base_lines):
                    return False
                return all(
                    base_lines[idx + k].rstrip("\r\n") == expected_old[k].rstrip("\r\n")
                    for k in range(len(expected_old))
                )
            if not _matches(target):
                for delta in range(1, 16):
                    if _matches(target - delta):
                        target = target - delta
                        break
                    if _matches(target + delta):
                        target = target + delta
                        break

        if target > src_idx:
            out_lines.extend(base_lines[src_idx:target])
            src_idx = target

        for tag, text in h["ops"]:
            if tag == " ":
                if src_idx < len(base_lines):
                    out_lines.append(base_lines[src_idx])
                    src_idx += 1
                else:
                    out_lines.append(text)
            elif tag == "-":
                if src_idx < len(base_lines):
                    src_idx += 1
            elif tag == "+":
                out_lines.append(text)

    if src_idx < len(base_lines):
        out_lines.extend(base_lines[src_idx:])
    return True, "".join(out_lines)


def _invert_file_patch(rel_path: str, fp: dict[str, Any]) -> dict[str, Any]:
    """Invert a single-file unified diff patch (used only when base commit is unreachable)."""
    inv_status = {"added": "deleted", "deleted": "added", "modified": "modified"}[fp["status"]]
    out_lines: list[str] = [f"diff --git a/{rel_path} b/{rel_path}\n"]
    if inv_status == "added":
        out_lines.append("new file mode 100644\n")
        out_lines.append("--- /dev/null\n")
        out_lines.append(f"+++ b/{rel_path}\n")
    elif inv_status == "deleted":
        out_lines.append("deleted file mode 100644\n")
        out_lines.append(f"--- a/{rel_path}\n")
        out_lines.append("+++ /dev/null\n")
    else:
        out_lines.append(f"--- a/{rel_path}\n")
        out_lines.append(f"+++ b/{rel_path}\n")

    for h in fp["hunks"]:
        out_lines.append(
            f"@@ -{h['new_start']},{h['new_count']} +{h['old_start']},{h['old_count']} @@\n"
        )
        for tag, text in h["ops"]:
            nt = text if text.endswith("\n") else text + "\n"
            if tag == "+":
                out_lines.append("-" + nt)
            elif tag == "-":
                out_lines.append("+" + nt)
            else:
                out_lines.append(" " + nt)

    diff_str = "".join(out_lines)
    adds, dels = _count_diff_lines(diff_str)
    return {
        "path": rel_path,
        "category": _classify_file_category(rel_path),
        "status": inv_status,
        "additions": adds,
        "deletions": dels,
        "diff": diff_str,
    }


def _make_file_diff_entry(rel_path: str, text_a: str | None, text_b: str | None) -> dict[str, Any] | None:
    if text_a == text_b:
        return None
    bytes_a = None if text_a is None else text_a.encode("utf-8")
    bytes_b = None if text_b is None else text_b.encode("utf-8")
    diff_str = _diff_blobs(rel_path, bytes_a, bytes_b)
    if not diff_str:
        return None
    if text_a is None:
        status = "added"
    elif text_b is None:
        status = "deleted"
    else:
        status = "modified"
    adds, dels = _count_diff_lines(diff_str)
    return {
        "path": rel_path,
        "category": _classify_file_category(rel_path),
        "status": status,
        "additions": adds,
        "deletions": dels,
        "diff": diff_str,
    }


def _read_run_schema(run_dir: Path) -> str | None:
    schema_p = run_dir / "interface_schema.json"
    if not schema_p.is_file():
        return None
    raw = schema_p.read_text(encoding="utf-8", errors="replace")
    try:
        parsed = json.loads(raw)
        return json.dumps(parsed, indent=2, ensure_ascii=False) + "\n"
    except Exception:
        return raw


def _load_commit_tree(
    store: _GitObjectStore | None,
    commit_sha: str,
) -> tuple[bool, dict[str, str]]:
    if store is None or not commit_sha:
        return False, {}
    try:
        tree_sha = _read_commit_tree_sha(store, commit_sha)
        if not tree_sha:
            return False, {}
        raw_tree = _walk_tree(store, tree_sha)
        return True, {p: sha for p, sha in raw_tree.items() if not _is_ignored_binary_asset(p)}
    except Exception:
        return False, {}


def _read_blob_text(store: _GitObjectStore | None, sha: str | None) -> tuple[bool, str | None]:
    """Return `(is_text, text_or_None)` for a Git blob SHA."""
    if not sha or store is None:
        return True, None
    try:
        obj_type, raw = store.read(sha)
        if obj_type != "blob":
            return False, None
        if len(raw) > DEFAULT_MAX_FILE_BYTES or _is_binary(raw):
            return False, None
        return True, raw.decode("utf-8", errors="replace")
    except Exception:
        return False, None


def _compute_per_file_diffs(
    dir_a: Path,
    dir_b: Path,
    *,
    yaml_a: str,
    yaml_b: str,
    has_cfg_a: bool,
    has_cfg_b: bool,
    commit_a: str,
    commit_b: str,
    patch_a: str,
    patch_b: str,
    repo_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    patches_a = _parse_unified_patch(patch_a)
    patches_b = _parse_unified_patch(patch_b)

    cand_repo = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[1]
    found = _find_git_root(cand_repo) if cand_repo.exists() else None
    store = _GitObjectStore(found[1]) if found is not None else None

    ok_a, tree_a = _load_commit_tree(store, commit_a)
    ok_b, tree_b = _load_commit_tree(store, commit_b)

    files: list[dict[str, Any]] = []

    if ok_a and ok_b:
        # Exact reconstruction: only inspect files whose base SHA changed OR that were patched in A or B
        candidate_paths = (
            {p for p in (set(tree_a) | set(tree_b)) if tree_a.get(p) != tree_b.get(p)}
            | set(patches_a.keys())
            | set(patches_b.keys())
        )
        for rel in sorted(candidate_paths):
            if _is_ignored_binary_asset(rel):
                continue
            pa = patches_a.get(rel)
            pb = patches_b.get(rel)
            if (pa and pa.get("is_binary")) or (pb and pb.get("is_binary")):
                continue

            is_text_a, base_a = _read_blob_text(store, tree_a.get(rel))
            is_text_b, base_b = _read_blob_text(store, tree_b.get(rel))
            if not is_text_a or not is_text_b:
                continue

            applied_a, eff_a = _apply_file_patch(base_a, pa)
            applied_b, eff_b = _apply_file_patch(base_b, pb)
            if applied_a and applied_b:
                entry = _make_file_diff_entry(rel, eff_a, eff_b)
                if entry is not None:
                    files.append(entry)
    else:
        # Graceful fallback when one or both commits are missing/unreachable
        candidate_paths = set(tree_a.keys()) | set(tree_b.keys()) | set(patches_a.keys()) | set(patches_b.keys())
        for rel in sorted(candidate_paths):
            if _is_ignored_binary_asset(rel):
                continue
            pa = patches_a.get(rel)
            pb = patches_b.get(rel)
            if (pa and pa.get("is_binary")) or (pb and pb.get("is_binary")):
                continue

            # Try exact reconstruction if possible for this file
            is_text_a, base_a = _read_blob_text(store, tree_a.get(rel)) if ok_a else (True, None)
            is_text_b, base_b = _read_blob_text(store, tree_b.get(rel)) if ok_b else (True, None)
            if not is_text_a or not is_text_b:
                continue

            if pa is None and pb is None:
                if ok_a and ok_b:
                    entry = _make_file_diff_entry(rel, base_a, base_b)
                    if entry:
                        files.append(entry)
                continue

            if pa is not None and pb is not None and pa["raw"] == pb["raw"] and commit_a == commit_b:
                continue

            applied_a, eff_a = _apply_file_patch(base_a, pa)
            applied_b, eff_b = _apply_file_patch(base_b, pb)
            if applied_a and applied_b and (ok_a or pa is not None) and (ok_b or pb is not None):
                entry = _make_file_diff_entry(rel, eff_a, eff_b)
                if entry is not None:
                    files.append(entry)
                continue

            # Partial-patch fallback (no base blob for a modified/deleted file)
            if pa is None and pb is not None:
                adds, dels = _count_diff_lines(pb["raw"])
                files.append({
                    "path": rel,
                    "category": _classify_file_category(rel),
                    "status": pb["status"],
                    "additions": adds,
                    "deletions": dels,
                    "diff": pb["raw"],
                })
            elif pa is not None and pb is None:
                files.append(_invert_file_patch(rel, pa))
            elif pa is not None and pb is not None:
                pdiff = "".join(
                    difflib.unified_diff(
                        pa["raw"].splitlines(keepends=True),
                        pb["raw"].splitlines(keepends=True),
                        fromfile=f"a/{rel}",
                        tofile=f"b/{rel}",
                        n=3,
                    )
                )
                if pdiff:
                    full_diff = f"diff --git a/{rel} b/{rel}\n{pdiff}"
                    adds, dels = _count_diff_lines(full_diff)
                    files.append({
                        "path": rel,
                        "category": _classify_file_category(rel),
                        "status": "modified",
                        "additions": adds,
                        "deletions": dels,
                        "diff": full_diff,
                    })

    # Include run artifact files: config_resolved.yaml and interface_schema.json
    cfg_entry = _make_file_diff_entry(
        "config_resolved.yaml",
        yaml_a if has_cfg_a else None,
        yaml_b if has_cfg_b else None,
    )
    if cfg_entry is not None:
        files.append(cfg_entry)

    schema_a = _read_run_schema(dir_a)
    schema_b = _read_run_schema(dir_b)
    schema_entry = _make_file_diff_entry("interface_schema.json", schema_a, schema_b)
    if schema_entry is not None:
        files.append(schema_entry)

    # Sort deterministically: code files alphabetically, then config & schema
    files.sort(key=lambda item: (1 if item["category"] in ("config", "schema") else 0, item["path"]))

    file_summary = {
        "total_files": len(files),
        "added": sum(1 for f in files if f["status"] == "added"),
        "modified": sum(1 for f in files if f["status"] == "modified"),
        "deleted": sum(1 for f in files if f["status"] == "deleted"),
        "total_additions": sum(f["additions"] for f in files),
        "total_deletions": sum(f["deletions"] for f in files),
    }
    return files, file_summary


def compute_run_diff(
    run_a_dir: str | Path,
    run_b_dir: str | Path,
    *,
    repo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute unified Config Diff, Git Diff summary, and exact per-file diffs between two runs."""
    dir_a = Path(run_a_dir)
    dir_b = Path(run_b_dir)

    cfg_a, yaml_a = _read_run_config(dir_a)
    cfg_b, yaml_b = _read_run_config(dir_b)
    has_cfg_a = (dir_a / "config_resolved.yaml").is_file() or (dir_a / "config_resolved.json").is_file()
    has_cfg_b = (dir_b / "config_resolved.yaml").is_file() or (dir_b / "config_resolved.json").is_file()
    git_a, patch_a = _read_run_git(dir_a)
    git_b, patch_b = _read_run_git(dir_b)

    # Config unified diff
    cfg_diff = "".join(
        difflib.unified_diff(
            yaml_a.splitlines(keepends=True),
            yaml_b.splitlines(keepends=True),
            fromfile=f"{dir_a.name}/config_resolved.yaml",
            tofile=f"{dir_b.name}/config_resolved.yaml",
            n=3,
        )
    )

    flat_a = _flatten_dict(cfg_a)
    flat_b = _flatten_dict(cfg_b)
    config_changes: list[dict[str, Any]] = []
    for key in sorted(set(flat_a) | set(flat_b)):
        va = flat_a.get(key)
        vb = flat_b.get(key)
        if va != vb:
            config_changes.append({"path": key, "a": va, "b": vb})

    commit_a = str(git_a.get("commit") or "")
    commit_b = str(git_b.get("commit") or "")
    same_commit = bool(commit_a and commit_a == commit_b)

    # Commit-to-commit diff if commits differ and repo is accessible
    commit_diff = ""
    if commit_a and commit_b and commit_a != commit_b:
        cand_repo = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[1]
        if cand_repo.exists():
            commit_diff = _diff_commits_pure_python(cand_repo, commit_a, commit_b)

    # Working-tree patch diff between A and B
    patch_diff = "".join(
        difflib.unified_diff(
            patch_a.splitlines(keepends=True),
            patch_b.splitlines(keepends=True),
            fromfile=f"{dir_a.name}/git_diff.patch",
            tofile=f"{dir_b.name}/git_diff.patch",
            n=3,
        )
    )

    # Exact per-file diffs (reconstructing commit tree + git_diff.patch + config + schema)
    files, file_summary = _compute_per_file_diffs(
        dir_a,
        dir_b,
        yaml_a=yaml_a,
        yaml_b=yaml_b,
        has_cfg_a=has_cfg_a,
        has_cfg_b=has_cfg_b,
        commit_a=commit_a,
        commit_b=commit_b,
        patch_a=patch_a,
        patch_b=patch_b,
        repo_dir=repo_dir,
    )

    # Human-readable summary
    parts: list[str] = []
    if same_commit:
        parts.append(f"Same commit {commit_a[:8]}")
    elif commit_a or commit_b:
        parts.append(f"Commit {commit_a[:8] or 'none'} -> {commit_b[:8] or 'none'}")
    else:
        parts.append("No Git commit recorded")

    parts.append(f"A:{'dirty' if git_a.get('dirty') else 'clean'}")
    parts.append(f"B:{'dirty' if git_b.get('dirty') else 'clean'}")
    if file_summary["total_files"] == 0:
        parts.append("no file differences")
    else:
        parts.append(
            f"{file_summary['total_files']} files "
            f"(+{file_summary['total_additions']}/-{file_summary['total_deletions']})"
        )

    return {
        "run_a": dir_a.name,
        "run_b": dir_b.name,
        "files": files,
        "file_summary": file_summary,
        "config_diff": cfg_diff,
        "config_changes": config_changes,
        "git_a": git_a,
        "git_b": git_b,
        "same_commit": same_commit,
        "commit_diff": commit_diff,
        "git_diff_a": patch_a,
        "git_diff_b": patch_b,
        "git_patch_diff": patch_diff,
        "git_summary": " | ".join(parts),
    }
