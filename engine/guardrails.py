"""Workspace observation, diff collection and recovery. Snapshots never open user files."""
import ctypes
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path

from .project_profile import (is_cloud_root, is_protected_read_file, relative_name,
                             validate_write_paths)


def _git(folder, *args, check=True):
    return subprocess.run(["git", "--no-optional-locks", "-C", str(folder), *args],
                          capture_output=True, check=check, env={**os.environ, "LC_ALL": "C"})


def _git_root(folder):
    if not shutil.which("git"):
        if any((d / ".git").exists() for d in (folder, *folder.parents)):
            raise ValueError("Git is required to inspect this repository")
        return None
    result = _git(folder, "rev-parse", "--show-toplevel", check=False)
    if result.returncode and b"not a git repository" not in result.stderr.lower():
        raise ValueError(result.stderr.decode(errors="replace").strip())
    return None if result.returncode else Path(os.fsdecode(result.stdout.rstrip(b"\r\n"))).resolve()


def _status(root):
    return _git(root, "status", "--porcelain", "-uall", "-z").stdout


def snapshot_root(folder):
    """Return the authoritative coordinate root used by snapshot() (git toplevel if in git, else folder)."""
    resolved = Path(folder).resolve(strict=True)
    return _git_root(resolved) or resolved


def detect_workspace_kind(folder):
    folder = Path(folder).resolve(strict=True)
    root = _git_root(folder)
    cloud = any(is_cloud_root(p) for p in (folder, *folder.parents))
    return {"kind": "git" if root else ("onedrive" if cloud else "directory"),
            "root": str(root or folder), "oneDrive": cloud, "dirty": bool(root and _status(root))}


def cloud_placeholder(path):
    if os.name != "nt":
        return False
    value = ctypes.windll.kernel32.GetFileAttributesW(str(path))
    return value != -1 and bool(value & (0x00400000 | 0x00040000 | 0x1000))


_CONFLICT = re.compile(r"conflicted copy|conflict(?:ing)? copy|冲突副本|[- ](?:desktop|laptop)-[a-z0-9]+(?=\.)", re.I)
_SKIP = {".git", "node_modules", "__pycache__", ".venv"}


def _metadata(path):
    try:
        s = path.lstat()
        return [s.st_size, s.st_mtime_ns]
    except FileNotFoundError:
        return None


def _inventory(path, root, files):
    if path.name.casefold() in _SKIP or _CONFLICT.search(path.name) or cloud_placeholder(path):
        return
    try:
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode) and not getattr(info, "st_file_attributes", 0) & 0x400:
            for entry in path.iterdir():
                _inventory(entry, root, files)
        else:
            files[path.relative_to(root).as_posix()] = [info.st_size, info.st_mtime_ns]
    except FileNotFoundError:
        pass


def snapshot(folder, scope_paths=None):
    folder = Path(folder).resolve(strict=True)
    root = _git_root(folder)
    files = {}
    if root:
        head = _git(root, "rev-parse", "--verify", "HEAD", check=False)
        entries = iter(_status(root).split(b"\0"))
        for entry in entries:
            if not entry:
                continue
            flags, name = entry[:2].decode("ascii"), os.fsdecode(entry[3:])
            files[name] = [flags, _metadata(root / name)]
            if "R" in flags or "C" in flags:
                old = os.fsdecode(next(entries))
                files[old] = ["source", _metadata(root / old)]
        # Independently snapshot .aox/ metadata (including gitignored files like .aox/run.log)
        aox_files = {}
        seen_aox = set()
        for base in (root, folder):
            aox_dir = base / ".aox"
            if aox_dir.exists() and str(aox_dir) not in seen_aox:
                seen_aox.add(str(aox_dir))
                _inventory(aox_dir, root, aox_files)
        return {"kind": "git", "root": str(root), "head": head.stdout.decode().strip(), "files": files, "aoxFiles": aox_files}
    paths = [folder / relative_name(p) for p in scope_paths] if scope_paths else [folder]
    for path in paths:
        if not path.resolve().is_relative_to(folder):
            raise ValueError("Snapshot path escapes folder")
        _inventory(path, folder, files)
    return {"kind": "directory", "root": str(folder), "files": files}


def changed_paths(before, after):
    if any(before.get(k) != after.get(k) for k in ("kind", "root", "head")):
        return ["<workspace baseline>"]
    a, b = before["files"], after["files"]
    diff = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
    aa, ba = before.get("aoxFiles") or {}, after.get("aoxFiles") or {}
    diff |= {k for k in aa.keys() | ba.keys() if aa.get(k) != ba.get(k)}
    return sorted(diff)


def collect_diff(folder, diff_base=None, project_profile=None):
    folder = Path(folder).resolve(strict=True)
    root = _git_root(folder)
    if not root:
        return {"diff": "", "path": None, "bytes": 0, "git": False}
    prefix = Path(getattr(project_profile, "root", root)).relative_to(root).as_posix()
    excludes = []
    for pattern in (project_profile or {}).get("protected_read_globs", []):
        pattern = relative_name(pattern, patterns=True)
        if "/" not in pattern:
            pattern = "**/" + pattern
        excludes.append(":(top,exclude,glob,icase)" + (prefix + "/" if prefix != "." else "") + pattern)
    head = _git(root, "rev-parse", "--verify", "HEAD", check=False)
    rev = ["HEAD"] if head.returncode == 0 else []
    if diff_base:
        # Resolve a single user-supplied revision before constructing the range.
        base = _git(root, "rev-parse", "--verify", "--end-of-options", diff_base + "^{commit}")
        rev = [base.stdout.decode().strip() + "...HEAD"]
    limit = 60 * 1024
    # Stream subprocess output so large patches never accumulate in Python memory.
    with tempfile.TemporaryFile() as stream:
        def append(args, permitted):
            result = subprocess.run(["git", "--no-optional-locks", "-C", str(root), *args],
                                    stdout=stream, stderr=subprocess.PIPE)
            if result.returncode not in permitted:
                raise ValueError(result.stderr.decode(errors="replace"))
        flags = ["--no-ext-diff", "--no-textconv"]
        if not rev:
            append(["diff", "--cached", *flags, "--", ".", *excludes], {0})
        append(["diff", *flags, *rev, "--", ".", *excludes], {0})
        names = _git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", ".", *excludes).stdout
        for entry in filter(None, names.split(b"\0")):
            name = os.fsdecode(entry)
            path = root / name
            protected_root = getattr(project_profile, "root", root)
            if path.is_relative_to(protected_root) and is_protected_read_file(
                    path.relative_to(protected_root).as_posix(), project_profile):
                continue
            if not path.is_dir() and not cloud_placeholder(path):
                append(["diff", "--no-index", *flags, "--", "/dev/null", name], {0, 1})
        size = stream.seek(0, 2)
        stream.seek(0)
        if size <= limit:
            return {"git": True, "diff": stream.read().decode("utf-8", "replace"), "bytes": size, "path": None}
        with tempfile.NamedTemporaryFile(prefix="aox-diff-", suffix=".patch", delete=False) as output:
            shutil.copyfileobj(stream, output)
        return {"git": True, "diff": "", "bytes": size, "path": output.name}


def check_recovery(paths, base_dir=None):
    result = []
    for name in paths:
        path = Path(base_dir or ".") / name
        if not path.is_file():
            result.append({"path": str(name), "exists": path.exists(), "file": False})
            continue
        info = path.stat()
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        age = time.time() - info.st_mtime
        result.append({"path": str(name), "exists": True, "file": True, "bytes": info.st_size,
                       "sha256": digest.hexdigest(), "mtime": info.st_mtime, "recentChange": age < 120})
    return result


def format_acp_ascii(raw_text_or_obj):
    if isinstance(raw_text_or_obj, (str, bytes)):
        raw = raw_text_or_obj
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8-sig")
        raw_text_or_obj = json.loads(raw.lstrip("\ufeff"))
    return json.dumps(raw_text_or_obj, ensure_ascii=True, separators=(",", ":"))
