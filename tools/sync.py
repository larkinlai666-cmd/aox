"""Manifest-owned installation and read-only drift inspection."""
import hashlib
import json
import os
import re
import stat
import sys
from pathlib import Path

from engine import ROOT
from engine.guardrails import cloud_placeholder
from engine.project_profile import relative_name
from engine.state import atomic_json, atomic_write, file_lock, state_dir

FILES = {"SKILL.md", "README.md", "LICENSE"}
TREES = {"registry", "modes", "engine", "tools", "bin", "presets"}
EXCLUDE = {"__pycache__", ".git", ".github", "tests", "node_modules", ".venv"}
MANIFEST = ".aox-sync-manifest.json"
LEGACY_V3_FILES = (
    "references/cross_device_invocation.md",
    "references/work_order_templates.md",
    "scripts/aox_preflight.py",
    "tests/test_aox_preflight.py",
)


def _managed(name):
    parts = relative_name(name).split("/")
    return (not any(p in EXCLUDE for p in parts) and not name.endswith((".pyc", ".pyo"))
            and (name in FILES or (len(parts) > 1 and parts[0] in TREES)))


def _safe(root, name):
    path = root / relative_name(name)
    if path.resolve() != path:
        raise ValueError(f"Refusing linked installation path: {path}")
    return path


def _hash(path):
    if cloud_placeholder(path):
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _prune_empty_parents(path, stop_root):
    parent = path.parent
    while parent != stop_root and parent.is_relative_to(stop_root):
        try:
            parent.rmdir()
        except OSError:
            break
        parent = parent.parent


def payload(root):
    root = Path(root).resolve()
    result = {name: _hash(_safe(root, name)) for name in FILES}
    for tree in sorted(TREES):
        for path in _safe(root, tree).rglob("*"):
            name = path.relative_to(root).as_posix()
            if _managed(name) and _safe(root, name).is_file():
                result[name] = _hash(path)
    return result


def standard_targets(home=None):
    home = Path(home or Path.home())
    targets = [home / path / "aox" for path in (".agents/skills", ".codex/skills", ".gemini/config/skills")]
    # Mature desktop hosts: automatically included when that host's config root exists on this machine.
    for host_root, rel_skills in (
        (".gemini/antigravity", ".gemini/antigravity/skills"),
        (".claude", ".claude/skills"),
        (".config/opencode", ".config/opencode/skills"),
    ):
        if (home / host_root).is_dir():
            targets.append(home / rel_skills / "aox")
    providers = home / ".t3/userdata/providers/antigravity"
    targets += [p / "config/skills/aox" for p in sorted(providers.glob("*")) if p.is_dir()]
    return targets


_STANDARD_SKILL_PARENTS = (
    ".agents/skills",
    ".codex/skills",
    ".gemini/config/skills",
    ".gemini/antigravity/skills",
    ".claude/skills",
    ".config/opencode/skills",
)


def _allowed_standard_parents(home_root):
    allowed = set()
    for rel in _STANDARD_SKILL_PARENTS:
        p = home_root / rel
        if p.resolve() == p:
            allowed.add(os.path.normcase(str(p)))
    t3_base = home_root / ".t3/userdata/providers/antigravity"
    if t3_base.is_dir() and t3_base.resolve() == t3_base:
        for prov in sorted(t3_base.glob("*")):
            if not prov.is_dir() or prov.resolve() != prov:
                continue
            skills = prov / "config/skills"
            if skills.resolve() == skills:
                allowed.add(os.path.normcase(str(skills)))
    return allowed


def _roots(standard, extra, *, home=None):
    home_root = Path(home or Path.home()).resolve()
    allowed_parents = _allowed_standard_parents(home_root)
    result = []
    seen = set()
    for p in standard:
        path = Path(p).expanduser().absolute()
        if path.is_symlink():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(home_root):
            continue
        if resolved.name.casefold() != "aox":
            continue
        if os.path.normcase(str(resolved.parent)) not in allowed_parents:
            continue
        key = os.path.normcase(str(resolved))
        if key not in seen:
            seen.add(key)
            result.append(resolved)
    for p in extra:
        path = Path(p).expanduser().absolute()
        key = os.path.normcase(str(path))
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def _manifest(path):
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict) or not isinstance(value.get("files"), dict):
        raise ValueError(f"Invalid sync manifest: {path}")
    for name in value["files"]:
        if not _managed(name):
            raise ValueError(f"Foreign manifest entry: {name}")
    return value


def _version(root):
    return json.loads((root / "registry/providers.json").read_text(encoding="utf-8-sig"))["version"]


def sync(targets=(), apply=False, *, source=ROOT, home=None):
    source = Path(source).resolve()
    files, version = payload(source), _version(source)
    known = [p for p in standard_targets(home) if p.parent.is_dir() or p.parent.parent.is_dir()]
    results = []
    for dest in _roots(known, targets, home=home):
        if dest.resolve() != dest or dest == source or dest.is_relative_to(source) or source.is_relative_to(dest):
            raise ValueError(f"Linked or overlapping distribution root: {dest}")
        if dest.exists() and not dest.is_dir():
            raise ValueError(f"Target is not a directory: {dest}")
        def operations():
            manifest = _safe(dest, MANIFEST)
            had_manifest = manifest.exists()
            old = _manifest(manifest).get("files", {})
            case_insensitive = os.name == "nt" or sys.platform == "darwin"
            new_norm = {n.casefold() for n in files} if case_insensitive else set(files)
            remove = sorted(
                n for n in (set(old) - files.keys())
                if (n.casefold() if case_insensitive else n) not in new_norm
            )
            legacy_remove = []
            if not had_manifest and (dest / "SKILL.md").is_file():
                for rel in LEGACY_V3_FILES:
                    if (_safe(dest, rel)).is_file():
                        legacy_remove.append(rel)
            changed = []
            for name, digest in sorted(files.items()):
                path = _safe(dest, name)
                if not path.is_file() or cloud_placeholder(path) or _hash(path) != digest:
                    changed.append(name)
            if apply:
                for name in changed:
                    src = _safe(source, name)
                    data = src.read_bytes()
                    if hashlib.sha256(data).hexdigest() != files[name]:
                        raise ValueError(f"Source changed during distribution: {name}")
                    mode = stat.S_IMODE(src.stat().st_mode) | (0o111 if name.endswith(".sh") else 0)
                    atomic_write(_safe(dest, name), data, mode)
                for name in [*remove, *legacy_remove]:
                    target = _safe(dest, name)
                    target.unlink(missing_ok=True)
                    _prune_empty_parents(target, dest)
                atomic_json(manifest, {"version": version, "files": files})
            return {"path": str(dest), "changed": changed, "removed": [*remove, *legacy_remove], "applied": apply}
        if apply:
            lock = hashlib.sha256(os.path.normcase(str(dest)).encode()).hexdigest()
            with file_lock(state_dir() / ("sync-" + lock + ".lock")):
                results.append(operations())
        else:
            results.append(operations())
    return results


def _scan(folder):
    for parent, dirs, names in os.walk(folder, followlinks=False):
        root = Path(parent)
        dirs[:] = [n for n in dirs if n not in EXCLUDE and not (root / n).is_symlink()
                   and (root / n).resolve() == root / n and not cloud_placeholder(root / n)]
        if "SKILL.md" in names:
            skill = root / "SKILL.md"
            if root.name.casefold() == "aox":
                yield root
                dirs.clear()
            elif not cloud_placeholder(skill) and re.search(
                r"(?m)^name:\s*['\"]?aox['\"]?\s*$",
                skill.read_text(encoding="utf-8-sig", errors="replace")[:4096],
            ):
                yield root
                dirs.clear()


def doctor(targets=(), scan_dirs=(), *, source=ROOT, home=None):
    source = Path(source).resolve()
    files, version = payload(source), _version(source)
    extra = [*targets, *(p for d in scan_dirs for p in _scan(Path(d).resolve()))]
    reports = []
    for path in _roots(standard_targets(home), extra, home=home):
        row = {"path": str(path), "expectedVersion": version, "installedVersion": None, "differences": []}
        if not path.exists():
            status = "MISSING"
        elif path == source:
            row["installedVersion"] = version
            status = "IN_SYNC"
        elif path.resolve() != path:
            status = "DRIFTED"
            row["differences"].append("linked installation")
        elif not (path / MANIFEST).exists():
            status = "LEGACY_SHADOW" if (path / "SKILL.md").exists() else "MISSING"
        else:
            try:
                manifest = _manifest(_safe(path, MANIFEST))
                row["installedVersion"] = manifest.get("version")
                for tree in TREES:
                    for item in _safe(path, tree).rglob("*"):
                        name = item.relative_to(path).as_posix()
                        if _managed(name) and item.is_file() and name not in files:
                            row["differences"].append(name)
                for name, digest in files.items():
                    target = _safe(path, name)
                    if not target.is_file():
                        row["differences"].append(name)
                    elif cloud_placeholder(target):
                        row["differences"].append(f"{name} (cloud placeholder)")
                    elif _hash(target) != digest:
                        row["differences"].append(name)
                if manifest.get("version") != version or manifest.get("files") != files:
                    row["differences"].append(MANIFEST)
            except (ValueError, OSError) as exc:
                row["differences"].append(str(exc))
            status = "DRIFTED" if row["differences"] else "IN_SYNC"
        reports.append(dict(row, status=status))
    return reports
