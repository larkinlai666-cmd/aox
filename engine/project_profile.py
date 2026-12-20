"""Bounded project discovery and path-based write ownership checks."""
import fnmatch
import json
import os
import re
from pathlib import Path, PurePosixPath

from .registry import PolicyError, load_registry
from .state import is_cloud_root


class Profile(dict):
    def __init__(self, root, values=None, rules=""):
        super().__init__(values or {})
        self.root = Path(root).resolve()
        self.rules = rules


MACHINE_PATH = re.compile(r"(?:(?<![\w])[a-zA-Z]:[\\/]|/(?:Users|home)/[^/\s]+/)", re.I)


def relative_name(value, patterns=False):
    if not isinstance(value, str) or not value.strip():
        raise PolicyError("Paths must be nonempty relative strings")
    value = value.replace("\\", "/").rstrip("/")
    parts = value.split("/")
    if (not value or value.startswith("/") or ":" in value or "\0" in value
            or any(p in {"", ".", ".."} or p.endswith((".", " ")) for p in parts)
            or (not patterns and any(c in value for c in "*?["))):
        raise PolicyError(f"Invalid relative path: {value!r}")
    return value


def load_profile(folder, registry=None):
    start = Path(folder).resolve()
    for root in (start, *start.parents):
        if is_cloud_root(root) or root == root.parent:
            break
        config = root / ".aox/profile.json"
        if config.is_file():
            if config.resolve() != config:
                raise PolicyError("Linked project configuration crosses the discovery boundary")
            raw = config.read_text(encoding="utf-8-sig")
            data = json.loads(raw)
            policy = (registry or load_registry())["policies"]
            if not isinstance(data, dict) or set(data) - set(policy["projectProfileAllowedKeys"]):
                raise PolicyError("Unknown/forbidden project profile keys")
            if "schema" in data and data["schema"] != "aox-project-profile/4":
                raise PolicyError("Unsupported project profile schema")
            for key, value in data.items():
                if key in {"schema", "id", "title"}:
                    valid = isinstance(value, str)
                elif key in {"clone_forbidden", "allow_non_git_parallel_docs"}:
                    valid = isinstance(value, bool)
                else:
                    valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
                if not valid:
                    raise PolicyError(f"Invalid project profile field {key}")
            for key in ("readonly_paths", "protected_read_globs", "shared_ledgers"):
                for name in data.get(key, []):
                    relative_name(name, patterns=True)
            rules_path = config.with_name("rules.md")
            if rules_path.resolve() != rules_path:
                raise PolicyError("Linked project rules cross the discovery boundary")
            rules = rules_path.read_text(encoding="utf-8-sig") if rules_path.is_file() else ""
            if MACHINE_PATH.search(json.dumps(data, ensure_ascii=False)) or MACHINE_PATH.search(rules):
                raise PolicyError("Machine-specific absolute path in project configuration")
            return Profile(root, data, rules)
        if (root / ".git").exists():
            break
    return Profile(start)


def _matches(path, patterns, *, descendants=False, basename=False):
    parts = PurePosixPath(relative_name(str(path))).as_posix().casefold().split("/")
    for pattern in patterns:
        terms = relative_name(pattern, patterns=True).casefold().split("/")
        if basename and len(terms) == 1 and any(fnmatch.fnmatchcase(p, terms[0]) for p in parts):
            return True
        # Reachable glob positions after consuming each component. A completed
        # pattern also protects its subtree. ** consumes zero or more segments.
        positions = {0}
        for index in range(len(parts) + 1):
            for pos in range(len(terms)):
                if pos in positions and terms[pos] == "**":
                    positions.add(pos + 1)
            if len(terms) in positions or (index == len(parts) and descendants and positions):
                return True
            if index < len(parts):
                positions = {pos if terms[pos] == "**" else pos + 1 for pos in positions
                             if terms[pos] == "**" or fnmatch.fnmatchcase(parts[index], terms[pos])}
    return False


def is_aox_meta_path(path):
    parts = PurePosixPath(relative_name(str(path))).as_posix().casefold().split("/")
    return any(p in {".git", ".aox"} for p in parts)


def is_readonly_path(path, project_profile=None):
    return is_aox_meta_path(path) or _matches(path, (project_profile or {}).get("readonly_paths", []))


def is_protected_read_file(path, project_profile=None):
    return _matches(path, (project_profile or {}).get("protected_read_globs", []), basename=True)


def is_shared_ledger(path, project_profile=None):
    defaults = load_registry()["policies"]["defaultSharedLedgers"]
    return _matches(path, [*defaults, *(project_profile or {}).get("shared_ledgers", [])], basename=True)


def validate_write_paths(shards, project_profile=None):
    profile = project_profile or {}
    used = []
    for shard in shards:
        paths = shard["writePaths"] if isinstance(shard, dict) else shard
        if not isinstance(paths, list) or not paths:
            raise PolicyError("Each writable shard needs an explicit writePaths list")
        for value in paths:
            name = relative_name(value)
            if is_aox_meta_path(name):
                raise PolicyError("Git and .aox metadata are strictly read-only and outside shard ownership")
            root = getattr(project_profile, "root", None)
            if root and Path(root, name).resolve() != Path(root, name):
                raise PolicyError(f"Linked write path: {name}")
            target = Path(root, name) if root else None
            directory = target.is_dir() if target and target.exists() else not PurePosixPath(name).suffix
            if directory and target and target.is_dir():
                ledger_names = {n.casefold() for n in load_registry()["policies"]["defaultSharedLedgers"]}
                for _, _, children in os.walk(target, followlinks=False):
                    if any(child.casefold() in ledger_names for child in children):
                        raise PolicyError(f"Write directory contains a shared ledger: {name}")
            restrictions = [*profile.get("readonly_paths", []), *profile.get("shared_ledgers", []),
                            *profile.get("protected_read_globs", [])]
            literal = [rule for rule in restrictions if not any(c in rule for c in "*?[")]
            if (is_shared_ledger(name, profile) or is_protected_read_file(name, profile)
                    or _matches(name, restrictions, descendants=directory) or _matches(name, literal, descendants=True)):
                raise PolicyError(f"Protected write path: {name}")
            key = name.casefold().split("/")
            if any(old[:len(key)] == key or key[:len(old)] == old for old in used):
                raise PolicyError(f"Overlapping write paths: {name}")
            used.append(key)
    return True
