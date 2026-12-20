"""Minimal registry loader, policy guardrails, CLI discovery, and single-source brain-family inference."""
import copy
import glob
import json
import os
import re
import shutil
from pathlib import Path

from . import ROOT
from .state import atomic_json, file_lock, state_dir


class PolicyError(Exception):
    pass


_ALLOWED_POLICY_SCHEMAS = frozenset({"aox-user-policy/5", "aox-user-policy/4"})
_PRESET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _deep_merge(base, overlay):
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _validate_policy_doc(doc):
    if not isinstance(doc, dict):
        raise ValueError("Policy document must be a JSON object")
    schema = doc.get("schema")
    if schema is not None and schema not in _ALLOWED_POLICY_SCHEMAS:
        raise ValueError(f"Unsupported user policy schema: {schema!r}")
    policies = doc.get("policies")
    if policies is not None:
        if not isinstance(policies, dict):
            raise ValueError("Policy 'policies' field must be an object")
        for list_key in ("forbiddenDrivers", "forbiddenCliIds"):
            val = policies.get(list_key)
            if val is not None and (not isinstance(val, list) or not all(isinstance(x, str) for x in val)):
                raise ValueError(f"Policy '{list_key}' must be a list of strings")
        allowlist = policies.get("driverModelAllowlist")
        if allowlist is not None:
            if not isinstance(allowlist, dict) or any(
                not isinstance(k, str) or not isinstance(v, list) or not all(isinstance(m, str) for m in v)
                for k, v in allowlist.items()
            ):
                raise ValueError("Policy 'driverModelAllowlist' must map channel strings to lists of model strings")
        max_p = policies.get("maxParallel")
        if max_p is not None:
            if not isinstance(max_p, dict) or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in max_p.values()
            ):
                raise ValueError("Policy 'maxParallel' values must be positive integers")


def load_registry(root=ROOT, policy=True):
    reg = _read_json(Path(root) / "registry/providers.json")
    reg["activePreset"] = None
    if policy:
        policy_path = state_dir() / "policy.json"
        if policy_path.is_file():
            doc = _read_json(policy_path)
            _validate_policy_doc(doc)
            overlay = {
                k: v for k, v in doc.items()
                if k in {"policies", "localEndpoints", "localPreferences", "brainFamilies", "familyTraits"}
            }
            reg = _deep_merge(reg, overlay)
            reg["activePreset"] = doc.get("id") or "custom"
    return reg


def list_presets(root=ROOT):
    folder = Path(root) / "presets"
    if not folder.is_dir():
        return []
    rows = []
    for path in sorted(folder.glob("*.json")):
        doc = _read_json(path)
        rows.append({
            "id": doc.get("id", path.stem),
            "title": doc.get("title", ""),
            "description": doc.get("description", ""),
            "path": str(path),
        })
    return rows


def apply_preset(name_or_path, root=ROOT):
    candidate = Path(name_or_path).expanduser()
    if candidate.is_file():
        doc = _read_json(candidate)
    else:
        if not _PRESET_ID_RE.fullmatch(str(name_or_path)):
            raise ValueError(f"Invalid preset name or missing file: {name_or_path!r}")
        path = Path(root) / "presets" / f"{name_or_path}.json"
        if not path.is_file():
            raise ValueError(f"Unknown preset: {name_or_path!r}")
        doc = _read_json(path)
    _validate_policy_doc(doc)
    folder = state_dir()
    with file_lock(folder / ".policy.lock"):
        atomic_json(folder / "policy.json", doc)
    return {"activePreset": doc.get("id") or Path(name_or_path).stem, "policyPath": str(folder / "policy.json")}


def clear_preset():
    folder = state_dir()
    path = folder / "policy.json"
    with file_lock(folder / ".policy.lock"):
        removed = path.exists()
        path.unlink(missing_ok=True)
    return {"cleared": removed, "policyPath": str(path)}


def canonical_channel(raw, registry=None):
    if not raw or not isinstance(raw, str):
        return ""
    low = raw.strip().casefold()
    if not low:
        return ""
    aliases = (registry or {}).get("channelAliases") or {}
    return str(aliases.get(low, low)).strip().casefold()


def channel_capability(channel, registry=None, *, driver=None):
    caps = (registry or {}).get("channelCapabilities") or {}
    for raw in (channel, driver):
        if not raw:
            continue
        canon = canonical_channel(raw, registry)
        meta = caps.get(canon)
        if isinstance(meta, dict):
            return {
                "channel": canon,
                "nativeBrains": list(meta.get("nativeBrains") or []),
                "proxyShell": bool(meta.get("proxyShell", False)),
                "webTool": str(meta.get("webTool") or "unknown"),
                "quotaScope": str(meta.get("quotaScope") or "model"),
                "specialties": list(meta.get("specialties") or []),
                "bestFor": str(meta.get("bestFor") or ""),
                "avoidFor": list(meta.get("avoidFor") or []),
            }
    return {
        "channel": canonical_channel(channel or driver, registry) or "unknown",
        "nativeBrains": [],
        "proxyShell": False,
        "webTool": "unknown",
        "quotaScope": "model",
        "specialties": [],
        "bestFor": "",
        "avoidFor": [],
    }


def family_traits(brain_family, registry=None):
    traits = ((registry or {}).get("familyTraits") or {}).get(str(brain_family or "").strip().casefold())
    if not isinstance(traits, dict):
        return {"specialties": [], "bestFor": "", "avoidFor": []}
    return {
        "specialties": list(traits.get("specialties") or []),
        "bestFor": str(traits.get("bestFor") or ""),
        "avoidFor": list(traits.get("avoidFor") or []),
    }


def effective_traits(channel, brain_family, registry=None, *, driver=None):
    """Merge channel capabilities with model-family traits (taking union of avoidFor so proxy shells never lose guardrails)."""
    cap = channel_capability(channel, registry, driver=driver)
    ft = family_traits(brain_family, registry)
    specs = list(dict.fromkeys([*cap["specialties"], *ft["specialties"]]))
    avoid = list(dict.fromkeys([*cap["avoidFor"], *ft["avoidFor"]]))
    # For proxy shells (e.g. cursor/opencode), prefer the hosted model family's bestFor description when present.
    best_for = ft["bestFor"] if (cap["proxyShell"] and ft["bestFor"]) else (cap["bestFor"] or ft["bestFor"])
    return {**cap, "specialties": specs, "avoidFor": avoid, "bestFor": best_for}


def find_cli_row(raw_cli, registry=None):
    """Resolve CLI catalog row by exact id OR canonical channel alias (e.g. 'cursor' -> 'cursor-grok')."""
    reg = load_registry(policy=False) if registry is None else registry
    raw_low = str(raw_cli or "").strip().casefold()
    canon = canonical_channel(raw_low, reg)
    rows = reg.get("cliCatalog") or []
    for row in rows:
        if str(row.get("id", "")).casefold() == raw_low:
            return row
    for row in rows:
        cid = str(row.get("id", "")).casefold()
        if cid == canon or canonical_channel(cid, reg) == canon:
            return row
    return None


def infer_brain_family(model, *, provider=None, driver=None, cli_id=None, registry=None):
    """Single source of truth for brain-family inference from model ID and channel metadata."""
    reg = load_registry(policy=False) if registry is None else registry
    low = str(model or "").strip().casefold()
    families = reg.get("brainFamilies") or {}
    if low and low not in {"default", "auto", "*"}:
        for family, tokens in families.items():
            for token in tokens:
                tok = str(token).casefold()
                if not tok:
                    continue
                if tok.endswith("-"):
                    if tok in low:
                        return family
                elif re.search(rf"(?:^|[^a-z0-9]){re.escape(tok)}(?:$|[^a-z])", low):
                    return family
                elif len(tok) >= 4 and tok in low:
                    return family
    # Fall back to channel's native brain ONLY for non-proxy single-family channels.
    for raw_ch in (provider, cli_id, driver):
        if not raw_ch:
            continue
        cap = channel_capability(raw_ch, reg)
        if not cap["proxyShell"] and len(cap["nativeBrains"]) == 1:
            return cap["nativeBrains"][0]
    return "unknown"


def check_policy(registry, driver, cli_id, model):
    policies = (registry or {}).get("policies") or {}
    forbidden_drivers = {str(x).casefold() for x in policies.get("forbiddenDrivers") or []}
    forbidden_clis = {str(x).casefold() for x in policies.get("forbiddenCliIds") or []}
    drv_low = str(driver or "").strip().casefold()
    cli_low = str(cli_id or "").strip().casefold()
    drv_canon = canonical_channel(drv_low, registry)
    cli_canon = canonical_channel(cli_low, registry)
    if drv_low in forbidden_drivers or drv_canon in forbidden_drivers:
        raise PolicyError(f"Policy forbids driver {driver!r}")
    if cli_low in forbidden_clis or cli_canon in forbidden_clis:
        raise PolicyError(f"Policy forbids CLI {cli_id!r}")
    allowlist = policies.get("driverModelAllowlist") or {}
    if model != "*":
        model_str = str(model or "").strip()
        model_low = model_str.casefold()
        for key, allowed in allowlist.items():
            k_low = str(key).strip().casefold()
            k_canon = canonical_channel(k_low, registry)
            if k_low in {drv_low, cli_low} or k_canon in {drv_canon, cli_canon}:
                allowed_set = {str(m).strip().casefold() for m in allowed if isinstance(m, str) and m.strip()}
                if not model_low:
                    raise PolicyError(f"Policy restricts {key!r} to {sorted(allowed_set)}, got blank model {model!r}")
                match_forms = {model_low}
                if "/" in model_low:
                    pfx, rest = model_low.split("/", 1)
                    if rest and (
                        pfx in {drv_low, cli_low, drv_canon, cli_canon}
                        or canonical_channel(pfx, registry) in {drv_canon, cli_canon}
                    ):
                        match_forms.add(rest)
                if not (match_forms & allowed_set):
                    raise PolicyError(f"Policy restricts {key!r} to {sorted(allowed_set)}, got {model!r}")
    return True


def _natural_key(path_str):
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", str(path_str))]


def _search_path(env):
    cur = env.get("PATH", "")
    extras = (
        [
            "/opt/homebrew/bin",
            "/usr/local/bin",
            str(Path.home() / ".local/bin"),
            str(Path.home() / ".opencode/bin"),
            str(Path.home() / ".grok/bin"),
            str(Path.home() / ".kimi-code/bin"),
        ]
        if os.name != "nt"
        else [
            str(Path.home() / ".local/bin"),
            str(Path.home() / "AppData/Roaming/npm"),
            str(Path.home() / "bin"),
        ]
    )
    parts = [p for p in cur.split(os.pathsep) if p] + extras
    return os.pathsep.join(dict.fromkeys(parts))


def discover_clis(registry, *, env=None, home=None):
    """Discover installed CLI executables across PATH and standard fallback paths."""
    run_env = os.environ if env is None else env
    search_path = _search_path(run_env)
    home_dir = Path(home).expanduser() if home is not None else Path.home()
    found = {}
    for row in registry.get("cliCatalog") or []:
        cid = row["id"]
        exe = None
        for name in row.get("find") or []:
            hit = shutil.which(name, path=search_path)
            if hit:
                exe = hit
                break
        if exe is None:
            for raw_pat in row.get("paths") or []:
                expanded = str(home_dir / raw_pat[2:]) if raw_pat.startswith("~/") else raw_pat
                matches = [m for m in glob.glob(expanded) if os.path.isfile(m)]
                if matches:
                    matches.sort(key=_natural_key, reverse=True)
                    exe = matches[0]
                    break
        if exe:
            found[cid] = exe
    return found
