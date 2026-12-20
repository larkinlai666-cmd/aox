"""Minimal host-local persistent configuration (never in Git, never in cloud folders).

Stores only four clean machine-specific facts:
  1. interfaces: permanent quota/availability overrides (available | limited | no_quota | disabled)
  2. agents: multi-model ACP shell model registrations (zero API keys)
  3. quotaSensors: read-only local JSON files providing live subscription quota snapshots
  4. preferences: host preferences (autoUpdate: notify | stable | main | off)
"""
import json
import os
import re
import time
from pathlib import Path

from .registry import canonical_channel
from .state import atomic_json, file_lock, state_dir

SCHEMA = "aox-local-config/5"
ACCEPTED_SCHEMAS = frozenset({"aox-local-config/5", "aox-local-config/4"})
VALID_INTERFACE_STATUSES = ("available", "limited", "no_quota", "disabled")
BLOCKING_STATUSES = frozenset({"no_quota", "disabled"})
_STATUS_SEVERITY = {"available": 0, "limited": 1, "no_quota": 2, "disabled": 3}
VALID_AUTO_UPDATE_MODES = ("notify", "stable", "main", "off")

_SELECTOR_RE = re.compile(r"^[\w.*:/@+-]+$")
_SENSOR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")


def config_path():
    return state_dir() / "local_config.json"


def _default_config():
    return {
        "schema": SCHEMA,
        "updatedAt": None,
        "interfaces": {},
        "agents": {},
        "quotaSensors": {},
        "preferences": {
            "autoUpdate": "notify",
        },
    }


def _normalize_config(raw):
    cfg = _default_config()
    if not isinstance(raw, dict):
        return cfg
    schema = raw.get("schema")
    if schema and schema not in ACCEPTED_SCHEMAS:
        raise ValueError(f"Unsupported local_config schema: {schema!r}")
    cfg["updatedAt"] = raw.get("updatedAt")
    if isinstance(raw.get("interfaces"), dict):
        cfg["interfaces"] = {
            k: v for k, v in raw["interfaces"].items()
            if isinstance(k, str) and isinstance(v, dict) and v.get("status") in VALID_INTERFACE_STATUSES
        }
    if isinstance(raw.get("agents"), dict):
        clean_agents = {}
        for cid, items in raw["agents"].items():
            if isinstance(cid, str) and isinstance(items, list):
                rows = [
                    it for it in items
                    if isinstance(it, dict) and isinstance(it.get("model"), str) and it["model"].strip()
                ]
                if rows:
                    clean_agents[cid.strip().casefold()] = rows
        cfg["agents"] = clean_agents
    if isinstance(raw.get("quotaSensors"), dict):
        clean_sensors = {}
        for name, spec in raw["quotaSensors"].items():
            if isinstance(name, str) and isinstance(spec, dict) and isinstance(spec.get("file"), str) and spec["file"].strip():
                clean_sensors[name] = {
                    "file": spec["file"].strip(),
                    "ttlSeconds": int(spec.get("ttlSeconds", 600)) if isinstance(spec.get("ttlSeconds", 600), (int, float)) else 600,
                    "note": str(spec.get("note") or ""),
                    "updatedAt": spec.get("updatedAt"),
                }
        cfg["quotaSensors"] = clean_sensors
    prefs = raw.get("preferences")
    if isinstance(prefs, dict):
        mode = prefs.get("autoUpdate", "notify")
        cfg["preferences"]["autoUpdate"] = mode if mode in VALID_AUTO_UPDATE_MODES else "notify"
    return cfg


def read_local_config():
    path = config_path()
    if not path.exists():
        return _default_config()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as exc:
        raise ValueError(f"Corrupted local_config.json: {exc}") from exc
    return _normalize_config(raw)


def _update_config(mutate):
    folder = state_dir()
    with file_lock(folder / ".local_config.lock"):
        path = folder / "local_config.json"
        if path.is_file():
            raw_old = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(raw_old, dict) and raw_old.get("schema") == "aox-local-config/4":
                bak = folder / "local_config.v4.bak.json"
                if not bak.exists():
                    # Backup failure MUST abort migration to prevent irreversible data loss.
                    atomic_json(bak, raw_old)
                else:
                    try:
                        existing_bak = json.loads(bak.read_text(encoding="utf-8-sig"))
                    except (OSError, ValueError):
                        existing_bak = None
                    if existing_bak != raw_old:
                        ts_ns = time.time_ns()
                        alt_bak = folder / f"local_config.v4.bak.{ts_ns}.json"
                        seq = 1
                        while alt_bak.exists():
                            alt_bak = folder / f"local_config.v4.bak.{ts_ns}.{seq}.json"
                            seq += 1
                        atomic_json(alt_bak, raw_old)
        cfg = read_local_config()
        mutate(cfg)
        cfg["schema"] = SCHEMA
        cfg["updatedAt"] = time.time()
        atomic_json(path, cfg)
        return cfg


def normalize_selector(raw, registry=None):
    text = str(raw or "").strip()
    if not text or not _SELECTOR_RE.fullmatch(text) or ".." in text:
        raise ValueError(f"Invalid interface selector: {raw!r}")
    if "/" not in text:
        ch = canonical_channel(text, registry)
        if not ch or "*" in ch:
            raise ValueError(f"Invalid channel in selector: {raw!r}")
        return f"{ch}/*"
    ch_raw, model = text.split("/", 1)
    ch_raw = ch_raw.strip()
    model = model.strip()
    if ch_raw == "*":
        if not model or model == "*":
            raise ValueError(f"Invalid wildcard selector: {raw!r}")
        return f"*/{model}"
    ch = canonical_channel(ch_raw, registry)
    if not ch or "*" in ch or not model:
        raise ValueError(f"Invalid interface selector: {raw!r}")
    return f"{ch}/{model}"


def set_interface_status(selector, status, *, reason="", registry=None):
    if status not in VALID_INTERFACE_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {VALID_INTERFACE_STATUSES}")
    key = normalize_selector(selector, registry)
    now = time.time()

    def mutate(cfg):
        cfg["interfaces"][key] = {
            "status": status,
            "reason": str(reason or "").strip(),
            "updatedAt": now,
        }

    cfg = _update_config(mutate)
    return key, cfg


def clear_interface_status(selector, *, registry=None):
    key = normalize_selector(selector, registry)
    removed = []

    def mutate(cfg):
        if key in cfg["interfaces"]:
            cfg["interfaces"].pop(key, None)
            removed.append(key)
        else:
            for existing in list(cfg["interfaces"]):
                if existing.casefold() == key.casefold():
                    cfg["interfaces"].pop(existing, None)
                    removed.append(existing)

    cfg = _update_config(mutate)
    return removed, cfg


def interface_status(
    local_cfg, *, provider=None, driver=None, cli_id=None, model=None, registry=None, isolated_instance=False
):
    """Return (status, matched_key, reason) checking exact channel/model before channel/* wildcard.

    When isolated_instance=True (e.g. custom account 'codex_work' with driver='codex'),
    matches ONLY the explicit instance/cliId so it never inherits 'codex/*' overrides.
    """
    interfaces = (local_cfg or {}).get("interfaces") or {}
    if not interfaces:
        return "available", None, ""
    norm_map = {k.casefold(): (k, v) for k, v in interfaces.items() if isinstance(v, dict)}
    channels = []
    sources = (cli_id, provider) if isolated_instance else (cli_id, provider, driver)
    for raw in sources:
        if not raw or not isinstance(raw, str):
            continue
        low = raw.strip().casefold()
        canon = canonical_channel(low, registry)
        for ch in (low, canon):
            if ch and ch not in channels:
                channels.append(ch)
    model_str = str(model or "").strip().casefold()
    wildcards = []
    if model_str and model_str != "*":
        for ch in channels:
            exact = f"{ch}/{model_str}"
            if exact in norm_map:
                orig_k, entry = norm_map[exact]
                return entry["status"], orig_k, entry.get("reason", "")
            if "/" in model_str:
                pfx, rest = model_str.split("/", 1)
                if canonical_channel(pfx, registry) == ch:
                    short_k = f"{ch}/{rest}"
                    if short_k in norm_map:
                        orig_k, entry = norm_map[short_k]
                        return entry["status"], orig_k, entry.get("reason", "")
        # Legacy & cross-channel wildcard model selector: */<model>
        # Collect ALL valid model forms (do NOT early-break) so stricter short-name rules win by severity;
        # only strip a leading prefix when that prefix belongs to the matched channel(s).
        wild_candidates = [f"*/{model_str}"]
        if "/" in model_str:
            pfx, rest = model_str.split("/", 1)
            if rest and (pfx in channels or canonical_channel(pfx, registry) in channels):
                wild_candidates.append(f"*/{rest}")
        for candidate_wild in wild_candidates:
            if candidate_wild in norm_map:
                wildcards.append(norm_map[candidate_wild])
    for ch in channels:
        wild = f"{ch}/*"
        if wild in norm_map:
            wildcards.append(norm_map[wild])
    if wildcards:
        orig_k, entry = max(wildcards, key=lambda item: _STATUS_SEVERITY.get(item[1]["status"], 0))
        return entry["status"], orig_k, entry.get("reason", "")
    return "available", None, ""


def add_agent_model(cli_id, model, *, note="", registry=None):
    cid = canonical_channel(cli_id, registry)
    if not cid or "*" in cid:
        raise ValueError(f"Invalid CLI id: {cli_id!r}")
    mod = str(model or "").strip()
    if not mod or "*" in mod or not _SELECTOR_RE.fullmatch(mod):
        raise ValueError(f"Invalid model id: {model!r}")
    now = time.time()

    def mutate(cfg):
        entries = [e for e in cfg["agents"].get(cid, []) if e.get("model", "").casefold() != mod.casefold()]
        entries.append({"model": mod, "note": str(note or "").strip(), "updatedAt": now})
        cfg["agents"][cid] = entries

    cfg = _update_config(mutate)
    return cid, mod, cfg


def remove_agent_model(cli_id, model, *, registry=None):
    cid = canonical_channel(cli_id, registry)
    mod = str(model or "").strip()
    removed = False

    def mutate(cfg):
        nonlocal removed
        entries = cfg["agents"].get(cid, [])
        kept = [e for e in entries if e.get("model", "").casefold() != mod.casefold()]
        removed = len(kept) < len(entries)
        if kept:
            cfg["agents"][cid] = kept
        else:
            cfg["agents"].pop(cid, None)

    cfg = _update_config(mutate)
    return removed, cfg


def list_agent_models(local_cfg=None, *, cli_id=None, registry=None):
    cfg = read_local_config() if local_cfg is None else local_cfg
    agents = cfg.get("agents") or {}
    if cli_id:
        cid = canonical_channel(cli_id, registry)
        return {cid: list(agents.get(cid, []))}
    return {k: list(v) for k, v in agents.items()}


def set_quota_sensor(name, file_path, *, ttl_seconds=600, note=""):
    clean_name = str(name or "").strip()
    if not _SENSOR_NAME_RE.fullmatch(clean_name):
        raise ValueError(f"Invalid sensor name: {name!r}")
    path_str = str(file_path or "").strip()
    if not path_str or any(ch in path_str for ch in ("\x00", "\r", "\n")):
        raise ValueError(f"Invalid sensor file path: {file_path!r}")
    if not isinstance(ttl_seconds, int) or isinstance(ttl_seconds, bool) or not 30 <= ttl_seconds <= 86400:
        raise ValueError("Sensor ttl_seconds must be an integer in [30, 86400]")
    resolved = str(Path(os.path.expanduser(path_str)).resolve())
    now = time.time()

    def mutate(cfg):
        cfg["quotaSensors"][clean_name] = {
            "file": resolved,
            "ttlSeconds": ttl_seconds,
            "note": str(note or "").strip(),
            "updatedAt": now,
        }

    cfg = _update_config(mutate)
    return clean_name, cfg["quotaSensors"][clean_name], cfg


def remove_quota_sensor(name):
    clean_name = str(name or "").strip()
    removed = False

    def mutate(cfg):
        nonlocal removed
        removed = cfg["quotaSensors"].pop(clean_name, None) is not None

    cfg = _update_config(mutate)
    return removed, cfg


def list_quota_sensors(local_cfg=None):
    cfg = read_local_config() if local_cfg is None else local_cfg
    return dict(cfg.get("quotaSensors") or {})


def set_auto_update_mode(mode):
    val = str(mode or "").strip().casefold()
    if val not in VALID_AUTO_UPDATE_MODES:
        raise ValueError(f"Invalid autoUpdate mode {mode!r}; expected one of {VALID_AUTO_UPDATE_MODES}")

    def mutate(cfg):
        cfg.setdefault("preferences", {})["autoUpdate"] = val

    cfg = _update_config(mutate)
    return val, cfg
