"""Host-local discovery, cooldown and round records. All mutations are serialized."""
import json
import math
import os
import re
import sys
import tempfile
import time
import threading
from contextlib import contextmanager
from pathlib import Path


_ONEDRIVE_ROOT = re.compile(r"onedrive(?:\s*\d+)?(?:\s*[-–—].*)?", re.I)


def is_cloud_root(path):
    if _ONEDRIVE_ROOT.fullmatch(path.name):
        return True
    return any(path == Path(value).resolve() for key, value in os.environ.items()
               if key.casefold() in {"onedrive", "onedrivecommercial", "onedriveconsumer"} and value)


def state_dir():
    folder = _configured_dir().resolve()
    boundaries = {Path(p).resolve() for p in os.environ.get("GIT_CEILING_DIRECTORIES", "").split(os.pathsep) if p}
    ancestors = (folder, *folder.parents)
    if any(is_cloud_root(path) for path in ancestors):
        raise ValueError("AOX state requires a local directory outside OneDrive")
    for path in ancestors:
        if (path / ".git").exists():
            raise ValueError("AOX state requires a directory outside the Git worktree")
        if path in boundaries:
            break
    return folder


def _configured_dir():
    override = os.environ.get("AOX_STATE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "aox"


_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS = {}


def _process_lock(path):
    key = os.path.normcase(str(Path(path).resolve()))
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _process_lock(path):
        with path.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                deadline = time.monotonic() + 30.0
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)


def atomic_write(path, data, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + "-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(name, mode)
        for attempt in range(6):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.025 * (2 ** attempt))
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def read_state():
    result = {"discoveredClis": {}, "cooldowns": {}, "rounds": {}}
    path = state_dir() / "state.json"
    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict) or any(not isinstance(value.get(k, {}), dict) for k in result):
            raise ValueError("Invalid AOX state: " + str(path))
        result.update(value)
    return result


def update_state(mutate):
    folder = state_dir()
    with file_lock(folder / ".state.lock"):
        state = read_state()
        mutate(state)
        atomic_json(folder / "state.json", state)
        return state


_profile_lock = threading.Lock()


def read_machine_profile():
    path = state_dir() / "machine_profile.json"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"observedAt": None, "discoveredClis": {}, "localModels": [], "metrics": {}}


def _update_profile(mutate):
    folder = state_dir()
    with _profile_lock, file_lock(folder / ".machine_profile.lock"):
        profile = read_machine_profile()
        mutate(profile)
        atomic_json(folder / "machine_profile.json", profile)
        return profile


def record_observation(discovered_clis, local_models):
    return _update_profile(lambda p: p.update(observedAt=time.time(), discoveredClis=discovered_clis,
                                               localModels=local_models))


def record_outcome(key, ok, latency_ms, reason=None):
    def update(profile):
        m = profile["metrics"].setdefault(key, dict(calls=0, successes=0, failures=0,
            consecutiveFailures=0, quotaHits=0, timeouts=0, totalLatencyMs=0))
        m["calls"] += 1
        m["successes" if ok else "failures"] += 1
        m["consecutiveFailures"] = 0 if ok else m["consecutiveFailures"] + 1
        m["quotaHits"] += int(reason == "quota")
        m["timeouts"] += int(reason == "timeout")
        m["totalLatencyMs"] += max(0, latency_ms)
        m["avgLatencyMs"] = round(m["totalLatencyMs"] / m["calls"], 2)
        m["lastStatus"] = "success" if ok else reason or "failure"
        m["lastSeenAt"] = time.time()
    _update_profile(update)


VALID_COOLDOWN_SCOPES = frozenset({"model", "brainFamily", "channel"})
_GENERIC_CHANNELS = frozenset({"acp", "acpregistry", "local", "coordinator-native"})

_RETRY_AFTER_PATTERNS = (
    re.compile(
        r"(?:try\s+again|retry|wait|reset(?:s)?|available)\s+(?:in|after)\s+"
        r"(?:(\d+(?:\.\d+)?)\s*(?:hours|hour|hrs|hr|h)(?=\d|\b)(?:\s*(?:,|and)\s*|\s*)?)?"
        r"(?:(\d+(?:\.\d+)?)\s*(?:minutes|minute|mins|min|m)(?=\d|\b)(?:\s*(?:,|and)\s*|\s*)?)?"
        r"(?:(\d+(?:\.\d+)?)\s*(?:seconds|second|secs|sec|s)(?=\d|\b))?",
        re.I,
    ),
    re.compile(
        r"(?:(\d+(?:\.\d+)?)\s*小时\s*)?(?:(\d+(?:\.\d+)?)\s*分钟\s*)?(?:(\d+(?:\.\d+)?)\s*秒)?\s*(?:后(?:重试|恢复|可用|重置))",
        re.I,
    ),
    re.compile(
        r"retry[-_\s]?after\s*[:=]\s*(\d+(?:\.\d+)?)\s*(hours|hour|hrs|hr|h|minutes|minute|mins|min|m|seconds|second|secs|sec|s)?\b",
        re.I,
    ),
)


def parse_retry_after_seconds(text):
    """Extract a bounded retry-after duration (60s..86400s) from provider error output, or None."""
    if not text or not isinstance(text, str):
        return None
    sample = text[:4000]
    for idx, pat in enumerate(_RETRY_AFTER_PATTERNS):
        for m in pat.finditer(sample):
            if idx == 2:
                val = float(m.group(1))
                unit = (m.group(2) or "s").casefold()
                if unit.startswith("h"):
                    total = val * 3600.0
                elif unit.startswith("m"):
                    total = val * 60.0
                else:
                    total = val
            else:
                hrs, mins, secs = m.group(1), m.group(2), m.group(3)
                if not any((hrs, mins, secs)):
                    continue
                total = (float(hrs) * 3600.0 if hrs else 0.0) + (float(mins) * 60.0 if mins else 0.0) + (float(secs) if secs else 0.0)
            if total > 0 and math.isfinite(total):
                return int(max(60, min(86400, round(total))))
    return None


def _canon_channel_safe(channel, registry):
    if not channel:
        return ""
    low = str(channel).strip().casefold()
    if not low:
        return ""
    if registry is None:
        return low
    from .local_config import canonical_channel
    return canonical_channel(low, registry)


def _strip_channel_prefix(channel, model, registry=None):
    low = str(model or "").strip().casefold()
    if "/" not in low:
        return low
    pfx, rest = low.split("/", 1)
    if rest and _canon_channel_safe(pfx, registry) == _canon_channel_safe(channel, registry):
        return rest
    return low


def _is_custom_instance(instance_id, driver_kind, registry=None):
    """True when a T3 providerInstanceId names a distinct custom account (e.g. codex_work with driverKind=codex)."""
    if not instance_id or not driver_kind:
        return False
    inst_low = instance_id.strip().casefold()
    drv_low = driver_kind.strip().casefold()
    if inst_low == drv_low or drv_low in _GENERIC_CHANNELS:
        return False
    if registry is not None:
        if _canon_channel_safe(inst_low, registry) == _canon_channel_safe(drv_low, registry):
            return False
    return True


def _candidate_channels(candidate, registry=None):
    inst = str(candidate.get("providerInstanceId") or "").strip()
    if candidate.get("isolatedInstance") and inst:
        low = inst.casefold()
        result = {low}
        if registry is not None:
            result.add(_canon_channel_safe(low, registry))
        return result

    raw = []
    for field in ("cliId", "providerInstanceId", "provider", "driverKind"):
        val = candidate.get(field)
        if not val or not isinstance(val, str):
            continue
        low = val.strip().casefold()
        if not low:
            continue
        if field == "driverKind" and low in _GENERIC_CHANNELS and any(candidate.get(f) for f in ("cliId", "providerInstanceId", "provider")):
            continue
        raw.append(low)
    result = set(raw)
    if registry is not None:
        for ch in raw:
            if ch not in _GENERIC_CHANNELS:
                result.add(_canon_channel_safe(ch, registry))
    return result


def _candidate_brain_family(candidate, registry=None, *, model_only=False):
    if not model_only:
        fam = candidate.get("brainFamily")
        if isinstance(fam, str) and fam.strip() and fam.strip().casefold() not in {"unknown", "auto", "auto-infer"}:
            return fam.strip().casefold()
    model = candidate.get("model")
    if not model or model == "*":
        return None
    if registry is not None:
        from .planner import infer_brain_family
        inferred = infer_brain_family(
            model,
            provider=None if model_only else (candidate.get("provider") or candidate.get("providerInstanceId")),
            driver=None if model_only else candidate.get("driverKind"),
            cli_id=None if model_only else candidate.get("cliId"),
            registry=registry,
        )
        if inferred and inferred not in {"unknown", "auto"}:
            return inferred.casefold()
    low = str(model).casefold()
    for token, family in (
        ("claude", "claude"), ("opus", "claude"), ("sonnet", "claude"), ("haiku", "claude"), ("fable", "claude"),
        ("gemini", "gemini"), ("gpt-", "openai"), ("o1", "openai"), ("o3", "openai"), ("o4", "openai"),
        ("grok", "grok"), ("kimi", "kimi"), ("k3", "kimi"), ("deepseek", "deepseek"), ("qwen", "qwen"),
    ):
        if token in low:
            return family
    return None


def channel_quota_scope(channel, registry=None, *, driver=None):
    if registry is None:
        return "model"
    caps_map = registry.get("channelCapabilities") or {}
    for ch in (channel, driver):
        if not ch:
            continue
        canon = _canon_channel_safe(ch, registry)
        meta = caps_map.get(canon)
        if isinstance(meta, dict) and meta.get("quotaScope") in VALID_COOLDOWN_SCOPES:
            return meta["quotaScope"]
    return "model"


def cooldown_key(candidate):
    return candidate["cliId"] + "/" + candidate["model"]


def cooldown_entry(candidate, state, *, registry=None, now=None):
    """Return the active cooldown entry matching exact model, brain-family scope, or channel wildcard."""
    cooldowns = (state or {}).get("cooldowns") or {}
    if not cooldowns:
        return None
    ts = time.time() if now is None else now
    ch_set = _candidate_channels(candidate, registry)
    if not ch_set:
        return None
    model = str(candidate.get("model") or "").strip()
    model_low = model.casefold()
    model_cores = {model_low}
    for ch in ch_set:
        model_cores.add(_strip_channel_prefix(ch, model_low, registry))
    fam = _candidate_brain_family(candidate, registry, model_only=True)

    best_entry = None
    best_expiry = 0.0
    for key, entry in cooldowns.items():
        if not isinstance(entry, dict):
            continue
        expires = entry.get("expiresAt", 0)
        if not isinstance(expires, (int, float)) or expires <= ts:
            continue
        if "/" not in key:
            continue
        k_ch, k_rest = key.split("/", 1)
        k_ch_low = k_ch.strip().casefold()
        k_ch_canon = _canon_channel_safe(k_ch_low, registry) if registry is not None else k_ch_low
        if k_ch_low not in ch_set and k_ch_canon not in ch_set:
            continue
        k_rest_low = k_rest.strip().casefold()
        matched = False
        if k_rest_low == "*":
            matched = True
        elif k_rest_low.startswith("family:"):
            target_fam = k_rest_low[7:].strip()
            if target_fam and fam and fam == target_fam:
                matched = True
        elif model_low == "*":
            matched = False
        else:
            k_core = _strip_channel_prefix(k_ch_canon, k_rest_low, registry)
            if k_rest_low in model_cores or k_core in model_cores:
                matched = True
        if matched and expires > best_expiry:
            best_expiry = expires
            best_entry = dict(entry, matchedKey=key)
    return best_entry


def cooling(candidate, state, *, registry=None):
    return cooldown_entry(candidate, state, registry=registry) is not None


def _cooldown_write_keys(candidate, *, registry=None, reason=None, scope=None):
    inst = str(candidate.get("providerInstanceId") or "").strip()
    drv = str(candidate.get("driverKind") or "").strip()
    custom_inst = _is_custom_instance(inst, drv, registry)
    cli = inst if custom_inst else str(candidate.get("cliId") or inst or candidate.get("provider") or "").strip()
    model = str(candidate.get("model") or "*").strip()
    if not cli or "*" in cli:
        raise ValueError(f"Cooldown target requires a concrete channel, not wildcard: {cli!r}")
    canon_ch = _canon_channel_safe(cli, registry) if registry is not None else cli.casefold()
    if not canon_ch or "*" in canon_ch:
        raise ValueError(f"Cooldown target requires a concrete channel, not wildcard: {cli!r}")

    if model.casefold().startswith("family:"):
        fam_explicit = model.split(":", 1)[1].strip().casefold()
        if not fam_explicit or "*" in fam_explicit:
            raise ValueError(f"Invalid brain-family cooldown selector: {cli}/{model}")
        if scope is not None and scope not in ("auto", "brainFamily"):
            raise ValueError(f"Explicit family selector {cli}/{model} requires brainFamily scope")
        return [f"{canon_ch}/family:{fam_explicit}"], "brainFamily"

    if scope is not None and scope != "auto":
        if scope not in VALID_COOLDOWN_SCOPES:
            raise ValueError(f"Invalid cooldown scope {scope!r}; expected one of {sorted(VALID_COOLDOWN_SCOPES)}")
        if model == "*" and scope != "channel":
            raise ValueError(f"Wildcard model selector {cli}/* requires scope='channel', not {scope!r}")
        eff_scope = scope
    elif model == "*":
        eff_scope = "channel"
    elif reason == "quota" and registry is not None:
        eff_scope = channel_quota_scope(canon_ch, registry, driver=drv or candidate.get("provider"))
    else:
        eff_scope = "model"

    keys = []
    if model and model != "*":
        keys.append(f"{cli}/{model}")
    if eff_scope == "channel":
        wild = f"{canon_ch}/*"
        if wild not in keys:
            keys.append(wild)
    elif eff_scope == "brainFamily":
        # Infer from model name ONLY so unknown models on multi-model shells (e.g. antigravity/glm-4.6)
        # fall back to model-level cooldown rather than accidentally tripping family:gemini.
        fam = _candidate_brain_family(candidate, registry, model_only=True)
        if fam:
            fkey = f"{canon_ch}/family:{fam}"
            if fkey not in keys:
                keys.append(fkey)
        else:
            eff_scope = "model"
    if not keys:
        keys.append(f"{canon_ch}/*")
    return keys, eff_scope


def set_cooldown(candidate, reason, seconds, *, registry=None, scope=None, note=""):
    if not isinstance(seconds, (int, float)) or not math.isfinite(seconds):
        raise ValueError("Cooldown seconds must be a finite number")
    keys, eff_scope = _cooldown_write_keys(candidate, registry=registry, reason=reason, scope=scope)
    source_model = str(candidate.get("model") or "*")

    def apply(state):
        now = time.time()
        expiry = now + seconds
        for key in keys:
            if expiry > state["cooldowns"].get(key, {}).get("expiresAt", 0):
                entry = {
                    "reason": reason,
                    "expiresAt": expiry,
                    "setAt": now,
                    "scope": eff_scope,
                    "sourceModel": source_model,
                }
                if note:
                    entry["note"] = note
                state["cooldowns"][key] = entry

    update_state(apply)
    return {"keys": keys, "scope": eff_scope, "reason": reason, "seconds": seconds}


def active_cooldowns(state=None, *, now=None):
    st = read_state() if state is None else state
    ts = time.time() if now is None else now
    out = {}
    for key, entry in (st.get("cooldowns") or {}).items():
        if not isinstance(entry, dict):
            continue
        expires = entry.get("expiresAt", 0)
        if isinstance(expires, (int, float)) and expires > ts:
            out[key] = {
                **entry,
                "remainingSeconds": max(1, int(round(expires - ts))),
            }
    return out


def clear_cooldown(selector=None, *, registry=None):
    """Clear matching cooldown entries (None/'*' clears all; 'codex' or 'codex/*' clears whole channel)."""
    removed = []
    remaining = {}

    def apply(state):
        nonlocal removed, remaining
        now = time.time()
        cooldowns = state.setdefault("cooldowns", {})
        if selector is None or str(selector).strip() in {"", "*"}:
            removed = sorted(cooldowns.keys())
            cooldowns.clear()
            remaining = {}
            return
        raw = str(selector).strip()
        if "/" in raw:
            sel_ch, sel_rest = raw.split("/", 1)
            sel_ch = sel_ch.strip().casefold()
            sel_rest = sel_rest.strip().casefold()
        else:
            sel_ch = raw.casefold()
            sel_rest = "*"
        sel_canon = _canon_channel_safe(sel_ch, registry) if registry is not None else sel_ch
        sel_core = _strip_channel_prefix(sel_canon, sel_rest, registry)
        to_del = []
        for key in list(cooldowns.keys()):
            if "/" not in key:
                continue
            k_ch, k_rest = key.split("/", 1)
            k_ch_low = k_ch.strip().casefold()
            k_ch_canon = _canon_channel_safe(k_ch_low, registry) if registry is not None else k_ch_low
            if k_ch_low != sel_ch and k_ch_canon != sel_canon:
                continue
            k_rest_low = k_rest.strip().casefold()
            if sel_rest == "*":
                to_del.append(key)
            elif sel_rest.startswith("family:"):
                target_fam = sel_rest[7:].strip()
                if k_rest_low == sel_rest:
                    to_del.append(key)
                elif target_fam and not k_rest_low.startswith("family:") and k_rest_low != "*":
                    if _candidate_brain_family({"cliId": k_ch_canon, "model": k_rest_low}, registry, model_only=True) == target_fam:
                        to_del.append(key)
            else:
                k_core = _strip_channel_prefix(k_ch_canon, k_rest_low, registry)
                if k_rest_low == sel_rest or k_core == sel_core:
                    to_del.append(key)
        for key in to_del:
            cooldowns.pop(key, None)
        removed = sorted(to_del)
        remaining = active_cooldowns(state, now=now)

    update_state(apply)
    return {"removedKeys": removed, "remainingActive": remaining}


def record_round(key, result):
    update_state(lambda state: state["rounds"].update({key: result}))
