"""Host-local atomic state, 3-state half-open circuit breakers, and time-decayed event memory."""
import datetime
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path


_ONEDRIVE_ROOT = re.compile(r"onedrive(?:\s*\d+)?(?:\s*[-–—].*)?", re.I)
_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS = {}
_STATE_LOCK = threading.Lock()
_EVENTS_LOCK = threading.Lock()
_PROFILE_LOCK = threading.Lock()

VALID_SCOPES = frozenset({"model", "brainFamily", "channel"})
VALID_OUTCOMES = frozenset({"success", "quota", "timeout", "stalled", "transient", "error", "cancelled"})
_GENERIC_CHANNELS = frozenset({"acp", "acpregistry", "local", "coordinator-native"})
_MAX_EVENT_LINES = 2000

_DEFAULT_CB = {
    "transientSeconds": 180,
    "quotaBackoffSeconds": [900, 1800, 3600, 7200],
    "maxCooldownSeconds": 86400,
    "canaryLeaseSeconds": 120,
    "trackRecordHalfLifeDays": 7.0,
}


def is_cloud_root(path):
    if _ONEDRIVE_ROOT.fullmatch(path.name):
        return True
    return any(
        path == Path(value).resolve()
        for key, value in os.environ.items()
        if key.casefold() in {"onedrive", "onedrivecommercial", "onedriveconsumer"} and value
    )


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

                handle.seek(0)
                if handle.seek(0, os.SEEK_END) == 0:
                    handle.write(b"\0")
                    handle.flush()
                handle.seek(0)
                while True:
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                        break
                    except OSError:
                        time.sleep(0.05)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def atomic_write(path, data, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if os.name != "nt":
            os.chmod(tmp, mode)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_json(path, value, mode=0o600):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"), mode)


def _normalize_state(raw):
    data = raw if isinstance(raw, dict) else {}
    breakers = {}
    # Migrate any legacy v0.6/v0.7 `cooldowns` entries into `breakers` seamlessly.
    for key, entry in (data.get("cooldowns") or {}).items():
        if isinstance(entry, dict) and isinstance(entry.get("expiresAt"), (int, float)):
            breakers[key] = {
                "reason": entry.get("reason", "quota"),
                "scope": entry.get("scope", "model"),
                "sourceModel": entry.get("sourceModel", "*"),
                "setAt": entry.get("setAt", 0),
                "softUntil": entry.get("softUntil", entry["expiresAt"]),
                "expiresAt": entry["expiresAt"],
                "strikes": int(entry.get("strikes", 1)),
                "explicitReset": bool(entry.get("explicitReset", False)),
                **({"note": entry["note"]} if entry.get("note") else {}),
            }
    for key, entry in (data.get("breakers") or {}).items():
        if isinstance(entry, dict):
            breakers[key] = dict(entry)
    sensor_obs = {}
    if isinstance(data.get("sensorObservations"), dict):
        for sk, sv in data["sensorObservations"].items():
            if isinstance(sk, str) and isinstance(sv, (int, float)) and not isinstance(sv, bool) and math.isfinite(sv):
                sensor_obs[sk] = float(sv)
    result = {
        "discoveredClis": dict(data.get("discoveredClis") or {}),
        "breakers": breakers,
        "rounds": dict(data.get("rounds") or {}),
        "sensorObservations": sensor_obs,
    }
    for extra in ("sourceRepo", "pendingSyncRepo"):
        if data.get(extra):
            result[extra] = data[extra]
    return result


def read_state():
    path = state_dir() / "state.json"
    if not path.exists():
        return {"discoveredClis": {}, "breakers": {}, "rounds": {}}
    try:
        return _normalize_state(json.loads(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError):
        return {"discoveredClis": {}, "breakers": {}, "rounds": {}}


def update_state(mutate, *, now=None):
    folder = state_dir()
    with _STATE_LOCK, file_lock(folder / ".state.lock"):
        st = read_state()
        mutate(st)
        # Prune hard-expired breakers on write, ALWAYS respecting active canary leases!
        ts = time.time() if now is None else float(now)
        st["breakers"] = {
            k: v for k, v in (st.get("breakers") or {}).items()
            if isinstance(v, dict)
            and max(
                float(v.get("expiresAt", 0) or 0) if isinstance(v.get("expiresAt"), (int, float)) else 0.0,
                float(v.get("canaryLeaseUntil", 0) or 0) if isinstance(v.get("canaryLeaseUntil"), (int, float)) else 0.0,
            ) > ts
        }
        atomic_json(folder / "state.json", st)
        return st


def read_machine_profile():
    path = state_dir() / "machine_profile.json"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, ValueError):
        return {"observedAt": None, "discoveredClis": {}, "localModels": []}


def record_observation(discovered_clis, local_models):
    folder = state_dir()
    with _PROFILE_LOCK, file_lock(folder / ".machine_profile.lock"):
        profile = read_machine_profile()
        profile.update(observedAt=time.time(), discoveredClis=discovered_clis, localModels=local_models)
        atomic_json(folder / "machine_profile.json", profile)
        return profile


# ---------------------------------------------------------------------------
# Reset-Time Parser (supports BOTH relative durations AND absolute clock times)
# ---------------------------------------------------------------------------

_REL_PATTERNS = (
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

_ABS_CLOCK_RE = re.compile(
    r"(?:try\s+again|retry|reset(?:s)?|available|until)\s+(?:at|after|on)?\s*"
    r"(?:[A-Za-z]{3,9}\s+\d{1,2}(?:st|nd|rd|th)?,?\s+)?"
    r"(\d{1,2})(?::(\d{2}))?(?::(\d{2}))?\s*(am|pm)?\s*(utc|gmt|z)?\b",
    re.I,
)
_ZH_CLOCK_RE = re.compile(
    r"(?:于|到|在)?\s*(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(?:UTC|GMT)?\s*(?:后)?(?:重置|恢复|重试|可用)",
    re.I,
)


def parse_retry_after(text, *, now=None):
    """Parse bounded (seconds, source) from relative durations OR absolute clock reset hints.

    Returns (int_seconds, 'relative' | 'clock') or (None, None).
    """
    if not text or not isinstance(text, str):
        return None, None
    sample = text[:4000]
    for idx, pat in enumerate(_REL_PATTERNS):
        for m in pat.finditer(sample):
            if idx == 2:
                val = float(m.group(1))
                unit = (m.group(2) or "s").casefold()
                total = val * 3600.0 if unit.startswith("h") else (val * 60.0 if unit.startswith("m") else val)
            else:
                hrs, mins, secs = m.group(1), m.group(2), m.group(3)
                if not any((hrs, mins, secs)):
                    continue
                total = (
                    (float(hrs) * 3600.0 if hrs else 0.0)
                    + (float(mins) * 60.0 if mins else 0.0)
                    + (float(secs) if secs else 0.0)
                )
            if total > 0 and math.isfinite(total):
                return int(max(60, min(86400, round(total)))), "relative"

    ts = time.time() if now is None else float(now)
    for pat, is_zh in ((_ABS_CLOCK_RE, False), (_ZH_CLOCK_RE, True)):
        for m in pat.finditer(sample):
            hour = int(m.group(1))
            minute = int(m.group(2) or 0)
            second = int(m.group(3) or 0)
            ampm = (m.group(4) or "").casefold() if not is_zh else ""
            tz_tok = (m.group(5) or "").casefold() if not is_zh else ("utc" if "utc" in m.group(0).casefold() or "gmt" in m.group(0).casefold() else "")
            if not is_zh and m.group(2) is None and not ampm:
                continue  # Avoid matching bare integers like "at 429"
            if ampm:
                if not 1 <= hour <= 12 or not 0 <= minute <= 59 or not 0 <= second <= 59:
                    continue
                hour = (hour % 12) + (12 if ampm == "pm" else 0)
            else:
                if not 0 <= hour <= 23 or not 0 <= minute <= 59 or not 0 <= second <= 59:
                    continue
            if tz_tok in {"utc", "gmt", "z"}:
                ref = datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc)
            else:
                ref = datetime.datetime.fromtimestamp(ts).astimezone()
            target_dt = ref.replace(hour=hour, minute=minute, second=second, microsecond=0)
            delta = (target_dt - ref).total_seconds()
            # Handle midnight wrap clock skew (e.g. 00:00:30 UTC seeing "at 23:59 UTC" = -90s -> 60s, NOT 86310s!).
            prev_day_delta = delta - 86400.0
            if -120.0 <= delta <= 0.0 or -120.0 <= prev_day_delta <= 0.0:
                delta = 60.0
            elif delta < -120.0:
                delta += 86400.0
            if 0 < delta <= 86400:
                return int(max(60, min(86400, round(delta)))), "clock"
    return None, None


def parse_retry_after_seconds(text, *, now=None):
    secs, _ = parse_retry_after(text, now=now)
    return secs


# ---------------------------------------------------------------------------
# 3-State Half-Open Circuit Breaker (Closed -> Open -> Half-Open -> Closed)
# ---------------------------------------------------------------------------

def _cb_policy(registry):
    pol = ((registry or {}).get("policies") or {}).get("circuitBreaker") or {}
    return {**_DEFAULT_CB, **pol}


def _canon_ch(ch, registry):
    if not ch:
        return ""
    low = str(ch).strip().casefold()
    if not low or registry is None:
        return low
    from .registry import canonical_channel

    return canonical_channel(low, registry)


def _strip_prefix(ch, model, registry=None):
    low = str(model or "").strip().casefold()
    if "/" not in low:
        return low
    pfx, rest = low.split("/", 1)
    if rest and _canon_ch(pfx, registry) == _canon_ch(ch, registry):
        return rest
    return low


def _candidate_channels(candidate, registry=None):
    inst = str(candidate.get("providerInstanceId") or "").strip()
    if candidate.get("isolatedInstance") and inst:
        low = inst.casefold()
        return {low, _canon_ch(low, registry)} - {""}
    raw = []
    for field in ("cliId", "providerInstanceId", "provider", "driverKind"):
        val = candidate.get(field)
        if not val or not isinstance(val, str):
            continue
        low = val.strip().casefold()
        if not low:
            continue
        if field == "driverKind" and low in _GENERIC_CHANNELS and any(
            candidate.get(f) for f in ("cliId", "providerInstanceId", "provider")
        ):
            continue
        raw.append(low)
    out = set(raw)
    if registry is not None:
        for ch in raw:
            if ch not in _GENERIC_CHANNELS:
                out.add(_canon_ch(ch, registry))
    return out


def _candidate_family(candidate, registry=None, *, model_only=False):
    if not model_only:
        fam = candidate.get("brainFamily")
        if isinstance(fam, str) and fam.strip() and fam.strip().casefold() not in {"unknown", "auto"}:
            return fam.strip().casefold()
    model = candidate.get("model")
    if not model or model == "*":
        return None
    from .registry import infer_brain_family

    inferred = infer_brain_family(
        model,
        provider=None if model_only else (candidate.get("provider") or candidate.get("providerInstanceId")),
        driver=None if model_only else candidate.get("driverKind"),
        cli_id=None if model_only else candidate.get("cliId"),
        registry=registry,
    )
    return None if inferred in {"unknown", "auto"} else inferred


def _breaker_keys(candidate, *, registry=None, reason=None, scope=None):
    inst = str(candidate.get("providerInstanceId") or "").strip()
    drv = str(candidate.get("driverKind") or "").strip()
    custom_inst = bool(
        inst and drv and drv.casefold() not in _GENERIC_CHANNELS
        and _canon_ch(inst, registry) != _canon_ch(drv, registry)
    )
    cli = inst if custom_inst else str(candidate.get("cliId") or inst or candidate.get("provider") or "").strip()
    model = str(candidate.get("model") or "*").strip()
    if not cli or "*" in cli:
        raise ValueError(f"Breaker target requires concrete channel, got: {cli!r}")
    canon_ch = _canon_ch(cli, registry)
    if not canon_ch or "*" in canon_ch:
        raise ValueError(f"Breaker target requires concrete channel, got: {cli!r}")

    if model.casefold().startswith("family:"):
        fam_explicit = model.split(":", 1)[1].strip().casefold()
        if not fam_explicit or "*" in fam_explicit:
            raise ValueError(f"Invalid family selector: {cli}/{model}")
        return [f"{canon_ch}/family:{fam_explicit}"], "brainFamily"

    if scope is not None and scope != "auto":
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid breaker scope {scope!r}")
        if model == "*" and scope != "channel":
            raise ValueError(f"Wildcard {cli}/* requires scope='channel'")
        eff_scope = scope
    elif model == "*":
        eff_scope = "channel"
    elif reason == "quota" and registry is not None:
        from .registry import channel_capability

        eff_scope = channel_capability(canon_ch, registry, driver=drv or candidate.get("provider"))["quotaScope"]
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
        fam = _candidate_family(candidate, registry, model_only=True)
        if fam:
            fkey = f"{canon_ch}/family:{fam}"
            if fkey not in keys:
                keys.append(fkey)
        else:
            eff_scope = "model"
    if not keys:
        keys.append(f"{canon_ch}/*")
    return keys, eff_scope


def breaker_status(candidate, state=None, *, registry=None, now=None):
    """Evaluate 3-state circuit breaker for candidate: closed | open | half_open."""
    st = read_state() if state is None else state
    breakers = (st or {}).get("breakers") or {}
    if not breakers:
        return {"state": "closed"}
    ts = time.time() if now is None else float(now)
    ch_set = _candidate_channels(candidate, registry)
    if not ch_set:
        return {"state": "closed"}
    model = str(candidate.get("model") or "").strip()
    model_low = model.casefold()
    model_cores = {model_low} | {_strip_prefix(ch, model_low, registry) for ch in ch_set}
    fam = _candidate_family(candidate, registry, model_only=True)

    best_open = None
    best_half = None
    any_canary_busy = False
    canary_owner = None
    matched_half_keys = []
    for key, entry in breakers.items():
        if not isinstance(entry, dict) or "/" not in key:
            continue
        expires = float(entry.get("expiresAt", 0) or 0) if isinstance(entry.get("expiresAt"), (int, float)) else 0.0
        lease_until = float(entry.get("canaryLeaseUntil", 0) or 0) if isinstance(entry.get("canaryLeaseUntil"), (int, float)) else 0.0
        effective_expiry = max(expires, lease_until)
        if effective_expiry <= ts:
            continue
        k_ch, k_rest = key.split("/", 1)
        k_ch_low = k_ch.strip().casefold()
        k_ch_canon = _canon_ch(k_ch_low, registry)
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
        elif model_low != "*":
            k_core = _strip_prefix(k_ch_canon, k_rest_low, registry)
            if k_rest_low in model_cores or k_core in model_cores:
                matched = True
        if not matched:
            continue

        soft_until = float(entry.get("softUntil", expires))
        info = {
            "matchedKey": key,
            "reason": entry.get("reason", "quota"),
            "scope": entry.get("scope", "model"),
            "setAt": entry.get("setAt", 0),
            "softUntil": soft_until,
            "expiresAt": effective_expiry,
            "strikes": int(entry.get("strikes", 1)),
            "explicitReset": bool(entry.get("explicitReset", False)),
            "note": entry.get("note", ""),
        }
        if lease_until > ts:
            any_canary_busy = True
            canary_owner = entry.get("canaryOwner")
        if ts < soft_until:
            info["state"] = "open"
            info["retryAfterSec"] = max(1, int(round(soft_until - ts)))
            if best_open is None or soft_until > best_open["softUntil"]:
                best_open = info
        else:
            matched_half_keys.append(key)
            info["state"] = "half_open"
            info["retryAfterSec"] = 0
            if best_half is None or effective_expiry > best_half["expiresAt"]:
                best_half = info

    if best_open is not None:
        best_open["canaryBusy"] = any_canary_busy
        best_open["canaryOwner"] = canary_owner if any_canary_busy else None
        return best_open
    if best_half is not None:
        best_half["canaryBusy"] = any_canary_busy
        best_half["canaryOwner"] = canary_owner if any_canary_busy else None
        best_half["matchedKeys"] = matched_half_keys
        return best_half
    return {"state": "closed"}


def cooling(candidate, state=None, *, registry=None, now=None):
    """True ONLY when breaker is hard-open (half_open allows a single controlled canary probe)."""
    return breaker_status(candidate, state, registry=registry, now=now)["state"] == "open"


def trip_breaker(
    candidate,
    reason,
    *,
    seconds=None,
    explicit_reset=False,
    registry=None,
    scope=None,
    note="",
    preserve_strikes=False,
    extra_fields=None,
    now=None,
):
    """Trip or escalate a 3-state circuit breaker.

    - Strikes only accumulate from same-reason active entries (timeouts never inflate quota backoff!).
    - Explicit reliable reset time CAN shorten an older longer blind lock across ALL same-scope quota keys!
    """
    cb = _cb_policy(registry)
    keys, eff_scope = _breaker_keys(candidate, registry=registry, reason=reason, scope=scope)
    source_model = str(candidate.get("model") or "*")
    ts = time.time() if now is None else float(now)
    target_ch = _canon_ch(keys[0].split("/", 1)[0], registry)
    target_fam = _candidate_family(candidate, registry, model_only=True)
    if not target_fam and source_model.casefold().startswith("family:"):
        target_fam = source_model.split(":", 1)[1].strip().casefold()
    result_info = {}

    def apply(st):
        breakers = st.setdefault("breakers", {})
        # Collect same-scope sibling quota keys when explicit_reset arrives so stale model keys also shorten!
        update_keys = list(keys)
        if explicit_reset and reason == "quota" and eff_scope in {"channel", "brainFamily"}:
            for existing_k, existing_e in breakers.items():
                if existing_k in update_keys or "/" not in existing_k or not isinstance(existing_e, dict):
                    continue
                if existing_e.get("expiresAt", 0) <= ts or existing_e.get("reason") != "quota":
                    continue
                ek_ch, ek_rest = existing_k.split("/", 1)
                if _canon_ch(ek_ch, registry) != target_ch:
                    continue
                if eff_scope == "channel" and existing_e.get("scope") == "channel":
                    update_keys.append(existing_k)
                elif eff_scope == "brainFamily" and existing_e.get("scope") == "brainFamily":
                    ek_fam = ek_rest[7:].strip().casefold() if ek_rest.casefold().startswith("family:") else _candidate_family(
                        {"cliId": target_ch, "model": ek_rest}, registry, model_only=True
                    )
                    if target_fam and ek_fam == target_fam:
                        update_keys.append(existing_k)

        prev_strikes = max(
            (
                int(breakers[k].get("strikes", 0))
                for k in update_keys
                if k in breakers and breakers[k].get("expiresAt", 0) > ts and breakers[k].get("reason") == reason
            ),
            default=0,
        )
        strikes = max(1, prev_strikes) if preserve_strikes else (prev_strikes + 1)
        if seconds is not None:
            if not isinstance(seconds, (int, float)) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Breaker seconds must be a positive finite number")
            soft_secs = float(min(seconds, cb["maxCooldownSeconds"]))
        elif reason == "quota":
            ladder = list(cb.get("quotaBackoffSeconds") or _DEFAULT_CB["quotaBackoffSeconds"])
            soft_secs = float(ladder[min(strikes - 1, len(ladder) - 1)])
        else:
            soft_secs = float(cb.get("transientSeconds", 180))

        soft_until = ts + soft_secs
        hard_secs = max(soft_secs + 3600.0, soft_secs * 3.0) if reason == "quota" else max(soft_secs * 2.0, 600.0)
        expires_at = min(ts + float(cb["maxCooldownSeconds"]), ts + hard_secs)

        for key in update_keys:
            existing = breakers.get(key)
            if (
                existing
                and existing.get("expiresAt", 0) > ts
                and existing.get("reason") == reason
                and not explicit_reset
                and existing.get("explicitReset")
                and existing.get("softUntil", 0) > soft_until
            ):
                continue
            prev_lease = (
                float(existing.get("canaryLeaseUntil", 0) or 0)
                if existing and isinstance(existing.get("canaryLeaseUntil"), (int, float))
                else 0.0
            )
            entry = {
                "reason": reason,
                "scope": eff_scope,
                "sourceModel": source_model,
                "setAt": ts,
                "softUntil": soft_until,
                "expiresAt": max(expires_at, prev_lease),
                "strikes": strikes,
                "explicitReset": bool(explicit_reset),
            }
            if prev_lease > ts and existing:
                entry["canaryLeaseUntil"] = prev_lease
                if existing.get("canaryOwner") is not None:
                    entry["canaryOwner"] = existing["canaryOwner"]
            if note:
                entry["note"] = str(note)
            if isinstance(extra_fields, dict):
                entry.update(extra_fields)
            breakers[key] = entry
        result_info.update(
            keys=update_keys,
            scope=eff_scope,
            reason=reason,
            softSeconds=int(round(soft_secs)),
            softUntil=soft_until,
            expiresAt=expires_at,
            strikes=strikes,
            explicitReset=bool(explicit_reset),
        )

    update_state(apply, now=ts)
    return result_info


def reconcile_quota_reading(
    channel,
    family=None,
    *,
    remaining_pct=None,
    resets_at=None,
    observed_at=0.0,
    source="sensor",
    registry=None,
    now=None,
):
    """Atomically reconcile a fresh read-only quota sensor reading with local breakers inside ONE state lock.

    - remaining_pct > 0 (observed AFTER breaker setAt): transitions ONLY matching `reason == 'quota'`
      open entries into `half_open` (single-flight canary ready), NEVER clearing fresh model timeouts!
    - remaining_pct <= 0: idempotently syncs exact resetsAt (or short 15m backoff if resetsAt missing)
      without incrementing strikes.
    """
    ts = time.time() if now is None else float(now)
    ch_canon = _canon_ch(channel, registry)
    fam_low = str(family).strip().casefold() if family else None
    cb = _cb_policy(registry)
    outcome = {"healedToHalfOpen": [], "synced": []}
    # M3: Validate remaining_pct & observed_at right at the state write boundary!
    if remaining_pct is None or not isinstance(remaining_pct, (int, float)) or isinstance(remaining_pct, bool) or not math.isfinite(remaining_pct):
        return outcome
    if not (0.0 <= float(remaining_pct) <= 100.0):
        return outcome
    if not isinstance(observed_at, (int, float)) or isinstance(observed_at, bool) or not math.isfinite(observed_at):
        return outcome
    observed_at = float(observed_at)
    remaining_pct = float(remaining_pct)

    def _matches_quota_entry(key, entry):
        if "/" not in key or not isinstance(entry, dict):
            return False
        if entry.get("expiresAt", 0) <= ts or entry.get("reason") != "quota":
            return False
        k_ch, k_rest = key.split("/", 1)
        if _canon_ch(k_ch, registry) != ch_canon:
            return False
        if not fam_low:
            return True
        k_rest_low = k_rest.strip().casefold()
        if k_rest_low == "*":
            return False
        if k_rest_low.startswith("family:"):
            return k_rest_low[7:].strip() == fam_low
        return _candidate_family({"cliId": ch_canon, "model": k_rest_low}, registry, model_only=True) == fam_low

    def mutate(st):
        breakers = st.setdefault("breakers", {})
        sensor_obs = st.setdefault("sensorObservations", {})
        scope_key = f"{ch_canon}/family:{fam_low}" if fam_low else f"{ch_canon}/*"
        last_scope_obs = float(sensor_obs.get(scope_key, 0.0) or 0.0)
        if remaining_pct is not None and remaining_pct > 0:
            if observed_at < last_scope_obs:
                return
            for key, entry in list(breakers.items()):
                if not _matches_quota_entry(key, entry):
                    continue
                prev_sensor = max(
                    float(entry.get("sensorObservedAt", 0) or 0),
                    float(entry.get("sensorHealedAt", 0) or 0),
                )
                entry_obs = prev_sensor if prev_sensor > 0 else float(entry.get("setAt", 0) or 0)
                if observed_at > entry_obs and float(entry.get("softUntil", 0)) > ts:
                    entry["softUntil"] = ts
                    entry["sensorHealedAt"] = observed_at
                    entry["sensorObservedAt"] = max(prev_sensor, observed_at)
                    entry["note"] = f"sensor_half_open:{source}({remaining_pct}%)"
                    outcome["healedToHalfOpen"].append(key)
            if observed_at > last_scope_obs:
                sensor_obs[scope_key] = observed_at
        elif remaining_pct is not None and remaining_pct <= 0:
            if observed_at < last_scope_obs:
                return
            primary_key = scope_key
            eff_scope = "brainFamily" if fam_low else "channel"
            keys_to_check = [primary_key] + [
                k for k, e in breakers.items() if k != primary_key and _matches_quota_entry(k, e)
            ]
            # Reject stale 0% sensor snapshots older than existing fresher runtime breakers or prior sensor reads!
            for k in keys_to_check:
                ex = breakers.get(k)
                if ex and max(float(ex.get("expiresAt", 0) or 0), float(ex.get("canaryLeaseUntil", 0) or 0)) > ts:
                    prev_sensor = max(
                        float(ex.get("sensorObservedAt", 0) or 0),
                        float(ex.get("sensorHealedAt", 0) or 0),
                    )
                    if prev_sensor > 0:
                        if observed_at < prev_sensor:
                            return
                        if ex.get("sensorHealedAt") and observed_at <= float(ex["sensorHealedAt"]):
                            return
                    elif observed_at <= float(ex.get("setAt", 0) or 0):
                        return
            existing = breakers.get(primary_key)
            if (
                existing
                and max(float(existing.get("expiresAt", 0) or 0), float(existing.get("canaryLeaseUntil", 0) or 0)) > ts
                and existing.get("sensorObservedAt") == observed_at
                and existing.get("sensorResetsAt") == resets_at
                and not existing.get("sensorHealedAt")
            ):
                return  # Strictly idempotent for identical sensor snapshot!
            has_reset = bool(resets_at is not None and resets_at > ts)
            soft_secs = (
                max(60.0, min(float(cb["maxCooldownSeconds"]), resets_at - ts))
                if has_reset
                else float((cb.get("quotaBackoffSeconds") or [900])[0])
            )
            soft_until = ts + soft_secs
            expires_at = min(ts + float(cb["maxCooldownSeconds"]), ts + max(soft_secs + 3600.0, soft_secs * 3.0))
            prev_strikes = max(1, int((existing or {}).get("strikes", 1)))
            for k in keys_to_check:
                prev_entry = breakers.get(k) if isinstance(breakers.get(k), dict) else None
                prev_lease = (
                    float(prev_entry.get("canaryLeaseUntil", 0) or 0)
                    if prev_entry and isinstance(prev_entry.get("canaryLeaseUntil"), (int, float))
                    else 0.0
                )
                new_entry = {
                    "reason": "quota",
                    "scope": eff_scope,
                    "sourceModel": f"family:{fam_low}" if fam_low else "*",
                    "setAt": ts,
                    "softUntil": soft_until,
                    "expiresAt": max(expires_at, prev_lease),
                    "strikes": prev_strikes,
                    "explicitReset": has_reset,
                    "sensorResetsAt": resets_at,
                    "sensorObservedAt": observed_at,
                    "note": f"live_sensor:{source}",
                }
                # NEVER wipe an active in-flight single-flight canary lease when sensor refreshes!
                if prev_lease > ts and prev_entry:
                    new_entry["canaryLeaseUntil"] = prev_lease
                    if prev_entry.get("canaryOwner") is not None:
                        new_entry["canaryOwner"] = prev_entry["canaryOwner"]
                breakers[k] = new_entry
            if observed_at > last_scope_obs:
                sensor_obs[scope_key] = observed_at
            outcome["synced"].append({"selector": primary_key, "resetsAt": resets_at, "explicitReset": has_reset})

    update_state(mutate, now=ts)
    return outcome


def acquire_canary_lease(candidate, *, owner="job", registry=None, ttl=None, now=None):
    """Single-flight lease during half_open across ALL matching scope keys (e.g. both codex/m1 and codex/*)."""
    cb = _cb_policy(registry)
    raw_ttl = cb.get("canaryLeaseSeconds", 120) if ttl is None else ttl
    if not isinstance(raw_ttl, (int, float)) or isinstance(raw_ttl, bool) or not math.isfinite(raw_ttl) or raw_ttl <= 0:
        raise ValueError("Canary lease TTL must be a positive finite number")
    lease_secs = float(raw_ttl)
    ts = time.time() if now is None else float(now)
    acquired = {"granted": False, "matchedKey": None, "matchedKeys": []}

    def mutate(st):
        status = breaker_status(candidate, st, registry=registry, now=ts)
        if status["state"] != "half_open":
            acquired["state"] = status["state"]
            acquired["granted"] = status["state"] == "closed"
            return
        keys = list(status.get("matchedKeys") or ([status["matchedKey"]] if status.get("matchedKey") else []))
        if not keys:
            acquired["granted"] = True
            return
        if status.get("canaryBusy"):
            acquired["granted"] = False
            acquired["matchedKey"] = status["matchedKey"]
            acquired["matchedKeys"] = keys
            acquired["canaryOwner"] = status.get("canaryOwner")
            return
        lease_until = ts + lease_secs
        for k in keys:
            entry = st["breakers"].get(k)
            if entry is not None:
                entry["canaryLeaseUntil"] = lease_until
                entry["canaryOwner"] = str(owner)
                # Ensure parent breaker key NEVER expires before its active single-flight canary lease!
                if float(entry.get("expiresAt", 0) or 0) < lease_until:
                    entry["expiresAt"] = lease_until
        acquired["granted"] = True
        acquired["matchedKey"] = keys[0]
        acquired["matchedKeys"] = keys
        acquired["leaseUntil"] = lease_until

    update_state(mutate, now=ts)
    return acquired


def release_canary_lease(matched_keys, *, owner=None, now=None):
    if not matched_keys:
        return
    keys = [matched_keys] if isinstance(matched_keys, str) else list(matched_keys)

    def mutate(st):
        breakers = st.get("breakers") or {}
        for k in keys:
            entry = breakers.get(k)
            if not entry:
                continue
            if owner is None or entry.get("canaryOwner") == str(owner):
                entry.pop("canaryLeaseUntil", None)
                entry.pop("canaryOwner", None)

    update_state(mutate, now=now)


def recover_breaker(selector=None, *, registry=None, now=None):
    """Immediately clear matching breakers (None/'*' clears all; 'codex' or 'codex/*' clears whole channel)."""
    ts = time.time() if now is None else float(now)
    removed = []

    def mutate(st):
        breakers = st.setdefault("breakers", {})
        if selector is None or str(selector).strip() in {"", "*"}:
            removed.extend(sorted(breakers.keys()))
            breakers.clear()
            return
        raw = str(selector).strip()
        if "/" in raw:
            ch_raw, mod_raw = raw.split("/", 1)
        else:
            ch_raw, mod_raw = raw, "*"
        ch_low = ch_raw.strip().casefold()
        ch_canon = _canon_ch(ch_low, registry)
        mod_low = mod_raw.strip().casefold()
        target_fam = mod_low[7:].strip() if mod_low.startswith("family:") else None
        if not target_fam and mod_low != "*":
            target_fam = _candidate_family({"cliId": ch_canon, "model": mod_low}, registry, model_only=True)

        for key in list(breakers.keys()):
            if "/" not in key:
                continue
            entry = breakers.get(key) or {}
            k_scope = entry.get("scope", "model")
            k_ch, k_rest = key.split("/", 1)
            k_ch_low = k_ch.strip().casefold()
            k_ch_canon = _canon_ch(k_ch_low, registry)
            if k_ch_low != ch_low and k_ch_canon != ch_canon:
                continue
            k_rest_low = k_rest.strip().casefold()
            hit = False
            if mod_low == "*":
                hit = True
            elif k_rest_low == "*" or k_scope == "channel":
                hit = True  # A verified success on codex/gpt-b heals both codex/* and the channel-scoped sibling entry!
            elif k_rest_low.startswith("family:"):
                k_fam = k_rest_low[7:].strip()
                if target_fam and k_fam == target_fam:
                    hit = True
            elif k_scope == "brainFamily" and target_fam:
                entry_fam = _candidate_family({"cliId": k_ch_canon, "model": k_rest_low}, registry, model_only=True)
                if entry_fam == target_fam:
                    hit = True
            else:
                k_core = _strip_prefix(k_ch_canon, k_rest_low, registry)
                m_core = _strip_prefix(ch_canon, mod_low, registry)
                if k_rest_low == mod_low or k_core == m_core:
                    hit = True
            if hit:
                breakers.pop(key, None)
                removed.append(key)

    st = update_state(mutate, now=ts)
    return {"removed": sorted(set(removed)), "activeBreakers": active_breakers(st, now=ts)}


def active_breakers(state=None, *, now=None):
    st = read_state() if state is None else state
    ts = time.time() if now is None else float(now)
    out = {}
    for key, entry in sorted((st.get("breakers") or {}).items()):
        if not isinstance(entry, dict):
            continue
        expires = float(entry.get("expiresAt", 0) or 0) if isinstance(entry.get("expiresAt"), (int, float)) else 0.0
        lease_until = float(entry.get("canaryLeaseUntil", 0) or 0) if isinstance(entry.get("canaryLeaseUntil"), (int, float)) else 0.0
        effective_expiry = max(expires, lease_until)
        if effective_expiry <= ts:
            continue
        soft_until = float(entry.get("softUntil", effective_expiry))
        b_state = "open" if ts < soft_until else "half_open"
        out[key] = {
            **entry,
            "state": b_state,
            "retryAfterSec": max(0, int(round(soft_until - ts))) if b_state == "open" else 0,
            "remainingHardSec": max(0, int(round(effective_expiry - ts))),
        }
    return out


# ---------------------------------------------------------------------------
# Symmetric Append-Only Event Log & Time-Decayed Track Record (7-Day Half-Life)
# ---------------------------------------------------------------------------

def events_path():
    return state_dir() / "events.jsonl"


def _append_event_row(row, *, event_id=None):
    folder = state_dir()
    path = folder / "events.jsonl"
    line = json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _EVENTS_LOCK, file_lock(folder / ".events.lock"):
        path.parent.mkdir(parents=True, exist_ok=True)
        existing_lines = []
        if path.is_file():
            try:
                existing_lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
            except OSError:
                existing_lines = []
        if event_id:
            for raw_ln in existing_lines:
                try:
                    prev = json.loads(raw_ln)
                    if isinstance(prev, dict) and prev.get("eventId") == event_id:
                        return False  # Deduplicated across full retained window!
                except ValueError:
                    continue
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line)
        if len(existing_lines) + 1 > _MAX_EVENT_LINES:
            try:
                all_lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
                trimmed = "\n".join(all_lines[-_MAX_EVENT_LINES:]) + "\n"
                atomic_write(path, trimmed.encode("utf-8"))
            except OSError:
                pass
    return True


def read_events(*, limit=500):
    path = events_path()
    if not path.is_file():
        return []
    rows = []
    try:
        for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines()[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except ValueError:
                continue
    except OSError:
        return []
    return rows


def record_event(
    target,
    outcome,
    *,
    task_tag="general",
    quality=None,
    latency_ms=None,
    driver=None,
    scope=None,
    seconds=None,
    error_text="",
    note="",
    source="host",
    event_id=None,
    event_only=False,
    registry=None,
    now=None,
):
    """Symmetric event recorder for BOTH successes and failures (T3, CLI, ACP, Local).

    - Supports optional `event_id` for idempotent deduplication (prevents double strike escalation).
    - Supports `driver` for custom isolated instances (e.g. target='codex_work/m1', driver='codex' -> codex_work/*).
    """
    out = str(outcome or "").strip().casefold()
    if out not in VALID_OUTCOMES:
        raise ValueError(f"Invalid outcome {outcome!r}; expected one of {sorted(VALID_OUTCOMES)}")
    if quality is not None:
        if not isinstance(quality, (int, float)) or isinstance(quality, bool) or not math.isfinite(quality) or not 1 <= quality <= 5:
            raise ValueError("Quality score must be a finite number in [1, 5]")
    raw_t = str(target or "").strip()
    if not raw_t or "/" not in raw_t:
        raise ValueError(f"Event target must be 'channel/model', got: {target!r}")
    ch_raw, mod_raw = raw_t.split("/", 1)
    ch = _canon_ch(ch_raw, registry) or ch_raw.strip().casefold()
    model = mod_raw.strip()
    if not ch or not model:
        raise ValueError(f"Invalid event target: {target!r}")

    if seconds is not None:
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Breaker seconds must be a positive finite number")
    if scope is not None and scope != "auto" and scope not in VALID_SCOPES:
        raise ValueError(f"Invalid breaker scope {scope!r}")

    ts = time.time() if now is None else float(now)
    norm_target = f"{ch}/{model}"
    drv_clean = str(driver or "").strip()
    cand = {"cliId": ch, "provider": ch, "providerInstanceId": ch, "driverKind": drv_clean or ch, "model": model}
    # Pre-validate breaker key resolution BEFORE writing event_id so invalid calls never consume an event_id!
    if not event_only and out in {"quota", "timeout", "stalled", "transient"}:
        if out == "quota" or model != "*" or scope == "channel":
            _breaker_keys(cand, registry=registry, reason=out, scope=scope if out == "quota" else (scope if (scope and scope != "auto") else "model"))
    row = {
        "ts": ts,
        "target": norm_target,
        "channel": ch,
        "model": model,
        "outcome": out,
        "taskTag": str(task_tag or "general").strip().casefold()[:48],
        "source": str(source or "host"),
    }
    if drv_clean:
        row["driver"] = drv_clean
    if event_id:
        row["eventId"] = str(event_id).strip()[:128]
    if quality is not None:
        row["quality"] = round(float(quality), 2)
    if latency_ms is not None and isinstance(latency_ms, (int, float)) and math.isfinite(latency_ms):
        row["latencyMs"] = max(0, int(round(latency_ms)))
    if note:
        row["note"] = str(note)[:240]

    written = _append_event_row(row, event_id=row.get("eventId"))
    if not written:
        return {"recorded": row, "deduplicated": True, "breaker": None, "activeBreakers": active_breakers(now=ts)}

    breaker_action = None
    if not event_only:
        if out == "success":
            breaker_action = {"action": "recovered", **recover_breaker(norm_target, registry=registry, now=ts)}
        elif out == "quota":
            parsed_secs, parse_src = parse_retry_after(error_text, now=ts) if error_text else (None, None)
            eff_secs = seconds if seconds is not None else parsed_secs
            explicit = bool(seconds is not None or parse_src is not None)
            info = trip_breaker(
                cand,
                "quota",
                seconds=eff_secs,
                explicit_reset=explicit,
                registry=registry,
                scope=scope,
                note=note or (f"parsed:{parse_src}" if parse_src else ""),
                now=ts,
            )
            breaker_action = {"action": "tripped", **info}
        elif out in {"timeout", "stalled", "transient"}:
            if model != "*" or scope == "channel":
                eff_scope = scope if (scope and scope != "auto") else "model"
                info = trip_breaker(
                    cand,
                    out,
                    seconds=seconds,
                    explicit_reset=bool(seconds is not None),
                    registry=registry,
                    scope=eff_scope,
                    note=note,
                    now=ts,
                )
                breaker_action = {"action": "tripped", **info}

    return {
        "recorded": row,
        "deduplicated": False,
        "breaker": breaker_action,
        "activeBreakers": active_breakers(now=ts),
    }


def summarize_track_record(events=None, *, half_life_days=7.0, now=None):
    """Compute exponentially time-decayed success rates (overall & by taskTag) with strict field validation."""
    rows = read_events() if events is None else events
    ts = time.time() if now is None else float(now)
    hl_sec = max(3600.0, float(half_life_days) * 86400.0)
    by_target = {}

    for row in rows:
        if not isinstance(row, dict):
            continue
        target = row.get("target")
        out = row.get("outcome")
        raw_ts = row.get("ts")
        if (
            not isinstance(target, str)
            or not target
            or not isinstance(out, str)
            or out not in VALID_OUTCOMES
            or out == "cancelled"
            or not isinstance(raw_ts, (int, float))
            or isinstance(raw_ts, bool)
            or not math.isfinite(raw_ts)
        ):
            continue
        ev_ts = float(raw_ts)
        age = max(0.0, ts - ev_ts)
        weight = 0.5 ** (age / hl_sec)
        rec = by_target.setdefault(
            target,
            {
                "calls": 0,
                "wSuccess": 0.0,
                "wFailure": 0.0,
                "wQuota": 0.0,
                "wQualitySum": 0.0,
                "wQualityWeight": 0.0,
                "lastOutcome": None,
                "lastSeenAt": 0.0,
                "byTag": {},
            },
        )
        rec["calls"] += 1
        is_ok = out == "success"
        if is_ok:
            rec["wSuccess"] += weight
        elif out == "quota":
            rec["wQuota"] += weight
        else:
            rec["wFailure"] += weight
        q = row.get("quality")
        if isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q):
            rec["wQualitySum"] += float(q) * weight
            rec["wQualityWeight"] += weight
        if ev_ts >= rec["lastSeenAt"]:
            rec["lastSeenAt"] = ev_ts
            rec["lastOutcome"] = out
        tag = str(row.get("taskTag") or "general")
        t_rec = rec["byTag"].setdefault(tag, {"calls": 0, "wSuccess": 0.0, "wFailure": 0.0})
        t_rec["calls"] += 1
        if is_ok:
            t_rec["wSuccess"] += weight
        elif out != "quota":
            t_rec["wFailure"] += weight

    summary = {}
    for target, rec in by_target.items():
        eff_total = rec["wSuccess"] + rec["wFailure"]
        reliability = (rec["wSuccess"] + 2.0) / (eff_total + 3.0)
        tags_out = {}
        for tag, tr in rec["byTag"].items():
            t_tot = tr["wSuccess"] + tr["wFailure"]
            tags_out[tag] = {
                "calls": tr["calls"],
                "decayedReliability": round((tr["wSuccess"] + 1.5) / (t_tot + 2.25), 3),
            }
        summary[target] = {
            "calls": rec["calls"],
            "decayedReliability": round(reliability, 3),
            "decayedQuotaHits": round(rec["wQuota"], 2),
            "avgQuality": round(rec["wQualitySum"] / rec["wQualityWeight"], 2) if rec["wQualityWeight"] > 0 else None,
            "lastOutcome": rec["lastOutcome"],
            "lastSeenAt": rec["lastSeenAt"],
            "byTag": tags_out,
        }
    return summary
