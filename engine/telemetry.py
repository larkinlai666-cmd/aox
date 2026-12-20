"""Pluggable read-only live quota sensors and policy-enforced active probes."""
import datetime
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

from .local_config import BLOCKING_STATUSES, interface_status, read_local_config
from .registry import (
    PolicyError,
    canonical_channel,
    channel_capability,
    check_policy,
    discover_clis,
    find_cli_row,
    load_registry,
)
from .state import (
    acquire_canary_lease,
    breaker_status,
    read_state,
    reconcile_quota_reading,
    record_event,
    release_canary_lease,
)
from .transport_acp import child_env, kill_tree

_MAX_SENSOR_BYTES = 2 * 1024 * 1024
_SKIP_PROVIDER_STATUSES = frozenset({"probe_failed", "not_installed", "unsupported", "unauthenticated", "error"})
_FAMILY_HINTS = {
    "claude": ("claude", "opus", "sonnet", "haiku", "fable"),
    "gemini": ("gemini", "neon", "carbon", "helium", "hydrogen"),
    "openai": ("openai", "gpt", "codex", "astra", "sol"),
    "grok": ("grok", "xai"),
    "kimi": ("kimi", "moonshot"),
    "deepseek": ("deepseek",),
    "qwen": ("qwen",),
    "glm": ("glm", "zhipu"),
    "minimax": ("minimax",),
}


def _parse_ts(val):
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        v = float(val)
        return v / 1000.0 if v > 1e12 else v
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            v = float(s)
            return v / 1000.0 if v > 1e12 else v
        except ValueError:
            pass
        try:
            dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.astimezone()
            return dt.timestamp()
        except ValueError:
            return None
    return None


def _extract_pct(obj):
    if not isinstance(obj, dict):
        return None
    for key in ("remainingPct", "remainingPercent", "remaining_pct", "remaining_percent"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            fval = float(val)
            if 0.0 <= fval <= 100.0:
                return round(fval, 1)
    for key in ("usedPct", "usedPercent", "used_pct", "used_percent"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            fval = float(val)
            if 0.0 <= fval <= 100.0:
                return round(100.0 - fval, 1)
    for key in ("remaining_fraction", "remainingFraction"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            fval = float(val)
            if 0.0 <= fval <= 1.0:
                return round(fval * 100.0, 1)
    for key in ("used_fraction", "usedFraction"):
        val = obj.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            fval = float(val)
            if 0.0 <= fval <= 1.0:
                return round((1.0 - fval) * 100.0, 1)
    return None


def _extract_resets_at(obj):
    if not isinstance(obj, dict):
        return None
    for key in ("resetsAt", "resetAt", "resets_at", "reset_at", "reset_time", "resetTime", "nextResetAt"):
        ts = _parse_ts(obj.get(key))
        if ts is not None:
            return ts
    return None


def _classify_family_labels(text, registry=None):
    """Return all matched brain families for a group/window label (e.g. 'Claude and GPT models' -> ['claude', 'openai'])."""
    low = str(text or "").strip().casefold()
    if not low:
        return []
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", low) if tok]
    if not tokens:
        return []
    token_set = set(tokens)
    matched = set()
    # Combine built-in hints with declarative registry brainFamilies
    fam_hints = {k: set(v) for k, v in _FAMILY_HINTS.items()}
    for fam, patterns in ((registry or {}).get("brainFamilies") or {}).items():
        fam_low = str(fam).strip().casefold()
        bucket = fam_hints.setdefault(fam_low, {fam_low})
        bucket.add(fam_low)
        for pat in patterns or ():
            clean = str(pat).strip().strip("-_").casefold()
            if len(clean) >= 3:
                bucket.add(clean)
    for fam, keys in fam_hints.items():
        if token_set & keys or any(any(tok.startswith(k) and len(k) >= 4 for k in keys) for tok in tokens):
            matched.add(fam)
    return sorted(matched)


def _normalize_bucket(obj, observed_at, stale, source):
    pct = _extract_pct(obj)
    resets_at = _extract_resets_at(obj)
    windows = []
    for w_key in ("primary", "secondary"):
        w = obj.get(w_key)
        if isinstance(w, dict):
            windows.append(w)
    for list_key in ("windows", "buckets"):
        if isinstance(obj.get(list_key), list):
            windows.extend(w for w in obj[list_key] if isinstance(w, dict))
    if windows:
        w_pcts = [(p, _extract_resets_at(w)) for w in windows if (p := _extract_pct(w)) is not None]
        if w_pcts:
            min_pct, min_reset = min(w_pcts, key=lambda item: item[0])
            if pct is None or min_pct < pct:
                pct = min_pct
                if min_reset is not None:
                    resets_at = min_reset
    if pct is None and resets_at is None:
        return None
    return {
        "remainingPct": pct,
        "resetsAt": resets_at,
        "observedAt": observed_at,
        "stale": stale,
        "source": source,
    }


def _parse_sensor_payload(data, *, fallback_observed_at, ttl_seconds, source, registry, now):
    if not isinstance(data, dict):
        return {}
    top_status = str(data.get("status") or "").strip().casefold()
    if top_status and top_status not in {"ok", "success"}:
        return {}
    root_obs = (
        _parse_ts(data.get("observedAt") or data.get("checkedAt") or data.get("updatedAt") or data.get("timestamp"))
        or fallback_observed_at
    )
    result = {}

    def _merge_family_bucket(fam_map, fam_key, fb):
        prev = fam_map.get(fam_key)
        if prev is None:
            fam_map[fam_key] = fb
            return
        # If one bucket is fresh and the other is stale, prefer fresh; among same freshness, take tighter (lower) pct!
        if prev.get("stale") and not fb.get("stale"):
            fam_map[fam_key] = fb
            return
        if not prev.get("stale") and fb.get("stale"):
            return
        p_prev = prev.get("remainingPct")
        p_new = fb.get("remainingPct")
        if p_new is not None and (p_prev is None or p_new < p_prev):
            fam_map[fam_key] = fb
        elif p_new == p_prev and fb.get("resetsAt") is not None:
            if prev.get("resetsAt") is None or fb["resetsAt"] > prev["resetsAt"]:
                fam_map[fam_key] = fb

    def record_entry(ch_raw, payload):
        ch = canonical_channel(ch_raw, registry)
        if not ch or not isinstance(payload, dict):
            return
        row_status = str(payload.get("status") or "").strip().casefold()
        if row_status in _SKIP_PROVIDER_STATUSES:
            return
        entry_obs = (
            _parse_ts(
                payload.get("observedAt") or payload.get("checkedAt") or payload.get("updatedAt") or payload.get("timestamp")
            )
            or root_obs
        )
        entry_stale = bool(
            payload.get("stale") is True
            or row_status == "stale_fallback"
            or (now - entry_obs) > ttl_seconds
        )
        is_fam_scoped = (
            channel_capability(ch, registry)["quotaScope"] == "brainFamily"
            if registry is not None
            else (ch == "antigravity")
        )
        entry = result.setdefault(ch, {"observedAt": entry_obs, "stale": entry_stale, "source": source})
        if entry_obs > entry.get("observedAt", 0):
            entry["observedAt"] = entry_obs
            entry["stale"] = entry_stale

        fams = payload.get("families") or payload.get("groups")
        if isinstance(fams, dict):
            fam_out = entry.setdefault("families", {})
            for f_name, f_obj in fams.items():
                if not isinstance(f_obj, dict):
                    continue
                fb = _normalize_bucket(f_obj, entry_obs, entry_stale, source)
                if fb:
                    matched_fams = _classify_family_labels(f_name, registry) or [str(f_name).strip().casefold()]
                    for fam_key in matched_fams:
                        _merge_family_bucket(fam_out, fam_key, fb)
        elif isinstance(fams, list):
            fam_out = entry.setdefault("families", {})
            for f_obj in fams:
                if not isinstance(f_obj, dict):
                    continue
                f_name = str(f_obj.get("name") or f_obj.get("id") or f_obj.get("group") or f_obj.get("label") or "").strip()
                fb = _normalize_bucket(f_obj, entry_obs, entry_stale, source)
                if f_name and fb:
                    matched_fams = _classify_family_labels(f_name, registry)
                    if matched_fams:
                        for fam_key in matched_fams:
                            _merge_family_bucket(fam_out, fam_key, fb)
                    elif not is_fam_scoped:
                        _merge_family_bucket(fam_out, f_name.casefold(), fb)
                    else:
                        entry["unclassifiedWindows"] = True
        elif is_fam_scoped and isinstance(payload.get("windows"), list):
            # Keeper usage-limits flattens Antigravity model groups into windows[].label
            # (e.g. "Claude and GPT models · 5 小时", "Gemini Models · 5 小时").
            # Group by family so Claude/GPT hitting 0% NEVER locks Gemini under antigravity/*!
            fam_out = entry.setdefault("families", {})
            for w in payload["windows"]:
                if not isinstance(w, dict):
                    continue
                wb = _normalize_bucket(w, entry_obs, entry_stale, source)
                if not wb or wb.get("remainingPct") is None:
                    continue
                w_label = str(w.get("label") or w.get("name") or w.get("group") or w.get("id") or "")
                matched_fams = _classify_family_labels(w_label, registry)
                if matched_fams:
                    for fam_key in matched_fams:
                        _merge_family_bucket(fam_out, fam_key, wb)
                else:
                    entry["unclassifiedWindows"] = True
            if not fam_out:
                entry.pop("families", None)
        elif not is_fam_scoped:
            bucket = _normalize_bucket(payload, entry_obs, entry_stale, source)
            if bucket:
                cur_pct = entry.get("remainingPct")
                new_pct = bucket.get("remainingPct")
                cur_obs = entry.get("observedAt", 0)
                new_obs = bucket.get("observedAt", 0)
                if "remainingPct" not in entry or cur_pct is None:
                    entry.update(bucket)
                elif new_pct is not None:
                    if new_obs > cur_obs or (new_obs == cur_obs and new_pct < cur_pct):
                        entry.update(bucket)
                    elif new_obs == cur_obs and new_pct == cur_pct and bucket.get("resetsAt") is not None:
                        if entry.get("resetsAt") is None or bucket["resetsAt"] > entry["resetsAt"]:
                            entry.update(bucket)

    if isinstance(data.get("channels"), dict):
        for ch_raw, payload in data["channels"].items():
            record_entry(ch_raw, payload)

    for list_key in ("providers", "items", "limits"):
        val = data.get(list_key)
        if isinstance(val, dict):
            for ch_raw, payload in val.items():
                record_entry(ch_raw, payload)
        elif isinstance(val, list):
            for row in val:
                if not isinstance(row, dict):
                    continue
                ch_raw = row.get("channel") or row.get("provider") or row.get("id") or row.get("tool")
                if ch_raw:
                    record_entry(ch_raw, row)

    # Support direct `agy usage --json` top-level `groups`/`families` OR `command.data.groups` envelope
    if not result:
        cmd_groups = ((data.get("command") or {}).get("data") or {}).get("groups") if isinstance(data.get("command"), dict) else None
        if isinstance(cmd_groups, (dict, list)):
            record_entry("antigravity", {**data, "groups": cmd_groups})
        elif isinstance(data.get("groups") or data.get("families"), (dict, list)):
            record_entry("antigravity", data)

    return result


def read_live_quota(local_cfg=None, *, registry=None, now=None):
    """Read all configured read-only quota JSON snapshot files (zero subprocesses, zero network)."""
    cfg = read_local_config() if local_cfg is None else local_cfg
    reg = load_registry(policy=False) if registry is None else registry
    ts = time.time() if now is None else float(now)

    sources = []
    for name, spec in (cfg.get("quotaSensors") or {}).items():
        sources.append((name, spec["file"], int(spec.get("ttlSeconds", 600))))
    env_files = os.environ.get("AOX_QUOTA_SENSOR_FILE", "")
    for idx, raw in enumerate(p.strip() for p in env_files.split(os.pathsep) if p.strip()):
        sources.append((f"env:{idx}", raw, 600))

    merged = {}
    errors = []
    for name, raw_path, ttl in sources:
        path = Path(os.path.expanduser(raw_path))
        if not path.is_file():
            errors.append({"sensor": name, "error": "file not found"})
            continue
        try:
            st = path.stat()
            if st.st_size > _MAX_SENSOR_BYTES:
                errors.append({"sensor": name, "error": "sensor file exceeds 2MB limit"})
                continue
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            errors.append({"sensor": name, "error": str(exc)})
            continue
        parsed = _parse_sensor_payload(
            payload, fallback_observed_at=st.st_mtime, ttl_seconds=ttl, source=name, registry=reg, now=ts
        )
        for ch, entry in parsed.items():
            prev = merged.get(ch)
            if prev is None or entry.get("observedAt", 0) >= prev.get("observedAt", 0):
                merged[ch] = entry
    return {"channels": merged, "sensorCount": len(sources), "errors": errors}


def reconcile_live_quota(live_quota, *, registry=None, now=None):
    """Atomically reconcile fresh sensor readings with local circuit breakers."""
    ts = time.time() if now is None else float(now)
    reg = load_registry(policy=False) if registry is None else registry
    healed = []
    synced = []

    def _apply(channel, family, bucket):
        if not isinstance(bucket, dict) or bucket.get("stale"):
            return
        res = reconcile_quota_reading(
            channel,
            family,
            remaining_pct=bucket.get("remainingPct"),
            resets_at=bucket.get("resetsAt"),
            observed_at=float(bucket.get("observedAt") or 0),
            source=bucket.get("source") or "sensor",
            registry=reg,
            now=ts,
        )
        healed.extend(res["healedToHalfOpen"])
        synced.extend(res["synced"])

    for ch, entry in (live_quota.get("channels") or {}).items():
        if isinstance(entry.get("families"), dict):
            for fam, f_bucket in entry["families"].items():
                _apply(ch, fam, f_bucket)
        elif channel_capability(ch, reg)["quotaScope"] != "brainFamily":
            _apply(ch, None, entry)

    return {"healedToHalfOpen": healed, "synced": synced}


def _select_probe_model(ch, row, reg):
    """For inference probes, pick an explicit allowlisted model when driverModelAllowlist restricts the channel."""
    if ch == "antigravity":
        return None  # `agy usage --json` is a pure quota read, not model inference.
    allowlist = ((reg or {}).get("policies") or {}).get("driverModelAllowlist") or {}
    ch_canon = canonical_channel(ch, reg)
    row_id = str(row["id"]).casefold()
    kind_low = str(row["kind"]).casefold()
    for key, allowed in allowlist.items():
        k_low = str(key).strip().casefold()
        k_canon = canonical_channel(k_low, reg)
        if k_low in {ch_canon, row_id, kind_low} or k_canon in {ch_canon, row_id, kind_low}:
            valid = [str(m).strip() for m in allowed if isinstance(m, str) and m.strip()]
            if not valid:
                raise PolicyError(f"Policy allowlist for {key!r} is empty")
            return valid[0]
    return "default"


def _check_probe_policy(ch, executable, reg):
    row = find_cli_row(ch, reg)
    if not row:
        return False, None, f"unknown CLI {ch!r}"
    try:
        probe_model = _select_probe_model(ch, row, reg)
        check_model = "*" if ch == "antigravity" else probe_model
        check_policy(reg, row["kind"], row["id"], check_model)
        if executable:
            stem = Path(executable).stem.casefold()
            for actual in reg.get("cliCatalog") or []:
                if stem in {n.casefold() for n in (*(actual.get("find") or ()), actual["id"])}:
                    check_policy(reg, actual["kind"], actual["id"], check_model)
    except PolicyError as exc:
        return False, None, str(exc)
    return True, probe_model, None


def _has_valid_remaining_pct(parsed):
    for entry in (parsed or {}).values():
        if not isinstance(entry, dict):
            continue
        if entry.get("remainingPct") is not None:
            return True
        for fb in (entry.get("families") or {}).values():
            if isinstance(fb, dict) and fb.get("remainingPct") is not None:
                return True
    return False


def _active_cli_probe(cli_id, executable, timeout=12.0, *, probe_model=None, registry=None, now=None):
    """Run a minimal, safe, read-only CLI handshake (no shell=True) and parse real response semantics."""
    ts = time.time() if now is None else float(now)
    explicit_mod = probe_model if (probe_model and probe_model != "default") else None
    if cli_id == "antigravity":
        argv = [executable, "usage", "--json"]
    elif cli_id == "codex":
        argv = [executable, "exec", "--sandbox", "read-only", "--skip-git-repo-check"]
        if explicit_mod:
            argv += ["-m", explicit_mod]
        argv.append("Reply with OK only.")
    elif cli_id == "grok":
        argv = [executable, "-p", "Reply with OK only."]
        if explicit_mod:
            argv += ["-m", explicit_mod]
    elif cli_id == "claude":
        argv = [executable, "-p", "--tools", ""]
        if explicit_mod:
            argv += ["--model", explicit_mod]
        argv.append("Reply with OK only.")
    else:
        return {"probed": False, "reason": f"No built-in lightweight active probe for {cli_id}"}

    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=child_env(),
        start_new_session=(os.name != "nt"),
        creationflags=(
            (getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
            if os.name == "nt"
            else 0
        ),
    )
    try:
        out_b, err_b = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        return {"probed": True, "ok": False, "outcome": "timeout", "detail": f"probe timed out after {timeout}s"}
    except Exception as exc:
        kill_tree(proc)
        return {"probed": True, "ok": False, "outcome": "error", "detail": str(exc)}

    out = out_b.decode("utf-8", errors="replace").strip()
    err = err_b.decode("utf-8", errors="replace").strip()

    # Antigravity `usage --json` MUST contain at least one valid remainingPct — NEVER treat empty/0% as healthy!
    if cli_id == "antigravity":
        if proc.returncode != 0 or not out:
            return {"probed": True, "ok": False, "outcome": "error", "detail": (err or out)[:400]}
        try:
            payload = json.loads(out)
        except ValueError:
            return {"probed": True, "ok": False, "outcome": "error", "detail": "unparseable agy usage JSON"}
        parsed = _parse_sensor_payload(
            payload, fallback_observed_at=ts, ttl_seconds=600, source="agy-usage-probe", registry=registry, now=ts
        )
        if not parsed or not _has_valid_remaining_pct(parsed):
            return {"probed": True, "ok": False, "outcome": "error", "detail": "agy usage JSON contained no valid remainingPct"}
        rec = reconcile_live_quota({"channels": parsed}, registry=registry, now=ts)
        return {"probed": True, "ok": True, "outcome": "sensor_reconciled", "parsed": parsed, "reconciled": rec}

    if proc.returncode == 0 and out:
        return {"probed": True, "ok": True, "outcome": "success", "model": probe_model or "default", "detail": out[:200]}
    combined = f"{err}\n{out}".strip()
    low = combined.casefold()
    is_quota = any(tok in low for tok in ("rate limit", "usage limit", "quota", "429", "credit balance", "额度"))
    return {
        "probed": True,
        "ok": False,
        "outcome": "quota" if is_quota else "error",
        "model": probe_model or "default",
        "detail": combined[:400],
    }


def probe_channels(channels=None, *, active=False, timeout=12.0, registry=None, local_cfg=None, now=None):
    """Refresh live health via sensors (always) and optional policy-checked minimal active CLI probes."""
    reg = load_registry() if registry is None else registry
    cfg = read_local_config() if local_cfg is None else local_cfg
    ts = time.time() if now is None else float(now)

    live = read_live_quota(cfg, registry=reg, now=ts)
    reconciled = reconcile_live_quota(live, registry=reg, now=ts)
    active_results = []

    if active:
        discovered = discover_clis(reg)
        st = read_state()
        target_chs = [canonical_channel(c, reg) for c in (channels or []) if c]
        if not target_chs:
            target_chs = sorted({
                canonical_channel(k.split("/", 1)[0], reg)
                for k in (st.get("breakers") or {})
                if "/" in k
            })
        for ch in target_chs:
            q_stat, q_key, _ = interface_status(cfg, cli_id=ch, provider=ch, registry=reg)
            if q_stat in BLOCKING_STATUSES:
                active_results.append({"channel": ch, "skipped": True, "reason": f"permanently marked {q_stat} ({q_key})"})
                continue
            row = find_cli_row(ch, reg)
            exe = discovered.get(row["id"]) if row else discovered.get(ch)
            pol_ok, probe_model, pol_err = _check_probe_policy(ch, exe, reg)
            if not pol_ok:
                active_results.append({"channel": ch, "skipped": True, "reason": f"policy: {pol_err}"})
                continue
            if not exe:
                active_results.append({"channel": ch, "skipped": True, "reason": "CLI not installed locally"})
                continue
            # H6: After selecting concrete inference model, re-check model-level local_config permanent blocks!
            if ch != "antigravity" and row:
                mq_stat, mq_key, _ = interface_status(
                    cfg, cli_id=row["id"], provider=ch, driver=row["kind"], model=probe_model, registry=reg
                )
                if mq_stat in BLOCKING_STATUSES:
                    active_results.append({"channel": ch, "skipped": True, "reason": f"permanently marked {mq_stat} ({mq_key})"})
                    continue
            # H5: Inference probes MUST respect active canary leases across ALL breaker states (open AND half_open)!
            canary_keys = None
            if ch != "antigravity" and row:
                probe_cand = {"cliId": row["id"], "provider": ch, "driverKind": row["kind"], "model": probe_model or "default"}
                b_stat = breaker_status(probe_cand, read_state(), registry=reg, now=ts)
                if b_stat.get("canaryBusy"):
                    active_results.append({"channel": ch, "skipped": True, "reason": "breaker:canary_busy"})
                    continue
                if b_stat["state"] == "half_open":
                    lease = acquire_canary_lease(
                        probe_cand, owner="aox-probe", registry=reg, ttl=max(30.0, float(timeout) + 15.0), now=ts
                    )
                    if not lease["granted"]:
                        active_results.append({"channel": ch, "skipped": True, "reason": "breaker:half_open_canary_busy"})
                        continue
                    canary_keys = lease.get("matchedKeys") or lease.get("matchedKey")
            try:
                res = _active_cli_probe(ch, exe, timeout=timeout, probe_model=probe_model, registry=reg, now=ts)
                if res.get("probed"):
                    pm = res.get("model") or probe_model or "default"
                    if res.get("outcome") == "success":
                        record_event(f"{ch}/{pm}", "success", task_tag="probe", source="probe", registry=reg, now=ts)
                    elif res.get("outcome") == "quota":
                        record_event(
                            f"{ch}/{pm}" if pm != "default" else f"{ch}/*",
                            "quota",
                            task_tag="probe",
                            error_text=res.get("detail", ""),
                            source="probe",
                            registry=reg,
                            now=ts,
                        )
                    elif res.get("outcome") == "timeout":
                        record_event(
                            f"{ch}/probe",
                            "timeout",
                            task_tag="probe",
                            note=res.get("detail", ""),
                            source="probe",
                            event_only=True,
                            registry=reg,
                            now=ts,
                        )
            finally:
                if canary_keys:
                    release_canary_lease(canary_keys, owner="aox-probe", now=ts)
            active_results.append({"channel": ch, **res})

    return {
        "liveQuota": live,
        "reconciled": reconciled,
        "activeProbes": active_results,
    }
