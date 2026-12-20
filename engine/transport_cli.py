"""Unified task-contract executor for CLI, ACP, and local HTTP transports.

Hard invariants:
  - Strict schema validation on contract types (target, writePaths, taskNature, allowLocalCritical).
  - Upfront primary-target identity & policy validation (never masked by fallbacks).
  - Executes ONLY explicit targets (+ optional explicit fallbacks) with exact per-shard workspace
    auditing (serializing shared-root writable folders so cross-shard writes are NEVER masked).
  - Hard monotonic deadlines across root lock, slot wait, snapshots, execution, and fallbacks.
  - Holds concurrency slot & half-open canary lease UNTIL AFTER audit and symmetric event write.
"""
import json
import math
import os
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext
from pathlib import Path

from . import guardrails, modes, project_profile, transport_acp, transport_local
from .local_config import BLOCKING_STATUSES, interface_status, read_local_config
from .registry import (
    PolicyError,
    canonical_channel,
    check_policy,
    discover_clis,
    effective_traits,
    find_cli_row,
    infer_brain_family,
    load_registry,
)
from .state import (
    acquire_canary_lease,
    breaker_status,
    read_state,
    record_event,
    release_canary_lease,
)

_PROVIDER_QUOTA_LINE_RE = re.compile(
    r"(?:quota[\s_-]*exceeded|insufficient[\s_-]*quota|usage[\s_-]*limit(?:\s+(?:reached|exceeded))?|"
    r"rate[\s_-]*limit(?:[\s_-]*exceeded|\s+reached)?|too\s+many\s+requests|"
    r"http[\s/:_-]*429\b|status(?:\s+code)?\s*[:=]?\s*429\b|\b429\s+too\s+many\s+requests|"
    r"credit\s+balance\s+is\s+too\s+low|hit\s+your\s+(?:5-hour|weekly|daily|usage|plan|rate)\s+limit|"
    r"out\s+of\s+(?:usage\s+)?(?:credits|quota)|billing\s+hard\s+limit|额度(?:不足|耗尽|已用完|达上限))",
    re.I,
)
_QUOTA_CONTEXT_PREFIX_RE = re.compile(
    r"^(?:\[?\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}[^\]]*\]?\s*)?"
    r"(?:api[\s_-]*error|provider[\s_-]*error|http[\s_-]*error|rate[\s_-]*limit[\s_-]*error|"
    r"quota[\s_-]*error|openai[\s_-]*error|anthropic[\s_-]*error|codex[\s_-]*error|"
    r"error|fatal|exception|http\s+\d{3}|status(?:\s+code)?\s*[:=]?\s*\d{3}|"
    r"you(?:'ve|\s+have)\s+(?:reached|hit|exceeded)|your\s+(?:credit\s+balance|quota|usage\s+limit)|"
    r"rate[\s_-]*limit|too\s+many\s+requests|insufficient[\s_-]*quota|quota[\s_-]*exceeded)\b",
    re.I,
)
_JSON_QUOTA_TYPES = frozenset({
    "rate_limit_error", "rate_limit_exceeded", "insufficient_quota", "quota_exceeded", "usage_limit_reached",
})
_TRANSIENT_RE = re.compile(
    r"(?:http[\s/:_-]*(?:502|503|504|529)\b|overloaded|service\s+unavailable|bad\s+gateway|"
    r"gateway\s+timeout|connection\s+reset|temporarily\s+unavailable|econnreset)",
    re.I,
)


def _decode_stream(raw):
    if raw is None:
        return ""
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def _json_quota_line(line):
    text = line.strip()
    if not text.startswith("{") or not text.endswith("}"):
        return None
    try:
        obj = json.loads(text)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    err = obj.get("error")
    if isinstance(err, dict):
        etype = str(err.get("type") or err.get("code") or "").strip().casefold()
        status = err.get("status") or obj.get("status")
        msg = str(err.get("message") or "")
        if etype in _JSON_QUOTA_TYPES or status == 429 or _PROVIDER_QUOTA_LINE_RE.search(msg):
            return msg or text
    elif isinstance(err, str) and obj.get("status") == 429:
        return err
    if obj.get("code") == 429 or (isinstance(obj.get("message"), str) and _PROVIDER_QUOTA_LINE_RE.search(obj["message"])):
        return str(obj.get("message") or text)
    return None


def classify_error(code, output, stderr="", *, is_timeout=False):
    """Return (outcome, matched_line, structured_provider_signal) or (None, '', False)."""
    if code == 0 and not is_timeout:
        return None, "", False
    err_tail = (stderr or "")[-2048:]
    lines = [ln.strip() for ln in err_tail.splitlines() if ln.strip()]
    if not lines and not is_timeout:
        lines = [ln.strip() for ln in (output or "")[-1024:].splitlines() if ln.strip()]

    for ln in reversed(lines):
        j_msg = _json_quota_line(ln)
        if j_msg:
            return "quota", j_msg, True
        if _QUOTA_CONTEXT_PREFIX_RE.match(ln) and _PROVIDER_QUOTA_LINE_RE.search(ln):
            return "quota", ln, True

    if is_timeout:
        return "timeout", "", False

    for ln in reversed(lines):
        if _PROVIDER_QUOTA_LINE_RE.search(ln):
            return "quota", ln, False
    for ln in reversed(lines):
        if _TRANSIENT_RE.search(ln):
            return "transient", ln, False
    return "error", (lines[-1] if lines else ""), False


def _classify_rpc_error(exc):
    """Inspect ACP RpcError directly (code + full untrimmed JSON) before falling back to line matching."""
    raw = str(exc)
    if getattr(exc, "code", None) == 429:
        j_msg = _json_quota_line(raw)
        return "quota", (j_msg or raw), True
    j_msg = _json_quota_line(raw)
    if j_msg:
        return "quota", j_msg, True
    det, line, structured = classify_error(1, "", raw)
    return (det or "error"), line, structured


def _parse_single_target(raw, job, *, label="target"):
    if isinstance(raw, dict):
        t = dict(raw)
        raw_cli = t.get("cli") if "cli" in t else (t.get("cliId") if "cliId" in t else t.get("channel"))
        if not isinstance(raw_cli, str) or not raw_cli.strip():
            raise PolicyError(f"Invalid {label} missing cli: {raw!r}")
        cli = raw_cli.strip()
        if "model" in t and t["model"] is not None:
            if not isinstance(t["model"], str) or not t["model"].strip() or t["model"].strip() == "*":
                raise PolicyError(f"Invalid explicit {label} model: {t['model']!r}")
            model = t["model"].strip()
        else:
            model = "default"
    elif isinstance(raw, str) and "/" in raw:
        ch, mod = raw.split("/", 1)
        cli = ch.strip()
        model = mod.strip()
        if not cli or not model or model == "*":
            raise PolicyError(f"Invalid {label} selector: {raw!r}")
        t = {"cli": cli, "model": model}
    else:
        raise PolicyError(f"Invalid {label}: expected object or 'cli/model' string")
    return {
        "cli": cli,
        "model": model,
        "effort": t.get("effort") or job.get("effort"),
        "search": bool(t.get("search", job.get("search", False))),
    }


def _normalize_targets(job):
    """Require an explicit primary target BEFORE parsing optional fallbacks (fallbacks-only is rejected)."""
    raw_primary = job.get("target")
    if raw_primary is not None:
        primary = _parse_single_target(raw_primary, job, label="target")
    elif job.get("cli") is not None:
        raw_t = {"cli": job.get("cli")}
        if "model" in job and job.get("model") is not None:
            raw_t["model"] = job["model"]
        primary = _parse_single_target(raw_t, job, label="target")
    else:
        raise PolicyError("Unified task contract requires an explicit primary 'target' (cli + model)")

    targets = [primary]
    raw_fbs = job.get("fallbacks")
    if raw_fbs is not None:
        if not isinstance(raw_fbs, list):
            raise PolicyError("Contract 'fallbacks' must be a list of targets")
        for fb in raw_fbs:
            targets.append(_parse_single_target(fb, job, label="fallback"))
    return targets


def _validate_contract_fields(job, readonly, *, card=None):
    if not isinstance(job.get("prompt"), str) or not job["prompt"].strip():
        raise PolicyError("Contract requires a non-empty string 'prompt'")
    if "round" in job:
        rv = job["round"]
        if type(rv) is not int or rv < 1:
            raise PolicyError("Contract 'round' must be a positive integer")
        if card is not None and rv > card["max_rounds"]:
            raise PolicyError(f"Contract 'round'={rv} exceeds mode {card['id']!r} max_rounds={card['max_rounds']}")
    if "timeout" in job:
        tv = job["timeout"]
        if not isinstance(tv, (int, float)) or isinstance(tv, bool) or not math.isfinite(tv) or tv <= 0:
            raise PolicyError("Contract 'timeout' must be a positive finite number")
    if "maxSeconds" in job:
        ms = job["maxSeconds"]
        if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not math.isfinite(ms) or ms <= 0:
            raise PolicyError("Contract 'maxSeconds' must be a positive finite number")

    raw_wp = job.get("writePaths")
    if raw_wp is None:
        write_paths = []
    elif isinstance(raw_wp, list) and all(isinstance(p, str) for p in raw_wp):
        write_paths = list(raw_wp)
    else:
        raise PolicyError("Contract 'writePaths' must be a list of relative path strings")

    raw_nature = job.get("taskNature")
    if raw_nature is None:
        task_nature = []
    elif isinstance(raw_nature, list) and all(isinstance(n, str) for n in raw_nature):
        task_nature = [n.strip() for n in raw_nature if n.strip()]
    else:
        raise PolicyError("Contract 'taskNature' must be a list of strings (not a bare string)")

    raw_allow_loc = job.get("allowLocalCritical", False)
    if not isinstance(raw_allow_loc, bool):
        raise PolicyError("Contract 'allowLocalCritical' must be a boolean")

    if not readonly and not write_paths:
        raise PolicyError("Writable mode requires a non-empty 'writePaths' list")
    return write_paths, task_nature, raw_allow_loc


def _build_command(row, executable, target, folder, prompt, readonly, job):
    kind = row["kind"]
    model = target["model"]
    effort = target.get("effort")
    if kind == "codex":
        argv = [executable, "exec", "--skip-git-repo-check", "--sandbox", "read-only" if readonly else "workspace-write"]
        if model and model != "default":
            argv += ["-m", model]
        if effort:
            argv += ["-c", f'model_reasoning_effort="{effort}"']
        if target.get("search"):
            argv.append("--search")
        argv.append(prompt)
        return argv
    if kind == "agy":
        argv = [executable, "-p", prompt]
        if model and model != "default":
            argv += ["--model", model]
        if effort:
            argv += ["--effort", str(effort)]
        if readonly:
            argv += ["--mode", "plan"]
        return argv
    if kind == "claude":
        argv = [executable, "-p", prompt]
        if model and model != "default":
            argv += ["--model", model]
        if readonly:
            argv += ["--tools", ""]
        return argv
    if kind == "grok":
        argv = [executable, "-p", prompt]
        if model and model != "default":
            argv += ["-m", model]
        return argv
    if kind == "cursor":
        argv = [executable, "-p", prompt]
        if model and model != "default":
            argv += ["--model", model]
        return argv
    if kind == "kimi":
        argv = [executable, "--print", "-p", prompt]
        if model and model != "default":
            argv += ["-m", model]
        return argv
    raise PolicyError(f"Unsupported CLI kind {kind!r} for {row['id']}")


def _execute_target(row, executable, target, folder, prompt, readonly, job, profile, *, timeout, abs_write_paths, deadline=None):
    if row["kind"] == "acp" or (row["kind"] == "kimi" and readonly and row.get("acpArgs")):
        args = row.get("acpArgs") if row["kind"] == "kimi" else row.get("args", [])
        return transport_acp.run_acp(
            [executable, *args],
            folder,
            prompt,
            model=target["model"],
            effort=target.get("effort"),
            readonly=readonly,
            session_id=job.get("sessionId"),
            timeout=timeout,
            write_paths=abs_write_paths,
            profile=profile,
            deadline=deadline,
        )
    _remaining_or_raise(deadline, "before process launch")
    argv = _build_command(row, executable, target, folder, prompt, readonly, job)
    proc = transport_acp.start_process(argv, folder)
    try:
        comm_timeout = timeout
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                transport_acp.kill_tree(proc)
                raise _BudgetTimeoutError("Exceeded hard budget.maxSeconds after process launch")
            comm_timeout = min(timeout, rem)
        out_b, err_b = proc.communicate(timeout=comm_timeout)
    except _BudgetTimeoutError:
        transport_acp.kill_tree(proc)
        raise
    except subprocess.TimeoutExpired as exc:
        transport_acp.kill_tree(proc)
        raise exc
    except Exception:
        transport_acp.kill_tree(proc)
        raise
    return {
        "exitCode": proc.returncode,
        "output": _decode_stream(out_b).strip(),
        "stderr": _decode_stream(err_b).strip(),
    }


def _to_snapshot_coords(rel_paths, profile_root, snap_root):
    if profile_root == snap_root:
        return list(rel_paths)
    prefix = profile_root.relative_to(snap_root).as_posix()
    return [f"{prefix}/{p}" if prefix and prefix != "." else p for p in rel_paths]


def _violations(before, after, snap_allowed, profile, snap_root):
    bad = []
    prof_root = getattr(profile, "root", snap_root)
    for path in guardrails.changed_paths(before, after):
        if path == "<workspace baseline>" or project_profile.is_aox_meta_path(path):
            bad.append(path)
            continue
        if not snap_allowed or not any(path == a or path.startswith(a.rstrip("/") + "/") for a in snap_allowed):
            bad.append(path)
            continue
        full_p = (snap_root / path).resolve(strict=False)
        if not full_p.is_relative_to(prof_root):
            bad.append(path)
            continue
        prof_rel = full_p.relative_to(prof_root).as_posix()
        if (
            project_profile.is_readonly_path(prof_rel, profile)
            or project_profile.is_shared_ledger(prof_rel, profile)
            or project_profile.is_protected_read_file(prof_rel, profile)
        ):
            bad.append(path)
    return bad


class _BudgetTimeoutError(TimeoutError):
    pass


def _remaining_or_raise(deadline, stage):
    if deadline is None:
        return None
    rem = deadline - time.monotonic()
    if rem <= 0:
        raise _BudgetTimeoutError(f"Exceeded hard budget.maxSeconds ({stage})")
    return rem


@contextmanager
def _timed_lock(lock, deadline):
    if lock is None:
        yield
        return
    if deadline is None:
        lock.acquire()
    else:
        rem = _remaining_or_raise(deadline, "waiting for workspace write lock")
        if not lock.acquire(timeout=rem):
            raise _BudgetTimeoutError("Exceeded hard budget.maxSeconds waiting for workspace write lock")
    try:
        yield
    finally:
        lock.release()


def _slot_allocator(registry):
    per_pol = (registry.get("policies") or {}).get("perProviderMaxParallel") or {}
    default_cap = max(1, int(per_pol.get("default", 6)))
    limited_cap = max(1, int(per_pol.get("limited", 2)))
    guard = threading.Lock()
    sems = {}

    @contextmanager
    def acquire(channel, quota_status=None, *, deadline=None):
        with guard:
            ch_sem = sems.get(("ch", channel))
            if ch_sem is None:
                ch_sem = threading.BoundedSemaphore(default_cap)
                sems[("ch", channel)] = ch_sem
            lim_sem = None
            if quota_status == "limited":
                lim_sem = sems.get(("lim", channel))
                if lim_sem is None:
                    lim_sem = threading.BoundedSemaphore(limited_cap)
                    sems[("lim", channel)] = lim_sem

        def _acq(sem, label):
            if deadline is None:
                sem.acquire()
                return
            rem = _remaining_or_raise(deadline, label)
            if not sem.acquire(timeout=rem):
                raise _BudgetTimeoutError(f"Exceeded hard budget.maxSeconds ({label})")

        if lim_sem is not None:
            _acq(lim_sem, "waiting for limited concurrency slot")
        try:
            _acq(ch_sem, "waiting for channel concurrency slot")
            try:
                yield
            finally:
                ch_sem.release()
        finally:
            if lim_sem is not None:
                lim_sem.release()

    return acquire


def _check_executable_stem_policy(executable, model, reg):
    if not executable:
        return
    stem = Path(executable).stem.casefold()
    for actual in reg.get("cliCatalog") or []:
        if stem in {n.casefold() for n in (*(actual.get("find") or ()), actual["id"])}:
            check_policy(reg, actual["kind"], actual["id"], model)


def _check_task_nature_guard(mode_id, task_nature, channel, brain_family, driver, reg, *, allow_local_critical=False):
    if channel == "local" and mode_id in {"advise", "review"} and not allow_local_critical:
        return f"local transport is isolated from {mode_id!r} (complex architecture / final verdict)"
    natures = {str(n).strip().casefold() for n in (task_nature or []) if str(n).strip()}
    if not natures:
        return None
    traits = effective_traits(channel, brain_family, reg, driver=driver)
    avoid = {str(a).strip().casefold() for a in traits.get("avoidFor") or []}
    conflict = sorted(natures & avoid)
    if conflict:
        return f"target avoids explicit taskNature {conflict} ({traits.get('bestFor') or channel})"
    return None


def _validate_primary_target(primary, reg, discovered, *, executor=None):
    p_canon = canonical_channel(primary["cli"], reg) or primary["cli"].casefold()
    if p_canon == "local":
        return
    p_row = find_cli_row(primary["cli"], reg)
    if not p_row:
        raise PolicyError(f"Unknown primary CLI target: {primary['cli']!r}")
    check_policy(reg, p_row["kind"], p_row["id"], primary["model"])
    p_exe = discovered.get(p_row["id"])
    if not p_exe and executor is None:
        raise PolicyError(f"Primary CLI {p_row['id']!r} is not installed locally")
    _check_executable_stem_policy(p_exe, primary["model"], reg)


def submit(
    job,
    *,
    registry=None,
    local_cfg=None,
    slot_alloc=None,
    root_lock=None,
    executor=None,
    deadline=None,
):
    """Execute an explicit task contract with strict type checks, hard deadlines, and audit-before-report ordering."""
    entry_now = time.monotonic()
    if os.environ.get("AOX_ACTIVE") == "1":
        raise PolicyError("Recursive AOX dispatch is forbidden (AOX_ACTIVE=1)")
    if not isinstance(job, dict):
        raise PolicyError("Contract job must be a JSON object")
    if "maxSeconds" in job:
        ms = job["maxSeconds"]
        if not isinstance(ms, (int, float)) or isinstance(ms, bool) or not math.isfinite(ms) or ms <= 0:
            raise PolicyError("Contract 'maxSeconds' must be a positive finite number")
        job_deadline = entry_now + float(ms)
        deadline = min(deadline, job_deadline) if deadline is not None else job_deadline

    reg = load_registry() if registry is None else registry
    lcfg = read_local_config() if local_cfg is None else local_cfg
    mode_id = str(job.get("mode") or "investigate").strip()
    all_modes = modes.load_modes(reg)
    if mode_id not in all_modes:
        raise ValueError(f"Unknown mode {mode_id!r}; expected one of {sorted(all_modes)}")
    card = all_modes[mode_id]
    readonly = card["access"] == "read"
    write_paths, task_nature, allow_local_critical = _validate_contract_fields(job, readonly, card=card)
    folder = Path(job.get("folder") or ".").resolve()
    profile = project_profile.load_profile(folder, registry=reg)
    if not readonly:
        project_profile.validate_write_paths([{"writePaths": write_paths}], profile)
    allowed = [project_profile.relative_name(p) for p in write_paths] if not readonly else []
    snap_root = guardrails.snapshot_root(profile.root)
    snap_allowed = _to_snapshot_coords(allowed, profile.root, snap_root) if not readonly else []
    abs_write_paths = [str((profile.root / p).resolve()) for p in allowed]

    targets = _normalize_targets(job)
    discovered = discover_clis(reg)
    task_tag = str(job.get("taskTag") or mode_id)
    job_id = str(job.get("id") or f"job-{int(time.time() * 1000)}")
    attempts = []

    # Upfront primary target validation: unknown CLI, policy/stem conflict, or uninstalled CLI NEVER masked by fallbacks!
    _validate_primary_target(targets[0], reg, discovered, executor=executor)

    try:
        _remaining_or_raise(deadline, "before prompt/diff preparation")
    except _BudgetTimeoutError as exc:
        return {"jobId": job_id, "exitCode": 1, "status": "BUDGET_TIMEOUT", "attempts": attempts, "reason": str(exc)}

    diff_obj = guardrails.collect_diff(folder, job.get("diffBase"), profile) if card["diff"] else None
    full_prompt = modes.compose_prompt(
        card,
        str(job["prompt"]),
        profile=profile if profile else None,
        diff=diff_obj,
        round_number=int(job.get("round", 1)),
        write_paths=allowed,
    )

    for tgt in targets:
        try:
            _remaining_or_raise(deadline, "before target dispatch")
        except _BudgetTimeoutError as exc:
            return {"jobId": job_id, "exitCode": 1, "status": "BUDGET_TIMEOUT", "attempts": attempts, "reason": str(exc)}

        raw_cli = tgt["cli"]
        canon_cli = canonical_channel(raw_cli, reg) or raw_cli.casefold()
        model = tgt["model"]
        is_local = canon_cli == "local"

        if is_local:
            if not readonly:
                attempts.append({"target": f"local/{model}", "rejected": "local transport is read-only"})
                continue
            row = {"id": "local", "kind": "local"}
            cli_id = "local"
            entries = transport_local.discover_local_models(reg, deadline=deadline)
            try:
                _remaining_or_raise(deadline, "after local model discovery")
            except _BudgetTimeoutError as exc:
                return {"jobId": job_id, "exitCode": 1, "status": "BUDGET_TIMEOUT", "attempts": attempts, "reason": str(exc)}
            local_entry = transport_local.select_model(
                entries, reg, None if model == "default" else model, local_config=lcfg
            )
            if not local_entry and executor is None:
                attempts.append({"target": f"local/{model}", "rejected": "local model unavailable"})
                continue
            eff_model = local_entry["model"] if local_entry else model
            executable = None
        else:
            row = find_cli_row(raw_cli, reg)
            if not row:
                attempts.append({"target": f"{raw_cli}/{model}", "rejected": f"unknown CLI {raw_cli!r}"})
                continue
            cli_id = row["id"]
            eff_model = model
            local_entry = None
            executable = discovered.get(cli_id)

        try:
            check_policy(reg, row["kind"], cli_id, eff_model)
            _check_executable_stem_policy(executable, eff_model, reg)
        except PolicyError as exc:
            attempts.append({"target": f"{cli_id}/{eff_model}", "rejected": str(exc)})
            continue

        brain = infer_brain_family(eff_model, provider=canon_cli, driver=row["kind"], cli_id=cli_id, registry=reg)
        nature_err = _check_task_nature_guard(
            mode_id, task_nature, canon_cli, brain, row["kind"], reg, allow_local_critical=allow_local_critical
        )
        if nature_err:
            attempts.append({"target": f"{cli_id}/{eff_model}", "rejected": nature_err})
            continue

        q_stat, q_key, _ = interface_status(
            lcfg, provider=canon_cli, driver=row["kind"], cli_id=cli_id, model=eff_model, registry=reg
        )
        if q_stat in BLOCKING_STATUSES:
            attempts.append({"target": f"{cli_id}/{eff_model}", "rejected": f"local_config {q_stat} ({q_key})"})
            continue
        if not is_local and not executable and executor is None:
            attempts.append({"target": f"{cli_id}/{eff_model}", "rejected": f"CLI {cli_id!r} not installed"})
            continue

        cand = {"cliId": cli_id, "provider": canon_cli, "driverKind": row["kind"], "model": eff_model, "brainFamily": brain}
        ctx = slot_alloc(canon_cli, q_stat, deadline=deadline) if slot_alloc else nullcontext()

        try:
            with _timed_lock(root_lock, deadline), ctx:
                rem = _remaining_or_raise(deadline, "after acquiring slot")
                b_stat = breaker_status(cand, read_state(), registry=reg)
                if b_stat["state"] == "open":
                    attempts.append({
                        "target": f"{cli_id}/{eff_model}",
                        "rejected": f"breaker:open ({b_stat['reason']}, retryAfterSec={b_stat['retryAfterSec']})",
                    })
                    continue

                base_timeout = float(job.get("timeout", 120 if is_local else 300))
                eff_timeout = min(base_timeout, rem) if rem is not None else base_timeout
                canary_keys = None
                if b_stat["state"] == "half_open":
                    lease_ttl = max(120.0, eff_timeout + 30.0)
                    lease = acquire_canary_lease(cand, owner=job_id, registry=reg, ttl=lease_ttl)
                    if not lease["granted"]:
                        attempts.append({"target": f"{cli_id}/{eff_model}", "rejected": "breaker:half_open_canary_busy"})
                        continue
                    canary_keys = lease.get("matchedKeys") or lease.get("matchedKey")

                try:
                    before = guardrails.snapshot(profile.root)
                    # Re-check hard deadline AFTER snapshot immediately before launching executor!
                    rem_exec = _remaining_or_raise(deadline, "after workspace snapshot")
                    eff_timeout = min(base_timeout, rem_exec) if rem_exec is not None else base_timeout
                    start = time.monotonic()
                    outcome = None
                    err_line = ""
                    structured = False
                    try:
                        if executor is not None:
                            result = executor(row, executable, {**tgt, "model": eff_model}, folder, full_prompt, readonly, job, profile)
                        elif is_local:
                            # record=False so submit audits workspace FIRST and records ONCE with structured reason!
                            result = transport_local.run_local(
                                local_entry,
                                full_prompt,
                                timeout=eff_timeout,
                                local_config=lcfg,
                                record=False,
                                deadline=deadline,
                                registry=reg,
                            )
                            if result.get("reason"):
                                outcome = result["reason"]
                                err_line = str(result.get("output") or "")
                        else:
                            result = _execute_target(
                                row, executable, tgt, folder, full_prompt, readonly, job, profile,
                                timeout=eff_timeout, abs_write_paths=abs_write_paths, deadline=deadline,
                            )
                    except _BudgetTimeoutError as exc:
                        outcome = "budget_timeout"
                        err_line = str(exc)
                        result = {"exitCode": 1, "output": str(exc), "stderr": ""}
                    except transport_acp.RpcError as exc:
                        outcome, err_line, structured = _classify_rpc_error(exc)
                        result = {"exitCode": 1, "output": str(exc), "stderr": str(exc)}
                    except subprocess.TimeoutExpired as exc:
                        tout_out = _decode_stream(exc.stdout).strip()
                        tout_err = _decode_stream(exc.stderr).strip()
                        det, err_line, structured = classify_error(1, tout_out, tout_err, is_timeout=True)
                        outcome = det if det == "quota" else "timeout"
                        result = {"exitCode": 1, "output": tout_out or str(exc), "stderr": tout_err}
                    except TimeoutError as exc:
                        det, err_line, structured = classify_error(1, "", str(exc), is_timeout=True)
                        outcome = det if det == "quota" else "timeout"
                        result = {"exitCode": 1, "output": str(exc), "stderr": ""}
                    except Exception as exc:
                        outcome = "error"
                        err_line = str(exc)
                        result = {"exitCode": 1, "output": str(exc), "stderr": ""}

                    latency = round((time.monotonic() - start) * 1000)
                    after = guardrails.snapshot(profile.root)
                    changed = guardrails.changed_paths(before, after)
                    bad = _violations(before, after, snap_allowed, profile, snap_root)

                    # Audit ALWAYS completes BEFORE any success event is recorded!
                    if bad:
                        result = {**result, "exitCode": 3, "violations": bad}
                        record_event(
                            f"{canon_cli}/{eff_model}",
                            "error",
                            task_tag=task_tag,
                            latency_ms=latency,
                            driver=row["kind"],
                            scope="model",
                            note="workspace_violation",
                            source="local" if is_local else "cli",
                            registry=reg,
                        )
                        attempts.append({"target": f"{cli_id}/{eff_model}", "exitCode": 3, "outcome": "violation", "violations": bad})
                        viol_resp = {
                            **result,
                            "jobId": job_id,
                            "target": f"{cli_id}/{eff_model}",
                            "outcome": "violation",
                            "latencyMs": latency,
                            "attempts": attempts,
                        }
                        if not readonly and changed:
                            viol_resp["recoveryRequired"] = True
                        return viol_resp

                    # H4: Post-execution hard budget recheck (after audit!) — NEVER mark overshot execution as success!
                    if outcome == "budget_timeout" or (deadline is not None and time.monotonic() > deadline):
                        attempts.append({
                            "target": f"{cli_id}/{eff_model}",
                            "exitCode": 1,
                            "outcome": "timeout",
                            "canary": bool(canary_keys),
                            "latencyMs": latency,
                        })
                        tout_resp = {
                            "jobId": job_id,
                            "exitCode": 1,
                            "status": "BUDGET_TIMEOUT",
                            "target": f"{cli_id}/{eff_model}",
                            "latencyMs": latency,
                            "attempts": attempts,
                            "reason": err_line or "Exceeded hard budget.maxSeconds during execution",
                        }
                        if not readonly and changed:
                            tout_resp["recoveryRequired"] = True
                        return tout_resp

                    if outcome is None:
                        outcome, err_line, structured = classify_error(
                            result.get("exitCode", 1), result.get("output", ""), result.get("stderr", "")
                        )
                    ev_outcome = "success" if (outcome is None and result.get("exitCode") == 0) else (outcome or "error")
                    ev_scope = None if (ev_outcome == "quota" and structured) else ("model" if ev_outcome != "success" else None)

                    ev = record_event(
                        f"{canon_cli}/{eff_model}",
                        ev_outcome,
                        task_tag=task_tag,
                        latency_ms=latency,
                        driver=row["kind"],
                        scope=ev_scope,
                        error_text=err_line if structured else "",
                        source="local" if is_local else "cli",
                        registry=reg,
                    )
                    attempts.append({
                        "target": f"{cli_id}/{eff_model}",
                        "exitCode": result.get("exitCode", 1),
                        "outcome": ev_outcome,
                        "canary": bool(canary_keys),
                        "latencyMs": latency,
                    })
                    if ev_outcome == "success":
                        return {
                            **result,
                            "jobId": job_id,
                            "target": f"{cli_id}/{eff_model}",
                            "transport": "local" if is_local else row["kind"],
                            "outcome": "success",
                            "canaryRecovered": bool(canary_keys),
                            "latencyMs": latency,
                            "attempts": attempts,
                        }
                    # Writable shard partially modified before failing -> stop immediately (NEVER fallback onto dirty shard!).
                    if not readonly and changed:
                        return {
                            **result,
                            "jobId": job_id,
                            "target": f"{cli_id}/{eff_model}",
                            "outcome": ev_outcome,
                            "recoveryRequired": True,
                            "breaker": ev.get("breaker"),
                            "attempts": attempts,
                        }
                finally:
                    if canary_keys:
                        release_canary_lease(canary_keys, owner=job_id)
        except _BudgetTimeoutError as exc:
            return {"jobId": job_id, "exitCode": 1, "status": "BUDGET_TIMEOUT", "attempts": attempts, "reason": str(exc)}

    return {
        "jobId": job_id,
        "exitCode": 1,
        "status": "TARGET_UNAVAILABLE",
        "attempts": attempts,
        "reason": "所有显式指定目标均被政策、禁忌、熔断或运行错误阻断；请根据 attempts 实况由主控决定新目标。",
    }


def submit_batch(plan, *, registry=None, local_cfg=None, executor=None):
    """Execute a batch of explicit jobs with hard runtime budgets & per-shard workspace attribution."""
    # H4: Establish monotonic start clock FIRST before ANY registry/config/disk work!
    entry_now = time.monotonic()
    if not isinstance(plan, dict) or not isinstance(plan.get("jobs"), list) or not plan["jobs"]:
        raise ValueError("Plan requires a non-empty 'jobs' array")
    jobs = plan["jobs"]

    budget = plan.get("budget") or {}
    if not isinstance(budget, dict):
        raise ValueError("Plan 'budget' must be an object")
    max_agents = budget.get("maxAgents")
    if max_agents is not None:
        if not isinstance(max_agents, int) or isinstance(max_agents, bool) or max_agents < 1:
            raise ValueError("budget.maxAgents must be a positive integer")
        if len(jobs) > max_agents:
            raise PolicyError(f"Budget exceeded: {len(jobs)} jobs > budget.maxAgents={max_agents}")
    max_seconds = budget.get("maxSeconds")
    if max_seconds is not None and (
        not isinstance(max_seconds, (int, float)) or isinstance(max_seconds, bool) or not math.isfinite(max_seconds) or max_seconds <= 0
    ):
        raise ValueError("budget.maxSeconds must be a positive number")
    deadline = (entry_now + float(max_seconds)) if max_seconds is not None else None

    reg = load_registry() if registry is None else registry
    lcfg = read_local_config() if local_cfg is None else local_cfg

    # M1: Complete atomic preflight validation for ALL jobs BEFORE spawning ANY worker thread!
    all_modes = modes.load_modes(reg)
    discovered = discover_clis(reg)
    write_jobs = []
    job_snap_roots = []
    for j in jobs:
        if not isinstance(j, dict):
            raise PolicyError("Every job in 'jobs' must be a JSON object")
        m_id = str(j.get("mode") or "investigate").strip()
        if m_id not in all_modes:
            raise PolicyError(f"Unknown mode {m_id!r}; expected one of {sorted(all_modes)}")
        j_card = all_modes[m_id]
        ro = j_card["access"] == "read"
        _validate_contract_fields(j, readonly=ro, card=j_card)
        j_targets = _normalize_targets(j)
        _validate_primary_target(j_targets[0], reg, discovered, executor=executor)
        prof = project_profile.load_profile(j.get("folder") or ".", registry=reg)
        s_root = guardrails.snapshot_root(prof.root)
        job_snap_roots.append((prof, s_root))
        if not ro:
            write_jobs.append((j, prof, s_root))

    # H2: Serialize jobs sharing a writable SNAPSHOT root (git toplevel or folder) so EVERY shard
    # has exact, non-overlapping write attribution! Distinct git worktrees remain 100% concurrent.
    root_locks = {}
    if write_jobs:
        if len(write_jobs) >= 2 and not str(plan.get("contract") or "").strip():
            raise PolicyError("Parallel writable jobs require a shared 'contract' string")
        by_snap_root = {}
        for j, prof, s_root in write_jobs:
            project_profile.validate_write_paths([{"writePaths": j["writePaths"]}], prof)
            snap_paths = _to_snapshot_coords(
                [project_profile.relative_name(p) for p in j["writePaths"]], prof.root, s_root
            )
            by_snap_root.setdefault(s_root, []).append({"writePaths": snap_paths})
        for s_root, snap_shards in by_snap_root.items():
            # Cross-shard non-overlap check in unified snapshot-root coordinates!
            project_profile.validate_write_paths(snap_shards, project_profile.Profile(s_root))
            root_locks[s_root] = threading.Lock()

    # H4: If registry/preflight work already exhausted hard budget, return BUDGET_TIMEOUT with ZERO launches!
    if deadline is not None and time.monotonic() >= deadline:
        results = [
            {
                "jobId": str(j.get("id") or f"job-{i}"),
                "exitCode": 1,
                "status": "BUDGET_TIMEOUT",
                "attempts": [],
                "reason": "Exceeded hard budget.maxSeconds during batch preparation",
            }
            for i, j in enumerate(jobs)
        ]
        return {"status": "PARTIAL_FAILURE", "exitCode": 1, "count": len(results), "results": results}

    max_par = (reg.get("policies") or {}).get("maxParallel") or {}
    cap = int(max_par.get("write", 6) if write_jobs else max_par.get("readonly", 10))
    workers = max(1, min(len(jobs), cap))
    alloc = _slot_allocator(reg)
    results = [None] * len(jobs)

    def run_one(idx, item, s_root):
        return idx, submit(
            item,
            registry=reg,
            local_cfg=lcfg,
            slot_alloc=alloc,
            root_lock=root_locks.get(s_root),
            executor=executor,
            deadline=deadline,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(run_one, i, j, job_snap_roots[i][1]) for i, j in enumerate(jobs)]
        for fut in as_completed(futs):
            idx, res = fut.result()
            results[idx] = res

    violations = [v for r in results for v in (r.get("violations") or [])]
    has_violation = bool(violations) or any(r.get("exitCode") == 3 for r in results)
    failed = has_violation or any(r.get("exitCode", 1) != 0 for r in results)
    out = {
        "status": "VIOLATION" if has_violation else ("PARTIAL_FAILURE" if failed else "OK"),
        "exitCode": 3 if has_violation else int(failed),
        "count": len(results),
        "results": results,
    }
    if violations:
        out["violations"] = violations
    return out
