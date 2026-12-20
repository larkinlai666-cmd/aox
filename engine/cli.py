"""Thin deterministic CLI entry point for AOX v1.0."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import (
    ROOT,
    guardrails,
    local_config,
    modes,
    observe,
    project_profile,
    telemetry,
    transport_cli,
    transport_local,
)
from engine.registry import (
    PolicyError,
    apply_preset,
    clear_preset,
    discover_clis,
    list_presets,
    load_registry,
)
from engine.state import (
    acquire_canary_lease,
    active_breakers,
    breaker_status,
    read_state,
    record_event,
    record_observation,
    recover_breaker,
    release_canary_lease,
    state_dir,
    update_state,
)

_MODEL_ID_GUARD_RE = re.compile(
    r"\b(?:gpt-[456](?:o|(?:\.\d+)?(?:-[a-z0-9]+)?)|claude-(?:opus|sonnet|haiku|fable)-[1-9](?:[-.]\d+)?|"
    r"claude-[345](?:[-.]\d+)?-(?:opus|sonnet|haiku)|gemini-[234](?:\.\d+)?(?:[-.](?:pro|flash|neon|carbon|ultra))+|"
    r"grok-[34](?:\.\d+)?|kimi-k[23](?:\.\d+)?|deepseek-[vr]\d(?:\.\d+)?|qwen\d+(?:\.\d+)?-\d+b|o[134]-(?:mini|pro|preview))\b",
    re.I,
)
_SKILL_MAX_BYTES = 4500


def _read_input(value):
    return sys.stdin.read() if value == "-" else Path(value).read_text(encoding="utf-8-sig")


def self_check(root=ROOT):
    root = Path(root).resolve()
    issues = []

    # 1. Registry & concrete-model neutrality
    reg_path = root / "registry/providers.json"
    reg = load_registry(root=root, policy=False)
    reg_text = reg_path.read_text(encoding="utf-8-sig")
    if reg.get("schema") != "aox-registry/5":
        issues.append(f"Unexpected registry schema: {reg.get('schema')!r}")
    if _MODEL_ID_GUARD_RE.search(reg_text):
        issues.append("Concrete model version ID found in registry/providers.json (must stay model-neutral)")

    # 2. SKILL.md byte-budget anti-bloat guard & model neutrality
    skill_path = root / "SKILL.md"
    skill_bytes = skill_path.read_bytes()
    skill_text = skill_bytes.decode("utf-8-sig")
    if len(skill_bytes) > _SKILL_MAX_BYTES:
        issues.append(f"SKILL.md exceeds anti-bloat budget: {len(skill_bytes)} > {_SKILL_MAX_BYTES} bytes")
    if _MODEL_ID_GUARD_RE.search(skill_text):
        issues.append("Concrete model version ID found in SKILL.md")

    # 3. Mode cards validation & model neutrality
    try:
        loaded_modes = modes.load_modes(reg, root=root, overrides=False)
        for mid in ("advise", "investigate", "build", "review"):
            if mid not in loaded_modes:
                issues.append(f"Missing core primitive card: modes/{mid}.md")
        for mp in sorted((root / "modes").glob("*.md")):
            if _MODEL_ID_GUARD_RE.search(mp.read_text(encoding="utf-8-sig")):
                issues.append(f"Concrete model version ID found in {mp.relative_to(root)}")
    except Exception as exc:
        issues.append(f"Mode card validation failed: {exc}")

    # 4. Presets validation
    for pp in sorted((root / "presets").glob("*.json")):
        try:
            doc = json.loads(pp.read_text(encoding="utf-8-sig"))
            if not isinstance(doc, dict) or not doc.get("id"):
                issues.append(f"Invalid preset file: {pp.relative_to(root)}")
        except Exception as exc:
            issues.append(f"Corrupted preset {pp.relative_to(root)}: {exc}")

    # 5. Zero bytecode residue & zero machine-specific paths across repo
    skip_dirs = {".git", ".github", "node_modules", ".venv"}
    for parent, dirs, files in os.walk(root):
        rel_parts = Path(parent).relative_to(root).parts
        if "__pycache__" in dirs:
            issues.append(f"Bytecode residue: {(Path(parent) / '__pycache__').relative_to(root)}")
        dirs[:] = [d for d in dirs if d not in skip_dirs and d != "__pycache__"]
        for fn in files:
            if fn.endswith((".pyc", ".pyo")):
                issues.append(f"Bytecode file: {(Path(parent) / fn).relative_to(root)}")
                continue
            if fn.endswith((".py", ".md", ".json", ".sh", ".ps1")):
                fp = Path(parent) / fn
                if rel_parts and rel_parts[0] == "tests":
                    text = fp.read_text(encoding="utf-8-sig", errors="replace")
                    if project_profile.MACHINE_PATH.search(text):
                        issues.append(f"Machine-specific path in {fp.relative_to(root)}")
                else:
                    text = fp.read_text(encoding="utf-8-sig", errors="replace")
                    if project_profile.MACHINE_PATH.search(text):
                        issues.append(f"Machine-specific path in {fp.relative_to(root)}")

    return {
        "ok": not issues,
        "version": reg["version"],
        "skillBytes": len(skill_bytes),
        "skillBudgetBytes": _SKILL_MAX_BYTES,
        "issues": issues,
    }


def build_parser():
    p = argparse.ArgumentParser(prog="aox", description="AOX v1.0 — Thin smart orchestration kernel")
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. Core primitive: observe
    ob = sub.add_parser("observe", description="Observe live fleet, 3-state health, live quota sensors, and track record.")
    ob.add_argument("--caps", help="Path to host orchestrator_capabilities JSON or '-' for stdin")
    ob.add_argument("--host", help="Explicit host context (e.g. antigravity/gemini-4-neon, t3-code, codex)")
    ob.add_argument("--folder", help="Optional workspace folder to include .aox project boundaries")
    ob.add_argument("--no-bench", action="store_true", help="Skip optional external benchmark prior lookup")

    # 2. Core primitive: submit
    sm = sub.add_parser("submit", description="Execute explicit single job or batch plan under unified contract.")
    sm.add_argument("mode", nargs="?", help="Primitive mode: advise | investigate | build | review")
    sm.add_argument("folder", nargs="?", help="Workspace folder")
    sm.add_argument("prompt", nargs="?", help="Task prompt")
    sm.add_argument("--job", help="Single job contract JSON file or '-'")
    sm.add_argument("--plan", help="Batch jobs plan JSON file or '-'")
    sm.add_argument("--cli", help="Explicit target CLI id (e.g. codex, antigravity, opencode, local)")
    sm.add_argument("--model", default="default", help="Explicit target model id")
    sm.add_argument("--effort", help="Optional reasoning effort")
    sm.add_argument("--task-tag", default=None, help="Free-form task tag for time-decayed memory")
    sm.add_argument("--task-nature", action="append", default=[], help="Explicit task nature (e.g. heavy-coding) checked against avoidFor")
    sm.add_argument("--paths", nargs="*", default=[], help="Exclusive relative writePaths for build mode")
    sm.add_argument("--diff-base", help="Git diff base commit for review mode")
    sm.add_argument("--session-id", help="Optional ACP session id")
    sm.add_argument("--round", type=int, default=1)
    sm.add_argument("--timeout", type=float, default=300.0)
    sm.add_argument("--search", action="store_true", help="Enable search tool flag where supported")
    sm.add_argument("--max-agents", type=int, help="Hard runtime agent-count cap for --plan")
    sm.add_argument("--max-seconds", type=float, help="Hard runtime wall-clock cap for --plan")

    # 3. Core primitive: report
    rp = sub.add_parser("report", description="Symmetrically record success or failure and update 3-state circuit breakers.")
    rp.add_argument("--target", required=True, help="channel/model (e.g. codex/gpt-6.3-astra)")
    rp.add_argument("--outcome", required=True, choices=sorted(["success", "quota", "timeout", "stalled", "transient", "error", "cancelled"]))
    rp.add_argument("--task-tag", default="general")
    rp.add_argument("--quality", type=float, help="Optional 1..5 delivery quality score")
    rp.add_argument("--latency-ms", type=float)
    rp.add_argument("--driver", default="", help="Underlying driver kind for custom instances (e.g. codex for codex_work)")
    rp.add_argument("--event-id", default="", help="Optional idempotency key to prevent duplicate strike counting")
    rp.add_argument("--scope", choices=["auto", "model", "brainFamily", "channel"])
    rp.add_argument("--seconds", type=float, help="Explicit cooldown/reset duration in seconds")
    rp.add_argument("--error-text", default="", help="Provider error text for exact reset-time parsing")
    rp.add_argument("--note", default="")

    # 4. Core primitive: cancel
    cn = sub.add_parser("cancel", description="Check recovery state of interrupted writable paths.")
    cn.add_argument("paths", nargs="*")
    cn.add_argument("--base-dir", default=".")

    # Live telemetry & circuit breaker management
    pr = sub.add_parser("probe", description="Reconcile live quota sensors and optionally run active lightweight CLI probes.")
    pr.add_argument("channels", nargs="*", help="Optional channel IDs to probe")
    pr.add_argument("--active", action="store_true", help="Run minimal active read-only CLI handshake on cooling channels")
    pr.add_argument("--timeout", type=float, default=12.0)

    hl = sub.add_parser("health", description="Inspect or recover 3-state circuit breakers.").add_subparsers(dest="action", required=True)
    hl.add_parser("list")
    hc = hl.add_parser("clear")
    hc.add_argument("selector", nargs="?", help="channel, channel/*, channel/model, or omit with --all")
    hc.add_argument("--all", action="store_true", dest="clear_all")
    hr = hl.add_parser("recover")
    hr.add_argument("selector", help="channel or channel/model that recovered")
    hlease = hl.add_parser("lease", description="Atomically acquire a single-flight half-open canary lease for native hosts.")
    hlease.add_argument("target", help="channel/model")
    hlease.add_argument("--owner", default="host-canary")
    hlease.add_argument("--ttl", type=float, default=600.0)
    hrel = hl.add_parser("release", description="Release a previously acquired half-open canary lease.")
    hrel.add_argument("target", help="channel/model")
    hrel.add_argument("--owner", default="host-canary")

    # Local persistent config
    cf = sub.add_parser("config", description="Manage host-local persistent configuration.").add_subparsers(dest="section", required=True)
    cf.add_parser("show")
    cf_q = cf.add_parser("quota").add_subparsers(dest="qaction", required=True)
    cf_qs = cf_q.add_parser("set")
    cf_qs.add_argument("selector")
    cf_qs.add_argument("status", choices=list(local_config.VALID_INTERFACE_STATUSES))
    cf_qs.add_argument("--reason", default="")
    cf_qc = cf_q.add_parser("clear")
    cf_qc.add_argument("selector")

    cf_a = cf.add_parser("agent").add_subparsers(dest="aaction", required=True)
    cf_aa = cf_a.add_parser("add")
    cf_aa.add_argument("cli_id")
    cf_aa.add_argument("model")
    cf_aa.add_argument("--note", default="")
    cf_ar = cf_a.add_parser("remove")
    cf_ar.add_argument("cli_id")
    cf_ar.add_argument("model")
    cf_al = cf_a.add_parser("list")
    cf_al.add_argument("cli_id", nargs="?")

    cf_s = cf.add_parser("sensor").add_subparsers(dest="saction", required=True)
    cf_ss = cf_s.add_parser("set")
    cf_ss.add_argument("name")
    cf_ss.add_argument("--file", required=True, dest="file_path")
    cf_ss.add_argument("--ttl", type=int, default=600)
    cf_ss.add_argument("--note", default="")
    cf_sr = cf_s.add_parser("remove")
    cf_sr.add_argument("name")
    cf_s.add_parser("list")

    cf_u = cf.add_parser("auto-update")
    cf_u.add_argument("mode", choices=list(local_config.VALID_AUTO_UPDATE_MODES))

    # Presets
    ps = sub.add_parser("preset").add_subparsers(dest="paction", required=True)
    ps.add_parser("list")
    psa = ps.add_parser("apply")
    psa.add_argument("name_or_path")
    ps.add_parser("clear")

    # Setup / Show / Local / Guardrails
    sub.add_parser("setup")
    sub.add_parser("show")
    sub.add_parser("self-check")

    loc = sub.add_parser("local").add_subparsers(dest="laction", required=True)
    loc.add_parser("probe")
    loc_r = loc.add_parser("run")
    loc_r.add_argument("text", nargs="?")
    loc_r.add_argument("--prompt")
    loc_r.add_argument("--system-prompt", default="")
    loc_r.add_argument("--model")
    loc_r.add_argument("--timeout", type=float, default=120.0)
    loc_b = loc.add_parser("batch")
    loc_b.add_argument("--input", required=True)
    loc_b.add_argument("--instruction", required=True)
    loc_b.add_argument("--model")
    loc_b.add_argument("--workers", type=int)
    loc_b.add_argument("--timeout", type=float, default=120.0)

    df = sub.add_parser("diff")
    df.add_argument("folder")
    df.add_argument("--base")
    sn = sub.add_parser("snapshot")
    sn.add_argument("folder")
    sn.add_argument("scope_paths", nargs="*")
    rc = sub.add_parser("recover")
    rc.add_argument("paths", nargs="+")
    rc.add_argument("--base-dir", default=".")
    fa = sub.add_parser("format-acp")
    fa.add_argument("input")

    # Decoupled peripheral tools (tools/)
    bn = sub.add_parser("bench", description="Optional external benchmark cache tool.").add_subparsers(dest="baction", required=True)
    bn_r = bn.add_parser("refresh")
    bn_r.add_argument("--timeout", type=float, default=15.0)
    bn_s = bn.add_parser("show")
    bn_s.add_argument("model", nargs="?")
    bn_s.add_argument("--top", type=int, default=20)

    sy = sub.add_parser("sync")
    sy.add_argument("--apply", action="store_true")
    sy.add_argument("--target", action="append", default=[])
    dc = sub.add_parser("doctor")
    dc.add_argument("--json", action="store_true")
    dc.add_argument("--target", action="append", default=[])
    dc.add_argument("--scan-dir", action="append", default=[])

    up = sub.add_parser("update")
    up.add_argument("--check", action="store_true")
    up.add_argument("--auto", action="store_true")
    up.add_argument("--channel", choices=["stable", "main"])
    up.add_argument("--repo")
    up.add_argument("--dry-run", action="store_true")
    up.add_argument("--force", action="store_true")
    up.add_argument("--timeout", type=float)
    up.add_argument("--set-mode", choices=list(local_config.VALID_AUTO_UPDATE_MODES))
    up.add_argument("--install-schedule", action="store_true")
    up.add_argument("--uninstall-schedule", action="store_true")
    up.add_argument("--interval-hours", type=int)

    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    code = 0
    try:
        name = args.cmd
        if name == "self-check":
            result = self_check()
            code = int(not result["ok"])
        elif name == "observe":
            reg = load_registry()
            caps_raw = _read_input(args.caps) if args.caps else None
            result = observe.observe_fleet(
                reg, caps=caps_raw, host=args.host, folder=args.folder, include_benchmarks=not args.no_bench
            )
        elif name == "submit":
            if sum(bool(x) for x in (args.plan, args.job, args.mode)) > 1:
                parser.error("--plan, --job, and positional mode are mutually exclusive")
            if args.plan:
                plan = json.loads(_read_input(args.plan))
                if args.max_agents is not None or args.max_seconds is not None:
                    plan = dict(plan)
                    b = dict(plan.get("budget") or {})
                    if args.max_agents is not None:
                        b["maxAgents"] = args.max_agents
                    if args.max_seconds is not None:
                        b["maxSeconds"] = args.max_seconds
                    plan["budget"] = b
                result = transport_cli.submit_batch(plan)
            elif args.job:
                result = transport_cli.submit(json.loads(_read_input(args.job)))
            else:
                if not all((args.mode, args.folder, args.prompt, args.cli)):
                    parser.error("submit requires mode folder prompt --cli, or --job / --plan")
                result = transport_cli.submit({
                    "mode": args.mode,
                    "folder": args.folder,
                    "prompt": args.prompt,
                    "target": {"cli": args.cli, "model": args.model, "effort": args.effort, "search": args.search},
                    "taskTag": args.task_tag or args.mode,
                    "taskNature": args.task_nature,
                    "writePaths": args.paths,
                    "diffBase": args.diff_base,
                    "sessionId": args.session_id,
                    "round": args.round,
                    "timeout": args.timeout,
                })
            code = int(result.get("exitCode", 0))
        elif name == "report":
            reg = load_registry()
            result = record_event(
                args.target,
                args.outcome,
                task_tag=args.task_tag,
                quality=args.quality,
                latency_ms=args.latency_ms,
                driver=args.driver or None,
                scope=args.scope,
                seconds=args.seconds,
                error_text=args.error_text,
                note=args.note,
                event_id=args.event_id or None,
                source="cli-report",
                registry=reg,
            )
        elif name == "cancel":
            result = {"status": "CANCEL_CHECK", "recovery": guardrails.check_recovery(args.paths, args.base_dir)}
        elif name == "probe":
            result = telemetry.probe_channels(args.channels, active=args.active, timeout=args.timeout)
        elif name == "health":
            reg = load_registry()
            if args.action == "list":
                result = {"activeBreakers": active_breakers()}
            elif args.action == "clear":
                if not args.selector and not args.clear_all:
                    parser.error("health clear requires a selector or --all")
                result = recover_breaker(None if args.clear_all else args.selector, registry=reg)
            elif args.action == "recover":
                result = recover_breaker(args.selector, registry=reg)
            elif args.action == "lease":
                if "/" not in args.target:
                    raise ValueError("health lease requires channel/model")
                ch, mod = args.target.split("/", 1)
                result = acquire_canary_lease({"cliId": ch, "provider": ch, "model": mod}, owner=args.owner, registry=reg, ttl=args.ttl)
                code = 0 if result.get("granted") else 1
            else:
                if "/" not in args.target:
                    raise ValueError("health release requires channel/model")
                ch, mod = args.target.split("/", 1)
                b = breaker_status({"cliId": ch, "provider": ch, "model": mod}, registry=reg)
                keys = b.get("matchedKeys") or ([b["matchedKey"]] if b.get("matchedKey") else [])
                release_canary_lease(keys, owner=args.owner)
                result = {"released": keys, "owner": args.owner}
        elif name == "config":
            reg = load_registry()
            if args.section == "show":
                result = {"configPath": str(local_config.config_path()), "localConfig": local_config.read_local_config()}
            elif args.section == "quota":
                if args.qaction == "set":
                    k, cfg = local_config.set_interface_status(args.selector, args.status, reason=args.reason, registry=reg)
                    result = {"selector": k, "status": args.status, "localConfig": cfg}
                else:
                    rem, cfg = local_config.clear_interface_status(args.selector, registry=reg)
                    result = {"removed": rem, "localConfig": cfg}
            elif args.section == "agent":
                if args.aaction == "add":
                    cid, mod, cfg = local_config.add_agent_model(args.cli_id, args.model, note=args.note, registry=reg)
                    result = {"cliId": cid, "model": mod, "agents": cfg["agents"]}
                elif args.aaction == "remove":
                    ok, cfg = local_config.remove_agent_model(args.cli_id, args.model, registry=reg)
                    result = {"removed": ok, "agents": cfg["agents"]}
                else:
                    result = {"agents": local_config.list_agent_models(cli_id=args.cli_id, registry=reg)}
            elif args.section == "sensor":
                if args.saction == "set":
                    sname, spec, cfg = local_config.set_quota_sensor(
                        args.name, args.file_path, ttl_seconds=args.ttl, note=args.note
                    )
                    result = {"sensor": sname, "spec": spec, "quotaSensors": cfg["quotaSensors"]}
                elif args.saction == "remove":
                    ok, cfg = local_config.remove_quota_sensor(args.name)
                    result = {"removed": ok, "quotaSensors": cfg["quotaSensors"]}
                else:
                    result = {"quotaSensors": local_config.list_quota_sensors()}
            else:
                mode, cfg = local_config.set_auto_update_mode(args.mode)
                result = {"autoUpdate": mode, "localConfig": cfg}
        elif name == "preset":
            if args.paction == "list":
                result = {"presets": list_presets()}
            elif args.paction == "apply":
                result = apply_preset(args.name_or_path)
            else:
                result = clear_preset()
        elif name in {"setup", "show"}:
            reg = load_registry()
            found = discover_clis(reg)
            locs = transport_local.discover_local_models(reg)
            record_observation(found, locs)
            if name == "setup":
                def _save(s):
                    s["discoveredClis"] = found
                    if (ROOT / ".git").exists() and (ROOT / "registry/providers.json").is_file():
                        s["sourceRepo"] = str(ROOT.resolve())

                st = update_state(_save)
            else:
                st = read_state()
            obs = observe.observe_fleet(reg, discovered_clis=found, local_models=locs, state=st)
            result = {
                "version": reg["version"],
                "stateDir": str(state_dir()),
                "sourceRepo": st.get("sourceRepo"),
                "activePreset": reg["activePreset"],
                "discoveredClis": found,
                "localModels": locs,
                "localConfig": local_config.read_local_config(),
                "modes": sorted(modes.load_modes(reg)),
                "observation": obs,
            }
        elif name == "local":
            reg = load_registry()
            if args.laction == "probe":
                result = {"localModels": transport_local.discover_local_models(reg)}
            elif args.laction == "batch":
                result = transport_local.offload_batch(
                    json.loads(_read_input(args.input)),
                    args.instruction,
                    registry=reg,
                    model=args.model,
                    workers=args.workers,
                    timeout=args.timeout,
                )
                code = result["exitCode"]
            else:
                entry = transport_local.select_model(transport_local.discover_local_models(reg), reg, args.model)
                prompt = args.prompt or args.text
                if not prompt:
                    raise ValueError("local run requires a prompt")
                result = (
                    transport_local.run_local(entry, prompt, system_prompt=args.system_prompt, timeout=args.timeout)
                    if entry
                    else dict(transport_local.UNAVAILABLE)
                )
                code = result["exitCode"]
        elif name == "diff":
            result = guardrails.collect_diff(args.folder, args.base, project_profile.load_profile(args.folder))
        elif name == "snapshot":
            result = guardrails.snapshot(args.folder, args.scope_paths)
        elif name == "recover":
            result = guardrails.check_recovery(args.paths, args.base_dir)
        elif name == "format-acp":
            print(guardrails.format_acp_ascii(_read_input(args.input)))
            return 0
        elif name == "bench":
            from tools import benchmarks

            if args.baction == "refresh":
                cache = benchmarks.refresh_benchmarks(timeout=args.timeout)
                result = {"benchmarkStatus": benchmarks.benchmark_cache_status(cache)}
            else:
                cache = benchmarks.read_benchmark_cache()
                status = benchmarks.benchmark_cache_status(cache)
                if args.model:
                    slug, rec = benchmarks.lookup_benchmark(args.model, cache=cache, allow_stale=True)
                    result = {"benchmarkStatus": status, "query": args.model, "matchedSlug": slug, "record": rec}
                else:
                    models_map = (cache or {}).get("models") or {}
                    ranked = sorted(models_map.items(), key=lambda kv: (-kv[1]["intelligence"], kv[0]))[: max(1, args.top)]
                    result = {
                        "benchmarkStatus": status,
                        "topModels": [{"slug": s, "intelligence": r["intelligence"], "tendencies": r["tendencies"]} for s, r in ranked],
                    }
        elif name == "sync":
            from tools import sync

            result = sync.sync(args.target, args.apply)
        elif name == "doctor":
            from tools import sync, updater

            result = sync.doctor(args.target, args.scan_dir)
            code = int(any(row["status"] in {"DRIFTED", "LEGACY_SHADOW"} for row in result))
            if not args.json:
                for row in result:
                    print(row["status"], row["path"], ", ".join(row["differences"]))
                notice = updater.cached_update_notice()
                if notice:
                    print("UPDATE_AVAILABLE", notice["latestTag"], notice["message"])
                return code
        elif name == "update":
            from tools import updater

            if sum(bool(x) for x in (args.check, args.install_schedule, args.uninstall_schedule, args.set_mode)) > 1:
                parser.error("--check, --set-mode, --install-schedule, and --uninstall-schedule are mutually exclusive")
            if args.interval_hours is not None and not args.install_schedule:
                parser.error("--interval-hours can only be used with --install-schedule")
            if args.check and (args.auto or args.channel or args.dry_run):
                parser.error("--check cannot be combined with --auto, --channel, or --dry-run")
            if args.set_mode and (args.auto or args.channel or args.dry_run or args.force):
                parser.error("--set-mode cannot be combined with --auto, --channel, --dry-run, or --force")
            if (args.install_schedule or args.uninstall_schedule) and (args.auto or args.channel or args.force):
                parser.error("--install-schedule / --uninstall-schedule cannot be combined with --auto, --channel, or --force")
            if args.set_mode:
                mode, cfg = local_config.set_auto_update_mode(args.set_mode)
                result = {"configPath": str(local_config.config_path()), "autoUpdate": mode, "localConfig": cfg}
            elif args.install_schedule:
                result = updater.install_update_schedule(
                    repo=args.repo,
                    dry_run=args.dry_run,
                    interval_hours=12 if args.interval_hours is None else args.interval_hours,
                )
            elif args.uninstall_schedule:
                result = updater.uninstall_update_schedule(dry_run=args.dry_run)
            elif args.check:
                result = updater.check_for_update(
                    repo=args.repo, timeout=args.timeout if args.timeout is not None else 3.0, force=args.force
                )
            else:
                result = updater.perform_update(
                    channel=args.channel,
                    repo=args.repo,
                    auto=args.auto,
                    dry_run=args.dry_run,
                    force=args.force,
                    timeout=args.timeout if args.timeout is not None else 15.0,
                )
                code = int(result.get("exitCode", 0))
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return code
    except (PolicyError, ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"aox: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
