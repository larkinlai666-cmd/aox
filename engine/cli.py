"""AOX deterministic command line interface."""
import os
import sys

if os.environ.get("AOX_ACTIVE") == "1" and __name__ == "__main__":
    print("AOX_ACTIVE=1: recursive dispatch denied", file=sys.stderr)
    raise SystemExit(5)

import argparse
import ast
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import ROOT, benchmarks, guardrails, local_config, planner, sync, updater
from engine.modes import load_modes
from engine.project_profile import MACHINE_PATH
from engine.registry import apply_preset, clear_preset, discover_clis, list_presets, load_registry, resolve, show_preset
from engine.state import (
    active_cooldowns,
    clear_cooldown,
    read_state,
    record_observation,
    set_cooldown,
    state_dir,
    update_state,
)
from engine import transport_local
from engine.transport_cli import run_job, run_plan


def self_check(root=ROOT):
    root = Path(root).resolve()
    issues = []
    registry = load_registry(root, apply_policy=False)
    cards = load_modes(registry, root, overrides=False)
    if not {"advise", "investigate", "build", "review"} <= cards.keys():
        issues.append("Missing built-in cards")

    def model_ids(value):
        if isinstance(value, list):
            for item in value:
                yield from model_ids(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                if key == "model" and isinstance(item, str):
                    yield item.casefold()
                elif key == "driverModelAllowlist":
                    for ids in item.values():
                        yield from (m.casefold() for m in ids)
                else:
                    yield from model_ids(item)

    models = set(model_ids(json.loads((root / "registry/providers.json").read_text(encoding="utf-8-sig"))))
    for name in list_presets(root):
        try:
            models.update(model_ids(show_preset(root / "presets" / (name + ".json"), root)))
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            issues.append(f"Invalid preset {name}: {exc}")
    cache = []
    for base, dirs, names in os.walk(root):
        base = Path(base)
        dirs[:] = [name for name in dirs if name != ".git"]
        for name in dirs:
            if name == "__pycache__":
                cache.append(str((base / name).relative_to(root)))
        for name in names:
            path = base / name
            rel = path.relative_to(root).as_posix()
            if path.suffix in {".pyc", ".pyo"}:
                cache.append(rel)
            if path.suffix not in {".py", ".md", ".ps1", ".sh", ".json", ".yml", ".yaml"}:
                continue
            source = path.read_text(encoding="utf-8-sig")
            if path.suffix == ".py":
                try:
                    ast.parse(source, filename=rel, feature_version=(3, 10))
                except SyntaxError as exc:
                    issues.append(f"{rel}: {exc}")
            for line_no, line in enumerate(source.splitlines(), 1):
                if MACHINE_PATH.search(line):
                    issues.append(f"Machine-specific path in {rel}:{line_no}")
            if rel == "SKILL.md" or (rel.startswith("modes/") and path.suffix == ".md"):
                for model in models:
                    if model in source.casefold():
                        issues.append(f"Concrete model {model} in {rel}")
            if path.suffix == ".md":
                prose = re.sub(r"(?ms)^\s*\x60{3}.*?^\s*\x60{3}[^\n]*$", "", source)
                for dest in re.findall(r"\[[^\]\n]*\]\((<[^>]+>|[^\s)]+)(?:\s+[\"'][^)]*[\"'])?\)", prose):
                    link = urlsplit(dest.strip("<>"))
                    if not link.scheme and not link.netloc and link.path:
                        if not (path.parent / unquote(link.path)).exists():
                            issues.append(f"Broken link in {rel}: {dest}")
    issues.extend("Bytecode residue: " + name for name in cache)
    return {"ok": not issues, "version": registry["version"], "issues": issues,
            "documentedInstallExamples": []}


def parser():
    p = argparse.ArgumentParser(prog="aox")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("setup", "show", "self-check"):
        sub.add_parser(name)

    preset = sub.add_parser("preset").add_subparsers(dest="action", required=True)
    for action in ("list", "show", "apply", "clear"):
        cmd = preset.add_parser(action)
        if action in ("show", "apply"):
            cmd.add_argument("preset", nargs="?" if action == "show" else None)

    cfg = sub.add_parser("config").add_subparsers(dest="section", required=True)
    cfg.add_parser("show")
    cfg.add_parser("reset")
    suggest = cfg.add_parser("suggest")
    suggest.add_argument("--caps", "--input", dest="caps", help="Capabilities JSON file, or - for stdin")
    suggest.add_argument("--host", help="Current coordinator host (e.g. antigravity/gemini-4-neon)")
    suggest.add_argument("--apply", action="store_true", help="Write suggested ecological niche substitutes to local_config.json")
    suggest.add_argument("--force", action="store_true", help="Overwrite existing niche bindings when --apply is set")

    quota = cfg.add_parser("quota").add_subparsers(dest="action", required=True)
    qset = quota.add_parser("set")
    qset.add_argument("interface", help="Interface selector, e.g. antigravity/claude-opus-5-5 or grok/*")
    qset.add_argument("status", choices=local_config.VALID_QUOTA_STATUSES)
    qset.add_argument("--reason", default="")
    qset.add_argument("--caps", "--input", dest="caps", help="Optional capabilities JSON for substitute suggestion")
    qset.add_argument("--host", help="Optional current coordinator host")
    qset.add_argument("--auto-substitute", action="store_true",
                      help="Automatically bind recommended substitutes for impacted ecological niches")
    qset.add_argument("--force", action="store_true", help="Overwrite existing niche bindings with --auto-substitute")
    qclr = quota.add_parser("clear")
    qclr.add_argument("interface")

    niche = cfg.add_parser("niche").add_subparsers(dest="action", required=True)
    nset = niche.add_parser("set")
    nset.add_argument("role", help="Ecological niche/role name, e.g. advisor, scout-global, reviewer-red")
    nset.add_argument("targets", nargs="+",
                      help="Ordered substitute targets, e.g. codex/gpt-6.3-astra, codex/*, local-worker, coordinator-native")
    nset.add_argument("--mode", choices=local_config.VALID_NICHE_MODES, default="fallback")
    nset.add_argument("--note", default="")
    nset.add_argument("--force", action="store_true",
                      help="Explicitly allow binding a below-floor substitute to a complex niche")
    nclr = niche.add_parser("clear")
    nclr.add_argument("role")

    rate = cfg.add_parser("rate").add_subparsers(dest="action", required=True)
    rset = rate.add_parser("set")
    rset.add_argument("target", help="Model or interface selector, e.g. gpt-6.4-astra or antigravity/claude-opus-5-5")
    rset.add_argument("--intelligence", type=float, help="Intelligence score 0-100 anchored to current frontier")
    rset.add_argument("--grade", choices=local_config.VALID_GRADES)
    rset.add_argument("--max-complexity", dest="max_complexity", choices=local_config.VALID_COMPLEXITIES)
    rset.add_argument("--tendencies", dest="tendencies",
                      help="Comma-separated trait=score pairs (reasoning, coding, writing, search), e.g. reasoning=95,coding=98,search=94")
    rset.add_argument("--scores", dest="legacy_scores",
                      help="Legacy v4.2 alias accepting architecture/research/speed alongside modern traits")
    rset.add_argument("--reason", default="")
    rclr = rate.add_parser("clear")
    rclr.add_argument("target")

    agent = cfg.add_parser("agent").add_subparsers(dest="action", required=True)
    aadd = agent.add_parser("add")
    aadd.add_argument("cli_id", help="Installed CLI/ACP harness ID, e.g. opencode or dsh")
    aadd.add_argument("models", nargs="+", help="Concrete model IDs hosted by this agent, e.g. deepseek/deepseek-v4-pro")
    aadd.add_argument("--note", default="")
    arm = agent.add_parser("remove")
    arm.add_argument("cli_id")
    arm.add_argument("model")
    aclr = agent.add_parser("clear")
    aclr.add_argument("cli_id")
    agent.add_parser("list")

    au = cfg.add_parser("auto-update")
    au.add_argument("mode", choices=local_config.VALID_AUTO_UPDATE_MODES,
                    help="Host auto-update preference: notify (default), stable (auto-track releases), main, or off")

    bench = sub.add_parser("bench").add_subparsers(dest="action", required=True)
    bref = bench.add_parser("refresh")
    bref.add_argument("--source", choices=("all", "epoch", "lmarena", "tbench"), default="all")
    bref.add_argument("--timeout", type=float, default=20.0)
    bshow = bench.add_parser("show")
    bshow.add_argument("model", nargs="?", help="Optional model name to inspect exact benchmark metrics")
    bshow.add_argument("--top", type=int, default=20, help="Show top N ranked models when no model is specified")
    bench.add_parser("clear")

    assess = sub.add_parser("assess")
    assess.add_argument("--caps", "--input", dest="caps", help="Capabilities JSON file, or - for stdin")
    assess.add_argument("--host", help="Current coordinator host (e.g. antigravity/gemini-4-neon)")

    plan = sub.add_parser("plan")
    plan.add_argument("--caps", "--input", dest="caps", help="Capabilities JSON file, or - for stdin")
    plan.add_argument("--host", help="Current coordinator host (e.g. codex/gpt-6.3-astra)")
    plan.add_argument("--task", default="", help="Optional task description to infer optimal collaboration topology")
    plan.add_argument("--task-type", choices=("general", "architecture", "coding", "research", "writing", "review", "bulk"))
    plan.add_argument("--roles", help="Comma-separated ecological niches to resolve")
    plan.add_argument("--light", action="store_true")

    fo = sub.add_parser("failover", description="Trip scoped cooldown for a failed/exhausted interface and compute immediate strong replacements.")
    fo.add_argument("--failed", required=True, help="Failed interface selector, e.g. codex/gpt-6.3-astra, codex/*, or antigravity/claude-opus-5-5")
    fo.add_argument("--reason", choices=("quota", "transient", "timeout", "stalled"), default="quota")
    fo.add_argument("--role", help="Single impacted ecological niche to replace")
    fo.add_argument("--roles", help="Comma-separated impacted ecological niches to replace")
    fo.add_argument("--caps", "--input", dest="caps", help="Optional T3 capabilities JSON file, or - for stdin")
    fo.add_argument("--host", help="Optional current coordinator host (e.g. antigravity/gemini-4-neon)")
    fo.add_argument("--scope", choices=("auto", "channel", "brainFamily", "model"), default="auto")
    fo.add_argument("--seconds", type=float, help="Optional explicit cooldown duration in seconds (1..86400)")
    fo.add_argument("--error-text", default="", help="Optional provider error text for retry-after parsing and quota auto-detection")
    fo.add_argument("--light", action="store_true")

    cd = sub.add_parser("cooldown").add_subparsers(dest="action", required=True)
    cd.add_parser("list")
    cdset = cd.add_parser("set")
    cdset.add_argument("target", help="Interface selector, e.g. codex/*, codex/gpt-6.3-astra, or antigravity/family:claude")
    cdset.add_argument("--reason", choices=("quota", "transient", "timeout", "stalled"), default="quota")
    cdset.add_argument("--scope", choices=("auto", "channel", "brainFamily", "model"), default="auto")
    cdset.add_argument("--seconds", type=float, help="Optional explicit cooldown duration in seconds (1..86400)")
    cdset.add_argument("--note", default="")
    cdclr = cd.add_parser("clear")
    cdclr.add_argument("target", nargs="?", help="Selector to clear (e.g. codex/*, antigravity/family:claude), omit with --all to clear everything")
    cdclr.add_argument("--all", action="store_true", dest="clear_all")

    local = sub.add_parser("local").add_subparsers(dest="action", required=True)
    local.add_parser("probe")
    for action in ("run", "batch"):
        cmd = local.add_parser(action)
        cmd.add_argument("--model")
        cmd.add_argument("--timeout", type=float, default=120)
        if action == "run":
            cmd.add_argument("text", nargs="?")
            cmd.add_argument("--prompt")
            cmd.add_argument("--system-prompt", default="")
        else:
            cmd.add_argument("--input", required=True)
            cmd.add_argument("--instruction", required=True)
            cmd.add_argument("--workers", type=int)

    cmd = sub.add_parser("resolve")
    cmd.add_argument("--input", required=True, help="Capabilities JSON file, or - for stdin")
    cmd.add_argument("--roles", help="Comma-separated registry roles")
    cmd.add_argument("--host", help="Optional explicit coordinator host")
    cmd.add_argument("--light", action="store_true")

    cmd = sub.add_parser("run", description="Plan JSON: jobs use mode, folder, prompt, role, writePaths. "
                         "Parallel writes also require contract and acceptance.")
    cmd.add_argument("mode", nargs="?")
    cmd.add_argument("folder", nargs="?")
    cmd.add_argument("prompt", nargs="?")
    cmd.add_argument("--plan")
    for flag in ("role", "cli", "model", "session-id", "diff-base"):
        cmd.add_argument("--" + flag)
    cmd.add_argument("--write-path", "--write-paths", dest="paths", nargs="+", action="extend", default=[])
    cmd.add_argument("--round", type=int, default=1)
    cmd.add_argument("--timeout", type=float, default=300)
    cmd.add_argument("--light", action="store_true")
    cmd.add_argument("--force", action="store_true", help="Explicitly allow executing a below-floor model")

    cmd = sub.add_parser("diff")
    cmd.add_argument("folder", nargs="?", default=".")
    cmd.add_argument("--base", "--diff-base")

    cmd = sub.add_parser("snapshot")
    cmd.add_argument("folder", nargs="?", default=".")
    cmd.add_argument("--scope-paths", nargs="+")

    cmd = sub.add_parser("recover")
    cmd.add_argument("--paths", nargs="+", required=True)
    cmd.add_argument("--base-dir")

    cmd = sub.add_parser("format-acp")
    cmd.add_argument("--input", default="-", help="Input file (default stdin)")

    for name in ("sync", "doctor"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--target", action="append", default=[])
        if name == "sync":
            cmd.add_argument("--apply", action="store_true")
        else:
            cmd.add_argument("--scan-dir", action="append", default=[])
            cmd.add_argument("--json", action="store_true")

    upd = sub.add_parser(
        "update",
        description="Safe self-update check, 5-guard fast-forward upgrade, and lightweight OS schedule helper.",
    )
    upd.add_argument("--check", action="store_true", help="Read-only check for newer AOX release (3s timeout, 12h cached)")
    upd.add_argument("--auto", action="store_true", help="Unattended auto-update honoring local_config autoUpdate mode")
    upd.add_argument("--channel", choices=updater.VALID_UPDATE_CHANNELS, help="Update channel: stable (default) or main")
    upd.add_argument("--repo", help="Explicit local AOX Git repository path (auto-detected if omitted)")
    upd.add_argument("--dry-run", action="store_true", help="Preview update or schedule without mutating files")
    upd.add_argument("--force", action="store_true", help="Bypass 12h check/auto throttle (never bypasses dirty/branch guards)")
    upd.add_argument("--timeout", type=float, help="Network/git timeout seconds (default 3s for --check, 15s for update)")
    upd.add_argument("--set-mode", choices=local_config.VALID_AUTO_UPDATE_MODES,
                     help="Set host autoUpdate preference (notify/stable/main/off)")
    upd.add_argument("--install-schedule", action="store_true", help="Install lightweight 12h OS background auto-update schedule")
    upd.add_argument("--uninstall-schedule", action="store_true", help="Remove lightweight OS background auto-update schedule")
    upd.add_argument("--interval-hours", type=int, help="Schedule interval in hours (1..168, used with --install-schedule)")
    return p


def read_input(path):
    return sys.stdin.read() if path == "-" else Path(path).read_text(encoding="utf-8-sig")


def _handle_config(args, reg):
    section = args.section
    if section == "show":
        cfg = local_config.read_local_config()
        blocked_impact = {
            key: local_config.affected_niches(reg, key)
            for key, entry in cfg["interfaces"].items()
            if entry.get("status") in local_config.BLOCKING_STATUSES
        }
        return {"configPath": str(local_config.config_path()), "localConfig": cfg, "blockedImpact": blocked_impact}

    if section == "reset":
        cfg = local_config.reset_local_config()
        return {"configPath": str(local_config.config_path()), "reset": True, "localConfig": cfg}

    if section == "quota":
        if args.action == "set":
            # Pre-validate caps before mutating local_config.json so failed inputs never leave partial writes.
            caps_raw = None
            if args.caps:
                caps_raw = read_input(args.caps)
                from engine.registry import _caps_object
                _caps_object(caps_raw)
            key, cfg = local_config.set_interface_quota(args.interface, args.status, reason=args.reason, registry=reg)
            impact = planner.quota_impact_report(reg, key, caps=caps_raw, host=args.host)
            applied_niches = {}
            if args.auto_substitute and args.status in local_config.BLOCKING_STATUSES:
                to_apply = {
                    item["role"]: [item["recommended"]]
                    for item in impact
                    if item.get("needsSubstitute") and item.get("recommended")
                }
                if to_apply:
                    applied_niches, cfg = local_config.apply_niche_substitutes_batch(
                        to_apply, mode="fallback", force=args.force, registry=reg
                    )
            return {
                "configPath": str(local_config.config_path()),
                "interface": key,
                "status": args.status,
                "affectedNiches": impact,
                "appliedSubstitutes": applied_niches,
                "localConfig": cfg,
            }
        removed, cfg = local_config.clear_interface_quota(args.interface, registry=reg)
        return {"configPath": str(local_config.config_path()), "removed": removed, "localConfig": cfg}

    if section == "niche":
        if args.action == "set":
            role, binding, cfg = local_config.set_niche_substitutes(
                args.role, args.targets, mode=args.mode, note=args.note,
                allow_below_floor=args.force, registry=reg,
            )
            return {"configPath": str(local_config.config_path()), "role": role, "binding": binding, "localConfig": cfg}
        existed, cfg = local_config.clear_niche_substitutes(args.role)
        return {"configPath": str(local_config.config_path()), "role": local_config.canonical_role(args.role),
                "removed": existed, "localConfig": cfg}

    if section == "rate":
        if args.action == "set":
            def _parse_pairs(raw_str):
                if not raw_str:
                    return None
                parsed = {}
                for part in raw_str.split(","):
                    part = part.strip()
                    if not part:
                        continue
                    dim, sep, val = part.partition("=")
                    if not sep or not dim.strip() or not val.strip():
                        raise ValueError(f"Expected trait=score pair, got {part!r}")
                    parsed[dim.strip()] = float(val.strip())
                return parsed

            parsed_tendencies = _parse_pairs(args.tendencies)
            parsed_scores = _parse_pairs(args.legacy_scores)
            key, entry, cfg = local_config.set_model_rating(
                args.target, intelligence=args.intelligence, grade=args.grade,
                max_complexity=args.max_complexity, tendencies=parsed_tendencies,
                scores=parsed_scores, reason=args.reason, registry=reg,
            )
            return {"configPath": str(local_config.config_path()), "target": key, "rating": entry, "localConfig": cfg}
        removed, cfg = local_config.clear_model_rating(args.target, registry=reg)
        return {"configPath": str(local_config.config_path()), "removed": removed, "localConfig": cfg}

    if section == "agent":
        if args.action == "add":
            cid, entries, cfg = local_config.add_agent_models(args.cli_id, args.models, note=args.note, registry=reg)
            return {"configPath": str(local_config.config_path()), "cliId": cid, "models": entries, "localConfig": cfg}
        if args.action == "remove":
            cid, removed, cfg = local_config.remove_agent_model(args.cli_id, args.model, registry=reg)
            return {"configPath": str(local_config.config_path()), "cliId": cid, "removed": removed, "localConfig": cfg}
        if args.action == "clear":
            cid, existed, cfg = local_config.clear_agent_models(args.cli_id, registry=reg)
            return {"configPath": str(local_config.config_path()), "cliId": cid, "cleared": existed, "localConfig": cfg}
        cfg = local_config.read_local_config()
        return {"configPath": str(local_config.config_path()), "agents": local_config.registered_agent_models(cfg)}

    if section == "auto-update":
        mode, cfg = local_config.set_auto_update_mode(args.mode)
        return {"configPath": str(local_config.config_path()), "autoUpdate": mode, "localConfig": cfg}

    if section == "suggest":
        caps_raw = read_input(args.caps) if args.caps else None
        fleet = planner.collect_fleet(reg, caps=caps_raw, host=args.host)
        suggestions = planner.suggest_substitutes(reg, fleet, only_impacted=True)
        applied = {}
        if args.apply:
            to_apply = {
                s["role"]: [s["recommended"]]
                for s in suggestions
                if s.get("needsSubstitute") and s.get("recommended")
            }
            if to_apply:
                applied, _ = local_config.apply_niche_substitutes_batch(
                    to_apply, mode="fallback", force=args.force, registry=reg
                )
        return {
            "configPath": str(local_config.config_path()),
            "fleetArchetype": planner.classify_fleet(fleet)["archetype"],
            "suggestions": suggestions,
            "appliedSubstitutes": applied,
        }
    raise ValueError(f"Unknown config section: {section}")


def main(argv=None):
    if os.environ.get("AOX_ACTIVE") == "1":
        print("AOX_ACTIVE=1: recursive dispatch denied", file=sys.stderr)
        return 5
    p = parser()
    args = p.parse_args(argv)
    code = 0
    try:
        name = args.command
        if name == "self-check":
            result = self_check()
            code = int(not result["ok"])
        elif name == "preset":
            if args.action == "list":
                result = list_presets()
            elif args.action == "apply":
                result = apply_preset(args.preset)
            elif args.action == "show":
                result = show_preset(args.preset)
            else:
                clear_preset()
                result = {"activePreset": None}
        elif name == "config":
            result = _handle_config(args, load_registry())
        elif name == "bench":
            if args.action == "refresh":
                snap = benchmarks.refresh_benchmarks(source=args.source, timeout=args.timeout, write=True)
                ranked = sorted(
                    snap["models"].items(),
                    key=lambda kv: (-kv[1]["intelligence"], kv[0]),
                )[:15]
                result = {
                    "cachePath": str(benchmarks.cache_path()),
                    "fetchedAt": snap["fetchedAt"],
                    "modelCount": snap["modelCount"],
                    "agentPairCount": snap.get("agentPairCount", 0),
                    "sources": snap["sources"],
                    "fetchErrors": snap.get("fetchErrors") or {},
                    "topModels": [
                        {
                            "slug": slug,
                            "displayName": rec["displayName"],
                            "intelligence": rec["intelligence"],
                            "grade": rec["grade"],
                            "maxComplexity": rec["maxComplexity"],
                            "tendencies": rec["tendencies"],
                            "inclination": rec["inclination"],
                            "sources": rec["sources"],
                        }
                        for slug, rec in ranked
                    ],
                }
            elif args.action == "clear":
                existed = benchmarks.clear_benchmark_cache()
                result = {"cachePath": str(benchmarks.cache_path()), "cleared": existed}
            else:
                cache = benchmarks.read_benchmark_cache()
                status = benchmarks.benchmark_cache_status(cache)
                if args.model:
                    reg_aliases = load_registry().get("benchmarkAliases") or {}
                    slug, rec = benchmarks.lookup_benchmark(
                        args.model, cache=cache, allow_stale=True, aliases=reg_aliases
                    )
                    agent_pairs = {
                        k: v for k, v in ((cache or {}).get("agentModels") or {}).items()
                        if slug and v.get("modelSlug") == slug
                    }
                    result = {
                        "benchmarkStatus": status,
                        "query": args.model,
                        "matchedSlug": slug,
                        "record": rec,
                        "agentPairs": agent_pairs,
                    }
                else:
                    models = (cache or {}).get("models") or {}
                    ranked = sorted(models.items(), key=lambda kv: (-kv[1]["intelligence"], kv[0]))[: max(1, args.top)]
                    result = {
                        "benchmarkStatus": status,
                        "topModels": [
                            {
                                "slug": slug,
                                "displayName": rec["displayName"],
                                "intelligence": rec["intelligence"],
                                "grade": rec["grade"],
                                "maxComplexity": rec["maxComplexity"],
                                "tendencies": rec["tendencies"],
                                "inclination": rec["inclination"],
                                "latestDate": rec.get("latestDate", ""),
                                "sources": rec.get("sources", []),
                            }
                            for slug, rec in ranked
                        ],
                    }
        elif name == "assess":
            reg = load_registry()
            caps_raw = read_input(args.caps) if args.caps else None
            result = planner.assess_fleet(reg, caps=caps_raw, host=args.host)
            notice = updater.cached_update_notice(reg["version"])
            if notice:
                result["updateNotice"] = notice
        elif name == "plan":
            reg = load_registry()
            caps_raw = read_input(args.caps) if args.caps else None
            roles = [r.strip() for r in args.roles.split(",") if r.strip()] if args.roles else None
            result = planner.plan_collaboration(
                reg,
                caps=caps_raw,
                host=args.host,
                roles=roles,
                task=args.task,
                task_type=args.task_type,
                light=args.light,
            )
            notice = updater.cached_update_notice(reg["version"])
            if notice:
                result["updateNotice"] = notice
        elif name == "failover":
            reg = load_registry()
            caps_raw = read_input(args.caps) if args.caps else None
            roles = [r.strip() for r in args.roles.split(",") if r.strip()] if args.roles else None
            result = planner.plan_failover(
                reg,
                failed=args.failed,
                reason=args.reason,
                role=args.role,
                roles=roles,
                caps=caps_raw,
                host=args.host,
                scope=args.scope,
                seconds=args.seconds,
                error_text=args.error_text,
                light=args.light,
            )
        elif name == "cooldown":
            reg = load_registry()
            if args.action == "list":
                result = {"activeCooldowns": active_cooldowns()}
            elif args.action == "clear":
                if not args.target and not args.clear_all:
                    p.error("cooldown clear requires a target selector or --all")
                result = clear_cooldown(None if args.clear_all else args.target, registry=reg)
            else:
                raw_t = str(args.target or "").strip()
                if not raw_t or not re.fullmatch(r"[\w./:@*+-]+", raw_t) or ".." in raw_t:
                    raise ValueError(f"Invalid cooldown target: {args.target!r}")
                ch, model = raw_t.split("/", 1) if "/" in raw_t else (raw_t, "*")
                if not ch.strip() or not model.strip() or "*" in ch.strip():
                    raise ValueError(f"Invalid cooldown target: {args.target!r}")
                if args.seconds is not None:
                    if not (0 < args.seconds <= 86400):
                        raise ValueError("Cooldown seconds must be in (0, 86400]")
                    secs = float(args.seconds)
                else:
                    secs = float(reg["policies"]["retryCooldownSeconds"]["quota" if args.reason == "quota" else "transient"])
                cd_res = set_cooldown(
                    {"cliId": ch.strip(), "provider": ch.strip(), "model": model.strip()},
                    args.reason,
                    secs,
                    registry=reg,
                    scope=args.scope,
                    note=args.note,
                )
                result = {**cd_res, "activeCooldowns": active_cooldowns()}
        elif name == "local":
            reg = load_registry()
            if args.action == "batch":
                result = transport_local.offload_batch(json.loads(read_input(args.input)), args.instruction,
                            registry=reg, model=args.model, workers=args.workers, timeout=args.timeout)
                code = result["exitCode"]
            else:
                models = transport_local.discover_local_models(reg)
                if args.action == "probe":
                    result = {"localModels": models}
                else:
                    entry = transport_local.select_model(models, reg, args.model)
                    prompt = args.prompt or args.text
                    if not prompt:
                        raise ValueError("local run requires a prompt")
                    result = transport_local.run_local(entry, prompt, system_prompt=args.system_prompt,
                                timeout=args.timeout) if entry else dict(transport_local.UNAVAILABLE)
                    code = result["exitCode"]
        elif name in {"setup", "show"}:
            reg = load_registry()
            found = discover_clis(reg)
            local_models = transport_local.discover_local_models(reg)
            profile = record_observation(found, local_models)
            def _update_setup_state(s):
                s["discoveredClis"] = found
                if updater._is_valid_aox_git_repo(ROOT):
                    s["sourceRepo"] = str(ROOT.resolve())
            state = (update_state(_update_setup_state) if name == "setup" else read_state())
            lcfg = local_config.read_local_config()
            fleet = planner.collect_fleet(reg, discovered_clis=found, local_models=local_models,
                                          state=state, local_config=lcfg)
            fleet_summary = planner.classify_fleet(fleet, registry=reg)
            result = {"version": reg["version"], "stateDir": str(state_dir()), "discoveredClis": found,
                      "sourceRepo": state.get("sourceRepo"),
                      "activePreset": reg["activePreset"], "localModels": local_models,
                      "localConfig": lcfg, "benchmarkStatus": fleet.get("benchmarkStatus"),
                      "updateNotice": updater.cached_update_notice(reg["version"], local_config=lcfg),
                      "fleetSummary": fleet_summary,
                      "machineProfile": {"observedAt": profile["observedAt"], "metrics": profile["metrics"]},
                      "roles": reg["roles"], "cooldowns": state["cooldowns"], "modes": sorted(load_modes(reg))}
        elif name == "resolve":
            roles = [r.strip() for r in args.roles.split(",") if r.strip()] if args.roles else None
            result = resolve(load_registry(), read_input(args.input), roles, args.light, host=args.host)
        elif name == "run":
            if args.plan:
                if any((args.mode, args.folder, args.prompt)):
                    p.error("--plan cannot be combined with a positional job")
                result = run_plan(json.loads(read_input(args.plan)))
            else:
                if not all((args.mode, args.folder, args.prompt)):
                    p.error("run requires mode folder prompt, or --plan")
                result = run_job({"mode": args.mode, "folder": args.folder, "prompt": args.prompt,
                                  "role": args.role, "cli": args.cli, "model": args.model,
                                  "sessionId": args.session_id, "diffBase": args.diff_base,
                                  "writePaths": args.paths, "light": args.light, "round": args.round,
                                  "timeout": args.timeout, "allowBelowFloor": args.force})
            code = result["exitCode"]
        elif name == "recover":
            result = guardrails.check_recovery(args.paths, args.base_dir)
        elif name == "format-acp":
            print(guardrails.format_acp_ascii(read_input(args.input)))
            return 0
        elif name == "diff":
            from engine.project_profile import load_profile
            result = guardrails.collect_diff(args.folder, args.base, load_profile(args.folder))
        elif name == "snapshot":
            result = guardrails.snapshot(args.folder, args.scope_paths)
        elif name == "sync":
            result = sync.sync(args.target, args.apply)
        elif name == "doctor":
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
            if sum(bool(x) for x in (args.check, args.install_schedule, args.uninstall_schedule, args.set_mode)) > 1:
                p.error("--check, --set-mode, --install-schedule, and --uninstall-schedule are mutually exclusive")
            if args.interval_hours is not None and not args.install_schedule:
                p.error("--interval-hours can only be used with --install-schedule")
            if args.check and (args.auto or args.channel or args.dry_run):
                p.error("--check cannot be combined with --auto, --channel, or --dry-run")
            if args.set_mode and (args.auto or args.channel or args.dry_run or args.force):
                p.error("--set-mode cannot be combined with --auto, --channel, --dry-run, or --force")
            if (args.install_schedule or args.uninstall_schedule) and (args.auto or args.channel or args.force):
                p.error("--install-schedule / --uninstall-schedule cannot be combined with --auto, --channel, or --force")
            if args.set_mode:
                mode, cfg = local_config.set_auto_update_mode(args.set_mode)
                result = {"configPath": str(local_config.config_path()), "autoUpdate": mode, "localConfig": cfg}
            elif args.install_schedule:
                result = updater.install_update_schedule(
                    repo=args.repo, dry_run=args.dry_run,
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
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"aox: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
