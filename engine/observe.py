"""Honest real-time environment observation & Agent Army missionView for frontier coordinators."""
import json
import os
import time

from .local_config import BLOCKING_STATUSES, interface_status, read_local_config
from .project_profile import load_profile
from .registry import (
    PolicyError,
    canonical_channel,
    check_policy,
    discover_clis,
    effective_traits,
    infer_brain_family,
)
from .state import (
    active_breakers,
    breaker_status,
    read_state,
    summarize_track_record,
)
from .telemetry import read_live_quota, reconcile_live_quota
from .transport_local import discover_local_models


def detect_host_context(host=None, *, env=None, registry=None, has_caps=False):
    """Detect active desktop host and its native multi-agent capabilities."""
    run_env = os.environ if env is None else env
    raw = str(host or "").strip()
    is_t3_env = bool(
        has_caps
        or any(
            k.startswith("T3_ACP_MCP") or k.startswith("T3_CODE") or k in {"T3_THREAD_ID", "T3_PROJECT_ID"}
            for k in run_env
        )
    )
    channel = ""
    model = ""
    if raw:
        if "/" in raw:
            channel, model = raw.split("/", 1)
        else:
            channel = raw
        channel = canonical_channel(channel, registry)
    elif is_t3_env:
        channel = "t3-code"
    elif run_env.get("ANTIGRAVITY_AGENT") or run_env.get("ANTIGRAVITY_CONVERSATION_ID"):
        channel = "antigravity"
    elif run_env.get("CODEX_THREAD_ID") or run_env.get("CODEX_SANDBOX"):
        channel = "codex"
    elif run_env.get("CLAUDECODE") or run_env.get("CLAUDE_CODE_ENTRYPOINT"):
        channel = "claude"
    elif run_env.get("OPENCODE") or run_env.get("OPENCODE_SESSION_ID"):
        channel = "opencode"
    else:
        channel = "terminal"

    native_host = "t3-code" if (is_t3_env and channel != "t3-code") else channel
    native_hint = {
        "antigravity": "宿主支持原生子代理与 run_workflow（仅用户显式启用 /swarm 时使用 Swarm）；跨通道/跨供应商委派可使用 AOX submit。",
        "t3-code": "宿主为 T3 Code，跨模型/多路委派优先使用原生 delegate_task（显式传 target.model、省略 runtimeMode、禁轮询）；AOX 负责实况观测、半开租约与对称 report 闭环。",
        "codex": "宿主支持原生子代理与 worktree；跨模型委派可使用 AOX submit。",
        "claude": "宿主支持原生 Subagents / Agent Teams；跨模型委派可使用 AOX submit。",
        "opencode": "宿主支持多模型会话；多路跨通道并发可使用 AOX submit。",
    }.get(native_host, "终端环境可使用 AOX submit 按统一任务契约执行单路或并发子任务。")

    brain_family = (
        infer_brain_family(model, provider=channel, cli_id=channel, registry=registry)
        if (model or channel != "terminal")
        else "unknown"
    )
    out = {
        "host": channel,
        "nativeHost": native_host,
        "model": model or None,
        "brainFamily": brain_family,
        "nativeOrchestrationHint": native_hint,
    }
    if brain_family == "unknown":
        out["hostHint"] = "未识别主控大脑家族，请附 `--host <channel/model>` 以激活异源督导/终审标注。"
    return out


def _parse_caps_entries(caps):
    """Extract normalized provider/model entries from T3/host caps JSON (unwrapping structuredContent & online flags)."""
    if not caps:
        return []
    if isinstance(caps, str):
        caps = json.loads(caps)
    if not isinstance(caps, dict):
        return []
    if isinstance(caps.get("structuredContent"), dict):
        caps = caps["structuredContent"]
    out = []
    providers = caps.get("providers") or caps.get("providerInstances") or []
    if isinstance(providers, dict):
        providers = [{"id": k, **(v if isinstance(v, dict) else {})} for k, v in providers.items()]
    for prov in providers:
        if not isinstance(prov, dict):
            continue
        inst = str(prov.get("providerInstanceId") or prov.get("id") or prov.get("provider") or "").strip()
        drv = str(prov.get("driverKind") or prov.get("driver") or inst).strip()
        if not inst and not drv:
            continue
        prov_online = (
            prov.get("online", True) is not False
            and prov.get("available", True) is not False
            and prov.get("canRunChildTask", True) is not False
        )
        unavail_reason = str(prov.get("unavailableReason") or prov.get("status") or "host_unavailable")
        models = prov.get("models") or prov.get("availableModels") or []
        for item in models:
            if isinstance(item, str):
                mid = item.strip()
                mod_ok = True
                opts = []
            elif isinstance(item, dict):
                mid = str(item.get("id") or item.get("model") or item.get("slug") or "").strip()
                mod_ok = (
                    item.get("available", True) is not False
                    and item.get("enabled", True) is not False
                    and item.get("canRunChildTask", True) is not False
                )
                opts = item.get("options") or []
            else:
                continue
            if not mid:
                continue
            out.append({
                "providerInstanceId": inst or drv,
                "driverKind": drv or inst,
                "model": mid,
                "options": opts,
                "hostAvailable": bool(prov_online and mod_ok),
                "hostUnavailableReason": "" if (prov_online and mod_ok) else unavail_reason,
            })
    return out


def _read_optional_bench_cache():
    try:
        from tools import benchmarks

        cache = benchmarks.read_benchmark_cache()
        if not cache:
            return None, None
        status = benchmarks.benchmark_cache_status(cache)
        return cache, status
    except Exception:
        return None, None


def _lookup_capability_portrait(model, channel, bench_cache, bench_status, now):
    if not bench_cache:
        return None
    try:
        from tools import benchmarks

        slug, rec = benchmarks.lookup_benchmark(model, cache=bench_cache, channel=channel, allow_stale=True, now=now)
        if not rec:
            return None
        portrait = {
            "slug": slug,
            "intelligence": rec.get("intelligence"),
            "grade": rec.get("grade"),
            "maxComplexity": rec.get("maxComplexity"),
            "tendencies": rec.get("tendencies"),
            "measuredTraits": rec.get("measuredTraits"),
            "inclination": rec.get("inclination"),
            "latestDate": rec.get("latestDate", ""),
            "stale": bool((bench_status or {}).get("stale", False)),
        }
        if rec.get("agentOverlayApplied") and isinstance(rec.get("tendencies"), dict):
            portrait["cliModelCoding"] = rec["tendencies"].get("coding")
        else:
            pair_key = f"{canonical_channel(channel)}/{slug}" if channel and slug else None
            pair = ((bench_cache.get("agentModels") or {}).get(pair_key)) if pair_key else None
            if isinstance(pair, dict) and pair.get("coding") is not None:
                portrait["cliModelCoding"] = pair["coding"]
        return portrait
    except Exception:
        return None


def _read_optional_update_notice(version, local_cfg):
    try:
        from tools import updater

        return updater.cached_update_notice(version, local_config=local_cfg)
    except Exception:
        return None


def _lookup_live_quota(live_quota, channel, brain_family):
    ch_data = (live_quota.get("channels") or {}).get(channel)
    if not isinstance(ch_data, dict):
        return {"status": "unknown"}
    fams = ch_data.get("families")
    if isinstance(fams, dict) and brain_family and brain_family in fams:
        fb = fams[brain_family]
        return {
            "status": "stale" if fb.get("stale") else "live",
            "remainingPct": fb.get("remainingPct"),
            "resetsAt": fb.get("resetsAt"),
            "observedAt": fb.get("observedAt"),
            "source": fb.get("source"),
        }
    if ch_data.get("remainingPct") is not None or ch_data.get("resetsAt") is not None:
        return {
            "status": "stale" if ch_data.get("stale") else "live",
            "remainingPct": ch_data.get("remainingPct"),
            "resetsAt": ch_data.get("resetsAt"),
            "observedAt": ch_data.get("observedAt"),
            "source": ch_data.get("source"),
        }
    return {"status": "unknown"}


def observe_fleet(
    registry,
    *,
    caps=None,
    host=None,
    folder=None,
    discovered_clis=None,
    local_models=None,
    local_config=None,
    state=None,
    include_benchmarks=True,
    reconcile_sensors=True,
    now=None,
):
    """Build an honest real-time snapshot & Agent Army missionView for the frontier coordinator."""
    ts = time.time() if now is None else float(now)
    lcfg = read_local_config() if local_config is None else local_config
    live_quota = read_live_quota(lcfg, registry=registry, now=ts)
    sensor_reconcile = (
        reconcile_live_quota(live_quota, registry=registry, now=ts)
        if reconcile_sensors
        else {"healedToHalfOpen": [], "synced": []}
    )
    # M8: Whenever sensor reconciliation runs, ALWAYS read authoritative persisted state (never return a stale caller snapshot!).
    if state is None or reconcile_sensors:
        st = read_state()
    else:
        st = state
    clis = discover_clis(registry) if discovered_clis is None else discovered_clis
    locals_found = discover_local_models(registry) if local_models is None else local_models
    cb_pol = (registry.get("policies") or {}).get("circuitBreaker") or {}
    half_life = float(cb_pol.get("trackRecordHalfLifeDays", 7.0))
    track_summary = summarize_track_record(half_life_days=half_life, now=ts)
    bench_cache, bench_status = _read_optional_bench_cache() if include_benchmarks else (None, None)
    host_ctx = detect_host_context(host, registry=registry, has_caps=bool(caps))

    catalog_by_id = {row["id"]: row for row in registry.get("cliCatalog") or []}
    fleet = []
    seen = set()

    def build_card(*, channel, instance_id, driver, model, transport, host_available=True, host_unavail_reason="", extra=None):
        canon_ch = canonical_channel(channel, registry) or channel.casefold()
        dedup_key = (transport, instance_id.casefold(), model.casefold())
        if dedup_key in seen:
            return
        seen.add(dedup_key)

        brain = infer_brain_family(model, provider=canon_ch, driver=driver, cli_id=channel, registry=registry)
        traits = effective_traits(canon_ch, brain, registry, driver=driver)
        hetero = (brain != host_ctx["brainFamily"]) if (host_ctx["brainFamily"] != "unknown" and brain != "unknown") else None

        policy_ok, policy_reason = True, ""
        try:
            check_policy(registry, driver, channel, model)
        except PolicyError as exc:
            policy_ok, policy_reason = False, str(exc)

        inst_canon = canonical_channel(instance_id, registry)
        drv_canon = canonical_channel(driver, registry)
        isolated_inst = bool(
            inst_canon and drv_canon and drv_canon not in {"acp", "cli", "local"} and inst_canon != drv_canon
        )

        q_status, q_key, q_reason = interface_status(
            lcfg,
            provider=canon_ch,
            driver=driver,
            cli_id=instance_id,
            model=model,
            registry=registry,
            isolated_instance=isolated_inst,
        )
        cand = {
            "cliId": instance_id if isolated_inst else channel,
            "provider": canon_ch,
            "providerInstanceId": instance_id,
            "driverKind": driver,
            "model": model,
            "brainFamily": brain,
            "isolatedInstance": isolated_inst,
        }
        b_stat = breaker_status(cand, st, registry=registry, now=ts)
        lq = _lookup_live_quota(live_quota, canon_ch, brain)

        if not host_available:
            health = {"state": "blocked", "reason": f"host:{host_unavail_reason or 'unavailable'}"}
        elif not policy_ok:
            health = {"state": "blocked", "reason": policy_reason}
        elif q_status in BLOCKING_STATUSES:
            health = {"state": "blocked", "reason": f"local_config:{q_status}" + (f" ({q_reason})" if q_reason else "")}
        elif b_stat["state"] == "open":
            health = {
                "state": "open",
                "reason": b_stat["reason"],
                "retryAfterSec": b_stat["retryAfterSec"],
                "softUntil": b_stat["softUntil"],
                "strikes": b_stat["strikes"],
                "explicitReset": b_stat["explicitReset"],
                "matchedKey": b_stat["matchedKey"],
            }
        elif b_stat["state"] == "half_open":
            health = {
                "state": "half_open",
                "reason": b_stat["reason"],
                "strikes": b_stat["strikes"],
                "canaryBusy": b_stat["canaryBusy"],
                "matchedKey": b_stat["matchedKey"],
                "note": "已过静默期，允许放行 1 路单兵试探恢复；成功即自动清除冷却回池。",
            }
        else:
            health = {"state": "healthy"}
            if q_status == "limited":
                health["concurrencyHint"] = "limited (<=2)"

        target_id = f"{instance_id if isolated_inst else canon_ch}/{model}"
        tr = track_summary.get(target_id)
        portrait = _lookup_capability_portrait(model, canon_ch, bench_cache, bench_status, ts) if transport != "local" else None

        card = {
            "id": target_id,
            "channel": canon_ch,
            "instance": instance_id,
            "driver": driver,
            "model": model,
            "transport": transport,
            "brainFamily": brain,
            "heterogeneousToHost": hetero,
            "webTool": traits["webTool"],
            "quotaScope": traits["quotaScope"],
            "proxyShell": traits["proxyShell"],
            "specialties": traits["specialties"],
            "bestFor": traits["bestFor"],
            "avoidFor": traits["avoidFor"],
            "health": health,
            "liveQuota": lq,
            "trackRecord": tr,
        }
        if portrait:
            card["capability"] = portrait
        if extra:
            card.update(extra)
        fleet.append(card)

    # 1. Host-native capabilities (e.g. T3 orchestrator_capabilities JSON)
    for row in _parse_caps_entries(caps):
        inst = row["providerInstanceId"]
        drv = row["driverKind"]
        build_card(
            channel=canonical_channel(inst, registry) or canonical_channel(drv, registry) or inst,
            instance_id=inst,
            driver=drv,
            model=row["model"],
            transport="host-native",
            host_available=row["hostAvailable"],
            host_unavail_reason=row["hostUnavailableReason"],
        )

    # 2. Installed local CLIs & registered ACP shell models
    agents_map = lcfg.get("agents") or {}
    for cid, exe in sorted(clis.items()):
        cat = catalog_by_id.get(cid, {})
        kind = cat.get("kind", "cli")
        canon = canonical_channel(cid, registry)
        registered = agents_map.get(canon) or agents_map.get(cid) or []
        if registered:
            for item in registered:
                build_card(
                    channel=cid,
                    instance_id=cid,
                    driver=kind,
                    model=item["model"],
                    transport="acp" if kind == "acp" else "cli",
                    extra={"executable": exe, "note": item.get("note", "")},
                )
        else:
            build_card(
                channel=cid,
                instance_id=cid,
                driver=kind,
                model="default",
                transport="acp" if kind == "acp" else "cli",
                extra={"executable": exe},
            )

    # 3. Zero-token local HTTP models (Ollama / LM Studio / vLLM)
    for loc in locals_found:
        build_card(
            channel="local",
            instance_id="local",
            driver="local",
            model=loc["model"],
            transport="local",
            extra={"endpoint": loc["endpoint"], "tier": loc.get("tier"), "paramsB": loc.get("paramsB"), "costClass": "zero-token"},
        )

    proj_info = None
    if folder:
        try:
            prof = load_profile(folder, registry=registry)
            if prof:
                proj_info = {
                    "root": str(prof.root),
                    "id": prof.get("id"),
                    "readonlyPaths": prof.get("readonly_paths", []),
                    "sharedLedgers": prof.get("shared_ledgers", []),
                }
        except Exception as exc:
            proj_info = {"error": str(exc)}

    # Honest 5-group Agent Army missionView ("军团能力沙盘"):
    # NEVER falsely promotes unrated, B-grade, or proxy-hosted Grok/Kimi into coreBrains!
    mission_view = {
        "coreBrains": [],
        "specialists": [],
        "unratedOrMedium": [],
        "lightAndLocal": [],
        "recoveringOrUnavailable": [],
    }
    for card in fleet:
        h = card["health"]
        h_state = h["state"]
        cap_obj = card.get("capability") or {}
        grade = cap_obj.get("grade")
        avoid = set(card.get("avoidFor") or [])
        specs = set(card.get("specialties") or [])
        is_placeholder = card["model"] in {"default", "auto", "*"}
        brief = {
            "id": card["id"],
            "instance": card["instance"],
            "driver": card["driver"],
            "brainFamily": card["brainFamily"],
            "heterogeneousToHost": card["heterogeneousToHost"],
            "health": h_state,
            "canaryBusy": bool(h.get("canaryBusy", False)),
            "retryAfterSec": h.get("retryAfterSec"),
            "intelligence": cap_obj.get("intelligence"),
            "grade": grade,
            "maxComplexity": cap_obj.get("maxComplexity"),
            "measuredTraits": cap_obj.get("measuredTraits"),
            "tendencies": cap_obj.get("tendencies"),
            "cliModelCoding": cap_obj.get("cliModelCoding"),
            "ratingStatus": "rated" if grade else ("placeholder" if is_placeholder else "unrated"),
            "webTool": card["webTool"],
            "specialties": card["specialties"],
            "bestFor": card["bestFor"],
            "avoidFor": card["avoidFor"],
            "liveQuota": card["liveQuota"],
            "trackRecord": card["trackRecord"],
        }
        if h_state in {"open", "blocked"}:
            mission_view["recoveringOrUnavailable"].append(brief)
        elif card["transport"] == "local" or grade == "C":
            mission_view["lightAndLocal"].append(brief)
            if h_state == "half_open":
                mission_view["recoveringOrUnavailable"].append(brief)
        elif bool(avoid) or bool(specs & {"x-social-realtime", "cn-community-intel", "overseas-intel"}):
            mission_view["specialists"].append(brief)
            if h_state == "half_open":
                mission_view["recoveringOrUnavailable"].append(brief)
        elif grade in {"S", "A"} and not is_placeholder:
            mission_view["coreBrains"].append(brief)
            if h_state == "half_open":
                mission_view["recoveringOrUnavailable"].append(brief)
        else:
            mission_view["unratedOrMedium"].append(brief)
            if h_state == "half_open":
                mission_view["recoveringOrUnavailable"].append(brief)

    if include_benchmarks and not bench_cache:
        mission_view["ratingHint"] = (
            "本机尚未拉取三源权威榜缓存，当前候选按 unrated 展示；运行 `aox bench refresh`（零 Key 公开源）"
            "即可解锁 S/A 强核分层，未拉取前请由主控按已知模型能力与实测战绩自主排兵布阵。"
        )

    policies = registry.get("policies") or {}
    return {
        "version": registry["version"],
        "observedAt": ts,
        "host": host_ctx,
        "missionView": mission_view,
        "fleet": fleet,
        "activeBreakers": active_breakers(st, now=ts),
        "benchmarkStatus": bench_status,
        "liveSensors": {
            "configured": live_quota["sensorCount"],
            "reconciled": sensor_reconcile,
            "errors": live_quota["errors"],
        },
        "constraints": {
            "activePreset": registry.get("activePreset"),
            "forbiddenDrivers": policies.get("forbiddenDrivers", []),
            "forbiddenCliIds": policies.get("forbiddenCliIds", []),
            "driverModelAllowlist": policies.get("driverModelAllowlist", {}),
            "maxParallel": policies.get("maxParallel", {}),
            "perProviderMaxParallel": policies.get("perProviderMaxParallel", {}),
            "halfOpenCanaryRule": "half_open 通道同时最多放行 1 路试探任务；原生宿主可用 `health lease` 原子占槽，成功即 `report --outcome success` 清除冷却。",
            "project": proj_info,
        },
        "updateNotice": _read_optional_update_notice(registry["version"], lcfg),
    }
