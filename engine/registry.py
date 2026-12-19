"""Resolve registered roles against live T3 or locally discovered capabilities."""
import glob
import json
import os
import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit

from . import ROOT
from .local_config import (
    BLOCKING_STATUSES,
    canonical_channel,
    interface_status,
    read_local_config,
)
from .state import atomic_json, cooling, cooldown_key, file_lock, read_machine_profile, read_state, state_dir


class PolicyError(ValueError):
    pass


def check_policy(registry, driver, cli_id, model):
    policy = registry["policies"]
    channels = {driver}
    cli_ids = {cli_id}
    if driver and driver != "acpRegistry":
        channels.add(canonical_channel(driver, registry))
    if cli_id:
        cli_ids.add(canonical_channel(cli_id, registry))
    for row in registry.get("cliCatalog", []):
        row_canons = {canonical_channel(row.get(k), registry) for k in ("id", "kind", "driverKind") if row.get(k)}
        if row["id"] == cli_id or canonical_channel(cli_id, registry) in row_canons:
            channels.update((row["kind"], row.get("driverKind", row["kind"])))
            cli_ids.add(row["id"])
            break
    if channels.intersection(policy["forbiddenDrivers"]) or cli_ids.intersection(policy["forbiddenCliIds"]):
        raise PolicyError(f"Forbidden driver/CLI: {driver}/{cli_id}")
    for channel in channels | cli_ids:
        allow = policy["driverModelAllowlist"].get(channel)
        if allow is not None and model not in allow:
            raise PolicyError(f"{channel} policy refuses model {model!r}")


def _merge(base, updates):
    if not isinstance(updates, dict):
        raise PolicyError("Expected a JSON object in policy")
    for key, value in updates.items():
        if isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _strings(value):
    return isinstance(value, list) and all(isinstance(v, str) and v for v in value)


def _overlay(reg, preset):
    if not isinstance(preset, dict) or preset.get("schema") != "aox-user-policy/4":
        raise PolicyError("Expected aox-user-policy/4")
    for key in ("policies", "localPreferences"):
        _merge(reg.setdefault(key, {}), preset.get(key, {}))
    overrides = preset.get("roleOverrides", {})
    if not isinstance(overrides, dict) or not isinstance(preset.get("localEndpoints", []), list):
        raise PolicyError("Expected roleOverrides object and localEndpoints array")
    pinned = reg.setdefault("presetOverriddenRoles", [])
    for role, override in overrides.items():
        if role not in reg["roles"]:
            raise PolicyError(f"Unknown role: {role}")
        if isinstance(override, dict) and "candidates" in override and role not in pinned:
            pinned.append(role)
        _merge(reg["roles"][role], override)
    endpoints = reg.setdefault("localEndpoints", [])
    for ep in preset.get("localEndpoints", []):
        if not isinstance(ep, dict) or not (ep.get("id") or ep.get("url")):
            raise PolicyError("Expected a local endpoint id or URL")
        match = next((e for e in endpoints if (ep.get("id") and e.get("id") == ep["id"])
                      or (ep.get("url") and e.get("url") == ep["url"])), None)
        if match is None:
            endpoints.append(ep.copy())
        else:
            _merge(match, ep)
    reg["activePreset"] = preset.get("id") or "custom"


def _effective_registry(root, preset=None):
    reg = _json(Path(root) / "registry/providers.json")
    catalog = {row["id"]: row for row in reg["cliCatalog"]}
    for role in reg["roles"].values():
        for candidate in role["candidates"]:
            catalog[candidate["cliId"]].setdefault("driverKind", candidate["provider"])
    reg["activePreset"] = None
    if preset is not None:
        _overlay(reg, preset)
    policy = reg["policies"]
    if (not all(_strings(policy[k]) for k in ("forbiddenDrivers", "forbiddenCliIds"))
            or not all(_strings(v) for v in policy["driverModelAllowlist"].values())
            or not all(type(v) is int and v > 0 for v in policy["maxParallel"].values())):
        raise PolicyError("Invalid driver restrictions or concurrency limits")
    per_prov = policy.get("perProviderMaxParallel")
    if per_prov is not None:
        if not isinstance(per_prov, dict) or not all(type(v) is int and v > 0 for v in per_prov.values()):
            raise PolicyError("Invalid perProviderMaxParallel limits")
    if "allowSameVendorParallel" in policy and type(policy["allowSameVendorParallel"]) is not bool:
        raise PolicyError("allowSameVendorParallel must be a boolean")
    learning = policy["adaptiveLearning"]
    if (type(learning["enabled"]) is not bool
            or type(learning["failureRateDemotionThreshold"]) not in (float, int)
            or not all(type(learning[k]) is int and learning[k] > 0 for k in
                       ("consecutiveFailuresDemotion", "minCallsForDemotion"))
            or not 0 <= learning["failureRateDemotionThreshold"] <= 1):
        raise PolicyError("Invalid adaptive thresholds")
    if not _strings(reg.get("localPreferences", {}).get("preferTiers", [])):
        raise PolicyError("Expected preferTiers array")
    for ep in reg.get("localEndpoints", []):
        if not isinstance(ep.get("url"), str):
            raise PolicyError("Expected local endpoint URL")
        url = urlsplit(ep.get("url", ""))
        timeout = ep.get("probeTimeoutSec", 0.4)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.query or url.fragment
                or ep.get("kind", "auto") not in {"ollama", "openai", "auto"}
                or type(timeout) not in (int, float) or not 0 < timeout < float("inf")):
            raise PolicyError("Invalid local endpoint")
    for role in reg["roles"].values():
        if not isinstance(role["candidates"], list):
            raise PolicyError("Expected a candidates array")
        if role.get("transport") == "local" and role.get("fallbackRole") not in reg["roles"]:
            raise PolicyError("Local role requires a registered fallbackRole")
        permitted = []
        for c in role["candidates"]:
            if (not isinstance(c, dict) or not all(isinstance(c.get(k), str) and c[k]
                    for k in ("model", "provider", "cliId")) or c["cliId"] not in catalog
                    or not all(isinstance(c.get(k, {}), dict) for k in ("options", "lightOptions"))):
                raise PolicyError("Invalid role candidate")
            try:
                check_policy(reg, c["provider"], c["cliId"], c["model"])
            except PolicyError:
                continue
            permitted.append(c)
        role["candidates"] = permitted
    return reg


def active_policy():
    try:
        preset = _json(state_dir() / "policy.json")
    except FileNotFoundError:
        return None
    if not isinstance(preset, dict) or preset.get("schema") != "aox-user-policy/4":
        raise PolicyError("Expected aox-user-policy/4")
    return preset


def load_registry(root=ROOT, apply_policy=True):
    return _effective_registry(root, active_policy() if apply_policy else None)


def list_presets(root=ROOT):
    return sorted(p.stem for p in (Path(root) / "presets").glob("*.json"))


def show_preset(name_or_path=None, root=ROOT):
    if name_or_path is None:
        return active_policy()
    path = Path(name_or_path).expanduser()
    if path.name == str(name_or_path) and not path.suffix:
        builtin = Path(root) / "presets" / (path.name + ".json")
        if builtin.is_file():
            path = builtin
    preset = _json(path)
    if not isinstance(preset, dict):
        raise PolicyError("Expected aox-user-policy/4")
    _effective_registry(root, preset)
    return preset


def apply_preset(name_or_path, root=ROOT):
    if not name_or_path:
        raise PolicyError("Expected a preset name or path")
    preset = show_preset(name_or_path, root)
    folder = state_dir()
    with file_lock(folder / ".policy.lock"):
        atomic_json(folder / "policy.json", preset)
    return preset


def clear_preset():
    folder = state_dir()
    with file_lock(folder / ".policy.lock"):
        (folder / "policy.json").unlink(missing_ok=True)


def _gui_fallback_bin_dirs():
    """Fallback user/package binary dirs when GUI desktop apps launch with a minimal PATH."""
    if os.environ.get("AOX_DISABLE_GUI_PATH_FALLBACK") == "1":
        return []
    home = Path.home()
    candidates = [
        home / ".local" / "bin",
        home / ".opencode" / "bin",
        home / ".npm-global" / "bin",
        home / ".volta" / "bin",
        home / ".asdf" / "shims",
    ]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        local_appdata = os.environ.get("LOCALAPPDATA")
        if appdata:
            candidates.append(Path(appdata) / "npm")
        if local_appdata:
            candidates.extend([Path(local_appdata) / "pnpm", Path(local_appdata) / "Programs"])
    else:
        candidates.extend([Path("/opt/homebrew/bin"), Path("/usr/local/bin")])
    return [str(p) for p in candidates if p.is_dir()]


def discover_clis(registry):
    def version_key(path):
        return tuple((int(s) if s.isdigit() else s.casefold()) for s in re.split(r"(\d+)", path))

    raw_path = os.environ.get("PATH", "")
    extra_dirs = _gui_fallback_bin_dirs()
    search_parts = [p for p in [raw_path, *extra_dirs] if p]
    search_path = os.pathsep.join(dict.fromkeys(search_parts)) if search_parts else None

    found = {}
    for row in registry["cliCatalog"]:
        path = next((p for name in row["find"] if (p := shutil.which(name, path=search_path))), None)
        if not path:
            for pattern in row.get("paths", []):
                paths = [p for p in glob.glob(os.path.expanduser(pattern)) if os.path.isfile(p)
                         and (os.name == "nt" or os.access(p, os.X_OK))]
                if paths:
                    path = max(paths, key=version_key)
                    break
        if path:
            found[row["id"]] = os.path.abspath(path)
    return found


def _caps_object(raw):
    if isinstance(raw, str):
        return _caps_object(json.loads(raw.lstrip("\ufeff")))
    if isinstance(raw, dict):
        if isinstance(raw.get("providers"), list):
            return raw
        if raw.get("structuredContent") is not None:
            return _caps_object(raw["structuredContent"])
        for block in raw.get("content", []):
            if isinstance(block, dict) and isinstance(block.get("text"), str):
                try:
                    return _caps_object(block["text"])
                except ValueError:
                    pass
    raise ValueError("Expected orchestrator_capabilities providers")


def unpack_caps(raw):
    return _caps_object(raw)["providers"]


def adaptive_rank(targets, registry, metrics):
    policy = registry["policies"].get("adaptiveLearning", {})
    if not policy.get("enabled"):
        return targets
    ranked = []
    for target in targets:
        if target.get("transport") in {"coordinator-native", "local"}:
            ranked.append(target)
            continue
        m = metrics.get(cooldown_key(target), {})
        calls = m.get("calls", 0)
        streak = m.get("consecutiveFailures", 0) >= policy["consecutiveFailuresDemotion"]
        failure_rate = m.get("failures", 0) / calls if calls else 0
        if streak or (calls >= policy["minCallsForDemotion"] and failure_rate >= policy["failureRateDemotionThreshold"]):
            target = dict(target, adaptiveDemoted=True)
        ranked.append(target)
    return sorted(ranked, key=lambda t: t.get("adaptiveDemoted", False))


def _cli_unit(prof, c, q_status, *, registry=None):
    """Build a complete CLI agent unit matching planner fleet schema so scoring/proxy/gate parity holds."""
    provider = c.get("provider") or c.get("providerInstanceId") or c.get("cliId")
    cli_id = c.get("cliId") or provider
    driver = c.get("driverKind") or provider
    model = c["model"]
    return {
        **prof,
        "key": c.get("key") or f"{cli_id}/{model}",
        "provider": provider,
        "providerInstanceId": c.get("providerInstanceId") or cli_id,
        "driverKind": driver,
        "cliId": cli_id,
        "model": model,
        "transport": "cli",
        "quotaStatus": q_status,
        "favorite": bool(c.get("favorite", False)),
    }


def _find_role_candidate_match(spec, unit, registry):
    from .planner import _candidate_matches_agent
    for idx, cand in enumerate(spec.get("candidates", [])):
        if _candidate_matches_agent(cand, unit, registry):
            return cand, idx
    return None, None


def _expand_niche_substitutes_for_cli(
    registry, role, niche_cfg, state, local_cfg, light, discovered=None, benchmark_cache=None, coord_brain=None, coordinator=None
):
    """Expand local_config niche substitutes into ordered CLI/special dispatch targets."""
    from .benchmarks import read_benchmark_cache
    from .planner import _score_agent_for_niche, passes_niche_gate, profile_model, same_model, web_tool_disclosure

    bcache = read_benchmark_cache() if benchmark_cache is None else benchmark_cache
    spec = registry["roles"][role]
    catalog = {row["id"]: row for row in registry["cliCatalog"]}
    metrics = state["metrics"] if "metrics" in state else read_machine_profile()["metrics"]
    eff_coord = coordinator if coordinator is not None else ({"brainFamily": coord_brain} if coord_brain else None)

    known_by_channel = {}
    # Role's own candidates take precedence over generic cross-role order.
    for c in spec.get("candidates", []):
        ch = canonical_channel(c["provider"], registry)
        known_by_channel.setdefault(ch, [])
        if not any(x["cliId"] == c["cliId"] and x["model"] == c["model"] for x in known_by_channel[ch]):
            known_by_channel[ch].append(c)
    for rspec in registry["roles"].values():
        for c in rspec.get("candidates", []):
            ch = canonical_channel(c["provider"], registry)
            known_by_channel.setdefault(ch, [])
            if not any(x["cliId"] == c["cliId"] and x["model"] == c["model"] for x in known_by_channel[ch]):
                known_by_channel[ch].append(c)
    for agent_cli, entries in (local_cfg.get("agents") or {}).items():
        if agent_cli not in catalog:
            continue
        ch = canonical_channel(agent_cli, registry)
        known_by_channel.setdefault(ch, [])
        for item in entries:
            m = item.get("model")
            if m and not any(x["cliId"] == agent_cli and x["model"] == m for x in known_by_channel[ch]):
                known_by_channel[ch].append({"provider": agent_cli, "cliId": agent_cli, "model": m, "options": {}})

    expanded = []
    for sub in niche_cfg.get("substitutes", []):
        allow_below = sub.get("allowBelowFloor") is True
        kind = sub.get("kind")
        if kind == "coordinator-native":
            item = {
                "transport": "coordinator-native",
                "handledByCoordinator": True,
                "substituted": True,
                "nicheSource": "coordinator_native",
                "substituteNote": sub.get("note") or "按本机生态位配置由主控原生能力直接承接。",
            }
            if spec.get("complexity") == "high":
                item["coordinatorCapabilityUnverified"] = True
            expanded.append(item)
            continue
        if kind == "local-worker":
            if spec.get("access") == "write":
                continue
            complexity = spec.get("complexity", "low")
            gate = (registry.get("capabilityGates") or {}).get(complexity, {})
            if not allow_below and complexity != "low" and not gate.get("allowLocal", False):
                continue
            item = {
                "transport": "local",
                "model": sub.get("model"),
                "substituted": True,
                "nicheSource": "local_niche_substitute",
                "substituteNote": sub.get("note") or "按本机生态位配置卸载至本地零 Token 模型。",
            }
            if complexity != "low" and not gate.get("allowLocal", False):
                item["belowCapabilityFloor"] = True
                item["forcedBelowFloor"] = True
                item["capabilityWarning"] = (
                    f"已按 --force 将本地零 Token 模型越级绑定至 {role}（{complexity} 复杂度）；"
                    "结果仅作初稿，须严格人工核验。"
                )
            expanded.append(item)
            continue

        provider = sub.get("provider")
        cli_id = sub.get("cliId")
        model = sub.get("model", "*")
        if not cli_id:
            ch = canonical_channel(provider, registry)
            for row in catalog.values():
                if ch in {canonical_channel(row.get(k), registry) for k in ("id", "kind", "driverKind") if row.get(k)}:
                    cli_id = row["id"]
                    break
        if not cli_id or cli_id not in catalog:
            continue
        if discovered is not None and cli_id not in discovered:
            continue

        ch = canonical_channel(provider, registry)
        if model == "*":
            wild_items = []
            for c in known_by_channel.get(ch, []):
                if discovered is not None and c["cliId"] not in discovered:
                    continue
                if role == "advisor":
                    from .transport_cli import _is_registered_acp_advisor_model
                    row_c = catalog.get(c["cliId"])
                    if row_c and row_c.get("kind") in ("acp", "kimi") and not _is_registered_acp_advisor_model(registry, c["model"]):
                        continue
                try:
                    check_policy(registry, c["provider"], c["cliId"], c["model"])
                    if provider != c["provider"]:
                        check_policy(registry, provider, c["cliId"], c["model"])
                except PolicyError:
                    continue
                q_status, _, _ = interface_status(
                    local_cfg, provider=c["provider"], cli_id=c["cliId"], model=c["model"], registry=registry
                )
                if q_status in BLOCKING_STATUSES or cooling(c, state, registry=registry):
                    continue
                prof = profile_model(
                    registry, model=c["model"], provider=c["provider"], driver=catalog.get(c["cliId"], {}).get("kind"),
                    cli_id=c["cliId"], transport="cli", local_config=local_cfg, metrics=metrics, benchmark_cache=bcache,
                )
                unit = _cli_unit(prof, dict(c, driverKind=catalog.get(c["cliId"], {}).get("kind") or c["provider"]), q_status, registry=registry)
                sort_key, _, _, is_same_brain, gate_ok, gate_reason, fit = _score_agent_for_niche(
                    registry, role, unit, eff_coord, local_cfg, light=light
                )
                if not gate_ok and not allow_below:
                    continue
                use_light = bool(light or q_status == "limited")
                opts = c.get("lightOptions", c.get("options", {})) if use_light else c.get("options", {})
                target = dict(
                    c,
                    options=opts,
                    quotaStatus=q_status,
                    capabilityGrade=prof.get("grade"),
                    intelligence=prof.get("effectiveIntelligence"),
                    capabilityScore=prof.get("effectiveIntelligence"),
                    inclination=prof.get("inclination"),
                    webTool=prof.get("webTool", "unknown"),
                    fitScore=fit,
                    substituted=True,
                    nicheSource="local_niche_substitute",
                    substituteNote=sub.get("note") or "按本机生态位替代规则接管。",
                )
                wt_limited, wt_disc = web_tool_disclosure(spec, c["cliId"], prof.get("webTool", "unknown"))
                if wt_limited:
                    target["webToolLimited"] = True
                if wt_disc:
                    target["webToolDisclosure"] = wt_disc
                if not gate_ok:
                    target["belowCapabilityFloor"] = True
                    target["forcedBelowFloor"] = True
                    target["capabilityWarning"] = f"已按本机 --force 强制越级绑定 {c['model']} 至 {role}（{gate_reason}）。"
                if spec.get("preferHeterogeneous") and eff_coord and eff_coord.get("brainFamily"):
                    target["sameBrainFallback"] = is_same_brain
                    target["heterogeneous"] = not is_same_brain
                    if is_same_brain:
                        target["disclosure"] = spec.get("sameBrainDisclosure", "异源独立性下降")
                    else:
                        target.pop("disclosure", None)
                elif target.get("sameBrainFallback"):
                    target["disclosure"] = spec.get("sameBrainDisclosure", "异源独立性下降")
                wild_items.append((sort_key, target))
            wild_items.sort(key=lambda pair: pair[0])
            expanded.extend(t for _, t in wild_items)
        else:
            matched = next(
                (c for c in spec.get("candidates", [])
                 if c["cliId"] == cli_id and same_model(provider, model, c["provider"], c["model"], registry)),
                next(
                    (c for c in known_by_channel.get(ch, [])
                     if c["cliId"] == cli_id and same_model(provider, model, c["provider"], c["model"], registry)),
                    {},
                ),
            )
            resolved_model = matched.get("model", model)
            resolved_provider = matched.get("provider", provider)
            try:
                check_policy(registry, resolved_provider, cli_id, resolved_model)
                if provider != resolved_provider:
                    check_policy(registry, provider, cli_id, resolved_model)
                if provider != cli_id:
                    check_policy(registry, provider, provider, resolved_model)
            except PolicyError:
                continue
            q_status, _, _ = interface_status(
                local_cfg, provider=resolved_provider, cli_id=cli_id, model=resolved_model, registry=registry
            )
            if q_status in BLOCKING_STATUSES or cooling(
                {"cliId": cli_id, "provider": resolved_provider, "model": resolved_model},
                state,
                registry=registry,
            ):
                continue
            prof = profile_model(
                registry, model=resolved_model, provider=resolved_provider, cli_id=cli_id,
                transport="cli", local_config=local_cfg, metrics=metrics, benchmark_cache=bcache,
            )
            gate_ok, gate_reason = passes_niche_gate(
                registry, role, {**prof, "model": resolved_model, "transport": "cli"}, local_config=local_cfg
            )
            if not gate_ok and not allow_below:
                continue
            use_light = bool(light or q_status == "limited")
            base_opts = matched.get("lightOptions", matched.get("options", {})) if use_light else matched.get("options", {})
            opts = sub.get("options") or base_opts
            target = {
                **matched,
                "provider": resolved_provider,
                "cliId": cli_id,
                "model": resolved_model,
                "options": opts,
                "quotaStatus": q_status,
                "capabilityGrade": prof.get("grade"),
                "intelligence": prof.get("effectiveIntelligence"),
                "capabilityScore": prof.get("effectiveIntelligence"),
                "inclination": prof.get("inclination"),
                "webTool": prof.get("webTool", "unknown"),
                "substituted": True,
                "nicheSource": "local_niche_substitute",
                "substituteNote": sub.get("note") or "按本机生态位替代规则接管。",
            }
            wt_limited, wt_disc = web_tool_disclosure(spec, cli_id, prof.get("webTool", "unknown"))
            if wt_limited:
                target["webToolLimited"] = True
            if wt_disc:
                target["webToolDisclosure"] = wt_disc
            if not gate_ok:
                target["belowCapabilityFloor"] = True
                target["forcedBelowFloor"] = True
                target["capabilityWarning"] = f"已按本机 --force 强制越级绑定 {resolved_model} 至 {role}（{gate_reason}）。"
            if spec.get("preferHeterogeneous") and coord_brain:
                same_brain = prof.get("brainFamily") == coord_brain
                target["sameBrainFallback"] = same_brain
                target["heterogeneous"] = not same_brain
                if same_brain:
                    target["disclosure"] = spec.get("sameBrainDisclosure", "异源独立性下降")
                else:
                    target.pop("disclosure", None)
            elif target.get("sameBrainFallback"):
                target["disclosure"] = spec.get("sameBrainDisclosure", "异源独立性下降")
            expanded.append(target)
    return expanded


def _dedupe_targets(items):
    seen = set()
    result = []
    for item in items:
        sig = (item.get("transport"), item.get("cliId"), item.get("model"))
        if sig in seen:
            continue
        seen.add(sig)
        result.append(item)
    return result


def candidates(registry, role, state, light=False, local_config=None, discovered=None):
    from .benchmarks import read_benchmark_cache
    from .planner import _infer_smart_options, _score_agent_for_niche, collect_fleet, profile_model, web_tool_disclosure, with_effective_coordinator

    spec = registry["roles"][role]
    local_cfg = read_local_config() if local_config is None else local_config
    metrics = state["metrics"] if "metrics" in state else read_machine_profile()["metrics"]
    bcache = read_benchmark_cache()
    catalog_map = {row["id"]: row for row in registry["cliCatalog"]}

    # Collect live CLI fleet once when discovered CLIs are known so static and dynamic
    # candidates share the exact same effective coordinator, scoring, and proxy rules as `plan`.
    eff_fleet = None
    coordinator = None
    coord_brain = None
    if discovered:
        eff_fleet = with_effective_coordinator(
            registry,
            collect_fleet(
                registry, discovered_clis=discovered, local_models=[], state=state,
                local_config=local_cfg, benchmark_cache=bcache,
            ),
            light=light,
        )
        coordinator = eff_fleet.get("coordinator")
        coord_brain = (coordinator or {}).get("brainFamily")

    scored_qualified = []
    scored_below = []
    seen_sigs = set()
    primary_active = False

    def _add_cli_candidate(c, unit, *, is_static_primary=False):
        nonlocal primary_active
        sig = (unit["cliId"], unit["model"])
        if sig in seen_sigs:
            return
        seen_sigs.add(sig)
        if role == "advisor" and unit["cliId"] in catalog_map:
            from .transport_cli import _is_registered_acp_advisor_model
            if catalog_map[unit["cliId"]].get("kind") in ("acp", "kimi") and not _is_registered_acp_advisor_model(registry, unit["model"]):
                return
        sort_key, cand_match, _, is_same_brain, gate_ok, gate_reason, fit = _score_agent_for_niche(
            registry, role, unit, coordinator, local_cfg, fleet=eff_fleet, light=light
        )
        if is_static_primary and gate_ok:
            primary_active = True
        use_light = bool(light or unit.get("quotaStatus") == "limited")
        if cand_match is not None:
            options = cand_match.get("options", {})
            eff_opts = cand_match.get("lightOptions", options) if use_light else options
            base_c = dict(cand_match, provider=c.get("provider", cand_match["provider"]),
                          cliId=unit["cliId"], model=unit["model"])
        else:
            eff_opts = c.get("options") or _infer_smart_options(spec, unit, use_light)
            base_c = dict(c, provider=c.get("provider", unit["providerInstanceId"]),
                          cliId=unit["cliId"], model=unit["model"])
        target = dict(
            base_c,
            options=eff_opts,
            quotaStatus=unit.get("quotaStatus", "available"),
            capabilityGrade=unit.get("grade"),
            intelligence=unit.get("effectiveIntelligence"),
            capabilityScore=unit.get("effectiveIntelligence"),
            inclination=unit.get("inclination"),
            webTool=unit.get("webTool", "unknown"),
            fitScore=fit,
        )
        wt_limited, wt_disc = web_tool_disclosure(spec, unit["cliId"], unit.get("webTool", "unknown"))
        if wt_limited:
            target["webToolLimited"] = True
        if wt_disc:
            target["webToolDisclosure"] = wt_disc
        if spec.get("preferHeterogeneous") and coord_brain:
            target["sameBrainFallback"] = is_same_brain
            target["heterogeneous"] = not is_same_brain
        if not gate_ok:
            target["belowCapabilityFloor"] = True
            target["capabilityWarning"] = (
                f"当前设备无满足 {role}（{spec.get('complexity')} 复杂度）门槛的在线模型，"
                f"已由相对最强模型降级承接（{gate_reason}）。"
            )
        if unit.get("adaptiveDemoted"):
            target["adaptiveDemoted"] = True
        if target.get("sameBrainFallback"):
            target["disclosure"] = spec["sameBrainDisclosure"]
        if gate_ok:
            scored_qualified.append((sort_key, target))
        else:
            scored_below.append((sort_key, target))

    for idx, c in enumerate(spec["candidates"]):
        check_policy(registry, c["provider"], c["cliId"], c["model"])
        if discovered is not None and c["cliId"] not in discovered:
            continue
        q_status, _, _ = interface_status(
            local_cfg, provider=c["provider"], cli_id=c["cliId"], model=c["model"], registry=registry
        )
        if q_status in BLOCKING_STATUSES or cooling(c, state, registry=registry):
            continue
        drv = catalog_map.get(c["cliId"], {}).get("kind") or c["provider"]
        prof = profile_model(
            registry, model=c["model"], provider=c["provider"], driver=drv, cli_id=c["cliId"],
            transport="cli", local_config=local_cfg, metrics=metrics, benchmark_cache=bcache,
        )
        unit = _cli_unit(prof, dict(c, driverKind=drv), q_status, registry=registry)
        _add_cli_candidate(c, unit, is_static_primary=(idx == 0))

    preset_pinned = role in set(registry.get("presetOverriddenRoles") or ())
    allow_dynamic_fleet = (
        eff_fleet is not None
        and not preset_pinned
        and (spec.get("complexity", "low") != "low" or not scored_qualified)
    )
    if allow_dynamic_fleet:
        for agent in eff_fleet.get("activeAgents", []):
            if agent.get("placeholder") or agent.get("cliId") not in discovered:
                continue
            cand_spec = {
                "provider": agent["providerInstanceId"],
                "cliId": agent["cliId"],
                "model": agent["model"],
                "driverKind": agent["driverKind"],
                "options": {},
            }
            _add_cli_candidate(cand_spec, agent, is_static_primary=False)

    if eff_fleet is not None and not scored_qualified:
        from .planner import resolve_niche
        target_dyn, _ = resolve_niche(registry, role, eff_fleet, light=light)
        if target_dyn and (target_dyn.get("cliId") in discovered or target_dyn.get("transport") in {"coordinator-native", "local"}):
            skip_unreg_acp = False
            if role == "advisor" and target_dyn.get("cliId") in catalog_map:
                from .transport_cli import _is_registered_acp_advisor_model
                if catalog_map[target_dyn["cliId"]].get("kind") in ("acp", "kimi") and not _is_registered_acp_advisor_model(registry, target_dyn.get("model")):
                    skip_unreg_acp = True
            if not skip_unreg_acp:
                if target_dyn.get("belowCapabilityFloor"):
                    scored_below.append(((0, 1, -(target_dyn.get("intelligence") or 0), -(target_dyn.get("fitScore") or 0), 0, 0, 0, target_dyn.get("model") or ""), target_dyn))
                else:
                    scored_qualified.append(((0, 0, 0, 0, 0, 0, -(target_dyn.get("fitScore") or 0), target_dyn.get("model") or ""), target_dyn))

    scored_qualified.sort(key=lambda pair: pair[0])
    scored_below.sort(key=lambda pair: pair[0])
    qualified_pool = _dedupe_targets([t for _, t in scored_qualified])
    below_floor_pool = _dedupe_targets([t for _, t in scored_below])

    niche_cfg = local_cfg.get("niches", {}).get(role)
    subs = []
    if niche_cfg:
        subs = _expand_niche_substitutes_for_cli(
            registry, role, niche_cfg, state, local_cfg, light,
            discovered=discovered, benchmark_cache=bcache, coord_brain=coord_brain, coordinator=coordinator,
        )

    # Hard capability isolation: if ANY qualified candidate or explicit substitute exists, NEVER spill
    # retries into below-floor mediocre models!
    if subs:
        mode = niche_cfg.get("mode", "fallback")
        if mode == "override" or not primary_active or not qualified_pool:
            ordered = _dedupe_targets([*subs, *qualified_pool])
        else:
            ordered = _dedupe_targets([qualified_pool[0], *subs, *qualified_pool[1:]])
        yield from ordered
        return

    if qualified_pool:
        yield from qualified_pool
        return

    # Sole fallback when ZERO qualified candidates exist on the machine (all-weak fleet).
    if below_floor_pool:
        yield below_floor_pool[0]


def resolve(registry, caps, roles=None, light=False, state=None, local_models=None, local_config=None, host=None):
    from .planner import classify_fleet, collect_fleet, resolve_niche, with_effective_coordinator

    fleet = with_effective_coordinator(
        registry,
        collect_fleet(
            registry,
            caps=caps,
            local_models=local_models,
            state=state,
            local_config=local_config,
            host=host,
        ),
        light=light,
    )
    summary = classify_fleet(fleet, registry=registry)
    targets, degraded, missing, below_floor = {}, [], [], []
    for role in roles or registry["roles"]:
        target, secondary = resolve_niche(registry, role, fleet, light=light)
        if target is None:
            missing.append(role)
            continue
        targets[role] = target
        if secondary:
            degraded.append(role)
        if target.get("belowCapabilityFloor"):
            below_floor.append(role)
    return {
        "status": "DEGRADED_START" if missing else "READY",
        "capabilityGatePassed": not below_floor,
        "belowCapabilityFloorRoles": below_floor,
        "dispatchTargets": targets,
        "missingRoles": missing,
        "degradedRoles": degraded,
        "fleetArchetype": summary["archetype"],
        "complexReadiness": summary["complexReadiness"],
        "hybridLocal": summary["hybridLocal"],
        "activeBrainFamilies": summary["activeBrainFamilies"],
        "highCapableBrainFamilies": summary["highCapableBrainFamilies"],
        "benchmarkStatus": fleet.get("benchmarkStatus"),
        "localConfigActive": bool(
            fleet["localConfig"]["interfaces"]
            or fleet["localConfig"]["niches"]
            or fleet["localConfig"].get("modelRatings")
            or fleet["localConfig"].get("agents")
        ),
    }
