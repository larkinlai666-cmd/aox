"""Dynamic fleet profiling, external benchmark capability assessment, complexity gates, and collaboration planning."""
import math
import os
import re

from .benchmarks import (
    VALID_TENDENCIES,
    benchmark_cache_status,
    derive_grade,
    derive_inclination,
    derive_max_complexity,
    lookup_benchmark,
    read_benchmark_cache,
)
from .local_config import (
    BLOCKING_STATUSES,
    COMPLEXITY_RANK,
    GRADE_RANK,
    affected_niches,
    canonical_channel,
    canonical_role,
    interface_status,
    lookup_model_rating,
    normalize_interface_key,
    read_local_config,
)
from .state import (
    active_cooldowns,
    cooldown_entry,
    cooling,
    parse_retry_after_seconds,
    read_machine_profile,
    read_state,
    record_outcome,
    set_cooldown,
)

_UNSET = object()

BULK_NICHE_TAGS = frozenset({"fast", "reading", "batch"})
HIGH_INTENSITY_TAGS = frozenset({"deep", "architecture", "reasoning", "review", "redteam"})
SPECIALTY_TAGS = frozenset({"cn", "redteam", "search", "social", "web-deep"})

TASK_KEYWORDS = (
    ("bulk", ("批量", "初筛", "降噪", "分类", "打标", "定时", "抽取", "batch", "bulk", "triage", "classify")),
    ("architecture", ("架构", "设计", "选型", "规划", "机制", "0->1", "0→1", "schema", "architecture", "design", "rfc")),
    ("review", ("审查", "评审", "复核", "红队", "压测", "审计", "review", "redteam", "audit", "critique")),
    ("research", ("调研", "检索", "竞品", "情报", "查证", "市场", "舆情", "联网", "全网", "财报", "研报", "原文链接", "research", "search", "benchmark")),
    ("writing", ("策划案", "文档", "手册", "汇报", "报告", "写作", "精修", "spec", "doc", "write", "report", "manual")),
    ("coding", ("代码", "实现", "开发", "修复", "重构", "脚本", "单测", "测试", "bug", "code", "implement", "fix", "refactor", "build", "test")),
)

PROVIDER_DEFAULT_STRENGTHS = {
    "antigravity": ["reasoning", "planning", "writing", "search", "web-deep"],
    "codex": ["coding", "deep", "review"],
    "claude": ["reasoning", "architecture", "coding", "review", "writing", "search", "web-deep"],
    "grok": ["search", "social", "web-deep", "redteam", "review"],
    "cursor": ["coding"],
    "kimi": ["search", "cn", "web-deep", "coding"],
    "deepseek": ["reasoning", "coding", "cn"],
    "qwen": ["coding", "cn", "fast"],
    "gemini": ["reasoning", "planning", "fast", "search", "web-deep"],
    "opencode": ["coding", "reasoning", "web-deep"],
    "dsh": ["coding", "reasoning", "cn"],
}

_DEFAULT_CHANNEL_CAPABILITIES = {
    "antigravity": {"nativeBrains": ["gemini"], "proxyShell": True, "webTool": "native_deep"},
    "gemini": {"nativeBrains": ["gemini"], "proxyShell": False, "webTool": "native_deep"},
    "claude": {"nativeBrains": ["claude"], "proxyShell": False, "webTool": "native_deep"},
    "grok": {"nativeBrains": ["grok"], "proxyShell": False, "webTool": "native_deep"},
    "kimi": {"nativeBrains": ["kimi"], "proxyShell": False, "webTool": "native_deep"},
    "codex": {"nativeBrains": ["openai"], "proxyShell": False, "webTool": "limited"},
    "cursor": {"nativeBrains": [], "proxyShell": True, "webTool": "limited"},
    "opencode": {"nativeBrains": [], "proxyShell": True, "webTool": "limited"},
    "dsh": {"nativeBrains": ["deepseek"], "proxyShell": True, "webTool": "unknown"},
    "deepseek": {"nativeBrains": ["deepseek"], "proxyShell": False, "webTool": "unknown"},
    "qwen": {"nativeBrains": ["qwen"], "proxyShell": False, "webTool": "unknown"},
    "codebuddy": {"nativeBrains": [], "proxyShell": True, "webTool": "unknown"},
    "hermes": {"nativeBrains": [], "proxyShell": True, "webTool": "unknown"},
    "pi": {"nativeBrains": [], "proxyShell": True, "webTool": "unknown"},
}


def _channel_meta(registry, canon_ch):
    reg_caps = (registry or {}).get("channelCapabilities") or {}
    if canon_ch in reg_caps and isinstance(reg_caps[canon_ch], dict):
        return reg_caps[canon_ch]
    return _DEFAULT_CHANNEL_CAPABILITIES.get(canon_ch)


def _channel_default_strengths(registry, canon_ch):
    meta = _channel_meta(registry, canon_ch)
    if meta and isinstance(meta.get("strengths"), list):
        return list(meta["strengths"])
    return list(PROVIDER_DEFAULT_STRENGTHS.get(canon_ch, []))


def _resolve_web_tool(registry, canon_ch, *, brain_family=None, transport="t3", placeholder=False):
    if placeholder or transport == "local":
        return "disabled"
    meta = _channel_meta(registry, canon_ch)
    if meta:
        wt = str(meta.get("webTool") or "unknown")
        # Grok models exposed via Cursor / Grok Build retain native Grok search tooling.
        if canon_ch == "cursor" and brain_family == "grok" and wt == "limited":
            return "native_search"
        return wt
    return "unknown"


def web_tool_disclosure(role_spec, channel_label, web_tool):
    """Return (web_tool_limited, disclosure_text) for web-requiring niches."""
    if not role_spec or not role_spec.get("requiresWebTool"):
        return False, None
    wt = str(web_tool or "unknown")
    if wt == "native_deep":
        return False, None
    if wt == "native_search":
        return False, (
            f"当前通道 {channel_label} 具备原生实时联网检索（webTool=native_search），"
            "偏实时快讯与社媒检索而非全网长页深读，关键财报与深页原链请按需复核。"
        )
    return True, (
        f"当前通道 {channel_label} 的联网/深读工具状态为 {wt}（非原生全网深读工具链），"
        "关键财报、长网页与一手原链建议人工复核或优先切至具备原生搜索与深读能力的通道。"
    )

PROVIDER_DEFAULT_BRAIN = {
    "codex": "openai",
    "antigravity": "gemini",
    "claude": "claude",
    "grok": "grok",
    "kimi": "kimi",
    "deepseek": "deepseek",
    "qwen": "qwen",
    "gemini": "gemini",
}

DEFAULT_CAPABILITY_GATES = {
    "high": {"minGrade": "A", "minIntelligence": 85, "minTrait": 80, "allowLocal": False, "allowPlaceholder": False},
    "medium": {"minGrade": "B", "minIntelligence": 74, "minTrait": 65, "allowLocal": False, "allowPlaceholder": False},
    "low": {"minGrade": "C", "minIntelligence": 0, "minTrait": 0, "allowLocal": True, "allowPlaceholder": True},
}

GRADE_FLOOR_INTELLIGENCE = {"S": 92.0, "A": 86.0, "B": 76.0, "C": 66.0}
GRADE_CEIL_INTELLIGENCE = {"S": 100.0, "A": 89.0, "B": 83.0, "C": 72.0}
GRADE_DEFAULT_MAX_COMPLEXITY = {"S": "high", "A": "high", "B": "medium", "C": "low"}


def _clamp_score(value):
    return max(0.0, min(100.0, round(float(value), 1)))


def detect_host_from_env(env=None):
    """Auto-detect mature desktop/CLI host coordinator from standard runtime env vars."""
    src = os.environ if env is None else env
    if src.get("ANTIGRAVITY_AGENT") or src.get("ANTIGRAVITY_CONVERSATION_ID"):
        return "antigravity"
    if src.get("CODEX_THREAD_ID") or src.get("CODEX_CI") or src.get("CODEX_SANDBOX"):
        return "codex"
    if src.get("CLAUDECODE") or src.get("CLAUDE_CODE_ENTRYPOINT"):
        return "claude"
    if src.get("OPENCODE") or src.get("OPENCODE_SESSION_ID") or src.get("OPENCODE_CLIENT"):
        return "opencode"
    return None


def infer_task_type(task="", task_type=None):
    valid = {"general", "architecture", "coding", "research", "writing", "review", "bulk"}
    if task_type:
        low = str(task_type).strip().casefold()
        if low not in valid:
            raise ValueError(f"Unsupported task type {task_type!r}; expected one of {sorted(valid)}")
        return low
    if not task or not isinstance(task, str):
        return "general"
    low = task.casefold()
    for kind, words in TASK_KEYWORDS:
        if any(word in low for word in words):
            return kind
    return "general"


def infer_brain_family(model, provider=None, driver=None, cli_id=None, registry=None):
    if model:
        low = str(model).casefold()
        for rule in (registry or {}).get("modelProfiles", []):
            if re.search(rule["match"], low, re.I):
                if rule["brainFamily"] not in {"auto", "auto-infer"}:
                    return rule["brainFamily"]
                break
        for token, family in (
            ("claude", "claude"), ("opus", "claude"), ("sonnet", "claude"), ("haiku", "claude"),
            ("gemini", "gemini"),
            ("gpt-", "openai"), ("o1-", "openai"), ("o3-", "openai"), ("o4-", "openai"), ("codex", "openai"),
            ("grok", "grok"),
            ("kimi", "kimi"), ("k3", "kimi"), ("k2", "kimi"),
            ("deepseek", "deepseek"),
            ("qwen", "qwen"),
        ):
            if token in low:
                return family
    order = (provider, cli_id) if driver == "acpRegistry" else (driver, provider, cli_id)
    for candidate in order:
        if candidate and candidate != "acpRegistry":
            canon = canonical_channel(candidate, registry)
            return PROVIDER_DEFAULT_BRAIN.get(canon, canon)
    return "unknown"


def _metric_matches(registry, metrics, *, provider=None, driver=None, cli_id=None, model=None):
    if not metrics or not model:
        return []
    targets = set()
    for ch in (cli_id, provider, driver):
        if not ch or ch == "acpRegistry":
            continue
        targets.add(f"{ch}/{model}".casefold())
        try:
            targets.add(normalize_interface_key(f"{ch}/{model}", registry))
        except ValueError:
            pass
    matched = []
    for raw_key, value in metrics.items():
        low_key = str(raw_key).casefold()
        norm_key = low_key
        if "/" in raw_key:
            try:
                norm_key = normalize_interface_key(raw_key, registry)
            except ValueError:
                pass
        if low_key in targets or norm_key in targets:
            matched.append(value)
    return matched


def _runtime_calibration(registry, metrics, *, provider=None, driver=None, cli_id=None, model=None):
    policy = registry["policies"].get("adaptiveLearning", {})
    demoted = False
    verified = False
    for m in _metric_matches(registry, metrics, provider=provider, driver=driver, cli_id=cli_id, model=model):
        if not isinstance(m, dict):
            continue
        calls = m.get("calls", 0)
        failures = m.get("failures", 0)
        if policy.get("enabled"):
            streak = m.get("consecutiveFailures", 0) >= policy["consecutiveFailuresDemotion"]
            failure_rate = failures / calls if calls else 0
            if streak or (calls >= policy["minCallsForDemotion"] and failure_rate >= policy["failureRateDemotionThreshold"]):
                demoted = True
        if calls >= 3 and failures / calls <= 0.1:
            verified = True
    if demoted:
        return "degraded", -12, True
    if verified:
        return "verified", 0, False
    return "baseline", 0, False


def _extract_tendencies_from_entry(entry):
    out = {}
    prec = {}
    legacy = entry.get("scores")
    if isinstance(legacy, dict) and legacy:
        for k, v in legacy.items():
            if type(v) not in (int, float) or not 0 <= v <= 100:
                continue
            lk = str(k).strip().casefold()
            if lk == "speed":
                continue
            mapped = "reasoning" if lk == "architecture" else ("search" if lk == "research" else lk)
            if mapped in VALID_TENDENCIES:
                rank = 2 if lk == mapped else 1
                if rank >= prec.get(mapped, 0):
                    out[mapped] = float(v)
                    prec[mapped] = rank
    raw = entry.get("tendencies")
    if isinstance(raw, dict) and raw:
        for k, v in raw.items():
            if type(v) not in (int, float) or not 0 <= v <= 100:
                continue
            lk = str(k).strip().casefold()
            if lk in VALID_TENDENCIES:
                out[lk] = float(v)
                prec[lk] = 3
    return out or None


def _apply_local_rating(base, rating_key, rating_entry):
    if not rating_entry:
        return base
    result = dict(base)
    old_int = float(base["intelligence"])
    tendencies = dict(base["tendencies"])
    explicit_int = rating_entry.get("intelligence")
    explicit_tend = _extract_tendencies_from_entry(rating_entry)
    explicit_grade = rating_entry.get("grade")
    explicit_max = rating_entry.get("maxComplexity")

    intelligence = old_int
    if explicit_int is not None:
        intelligence = _clamp_score(explicit_int)
        delta = intelligence - old_int
        for dim in VALID_TENDENCIES:
            tendencies[dim] = _clamp_score(tendencies[dim] + delta)
    elif explicit_grade is not None:
        floor = GRADE_FLOOR_INTELLIGENCE[explicit_grade]
        ceil = GRADE_CEIL_INTELLIGENCE[explicit_grade]
        if GRADE_RANK[explicit_grade] > GRADE_RANK.get(base["grade"], 0):
            intelligence = max(intelligence, floor)
            for dim in VALID_TENDENCIES:
                tendencies[dim] = max(tendencies[dim], floor)
        elif GRADE_RANK[explicit_grade] < GRADE_RANK.get(base["grade"], 0):
            intelligence = min(intelligence, ceil)
            for dim in VALID_TENDENCIES:
                tendencies[dim] = min(tendencies[dim], ceil)

    if explicit_tend:
        for dim, val in explicit_tend.items():
            tendencies[dim] = _clamp_score(val)

    if explicit_grade:
        grade = explicit_grade
    elif explicit_int is not None:
        grade = derive_grade(intelligence)
    else:
        grade = base["grade"]

    if explicit_max:
        max_complexity = explicit_max
    elif explicit_grade:
        max_complexity = GRADE_DEFAULT_MAX_COMPLEXITY[explicit_grade]
    elif explicit_int is not None:
        max_complexity = derive_max_complexity(intelligence, grade)
    else:
        max_complexity = base["maxComplexity"]

    measured = set(base.get("measuredTraits") or [])
    if explicit_tend:
        measured.update(explicit_tend.keys())
    inclination = derive_inclination(tendencies, measured_traits=measured)
    strengths = list(base.get("strengths", []))
    for dim, tags_to_add in (
        ("reasoning", ("reasoning", "architecture", "review")),
        ("coding", ("coding", "deep")),
        ("writing", ("writing", "planning")),
    ):
        if tendencies.get(dim, 0) >= 85:
            for t in tags_to_add:
                if t not in strengths:
                    strengths.append(t)

    result.update(
        intelligence=_clamp_score(intelligence),
        tendencies={k: _clamp_score(v) for k, v in tendencies.items()},
        inclination=inclination,
        measuredTraits=sorted(measured),
        quality=round(intelligence),
        grade=grade,
        maxComplexity=max_complexity,
        strengths=strengths,
        unassessed=False,
        ratingSource=f"local_rating:{rating_key}",
        ratingReason=rating_entry.get("reason", ""),
    )
    return result


def profile_model(
    registry,
    *,
    model,
    provider,
    driver=None,
    cli_id=None,
    transport="t3",
    favorite=False,
    has_x_tools=False,
    available_options=None,
    params_b=None,
    local_tier=None,
    local_config=None,
    metrics=None,
    benchmark_cache=_UNSET,
):
    bcache = read_benchmark_cache() if benchmark_cache is _UNSET else benchmark_cache
    if transport == "local":
        tier = "local-" + (local_tier or "unknown")
        strengths = ["local", "zero-token", "batch", "reading"]
        low = str(model or "").casefold()
        if any(k in low for k in ("coder", "code", "qwen", "deepseek")):
            strengths.append("coding")
        if any(k in low for k in ("qwen", "deepseek", "glm", "yi", "kimi")):
            strengths.append("cn")
        bm_slug, bm_rec = lookup_benchmark(model, cache=bcache, channel="local")
        if bm_rec is not None and not bm_rec.get("agentOnly"):
            intelligence = float(bm_rec["intelligence"])
            tendencies = {k: _clamp_score(bm_rec["tendencies"].get(k, intelligence)) for k in VALID_TENDENCIES}
            local_measured = list(bm_rec.get("measuredTraits") or [])
            inclination = list(bm_rec.get("inclination") or derive_inclination(tendencies, measured_traits=local_measured))
            grade = derive_grade(intelligence)
            rating_source = "benchmark_local:" + "+".join(bm_rec.get("sources") or [])
            bm_sources = list(bm_rec.get("sources") or [])
            bm_date = bm_rec.get("latestDate", "")
        else:
            local_measured = []
            if local_tier == "large":
                intelligence = 72.0
                tendencies = {"reasoning": 72.0, "coding": 74.0, "writing": 70.0, "search": 64.0}
            elif local_tier == "medium":
                intelligence = 62.0
                tendencies = {"reasoning": 60.0, "coding": 64.0, "writing": 60.0, "search": 54.0}
            else:
                intelligence = 50.0
                tendencies = {"reasoning": 48.0, "coding": 52.0, "writing": 50.0, "search": 44.0}
            rating_source = "local_tier_baseline"
            bm_sources = []
            bm_date = ""
            if bm_rec is not None and bm_rec.get("agentOnly"):
                tendencies["coding"] = _clamp_score(0.45 * tendencies["coding"] + 0.55 * float(bm_rec["coding"]))
                local_measured.append("coding")
                rating_source += f"+tbench[{bm_rec.get('agentChannel', 'local')}]"
                bm_sources = ["terminal-bench"]
                bm_date = bm_rec.get("latestDate", "")
            inclination = derive_inclination(tendencies, measured_traits=local_measured)
            grade = "C"
        base = {
            "brainFamily": "local",
            "tier": tier,
            "grade": grade,
            "maxComplexity": "low",
            "intelligence": _clamp_score(intelligence),
            "quality": round(intelligence),
            "tendencies": tendencies,
            "inclination": inclination,
            "measuredTraits": sorted(set(local_measured)),
            "strengths": strengths,
            "webTool": "disabled",
            "paramsB": params_b,
            "placeholder": False,
            "unassessed": False,
            "ratingSource": rating_source,
            "benchmarkSlug": bm_slug,
            "benchmarkSources": bm_sources,
            "benchmarkDate": bm_date,
        }
    else:
        low = str(model or "").casefold()
        raw_ch = (
            (cli_id if cli_id and cli_id not in ("acp", "acpRegistry") else provider)
            if driver in ("acpRegistry", "acp")
            else (driver or provider or cli_id)
        )
        canon_ch = canonical_channel(raw_ch, registry)
        matched_rule = None
        for rule in registry.get("modelProfiles", []):
            if re.search(rule["match"], low, re.I):
                matched_rule = rule
                break

        is_auto = bool(matched_rule and matched_rule["brainFamily"] == "auto")
        is_weak_rule = bool(
            matched_rule
            and matched_rule.get("brainFamily") == "auto-infer"
            and matched_rule.get("grade") == "C"
            and matched_rule.get("maxComplexity") == "low"
        )
        designed_fast_tier = bool(
            matched_rule
            and not is_auto
            and (matched_rule.get("tier") == "fast" or "fast" in (matched_rule.get("strengths") or ()))
        )
        bm_aliases = registry.get("benchmarkAliases") or {}
        bm_slug, bm_rec = (
            (None, None)
            if (is_auto or is_weak_rule)
            else lookup_benchmark(model, cache=bcache, channel=canon_ch, aliases=bm_aliases)
        )
        agent_only_overlay = bm_rec if (bm_rec is not None and bm_rec.get("agentOnly")) else None

        if bm_rec is not None and not agent_only_overlay:
            if matched_rule and matched_rule["brainFamily"] not in {"auto", "auto-infer"}:
                family = matched_rule["brainFamily"]
            else:
                family = infer_brain_family(model, provider, driver, cli_id, registry)
            intelligence = _clamp_score(bm_rec["intelligence"])
            tendencies = {k: _clamp_score(bm_rec["tendencies"].get(k, intelligence)) for k in VALID_TENDENCIES}
            bm_measured = list(bm_rec["measuredTraits"]) if "measuredTraits" in bm_rec else None
            inclination = list(bm_rec.get("inclination") or derive_inclination(tendencies, measured_traits=bm_measured))
            grade = bm_rec.get("grade") or derive_grade(intelligence)
            max_complexity = bm_rec.get("maxComplexity") or derive_max_complexity(intelligence, grade)
            tier = "flagship" if grade == "S" else ("balanced" if grade in ("A", "B") else "fast")
            # Preserve structural channel capabilities (search/web-deep/cn/redteam) alongside benchmark traits.
            strengths = _channel_default_strengths(registry, canon_ch)
            if matched_rule and matched_rule.get("brainFamily") != "auto-infer":
                for tag in matched_rule.get("strengths", []):
                    if tag not in strengths:
                        strengths.append(tag)
            for trait in inclination:
                # Only promote pure cognitive traits from model inclination; shell web-search tooling
                # (`search` / `web-deep`) stays strictly owned by the runtime channel & explicit profile.
                if trait in ("reasoning", "coding", "writing") and trait not in strengths:
                    strengths.append(trait)
            if family in {"deepseek", "kimi", "qwen"} and "cn" not in strengths:
                strengths.append("cn")
            src_label = "benchmark:" + "+".join(bm_rec.get("sources") or ["external"])
            if bm_rec.get("agentMatched") and bm_rec.get("agentChannel"):
                src_label += f"[{bm_rec['agentChannel']}]"
            base = {
                "brainFamily": family,
                "tier": tier,
                "designedFastTier": designed_fast_tier,
                "grade": grade,
                "maxComplexity": max_complexity,
                "intelligence": intelligence,
                "quality": round(intelligence),
                "tendencies": tendencies,
                "inclination": inclination,
                "strengths": strengths,
                "webTool": _resolve_web_tool(registry, canon_ch, brain_family=family, transport=transport, placeholder=False),
                "placeholder": False,
                "unassessed": False,
                "ratingSource": src_label,
                "agentMatched": bool(bm_rec.get("agentMatched")),
                "benchmarkSlug": bm_slug,
                "benchmarkSources": list(bm_rec.get("sources") or []),
                "benchmarkDate": bm_rec.get("latestDate", ""),
            }
            if bm_measured is not None:
                base["measuredTraits"] = bm_measured
        elif matched_rule is not None:
            if is_auto:
                family = "auto"
            elif matched_rule["brainFamily"] == "auto-infer":
                family = infer_brain_family(model, provider, driver, cli_id, registry)
            else:
                family = matched_rule["brainFamily"]
            intelligence = _clamp_score(matched_rule.get("intelligence", matched_rule.get("quality", 75)))
            raw_tend = matched_rule.get("tendencies")
            if isinstance(raw_tend, dict) and raw_tend:
                tendencies = {dim: _clamp_score(raw_tend.get(dim, intelligence)) for dim in VALID_TENDENCIES}
            else:
                tendencies = {dim: intelligence for dim in VALID_TENDENCIES}
            grade = matched_rule.get("grade") or derive_grade(intelligence)
            max_complexity = matched_rule.get("maxComplexity") or derive_max_complexity(intelligence, grade)
            inclination = list(matched_rule.get("inclination") or derive_inclination(tendencies))
            snapshot_strengths = []
            if not is_auto and not is_weak_rule:
                snapshot_strengths.extend(_channel_default_strengths(registry, canon_ch))
            snapshot_strengths.extend(matched_rule.get("strengths", []))
            if not is_auto and family in {"deepseek", "kimi", "qwen"}:
                snapshot_strengths.append("cn")
            base = {
                "brainFamily": family,
                "tier": matched_rule.get("tier", "balanced"),
                "designedFastTier": designed_fast_tier,
                "grade": grade,
                "maxComplexity": max_complexity,
                "intelligence": intelligence,
                "quality": round(intelligence),
                "tendencies": tendencies,
                "inclination": inclination,
                "measuredTraits": ["reasoning", "coding", "writing"],
                "strengths": list(dict.fromkeys(snapshot_strengths)),
                "webTool": _resolve_web_tool(registry, canon_ch, brain_family=family, transport=transport, placeholder=is_auto),
                "placeholder": is_auto,
                "unassessed": False,
                "ratingSource": "bundled_snapshot",
                "benchmarkSlug": None,
                "benchmarkSources": list(registry.get("benchmarkBaselineSources") or []),
                "benchmarkDate": registry.get("capabilityBaselineDate", ""),
            }
        else:
            # Conservative fallback for unknown/unassessed models: qualifies for medium niches (74/B),
            # never auto-promoted into high-complexity roles without external benchmark or local calibration.
            intelligence = 74.0
            tendencies = {"reasoning": 74.0, "coding": 74.0, "writing": 72.0, "search": 72.0}
            inferred_family = infer_brain_family(model, provider, driver, cli_id, registry)
            base = {
                "brainFamily": inferred_family,
                "tier": "balanced",
                "designedFastTier": False,
                "grade": "B",
                "maxComplexity": "medium",
                "intelligence": intelligence,
                "quality": round(intelligence),
                "tendencies": tendencies,
                "inclination": ["balanced"],
                "measuredTraits": [],
                "strengths": _channel_default_strengths(registry, canon_ch),
                "webTool": _resolve_web_tool(registry, canon_ch, brain_family=inferred_family, transport=transport, placeholder=False),
                "placeholder": False,
                "unassessed": True,
                "ratingSource": "unassessed_conservative",
                "benchmarkSlug": None,
                "benchmarkSources": [],
                "benchmarkDate": "",
            }
        if agent_only_overlay is not None and not base.get("placeholder"):
            # Terminal-Bench-only record: apply coding execution overlay ONLY without altering pure-model
            # intelligence, grade, maxComplexity, reasoning, or writing.
            tend = dict(base["tendencies"])
            tend["coding"] = _clamp_score(0.45 * tend["coding"] + 0.55 * float(agent_only_overlay["coding"]))
            base["tendencies"] = tend
            base["inclination"] = derive_inclination(tend, measured_traits=base.get("measuredTraits"))
            base["agentMatched"] = True
            base["benchmarkSlug"] = bm_slug
            base["ratingSource"] = f"{base['ratingSource']}+tbench[{agent_only_overlay.get('agentChannel', canon_ch)}]"
            if "terminal-bench" not in base["benchmarkSources"]:
                base["benchmarkSources"] = [*base["benchmarkSources"], "terminal-bench"]
            if agent_only_overlay.get("latestDate"):
                base["benchmarkDate"] = agent_only_overlay["latestDate"]

    if local_config:
        r_key, r_entry = lookup_model_rating(
            local_config, provider=provider, driver=driver, cli_id=cli_id, model=model, registry=registry
        )
        if r_entry:
            base = _apply_local_rating(base, r_key, r_entry)

    health, penalty, demoted = _runtime_calibration(
        registry,
        metrics or {},
        provider=provider,
        driver=driver,
        cli_id=cli_id,
        model=model,
    )
    effective_tendencies = {
        dim: _clamp_score(val + penalty)
        for dim, val in base["tendencies"].items()
    }
    effective_intelligence = _clamp_score(base["intelligence"] + penalty)
    base.update(
        runtimeHealth=health,
        runtimePenalty=penalty,
        adaptiveDemoted=demoted,
        effectiveIntelligence=effective_intelligence,
        effectiveTendencies=effective_tendencies,
    )
    return base


def _gate_for_complexity(registry, complexity):
    gates = registry.get("capabilityGates") or DEFAULT_CAPABILITY_GATES
    return gates.get(complexity, DEFAULT_CAPABILITY_GATES.get(complexity, DEFAULT_CAPABILITY_GATES["low"]))


def passes_niche_gate(registry, role, agent, *, local_config=None):
    """Determine whether an agent passes physical tool gates and converged intelligence + primaryTrait floor."""
    spec = registry["roles"][canonical_role(role)]
    # Physical web-tool hard gate always applies even when complexity gates are disabled.
    if spec.get("requiresWebTool") and agent.get("webTool") == "disabled":
        return False, f"{agent.get('model')} 当前通道已禁用联网检索工具（webTool=disabled），不得承担 {role}"
    if local_config and local_config.get("preferences", {}).get("enforceComplexityGates") is False:
        return True, None
    complexity = spec.get("complexity", "low")
    gate = _gate_for_complexity(registry, complexity)

    if agent.get("placeholder") and not gate.get("allowPlaceholder", False):
        return False, f"占位默认模型 {agent.get('model')} 不得介入 {complexity} 复杂度生态位 {role}"
    if agent.get("transport") == "local" and not gate.get("allowLocal", False):
        return False, f"本地零 Token 模型 {agent.get('model')} 仅限低复杂度苦力位，不得介入 {complexity} 复杂度生态位 {role}"

    max_c = agent.get("maxComplexity", "low")
    if COMPLEXITY_RANK.get(max_c, 0) < COMPLEXITY_RANK.get(complexity, 0):
        return False, (
            f"{agent.get('model')} 当前最高允许复杂度为 {max_c}（{agent.get('grade')} 级），"
            f"低于 {role} 所需的 {complexity} 复杂度门槛"
        )

    min_grade = gate.get("minGrade", "C")
    if GRADE_RANK.get(agent.get("grade", "C"), 0) < GRADE_RANK.get(min_grade, 0):
        return False, f"{agent.get('model')} 当前评级 {agent.get('grade')} 低于 {role} 最低要求 {min_grade}"

    # Intrinsic + benchmark/calibrated intelligence determines complexity eligibility;
    # transient runtime penalties demote ranking without permanently barring recovery.
    intelligence = agent.get("intelligence", agent.get("effectiveIntelligence", 0))
    min_int = gate.get("minIntelligence", 0)
    if intelligence < min_int:
        return False, f"{agent.get('model')} 当前智力分 {intelligence} 低于 {role} 门槛 {min_int}"

    trait = spec.get("primaryTrait")
    min_trait = gate.get("minTrait", 0)
    if trait and min_trait > 0:
        tendencies = agent.get("tendencies") or agent.get("effectiveTendencies") or {}
        t_score = tendencies.get(trait, intelligence)
        if t_score < min_trait:
            return False, (
                f"{agent.get('model')} 的 {trait} 倾向分仅 {t_score}（{agent.get('grade')} 级），"
                f"低于 {role}（{complexity} 复杂度）门槛 {min_trait}"
            )
    return True, None


def check_model_niche_gate(registry, role, *, model, provider, cli_id=None, local_config=None, benchmark_cache=_UNSET):
    """Validate whether a candidate model meets a niche's capability floor (used by config niche set)."""
    canonical = canonical_role(role)
    prof = profile_model(
        registry,
        model=model,
        provider=provider,
        driver=provider,
        cli_id=cli_id or provider,
        transport="local" if canonical_channel(provider, registry) == "local" else "t3",
        local_config=local_config,
        benchmark_cache=benchmark_cache,
    )
    unit = {**prof, "model": model, "provider": provider, "transport": "local" if canonical_channel(provider, registry) == "local" else "t3"}
    ok, reason = passes_niche_gate(registry, canonical, unit, local_config=local_config)
    if not ok:
        return False, f"{reason}（若确需强制绑定请加 --force，或先用 aox bench refresh / aox config rate 校准）"
    return True, None


def _is_online(row):
    return (
        row.get("online") is not False
        and row.get("available") is not False
        and row.get("status") not in ("offline", "unavailable", "disabled")
    )


def _is_cooling_any(state, cli_id, provider_instance, model, *, registry=None, driver=None, brain_family=None, isolated_instance=False):
    cand = {
        "cliId": cli_id or provider_instance or "",
        "providerInstanceId": provider_instance or cli_id or "",
        "provider": provider_instance or cli_id or "",
        "driverKind": driver or "",
        "model": model,
    }
    if isolated_instance:
        cand["isolatedInstance"] = True
    if brain_family:
        cand["brainFamily"] = brain_family
    entry = cooldown_entry(cand, state, registry=registry)
    if entry is not None:
        return True, entry.get("reason", "cooldown")
    return False, None


def _normalized_model_core(channel, model, registry):
    low = str(model or "").strip().casefold()
    if "/" not in low:
        return low
    prefix, rest = low.split("/", 1)
    if rest and canonical_channel(prefix, registry) == canonical_channel(channel, registry):
        return rest
    return low


def same_model(channel_a, model_a, channel_b, model_b, registry):
    if str(model_a).casefold() == str(model_b).casefold():
        return True
    return _normalized_model_core(channel_a, model_a, registry) == _normalized_model_core(channel_b, model_b, registry)


def _candidate_matches_agent(candidate, agent, registry):
    if not agent or agent.get("transport") == "local":
        return False
    agent_driver = agent.get("driverKind")
    agent_inst = agent.get("providerInstanceId")
    agent_cli = agent.get("cliId")
    agent_model = agent.get("model")
    if not agent_driver or not agent_inst or not agent_model or agent_model == "*":
        return False
    if not same_model(candidate["provider"], candidate["model"], agent_inst, agent_model, registry):
        return False
    cand_ch = canonical_channel(candidate["provider"], registry)
    cand_cli = canonical_channel(candidate["cliId"], registry)
    if agent_driver == "acpRegistry":
        return (
            canonical_channel(agent_inst, registry) in {cand_ch, cand_cli}
            or canonical_channel(agent_cli, registry) in {cand_ch, cand_cli}
        )
    allowed_drivers = {candidate["provider"], *candidate.get("driverHints", [])}
    if agent_driver in allowed_drivers:
        return True
    return canonical_channel(agent_driver, registry) in {cand_ch, cand_cli}


def _infer_cli_for_provider(registry, driver, instance):
    aliases = {}
    for row in registry["cliCatalog"]:
        if row["kind"] != "acp":
            aliases[row.get("driverKind", row["kind"])] = row["id"]
            aliases[canonical_channel(row.get("driverKind", row["kind"]), registry)] = row["id"]
            aliases[canonical_channel(row["id"], registry)] = row["id"]
    if driver in ("acpRegistry", "acp"):
        return aliases.get(canonical_channel(instance, registry), instance)
    return aliases.get(driver, aliases.get(canonical_channel(driver, registry), driver))


def _resolve_bare_host_brain(ch, registry, units):
    canon = canonical_channel(ch, registry)
    matching = [
        u for u in units
        if not u.get("placeholder") and (
            canonical_channel(u.get("providerInstanceId"), registry) == canon
            or canonical_channel(u.get("driverKind"), registry) == canon
            or canonical_channel(u.get("cliId"), registry) == canon
        )
    ]
    fav = next((u for u in matching if u.get("favorite")), None)
    if fav:
        return fav["brainFamily"]
    families = {u["brainFamily"] for u in matching if u.get("brainFamily")}
    if len(families) == 1:
        return next(iter(families))
    return PROVIDER_DEFAULT_BRAIN.get(canon, canon)


def _parse_host_spec(host, registry, units=()):
    if not host:
        return None
    raw = str(host).strip()
    if "/" in raw:
        ch, model = raw.split("/", 1)
        return {
            "providerInstanceId": ch,
            "driverKind": ch,
            "model": model,
            "brainFamily": infer_brain_family(model, ch, ch, ch, registry),
            "source": "explicit_host",
        }
    return {
        "providerInstanceId": raw,
        "driverKind": raw,
        "model": None,
        "brainFamily": _resolve_bare_host_brain(raw, registry, units),
        "source": "explicit_host",
    }


def _check_all_policy_views(registry, *, driver, instance, inferred_cli, cli, model):
    from .registry import check_policy

    checks = [
        (driver, inferred_cli),
        (driver, cli),
        (driver, instance),
    ]
    if driver == "acpRegistry":
        checks.extend([
            (instance, cli),
            (instance, instance),
            (instance, inferred_cli),
        ])
    seen = set()
    for drv, cid in checks:
        if not drv or not cid or (drv, cid) in seen:
            continue
        seen.add((drv, cid))
        check_policy(registry, drv, cid, model)


def collect_fleet(
    registry,
    *,
    caps=None,
    discovered_clis=None,
    local_models=None,
    state=None,
    local_config=None,
    host=None,
    benchmark_cache=_UNSET,
):
    """Inventory all connected active and excluded agents from T3 caps, CLIs, and local endpoints."""
    from .registry import PolicyError, _caps_object, check_policy, discover_clis
    from .transport_local import discover_local_models

    state = read_state() if state is None else state
    metrics = state["metrics"] if "metrics" in state else read_machine_profile()["metrics"]
    local_cfg = read_local_config() if local_config is None else local_config
    bcache = read_benchmark_cache() if benchmark_cache is _UNSET else benchmark_cache

    active = []
    excluded = []
    unconfirmed = []
    seen_keys = set()
    all_units = []
    snapshot = None
    discovered_cli_keys = set()

    if caps is not None:
        snapshot = _caps_object(caps)
        driver_instance_counts = {}
        for p in snapshot["providers"]:
            p_drv = p.get("driverKind")
            if p_drv and p_drv.casefold() not in {"acp", "acpregistry"} and p.get("canRunChildTask", True) and _is_online(p):
                driver_instance_counts[p_drv.casefold()] = driver_instance_counts.get(p_drv.casefold(), 0) + 1
        for p in snapshot["providers"]:
            driver = p.get("driverKind")
            instance = p.get("providerInstanceId", driver)
            if not driver:
                continue
            inferred_cli = _infer_cli_for_provider(registry, driver, instance)
            cli = p.get("cliId", inferred_cli)
            if not p.get("canRunChildTask", True) or not _is_online(p):
                excluded.append({
                    "providerInstanceId": instance,
                    "driverKind": driver,
                    "cliId": cli,
                    "model": "*",
                    "transport": "t3",
                    "excludedReason": "provider_disabled" if not p.get("canRunChildTask", True) else "offline",
                    "constraints": p.get("constraints", []),
                })
                continue
            for info in p.get("models", []):
                info = {"id": info} if isinstance(info, str) else info
                model = info.get("id")
                if not model:
                    continue
                if not _is_online(info) or not info.get("canRunChildTask", True):
                    excluded.append({
                        "providerInstanceId": instance,
                        "driverKind": driver,
                        "cliId": cli,
                        "model": model,
                        "transport": "t3",
                        "excludedReason": "model_unavailable",
                    })
                    continue

                prof = profile_model(
                    registry,
                    model=model,
                    provider=instance,
                    driver=driver,
                    cli_id=cli,
                    transport="t3",
                    favorite=bool(info.get("favorite")),
                    available_options=info.get("options"),
                    local_config=local_cfg,
                    metrics=metrics,
                    benchmark_cache=bcache,
                )
                unit = {
                    "key": f"{instance}/{model}",
                    "providerInstanceId": instance,
                    "driverKind": driver,
                    "cliId": cli,
                    "model": model,
                    "transport": "t3",
                    "favorite": bool(info.get("favorite")),
                    "hasXTools": canonical_channel(driver, registry) == "grok" and driver != "cursor",
                    "availableOptions": info.get("options"),
                    **prof,
                }
                all_units.append(unit)

                try:
                    _check_all_policy_views(
                        registry, driver=driver, instance=instance,
                        inferred_cli=inferred_cli, cli=cli, model=model,
                    )
                except PolicyError as exc:
                    excluded.append({**unit, "excludedReason": "policy_forbidden", "detail": str(exc)})
                    continue

                q_status, q_key, q_entry = interface_status(
                    local_cfg, provider=instance, driver=driver, cli_id=cli, model=model, registry=registry
                )
                if q_status in BLOCKING_STATUSES:
                    excluded.append({
                        **unit,
                        "quotaStatus": q_status,
                        "quotaRule": q_key,
                        "excludedReason": q_status,
                        "detail": (q_entry or {}).get("reason", ""),
                    })
                    continue

                is_cool, cool_reason = _is_cooling_any(
                    state, cli, instance, model,
                    registry=registry, driver=driver, brain_family=unit.get("brainFamily"),
                    isolated_instance=(driver_instance_counts.get(driver.casefold(), 0) > 1),
                )
                if is_cool:
                    excluded.append({
                        **unit,
                        "quotaStatus": q_status,
                        "excludedReason": f"cooling:{cool_reason}",
                    })
                    continue

                dedup = (instance, driver, model)
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                active.append({
                    **unit,
                    "quotaStatus": q_status,
                    "quotaRule": q_key,
                })
    else:
        clis = discover_clis(registry) if discovered_clis is None else discovered_clis
        discovered_cli_keys = set(clis.keys())
        catalog = {row["id"]: row for row in registry["cliCatalog"]}
        known_by_cli = {}
        for role_spec in registry["roles"].values():
            for cand in role_spec.get("candidates", []):
                known_by_cli.setdefault(cand["cliId"], [])
                if not any(m["model"] == cand["model"] for m in known_by_cli[cand["cliId"]]):
                    known_by_cli[cand["cliId"]].append(cand)
        for agent_cli, entries in (local_cfg.get("agents") or {}).items():
            if agent_cli not in catalog:
                continue
            known_by_cli.setdefault(agent_cli, [])
            for item in entries:
                m = item.get("model")
                if m and not any(x["model"].casefold() == m.casefold() for x in known_by_cli[agent_cli]):
                    known_by_cli[agent_cli].append({"provider": agent_cli, "cliId": agent_cli, "model": m, "options": {}})

        for cli_id, exec_path in clis.items():
            row = catalog.get(cli_id, {"id": cli_id, "kind": cli_id})
            driver = row.get("driverKind", row["kind"])
            if row["kind"] == "acp" and not known_by_cli.get(cli_id):
                q_status, q_key, q_entry = interface_status(
                    local_cfg, provider=cli_id, driver=driver, cli_id=cli_id, model="*", registry=registry
                )
                if q_status in BLOCKING_STATUSES:
                    excluded.append({
                        "providerInstanceId": cli_id,
                        "driverKind": driver,
                        "cliId": cli_id,
                        "model": "*",
                        "transport": "acp",
                        "quotaStatus": q_status,
                        "quotaRule": q_key,
                        "excludedReason": q_status,
                        "detail": (q_entry or {}).get("reason", ""),
                    })
                elif cli_id in registry["policies"]["forbiddenCliIds"] or driver in registry["policies"]["forbiddenDrivers"]:
                    excluded.append({
                        "providerInstanceId": cli_id,
                        "driverKind": driver,
                        "cliId": cli_id,
                        "model": "*",
                        "transport": "acp",
                        "excludedReason": "policy_forbidden",
                    })
                else:
                    unconfirmed.append({
                        "cliId": cli_id,
                        "name": row.get("name", cli_id),
                        "executable": exec_path,
                        "transport": "acp",
                        "reason": "acp_model_unconfirmed",
                    })
                continue

            cand_list = known_by_cli.get(cli_id, [])
            for cand in cand_list:
                model = cand["model"]
                provider = cand["provider"]
                prof = profile_model(
                    registry,
                    model=model,
                    provider=provider,
                    driver=driver,
                    cli_id=cli_id,
                    transport="cli",
                    local_config=local_cfg,
                    metrics=metrics,
                    benchmark_cache=bcache,
                )
                unit = {
                    "key": f"{cli_id}/{model}",
                    "providerInstanceId": provider,
                    "driverKind": driver,
                    "cliId": cli_id,
                    "model": model,
                    "transport": "acp" if row["kind"] == "acp" else "cli",
                    "executable": exec_path,
                    "favorite": False,
                    "hasXTools": bool(cand.get("hasXTools", False)),
                    "availableOptions": None,
                    **prof,
                }
                all_units.append(unit)
                try:
                    check_policy(registry, driver, cli_id, model)
                    check_policy(registry, provider, cli_id, model)
                except PolicyError as exc:
                    excluded.append({**unit, "excludedReason": "policy_forbidden", "detail": str(exc)})
                    continue

                q_status, q_key, q_entry = interface_status(
                    local_cfg, provider=provider, driver=driver, cli_id=cli_id, model=model, registry=registry
                )
                if q_status in BLOCKING_STATUSES:
                    excluded.append({
                        **unit,
                        "quotaStatus": q_status,
                        "quotaRule": q_key,
                        "excludedReason": q_status,
                        "detail": (q_entry or {}).get("reason", ""),
                    })
                    continue

                is_cool, cool_reason = _is_cooling_any(
                    state, cli_id, provider, model,
                    registry=registry, driver=driver, brain_family=unit.get("brainFamily"),
                )
                if is_cool:
                    excluded.append({
                        **unit,
                        "quotaStatus": q_status,
                        "excludedReason": f"cooling:{cool_reason}",
                    })
                    continue

                dedup = (cli_id, model)
                if dedup in seen_keys:
                    continue
                seen_keys.add(dedup)
                active.append({
                    **unit,
                    "quotaStatus": q_status,
                    "quotaRule": q_key,
                })

    raw_local = discover_local_models(registry) if local_models is None else list(local_models)
    active_local = []
    for entry in raw_local:
        model = entry.get("model")
        base_local = {
            **entry,
            "providerInstanceId": "local",
            "driverKind": "local",
            "cliId": "local",
            "transport": "local",
        }
        try:
            check_policy(registry, "local", "local", model)
        except PolicyError as exc:
            excluded.append({**base_local, "excludedReason": "policy_forbidden", "detail": str(exc)})
            continue
        q_status, q_key, q_entry = interface_status(
            local_cfg, provider="local", driver="local", cli_id="local", model=model, registry=registry
        )
        if q_status in BLOCKING_STATUSES:
            excluded.append({
                **base_local,
                "quotaStatus": q_status,
                "quotaRule": q_key,
                "excludedReason": q_status,
                "detail": (q_entry or {}).get("reason", ""),
            })
            continue
        prof = profile_model(
            registry, model=model, provider="local", driver="local", cli_id="local",
            transport="local", params_b=entry.get("paramsB"), local_tier=entry.get("tier"),
            local_config=local_cfg, metrics=metrics, benchmark_cache=bcache,
        )
        active_local.append({
            **prof,
            **entry,
            "profileTier": prof["tier"],
            "quotaStatus": q_status,
        })

    eff_host = None if (isinstance(host, str) and host.strip().casefold() == "auto") else host
    coordinator = _parse_host_spec(eff_host, registry, all_units)
    if coordinator is None and snapshot is not None:
        inh_inst = snapshot.get("inheritedProviderInstanceId")
        inh_model = snapshot.get("inheritedModel")
        if inh_inst or inh_model:
            matched = next(
                (u for u in all_units if u["providerInstanceId"] == inh_inst and (not inh_model or u["model"] == inh_model)),
                next((u for u in all_units if u["providerInstanceId"] == inh_inst), None),
            )
            driver = matched["driverKind"] if matched else inh_inst
            brain = (
                infer_brain_family(inh_model, inh_inst, driver, matched["cliId"] if matched else inh_inst, registry)
                if inh_model
                else (matched["brainFamily"] if matched else _resolve_bare_host_brain(inh_inst, registry, all_units))
            )
            coordinator = {
                "providerInstanceId": inh_inst,
                "driverKind": driver,
                "model": inh_model,
                "brainFamily": brain,
                "source": "t3_inherited",
            }
    if coordinator is None and snapshot is None:
        env_host = detect_host_from_env()
        if env_host:
            env_canon = canonical_channel(env_host, registry)
            present_channels = {canonical_channel(c, registry) for c in discovered_cli_keys} | {
                canonical_channel(u.get("cliId") or u.get("providerInstanceId"), registry) for u in all_units
            }
            if not present_channels or env_canon in present_channels:
                coordinator = _parse_host_spec(env_host, registry, all_units)
                if coordinator is not None:
                    coordinator["source"] = "env_host"

    return {
        "mode": "t3" if caps is not None else "cli",
        "coordinator": coordinator,
        "activeAgents": active,
        "excludedAgents": excluded,
        "unconfirmedChannels": unconfirmed,
        "localModels": active_local,
        "localConfig": local_cfg,
        "state": state,
        "metrics": metrics,
        "benchmarkCache": bcache,
        "benchmarkStatus": benchmark_cache_status(bcache),
    }


def _sanitize_options(raw_opts, available_options):
    if not isinstance(available_options, list):
        return dict(raw_opts)
    return {
        o["id"]: raw_opts[o["id"]]
        for o in available_options
        if o["id"] in raw_opts and raw_opts[o["id"]] in o.get("values", [])
    }


def _infer_smart_options(spec, agent, use_light):
    available = agent.get("availableOptions")
    if not isinstance(available, list) or not available:
        return {}
    tags = set(spec.get("capabilityTags", []))
    is_heavy = bool(tags & HIGH_INTENSITY_TAGS) and not use_light
    is_fast = bool(tags & BULK_NICHE_TAGS) or use_light
    result = {}
    for opt in available:
        oid = opt.get("id")
        vals = opt.get("values") or []
        if not oid or not vals:
            continue
        if oid in {"thought_level", "reasoningEffort", "reasoning_effort", "effort", "thinking"}:
            if is_heavy:
                prefs = ("xhigh", "high", "medium") if oid == "thought_level" and agent.get("tier") == "flagship" else ("high", "xhigh", "medium")
            elif is_fast:
                prefs = ("medium", "low", "high")
            else:
                prefs = ("high", "medium")
            chosen = next((v for v in prefs if v in vals), None)
            if chosen is not None:
                result[oid] = chosen
        elif oid == "mode" and "default" in vals:
            result[oid] = "default"
    return result


def _distinct_cloud_families(fleet):
    non_placeholder = [a for a in fleet["activeAgents"] if not a.get("placeholder")]
    if non_placeholder:
        return sorted({a["brainFamily"] for a in non_placeholder})
    return ["auto"] if fleet["activeAgents"] else []


def _is_high_complexity_capable(registry, agent, local_config=None):
    if agent.get("placeholder") or agent.get("transport") == "local":
        return False
    for role, spec in registry.get("roles", {}).items():
        if spec.get("complexity") == "high" and passes_niche_gate(registry, role, agent, local_config=local_config)[0]:
            return True
    return False


def _is_medium_complexity_capable(registry, agent, local_config=None):
    if agent.get("placeholder") or agent.get("transport") == "local":
        return False
    for role, spec in registry.get("roles", {}).items():
        if spec.get("complexity") == "medium" and passes_niche_gate(registry, role, agent, local_config=local_config)[0]:
            return True
    return False


def _high_capable_families(registry, fleet):
    return sorted({
        a["brainFamily"]
        for a in fleet["activeAgents"]
        if _is_high_complexity_capable(registry, a, fleet.get("localConfig"))
    })


def _agent_canonical_channel(agent, registry):
    driver = agent.get("driverKind")
    cli_id = agent.get("cliId")
    provider = agent.get("providerInstanceId") or agent.get("provider")
    raw_ch = (
        (cli_id if cli_id and cli_id not in ("acp", "acpRegistry") else provider)
        if driver in ("acpRegistry", "acp")
        else (driver or provider or cli_id)
    )
    return canonical_channel(raw_ch, registry)


def _is_third_party_proxy_channel(agent, registry):
    """True ONLY when a known registered proxy/aggregator shell hosts a non-native brain family.

    Unknown custom channels (e.g. `custom/*`, `acme/*`) and first-party channels are NEVER penalized.
    """
    if not agent or agent.get("placeholder") or agent.get("transport") == "local":
        return False
    ch = _agent_canonical_channel(agent, registry)
    meta = _channel_meta(registry, ch)
    if not meta or not meta.get("proxyShell"):
        return False
    family = agent.get("brainFamily")
    if not family or family == "unknown":
        return False
    return family not in set(meta.get("nativeBrains") or [])


def _niche_fit_score(registry, role, agent, cand_match=None, cand_index=None):
    spec = registry["roles"][role]
    complexity = spec.get("complexity", "low")
    tags = set(spec.get("capabilityTags", []))
    primary_trait = spec.get("primaryTrait")
    eff_tend = agent.get("effectiveTendencies") or agent.get("tendencies") or {}
    eff_int = agent.get("effectiveIntelligence", agent.get("intelligence", 70.0))

    agent_strengths = set(agent.get("strengths", []))
    specialty_hits = len((tags & SPECIALTY_TAGS) & agent_strengths)

    if complexity == "low":
        # Low-complexity chores protect frontier S-tier models when explicitly designed fast/light tiers exist.
        # Only models explicitly marked as fast-tier in modelProfiles (not derived from weak C grade or channel
        # default tags) earn the lightweight save bonus; third-party proxy shells are penalized vs native channels.
        grade = agent.get("grade", "B")
        is_fast_light = bool(agent.get("designedFastTier"))
        if grade == "C":
            tier_save_bonus = 120.0 if is_fast_light else 0.0
        elif grade == "B":
            tier_save_bonus = 85.0 if is_fast_light else 20.0
        else:
            tier_save_bonus = {"A": 40.0, "S": 0.0}.get(grade, 40.0)
        score = tier_save_bonus + eff_int * 2.0 + specialty_hits * 40.0
        if _is_third_party_proxy_channel(agent, registry):
            score -= 60.0
    else:
        trait_val = eff_tend.get(primary_trait, eff_int) if primary_trait else eff_int
        score = eff_int * 6.5 + trait_val * 3.5 + specialty_hits * 175.0
        # Prefer first-party native shells over third-party proxy shells for the same model family,
        # without penalizing custom/unknown providers.
        if _is_third_party_proxy_channel(agent, registry):
            score -= 12.0
        # Agile medium niches (e.g. builder-fast) prefer qualified A/B agile models over S flagships
        # so frontier S-tier quota stays focused on high-complexity work.
        if spec.get("preferFastTier") and complexity == "medium" and agent.get("grade") in ("A", "B"):
            score += 140.0
            if "fast" in agent_strengths:
                score += 45.0

    if agent.get("favorite"):
        score += 12.0
    if cand_match is not None and cand_index is not None:
        score += max(0, 24 - cand_index * 6)
    if agent.get("quotaStatus") == "limited" and (cand_index is None or cand_index > 0):
        score -= 25.0
    return round(score, 1)


def _score_agent_for_niche(registry, role, agent, coordinator, local_cfg, fleet=None, light=False):
    spec = registry["roles"][role]
    tags = set(spec.get("capabilityTags", []))
    prefer_hetero = bool(spec.get("preferHeterogeneous")) and local_cfg.get("preferences", {}).get("preferHeterogeneous", True)
    preserve_limited = local_cfg.get("preferences", {}).get("preserveLimitedForPrimary", True)

    cand_match = None
    cand_index = None
    for idx, cand in enumerate(spec.get("candidates", [])):
        if _candidate_matches_agent(cand, agent, registry):
            cand_match = cand
            cand_index = idx
            break

    gate_ok, gate_reason = passes_niche_gate(registry, role, agent, local_config=local_cfg)

    is_placeholder = bool(agent.get("placeholder"))
    if is_placeholder:
        is_same_brain = True
        is_same_instance = True
    elif coordinator is not None and coordinator.get("brainFamily"):
        is_same_brain = agent["brainFamily"] == coordinator["brainFamily"]
        is_same_instance = agent["providerInstanceId"] == coordinator.get("providerInstanceId")
    elif fleet is not None and len(_distinct_cloud_families(fleet)) <= 1:
        is_same_brain = True
        is_same_instance = True
    else:
        is_same_brain = bool(cand_match and cand_match.get("sameBrainFallback"))
        is_same_instance = False

    hetero_penalty = ((1, 1 if is_same_instance else 0) if is_same_brain else (0, 0)) if prefer_hetero else (0, 0)
    demoted_penalty = 1 if agent.get("adaptiveDemoted") else 0
    is_bulk = bool(tags & BULK_NICHE_TAGS)
    limited_bulk_penalty = 1 if (preserve_limited and is_bulk and agent.get("quotaStatus") == "limited") else 0

    fit = _niche_fit_score(registry, role, agent, cand_match=cand_match, cand_index=cand_index)
    eff_int = agent.get("effectiveIntelligence", agent.get("intelligence", 0))

    # Qualified models prioritize heterogeneity; when NO model passes the gate, degrade by strongest
    # effective intelligence & niche fit FIRST (heterogeneity is only a tie-breaker among equal peers).
    if gate_ok:
        sort_key = (
            1 if is_placeholder else 0,
            0,
            hetero_penalty[0],
            hetero_penalty[1],
            demoted_penalty,
            limited_bulk_penalty,
            -fit,
            agent["key"],
        )
    else:
        sort_key = (
            1 if is_placeholder else 0,
            1,
            -eff_int,
            -fit,
            demoted_penalty,
            hetero_penalty[0],
            hetero_penalty[1],
            agent["key"],
        )
    return sort_key, cand_match, cand_index, is_same_brain, gate_ok, gate_reason, fit


def _primary_is_active(registry, role, fleet):
    spec = registry["roles"][role]
    cands = spec.get("candidates", [])
    if not cands:
        return False
    primary = cands[0]
    for agent in fleet["activeAgents"]:
        if _candidate_matches_agent(primary, agent, registry):
            gate_ok, _ = passes_niche_gate(registry, role, agent, local_config=fleet["localConfig"])
            return gate_ok
    q_status, _, _ = interface_status(
        fleet["localConfig"],
        provider=primary["provider"],
        cli_id=primary["cliId"],
        model=primary["model"],
        registry=registry,
    )
    if q_status in BLOCKING_STATUSES:
        return False
    is_cool, _ = _is_cooling_any(
        fleet["state"], primary["cliId"], primary["provider"], primary["model"], registry=registry
    )
    if is_cool:
        return False
    if any(_candidate_matches_agent(primary, ex, registry) for ex in fleet["excludedAgents"]):
        return False
    if fleet.get("mode") == "t3":
        bcache = fleet.get("benchmarkCache")
        p_prof = profile_model(registry, model=primary["model"], provider=primary["provider"], cli_id=primary["cliId"], benchmark_cache=bcache)
        for alt in cands[1:]:
            if alt["cliId"] != primary["cliId"]:
                continue
            alt_prof = profile_model(registry, model=alt["model"], provider=alt["provider"], cli_id=alt["cliId"], benchmark_cache=bcache)
            if alt_prof["brainFamily"] == p_prof["brainFamily"] and alt_prof["tier"] == p_prof["tier"]:
                for agent in fleet["activeAgents"]:
                    if _candidate_matches_agent(alt, agent, registry):
                        gate_ok, _ = passes_niche_gate(registry, role, agent, local_config=fleet["localConfig"])
                        if gate_ok:
                            return True
    return False


def _format_target(
    registry,
    role,
    agent,
    *,
    cand_match=None,
    coordinator=None,
    fleet=None,
    light=False,
    source="primary",
    note="",
    gate_ok=True,
    gate_reason=None,
    fit_score=None,
    blocked_weak=None,
    forced_override=False,
):
    spec = registry["roles"][role]
    use_light = bool(light or agent.get("quotaStatus") == "limited")
    if cand_match is not None:
        raw_opts = cand_match.get("lightOptions", cand_match.get("options", {})) if use_light else cand_match.get("options", {})
        opts = _sanitize_options(raw_opts, agent.get("availableOptions"))
    else:
        opts = _infer_smart_options(spec, agent, use_light)

    single_family = fleet is not None and len(_distinct_cloud_families(fleet)) <= 1
    if agent.get("placeholder"):
        same_brain = True
        hetero_confident = True
    elif coordinator is not None and coordinator.get("brainFamily"):
        same_brain = agent["brainFamily"] == coordinator["brainFamily"]
        hetero_confident = True
    elif single_family:
        same_brain = True
        hetero_confident = True
    else:
        same_brain = bool(cand_match and cand_match.get("sameBrainFallback"))
        hetero_confident = bool(cand_match and ("heterogeneous" in cand_match or "sameBrainFallback" in cand_match))

    result = {
        "driverKind": agent["driverKind"],
        "providerInstanceId": agent["providerInstanceId"],
        "cliId": agent["cliId"],
        "model": agent["model"],
        "options": opts,
        "brainFamily": agent["brainFamily"],
        "tier": agent.get("tier"),
        "capabilityGrade": agent.get("grade"),
        "intelligence": agent.get("effectiveIntelligence", agent.get("intelligence")),
        "capabilityScore": agent.get("effectiveIntelligence", agent.get("intelligence")),
        "inclination": agent.get("inclination", ["balanced"]),
        "ratingSource": agent.get("ratingSource"),
        "maxComplexity": agent.get("maxComplexity"),
        "quotaStatus": agent.get("quotaStatus", "available"),
        "webTool": agent.get("webTool", "unknown"),
        "nicheSource": source,
    }
    if fit_score is not None:
        result["fitScore"] = fit_score
    wt_limited, wt_disc = web_tool_disclosure(spec, agent["providerInstanceId"], agent.get("webTool", "unknown"))
    if wt_limited:
        result["webToolLimited"] = True
    if wt_disc:
        result["webToolDisclosure"] = wt_disc
    if cand_match is None and source in {"dynamic_optimal", "below_floor_fallback", "same_brain_fallback"}:
        result["adapted"] = True
    if agent.get("adaptiveDemoted"):
        result["adaptiveDemoted"] = True
    if "hasXTools" in (cand_match or {}):
        result["hasXTools"] = cand_match["hasXTools"]
    elif agent.get("hasXTools"):
        result["hasXTools"] = True
    if spec.get("preferHeterogeneous"):
        if same_brain:
            result["heterogeneous"] = False
            result["sameBrainFallback"] = True
            result["disclosure"] = spec.get("sameBrainDisclosure", "异源独立性下降")
        elif hetero_confident:
            result["heterogeneous"] = True
    if not gate_ok:
        result["belowCapabilityFloor"] = True
        if forced_override:
            result["forcedBelowFloor"] = True
            result["capabilityWarning"] = (
                f"已按本机 --force 强制越级绑定 {agent['model']} 至 {role}（{gate_reason}）；"
                "该模型未达此复杂度门槛，请严格人工核验。"
            )
        else:
            result["capabilityWarning"] = (
                f"当前设备未接入满足 {role}（{spec.get('complexity')} 复杂度）门槛的模型，"
                f"已由相对最强模型降级承接（{gate_reason}）；高风险变更请拆分小步并人工复核。"
            )
    if blocked_weak:
        result["blockedWeakModels"] = blocked_weak
    if agent.get("quotaStatus") == "limited":
        result["budgetNotice"] = "该接口已标记额度紧张，已优先切至轻档参数。"
    if note:
        result["substituteNote"] = note
    return result


def _coordinator_unit(registry, fleet):
    coordinator = fleet.get("coordinator")
    if not coordinator:
        return None
    c_inst = coordinator.get("providerInstanceId")
    c_model = coordinator.get("model")
    if c_inst == "local":
        for m in fleet.get("localModels", []):
            if not c_model or m.get("model") == c_model:
                return {**m, "transport": "local"}
        return None
    if c_model:
        for a in fleet.get("activeAgents", []):
            if a.get("providerInstanceId") == c_inst and same_model(c_inst, c_model, a["providerInstanceId"], a["model"], registry):
                return a
        prof = profile_model(
            registry,
            model=c_model,
            provider=c_inst or coordinator.get("driverKind") or "coordinator",
            driver=coordinator.get("driverKind") or c_inst,
            cli_id=c_inst,
            transport="t3",
            local_config=fleet.get("localConfig"),
            metrics=fleet.get("metrics"),
            benchmark_cache=fleet.get("benchmarkCache"),
        )
        return {**prof, "model": c_model, "providerInstanceId": c_inst, "transport": "t3"}
    return None


def _match_substitute_entry(registry, role, sub, fleet, light=False):
    from .transport_local import select_model

    spec = registry["roles"][role]
    coordinator = fleet["coordinator"]
    allow_below = sub.get("allowBelowFloor") is True
    kind = sub.get("kind")
    if kind == "coordinator-native":
        writable = spec.get("access") == "write"
        complexity = spec.get("complexity", "low")
        coord_unit = _coordinator_unit(registry, fleet)
        gate_ok = True
        gate_reason = None
        unverified = False
        if coord_unit is not None:
            gate_ok, gate_reason = passes_niche_gate(registry, role, coord_unit, local_config=fleet["localConfig"])
            if not gate_ok and not allow_below:
                return None
        elif complexity == "high":
            unverified = True
        result = {
            "transport": "coordinator-native",
            "handledByCoordinator": True,
            "substituted": True,
            "nicheSource": "coordinator_native",
            "substituteNote": sub.get("note") or (
                "按本机生态位配置交由主控亲自执行该写任务（引擎不会静默跳过写操作）。" if writable
                else "按本机生态位配置由主控原生能力直接承接，不额外派子代理。"
            ),
        }
        if coord_unit is not None:
            result["capabilityGrade"] = coord_unit.get("grade")
            result["intelligence"] = coord_unit.get("effectiveIntelligence")
            result["capabilityScore"] = coord_unit.get("effectiveIntelligence")
            result["webTool"] = coord_unit.get("webTool", "unknown")
            if spec.get("requiresWebTool") and coord_unit.get("webTool") not in ("native_deep", "native_search"):
                result["webToolLimited"] = True
                result["webToolDisclosure"] = (
                    f"主控通道当前联网/深读工具状态为 {coord_unit.get('webTool', 'unknown')}（非原生全网深读工具链），"
                    "关键一手原链请复核。"
                )
        elif spec.get("requiresWebTool"):
            result["webTool"] = "unknown"
            result["webToolLimited"] = True
        if not gate_ok:
            result["belowCapabilityFloor"] = True
            result["forcedBelowFloor"] = True
            result["capabilityWarning"] = (
                f"已按 --force 将 {role} 强制交还主控（{gate_reason}）；主控能力低于此复杂度门槛，请严格人工核验。"
            )
        elif unverified:
            result["coordinatorCapabilityUnverified"] = True
        if writable:
            result["requiresCoordinatorExecution"] = True
        return result
    if kind == "local-worker":
        if spec.get("access") == "write":
            return None
        complexity = spec.get("complexity", "low")
        gate = _gate_for_complexity(registry, complexity)
        if not allow_below and complexity != "low" and not gate.get("allowLocal", False):
            return None
        entry = select_model(fleet["localModels"], registry, sub.get("model"), local_config=fleet["localConfig"])
        if not entry:
            return None
        res = dict(
            entry,
            transport="local",
            costClass="zero-token",
            substituted=True,
            nicheSource="local_niche_substitute",
            draftNotice=registry["roles"]["local-worker"].get("draftNotice"),
            substituteNote=sub.get("note") or "按本机生态位配置卸载至本地零 Token 模型。",
        )
        if complexity != "low" and not gate.get("allowLocal", False):
            res["belowCapabilityFloor"] = True
            res["forcedBelowFloor"] = True
            res["capabilityWarning"] = (
                f"已按 --force 将本地零 Token 模型 {entry['model']} 越级绑定至 {role}（{complexity} 复杂度）；"
                "结果仅作初稿，须严格人工核验。"
            )
        return res

    sub_ch = canonical_channel(sub.get("provider") or sub.get("cliId"), registry)
    sub_model = sub.get("model", "*")
    matched_agents = []
    for agent in fleet["activeAgents"]:
        a_ch = canonical_channel(
            agent["providerInstanceId"] if agent["driverKind"] == "acpRegistry" else agent["driverKind"],
            registry,
        )
        a_cli_ch = canonical_channel(agent["cliId"], registry)
        if sub_ch not in {a_ch, a_cli_ch}:
            continue
        if sub_model != "*" and not same_model(sub.get("provider", sub_ch), sub_model, agent["providerInstanceId"], agent["model"], registry):
            continue
        matched_agents.append(agent)

    if not matched_agents:
        return None

    scored = [
        (_score_agent_for_niche(registry, role, a, coordinator, fleet["localConfig"], fleet=fleet, light=light), a)
        for a in matched_agents
    ]
    if not allow_below:
        qualified = [item for item in scored if item[0][4]]
        if not qualified:
            return None
        scored = qualified

    scored.sort(key=lambda item: item[0][0])
    (_, cand_match, _, _, gate_ok, gate_reason, fit), best = scored[0]
    target = _format_target(
        registry,
        role,
        best,
        cand_match=cand_match,
        coordinator=coordinator,
        fleet=fleet,
        light=light,
        source="local_niche_substitute",
        note=sub.get("note") or "按本机生态位替代规则接管。",
        gate_ok=gate_ok,
        gate_reason=gate_reason,
        fit_score=fit,
        forced_override=allow_below,
    )
    if isinstance(sub.get("options"), dict) and sub["options"]:
        target["options"] = _sanitize_options(sub["options"], best.get("availableOptions"))
    target["substituted"] = True
    return target


def resolve_niche(registry, role, fleet, *, light=False, ignore_preset_pin=False):
    """Resolve a single ecological niche against the live fleet, capability gates, and local_config."""
    from .transport_local import select_model

    canonical = canonical_role(role)
    spec = registry["roles"][canonical]
    local_cfg = fleet["localConfig"]
    niche_cfg = local_cfg.get("niches", {}).get(canonical)

    if spec.get("transport") == "local":
        if niche_cfg and niche_cfg.get("mode") == "override":
            for sub in niche_cfg["substitutes"]:
                hit = _match_substitute_entry(registry, canonical, sub, fleet, light=light)
                if hit:
                    return hit, False
        entry = select_model(fleet["localModels"], registry, local_config=local_cfg)
        if entry:
            return dict(
                entry,
                transport="local",
                costClass="zero-token",
                nicheSource="local_worker",
                draftNotice=spec.get("draftNotice"),
            ), False
        if niche_cfg and niche_cfg.get("mode") == "fallback":
            for sub in niche_cfg["substitutes"]:
                hit = _match_substitute_entry(registry, canonical, sub, fleet, light=light)
                if hit:
                    hit["localUnavailable"] = True
                    return hit, True
        fallback_role = spec["fallbackRole"]
        target, _ = resolve_niche(registry, fallback_role, fleet, light=light)
        if target is None:
            return None, True
        target = dict(target, localUnavailable=True, fallbackRole=fallback_role)
        return target, True

    primary_ok = _primary_is_active(registry, canonical, fleet)
    if niche_cfg:
        mode = niche_cfg.get("mode", "fallback")
        if mode == "override" or not primary_ok:
            for sub in niche_cfg.get("substitutes", []):
                hit = _match_substitute_entry(registry, canonical, sub, fleet, light=light)
                if hit:
                    return hit, (mode == "fallback" and not primary_ok)

    if not fleet["activeAgents"]:
        return None, False

    coordinator = fleet["coordinator"]
    candidate_agents = fleet["activeAgents"]
    if not ignore_preset_pin and canonical in set(registry.get("presetOverriddenRoles") or ()):
        preset_agents = [
            a for a in candidate_agents
            if any(_candidate_matches_agent(c, a, registry) for c in spec.get("candidates", []))
        ]
        # Honor preset-pinned candidate pools whenever at least one gate-passing preset candidate is active
        # (matching CLI `registry.candidates()` identically); fall back to full fleet only when all preset
        # candidates are unavailable or blocked.
        preset_ok = [a for a in preset_agents if passes_niche_gate(registry, canonical, a, local_config=local_cfg)[0]]
        if preset_ok:
            candidate_agents = preset_agents

    scored = [
        (_score_agent_for_niche(registry, canonical, a, coordinator, local_cfg, fleet=fleet, light=light), a)
        for a in candidate_agents
    ]
    scored.sort(key=lambda item: item[0][0])
    (_, cand_match, cand_index, is_same_brain, gate_ok, gate_reason, fit), best = scored[0]

    blocked_weak = []
    if gate_ok and spec.get("complexity") == "high":
        trait = spec.get("primaryTrait")
        gate_h = _gate_for_complexity(registry, "high")
        min_int = gate_h.get("minIntelligence", 85)
        min_trait = gate_h.get("minTrait", 80)
        for (tup, a) in scored:
            if tup[4] or a.get("placeholder"):
                continue
            if COMPLEXITY_RANK.get(a.get("maxComplexity", "low"), 0) < COMPLEXITY_RANK["high"]:
                tag = f"{a.get('grade')}级/仅限{a.get('maxComplexity')}"
            elif a.get("intelligence", 0) < min_int:
                tag = f"{a.get('grade')}级/智力{a.get('intelligence')}<{min_int}"
            elif trait and (a.get("tendencies") or {}).get(trait, 0) < min_trait:
                tag = f"{a.get('grade')}级/{trait}={a['tendencies'][trait]}<{min_trait}"
            else:
                tag = f"{a.get('grade')}级/智力{a.get('intelligence')}"
            blocked_weak.append(f"{a['key']} ({tag})")

    if not gate_ok:
        source = "below_floor_fallback"
        secondary = True
    elif cand_match is not None and cand_index == 0 and not (is_same_brain and spec.get("preferHeterogeneous")):
        source = "primary"
        secondary = False
    elif cand_match is not None and primary_ok and not (is_same_brain and spec.get("preferHeterogeneous")):
        source = "primary"
        secondary = cand_index > 0 and canonical_channel(cand_match["provider"], registry) != canonical_channel(spec["candidates"][0]["provider"], registry)
    elif is_same_brain and spec.get("preferHeterogeneous"):
        source = "same_brain_fallback"
        secondary = True
    else:
        source = "dynamic_optimal"
        secondary = not primary_ok or cand_match is None or cand_index > 0

    target = _format_target(
        registry,
        canonical,
        best,
        cand_match=cand_match,
        coordinator=coordinator,
        fleet=fleet,
        light=light,
        source=source,
        gate_ok=gate_ok,
        gate_reason=gate_reason,
        fit_score=fit,
        blocked_weak=blocked_weak or None,
    )
    if source in {"dynamic_optimal", "same_brain_fallback", "below_floor_fallback"} and not primary_ok:
        target["substituted"] = True
    if spec.get("fallbackToCoordinatorSearch") and cand_match is None:
        target["coordinatorSearchRecommended"] = True
        target["substituteNote"] = "未接入对应专精检索代理，优先使用主控原生联网检索，或改由当前可用最优模型补位。"
    return target, secondary


def classify_fleet(fleet, registry=None):
    """Derive fleet archetype and capability-stratified counts from truly active agents."""
    from .registry import load_registry
    reg = load_registry() if registry is None else registry
    cloud = fleet["activeAgents"]
    local = fleet["localModels"]
    families = _distinct_cloud_families(fleet)
    high_families = _high_capable_families(reg, fleet)
    tiers = sorted({a["tier"] for a in cloud if a.get("tier") and a["tier"] != "unknown" and not a.get("placeholder")})
    has_local = bool(local)

    complex_ready = [a for a in cloud if _is_high_complexity_capable(reg, a, fleet.get("localConfig"))]
    medium_ready = [
        a for a in cloud
        if a not in complex_ready and _is_medium_complexity_capable(reg, a, fleet.get("localConfig"))
    ]
    light_only = [
        a for a in cloud
        if not a.get("placeholder") and a not in complex_ready and a not in medium_ready
    ]

    if not cloud and not has_local:
        archetype = "unavailable"
    elif not cloud and has_local:
        archetype = "local-only"
    elif len(families) == 1:
        archetype = "solo-tiered" if len(tiers) >= 2 else "solo-single"
    elif len(families) == 2:
        archetype = "dual-hetero"
    else:
        archetype = "multi-specialist"

    if not complex_ready:
        complex_readiness = "none"
    elif len(high_families) == 1:
        complex_readiness = "single-brain"
    elif len(high_families) == 2:
        complex_readiness = "dual-hetero"
    else:
        complex_readiness = "multi-hetero"

    return {
        "archetype": archetype,
        "hybridLocal": bool(cloud and has_local),
        "activeBrainFamilies": families,
        "highCapableBrainFamilies": high_families,
        "complexReadiness": complex_readiness,
        "activeTiers": tiers,
        "cloudAgentCount": len(cloud),
        "localModelCount": len(local),
        "capabilityCounts": {
            "complexReady": len(complex_ready),
            "standardReady": len(medium_ready),
            "lightOnly": len(light_only) + len(local),
        },
    }


def with_effective_coordinator(registry, fleet, *, light=False):
    """Infer a consistent effective coordinator across assess, plan, and resolve when host/inherited is absent."""
    if fleet["coordinator"] is not None or not fleet["activeAgents"]:
        return fleet
    coord_target, _ = resolve_niche(registry, "coordinator", fleet, light=light)
    if coord_target and coord_target.get("providerInstanceId"):
        inferred = {
            "providerInstanceId": coord_target["providerInstanceId"],
            "driverKind": coord_target["driverKind"],
            "model": coord_target["model"],
            "brainFamily": coord_target["brainFamily"],
            "source": "inferred_best",
        }
        return dict(fleet, coordinator=inferred)
    if coord_target and coord_target.get("transport") == "local":
        inferred = {
            "providerInstanceId": "local",
            "driverKind": "local",
            "model": coord_target.get("model"),
            "brainFamily": "local",
            "source": "local_override",
        }
        return dict(fleet, coordinator=inferred)
    return fleet


def assess_fleet(
    registry,
    *,
    caps=None,
    discovered_clis=None,
    local_models=None,
    state=None,
    local_config=None,
    host=None,
):
    """Produce a complete current model capability assessment report for all connected models."""
    fleet = with_effective_coordinator(
        registry,
        collect_fleet(
            registry,
            caps=caps,
            discovered_clis=discovered_clis,
            local_models=local_models,
            state=state,
            local_config=local_config,
            host=host,
        ),
    )
    summary = classify_fleet(fleet, registry=registry)
    local_cfg = fleet["localConfig"]

    all_active = [*fleet["activeAgents"], *fleet["localModels"]]
    rankings = []
    complex_ready, standard_ready, light_only = [], [], []

    for agent in all_active:
        if agent.get("placeholder"):
            continue
        is_local = agent.get("transport") == "local"
        key = f"local/{agent['model']}" if is_local else agent["key"]
        qualified_high = []
        qualified_medium = []
        blocked_complex = []
        for role, spec in registry["roles"].items():
            if role == "local-worker":
                continue
            ok, _ = passes_niche_gate(registry, role, agent, local_config=local_cfg)
            comp = spec.get("complexity", "low")
            if comp == "high":
                if ok:
                    qualified_high.append(role)
                else:
                    blocked_complex.append(role)
            elif comp == "medium" and ok:
                qualified_medium.append(role)

        # Rank best niches by fit score among niches this model actually qualifies for
        niche_fits = []
        for role, spec in registry["roles"].items():
            if role == "local-worker":
                if is_local:
                    niche_fits.append((1000, role))
                continue
            ok, _ = passes_niche_gate(registry, role, agent, local_config=local_cfg)
            if ok:
                niche_fits.append((_niche_fit_score(registry, role, agent), role))
        niche_fits.sort(reverse=True)
        best_niches = [r for _, r in niche_fits[:3]]

        row = {
            "key": key,
            "providerInstanceId": "local" if is_local else agent["providerInstanceId"],
            "model": agent["model"],
            "brainFamily": agent["brainFamily"],
            "grade": agent.get("grade"),
            "intelligence": agent.get("intelligence"),
            "effectiveIntelligence": agent.get("effectiveIntelligence"),
            "maxComplexity": agent.get("maxComplexity"),
            "tendencies": agent.get("tendencies"),
            "inclination": agent.get("inclination", ["balanced"]),
            "bestNiches": best_niches,
            "qualifiedHighNiches": sorted(qualified_high),
            "blockedComplexNiches": sorted(blocked_complex),
            "ratingSource": agent.get("ratingSource"),
            "benchmarkDate": agent.get("benchmarkDate", ""),
            "benchmarkSources": agent.get("benchmarkSources", []),
            "runtimeHealth": agent.get("runtimeHealth"),
            "runtimePenalty": agent.get("runtimePenalty", 0),
            "quotaStatus": agent.get("quotaStatus", "available"),
            "unassessed": bool(agent.get("unassessed")),
        }
        rankings.append(row)
        if not is_local and _is_high_complexity_capable(registry, agent, local_cfg):
            complex_ready.append(key)
        elif not is_local and _is_medium_complexity_capable(registry, agent, local_cfg):
            standard_ready.append(key)
        else:
            light_only.append(key)

    rankings.sort(
        key=lambda r: (
            -GRADE_RANK.get(r["grade"], 0),
            -COMPLEXITY_RANK.get(r["maxComplexity"], 0),
            -(r["effectiveIntelligence"] or 0),
            r["key"],
        )
    )

    best_for_niche = {}
    for role, spec in registry["roles"].items():
        target, _ = resolve_niche(registry, role, fleet)
        if target is None:
            best_for_niche[role] = {"complexity": spec.get("complexity", "low"), "assigned": None}
            continue
        assigned = (
            "coordinator-native" if target.get("transport") == "coordinator-native"
            else f"local/{target['model']}" if target.get("transport") == "local"
            else f"{target['providerInstanceId']}/{target['model']}"
        )
        best_for_niche[role] = {
            "complexity": spec.get("complexity", "low"),
            "primaryTrait": spec.get("primaryTrait"),
            "assigned": assigned,
            "capabilityGrade": target.get("capabilityGrade"),
            "intelligence": target.get("intelligence", target.get("capabilityScore")),
            "inclination": target.get("inclination"),
            "fitScore": target.get("fitScore"),
            "belowCapabilityFloor": bool(target.get("belowCapabilityFloor")),
            "blockedWeakModels": target.get("blockedWeakModels", []),
        }

    return {
        "baselineDate": registry.get("capabilityBaselineDate"),
        "benchmarkStatus": fleet.get("benchmarkStatus"),
        "capabilityGates": registry.get("capabilityGates", DEFAULT_CAPABILITY_GATES),
        "fleetSummary": summary,
        "tiers": {
            "complexReady": complex_ready,
            "standardReady": standard_ready,
            "lightOnly": light_only,
        },
        "rankings": rankings,
        "bestForEachNiche": best_for_niche,
    }


def _build_strategy(registry, fleet, summary, canonical_niche_map, task_type):
    archetype = summary["archetype"]
    hybrid_local = summary["hybridLocal"]
    families = summary["activeBrainFamilies"]
    high_families = summary["highCapableBrainFamilies"]
    complex_readiness = summary["complexReadiness"]

    descriptions = {
        "unavailable": (
            "无可用代理（需先配置或恢复额度）",
            "当前无可用的云端或本地代理（可能全部被禁用、无额度或处于冷却期），请先检查本机配置或恢复至少一条可用接口。",
            ["检查 `aox config show` 与 `aox show` 解除误标的无额度接口或接入可用 CLI/本地模型"],
        ),
        "local-only": (
            "纯本地零 Token 模式",
            "当前仅本地免费模型在线，由最强本地模型承担单核处理，适合资料初筛、摘要与离线探索，复杂架构拍板需人工把关。",
            ["不把高风险不可逆代码修改交给小参数本地模型自动执行"],
        ),
        "solo-single": (
            "单核精简直出 + 按需干净上下文盲审",
            f"当前仅接入单一可用大脑（{', '.join(families)}）且无快慢分档，最优解不是强行套用多角色流水线，而是主控直接推进，仅在多独立写域并行或高风险盲审时开启干净上下文分片。",
            [
                "严禁把同一模型套多个角色马甲空转接力",
                "不假装异源独立性；高风险不可逆决策把关键假设与备选直呈用户拍板",
            ],
        ),
        "solo-tiered": (
            "单厂多档分层并发",
            f"当前为单一脑族（{', '.join(families)}）但具备多档算力（{', '.join(summary['activeTiers'])}），最优解是旗舰档统筹与终审、轻快档并发扫描与分片构建，以算力分层换速度与省额。",
            [
                "不伪装异源双脑盲推；终审须明示同脑上下文边界",
                "避免用旗舰档承担机械式多文件扫读，也禁止轻快档介入高复杂度架构与深改",
            ],
        ),
        "dual-hetero": (
            "双核异源互补 + 交叉盲审",
            f"当前接入双异源大脑（{' + '.join(families)}），是最具性价比的黄金协作阵型：按专长互补分工，高风险决策走双脑盲推或异源督导，交付前交叉硬伤审查。",
            [
                "不为缺席的第三/四厂牌（如无 Grok/Kimi/Opus）硬凑空角色或报错停工",
                "缺席的海外/国内检索生态位直接由主控原生联网或另一异源大脑补位",
            ],
        ),
        "multi-specialist": (
            "多核专精军团（按需点将）",
            f"当前接入 {len(families)} 个异源大脑家族（{' + '.join(families)}），可按可观测触发器精准调用督导、工程主力、海外/国内情报与异源审校。",
            [
                "严禁为了展示多 Agent 而无触发条件全员出动",
                "每个阶段只拉真正增加信息增量或异源独立性的角色",
            ],
        ),
    }

    name, rationale, avoid = descriptions[archetype]
    if archetype in {"dual-hetero", "multi-specialist"} and complex_readiness == "single-brain":
        name = f"单强核主导（{high_families[0]}）+ 轻快/专精辅助"
        rationale = (
            f"虽然接入了多个大脑家族（{' + '.join(families)}），但仅有 {high_families[0]} 达到高复杂度能力门槛，"
            "其余接口仅适合中/低复杂度专精或轻快扫描。复杂架构、深度重构与硬伤终审全部锁定在当前最强旗舰，绝不让能力一般的异源模型介入复杂工作。"
        )
        avoid = [
            *avoid,
            "已隔离未达高复杂度门槛的一般/轻快模型，禁止其介入架构督导、深度重构与硬伤终审；此类模型仅用于轻检索或并发扫读",
        ]
    elif archetype not in {"unavailable", "local-only"} and complex_readiness == "none":
        name += "（无高复杂度旗舰·降级受控模式）"
        rationale += " 当前已接入模型均未达到高复杂度（high）能力门槛，高风险架构与核心重构须拆分极小步并由人工严格把关。"
        avoid = [*avoid, "严禁将复杂架构拍板或大范围重构全权委托给未达标的一般/轻快模型"]

    if hybrid_local:
        name += " + 本地零 Token 苦力卸载"
        rationale += " 同时检测到在线本地免费模型，大批量/重复/定时低门槛预处理应自动下沉 local-worker（0 付费 Token）。"
        avoid = [*avoid, "不把重复性大批量初筛/摘要消耗在付费云端旗舰模型上"]

    def step(phase, mode, role, purpose, optional=False):
        t = canonical_niche_map.get(canonical_role(role))
        if t is None:
            return None
        if optional and t.get("belowCapabilityFloor"):
            return None
        if t.get("transport") == "coordinator-native":
            assigned = "coordinator-native"
        elif t.get("transport") == "local":
            assigned = f"local/{t['model']}"
        else:
            assigned = f"{t['providerInstanceId']}/{t['model']}"
        return {
            "phase": phase,
            "mode": mode,
            "role": role,
            "assigned": assigned,
            "capabilityGrade": t.get("capabilityGrade"),
            "nicheSource": t.get("nicheSource"),
            "heterogeneous": t.get("heterogeneous"),
            "belowCapabilityFloor": bool(t.get("belowCapabilityFloor")),
            "webTool": t.get("webTool"),
            "webToolLimited": bool(t.get("webToolLimited")),
            "supportsFanOut": role not in {"advisor", "coordinator"} and t.get("transport") != "coordinator-native",
            "optional": optional,
            "purpose": purpose,
        }

    advisor_hetero = bool(canonical_niche_map.get("advisor", {}).get("heterogeneous")) and not canonical_niche_map.get("advisor", {}).get("belowCapabilityFloor")
    reviewer_hetero = bool(canonical_niche_map.get("reviewer-eng", {}).get("heterogeneous")) and not canonical_niche_map.get("reviewer-eng", {}).get("belowCapabilityFloor")
    builder_deep_ok = not canonical_niche_map.get("builder-deep", {}).get("belowCapabilityFloor")
    has_complex_hetero = complex_readiness in {"dual-hetero", "multi-hetero"}
    workflow = []
    if archetype == "unavailable":
        workflow = []
    elif archetype == "local-only":
        s = step("本地预处理与探索", "investigate", "local-worker", "使用最强本地模型执行离线初筛与整理")
        if s:
            workflow.append(s)
    elif task_type == "bulk":
        if hybrid_local:
            workflow.append(step("本地零 Token 批量初筛", "investigate", "local-worker", "由本地模型按固定结构化模板并发预处理"))
        else:
            workflow.append(step("轻快并发初筛", "investigate", "scanner", "使用当前最轻快且可用的接口并发分片处理"))
        workflow.append(step("主控抽检定稿", "review", "coordinator", "线上主控抽检核验关键结论并汇总定稿"))
    elif task_type == "architecture":
        if has_complex_hetero and advisor_hetero:
            workflow.append(step("前置高能力异源督导 / 双脑盲推", "advise", "advisor", "仅由高复杂度达标异源旗舰承担督导（supervise 用 4 栏反盲区简报；0→1 blind 仅给原始诉求/背景/约束/验收标准，不剧透主控方案）"))
            if archetype == "multi-specialist" and canonical_niche_map.get("reviewer-red", {}).get("nicheSource") != "same_brain_fallback":
                workflow.append(step("红队反例压测", "review", "reviewer-red", "针对高风险假设寻找极端反例", optional=True))
        elif complex_readiness in {"single-brain", "dual-hetero", "multi-hetero"}:
            workflow.append(step("轻快背景取证", "investigate", "scanner", "让轻快模型先核对事实，不介入架构决策", optional=True))
            adv_t = canonical_niche_map.get("advisor", {})
            adv_purpose = (
                "当前督导位未达标或主控能力未验证，请以小步推演并由人工严格核验"
                if adv_t.get("belowCapabilityFloor") or adv_t.get("coordinatorCapabilityUnverified")
                else "无第二个高能力异源模型，拒绝弱模型充数，由当前最强旗舰隔离复核并明示同脑边界"
            )
            workflow.append(step("强核干净上下文二视角核查", "advise", "advisor", adv_purpose))
        else:
            workflow.append(step("受控小步方案 + 人工把关", "advise", "advisor", "全机无高复杂度达标模型，仅做小步推演并把关键假设直呈用户拍板"))
    elif task_type == "coding":
        if has_complex_hetero and builder_deep_ok and reviewer_hetero:
            workflow.append(step("事实取证 / 接口摸底", "investigate", "builder-fast", "先查清现状与边界，避免拍脑袋改码", optional=True))
            workflow.append(step("受控核心实现与测试", "build", "builder-deep", "由当前工程能力最强的旗舰落地实现并跑通测试"))
            workflow.append(step("高能力异源硬伤审查", "review", "reviewer-eng", "交付前由高复杂度达标异源模型基于 diff 独立审查"))
        elif builder_deep_ok and complex_readiness in {"single-brain", "dual-hetero", "multi-hetero"}:
            workflow.append(step("核心实现锁定强核", "build", "builder-deep", "复杂核心代码锁定最强旗舰，不让一般模型乱入深改"))
            rev_phase = "高能力异源硬伤审查" if reviewer_hetero else "强核干净上下文审查"
            rev_purpose = (
                "交付前由高复杂度达标异源模型基于 diff 独立审查" if reviewer_hetero
                else "交付前由最强旗舰隔离上下文复核边界（明示同脑）"
            )
            workflow.append(step(rev_phase, "review", "reviewer-eng", rev_purpose))
        else:
            workflow.append(step("受控小步实现", "build", "builder-fast", "当前无工程高复杂度达标模型，建议拆分极小粒度任务并人工核验"))
            workflow.append(step("交付前干净上下文核查", "review", "reviewer-eng", "基于 diff 隔离复核边界与回归", optional=True))
    elif task_type == "research":
        if hybrid_local:
            workflow.append(step("本地批量初筛降噪", "investigate", "local-worker", "对大批量文档/一手原文做零 Token 初筛", optional=True))
        res_t = canonical_niche_map.get("researcher")
        res_present = res_t is not None
        res_unverified = bool(res_t and res_t.get("coordinatorCapabilityUnverified"))
        res_ok = res_present and not res_t.get("belowCapabilityFloor") and not res_unverified
        res_web_deep = bool(res_t and res_t.get("webTool") == "native_deep" and not res_t.get("webToolLimited"))
        res_web_search = bool(res_t and res_t.get("webTool") == "native_search" and not res_t.get("webToolLimited"))
        res_is_coord = bool(res_t and res_t.get("transport") == "coordinator-native")

        if res_ok:
            if res_is_coord:
                res_phase = (
                    "主控原生全网深度调研" if res_web_deep
                    else "主控原生实时联网调研" if res_web_search
                    else "主控全网调研（联网工具受限/未验证）"
                )
                res_purpose = (
                    "由主控原生联网与深读工具链直接承接核心深研，不额外派子代理"
                    if res_web_deep
                    else "由主控原生实时联网检索直接承接（偏实时检索而非全网长页深读，关键财报与深页原链请按需复核）"
                    if res_web_search
                    else "按本机配置由主控承接，但当前通道联网深读工具受限或未验证，关键一手原链请复核"
                )
            elif res_web_deep:
                res_phase = "全网深度调研主力" if archetype == "multi-specialist" else "全网深度调研（可同厂牌并发多开）"
                res_purpose = (
                    "由当前高智力且具备原生联网深读工具链的模型承担核心深研（支持同厂牌多实例并发，不避让主控同脑）"
                    if archetype == "multi-specialist"
                    else "由当前高能力且具备原生联网深读工具链的模型按独立信源并发切分（不避让主控同厂牌），缺席专精侧翼由主力原生联网补齐"
                )
            elif res_web_search:
                res_phase = "全网实时联网调研主力（偏实时检索）"
                res_purpose = (
                    "由当前高能力且具备原生实时联网检索的模型并发切分（支持同厂牌并发；偏实时检索而非全网长页深读，关键财报与深页原链请复核）"
                )
            else:
                res_phase = "全网深度调研（联网工具受限兜底）"
                res_purpose = (
                    "当前设备无原生全网深读壳子，已降级由相对最强高能力模型承担（当前通道联网/深读工具受限或未验证，关键财报与原链请复核）"
                )
            workflow.append(step(res_phase, "investigate", "researcher", res_purpose))
        elif res_present and res_unverified:
            workflow.append(step(
                "主控受控调研（能力与联网未验证）",
                "investigate",
                "researcher",
                "已绑定主控承接，但当前主控模型能力与联网工具链均未验证，请小步检索并人工核验一手原链",
            ))
        else:
            # Prefer a gate-passing AND web-capable fallback role first so offline/local scanner never masks
            # a qualified web-capable scout; only fall back to below-floor/offline roles if no executable option exists.
            fallback_candidates = ("scanner", "scout-global", "scout-cn", "builder-fast")
            fallback_role = next(
                (
                    r for r in fallback_candidates
                    if r in canonical_niche_map
                    and not canonical_niche_map[r].get("belowCapabilityFloor")
                    and canonical_niche_map[r].get("webTool") != "disabled"
                    and canonical_niche_map[r].get("transport") != "local"
                ),
                next(
                    (r for r in fallback_candidates if r in canonical_niche_map and not canonical_niche_map[r].get("belowCapabilityFloor")),
                    next((r for r in fallback_candidates if r in canonical_niche_map), None),
                ),
            )
            if fallback_role:
                workflow.append(step(
                    "多源并行调研（受控降级）" if res_present else "多源并行取证",
                    "investigate",
                    fallback_role,
                    "当前无达标高复杂调研主力，按独立信源切分只读检索并由人工核验关键结论"
                    if res_present
                    else "当前指定角色集不含高复杂调研主力，按已解析角色切分只读检索",
                ))

        if archetype == "multi-specialist":
            workflow.append(step("海外实时社媒与动态侦察", "investigate", "scout-global", "拉取海外一手社媒、实时舆情与一线动态", optional=True))
            workflow.append(step("国内中文社区一手检索", "investigate", "scout-cn", "补齐国内社区与中文一手资料", optional=True))
            workflow.append(step("代码库与脚本交叉取证", "investigate", "builder-fast", "仅涉及源码核查、数据脚本验算或工程反例时拉起，不替代开放互联网市场调研", optional=True))
        elif not res_present:
            for extra_role, extra_phase, extra_desc in (
                ("scout-global", "海外实时社媒与动态侦察", "拉取海外一手社媒、实时舆情与一线动态"),
                ("scout-cn", "国内中文社区一手检索", "补齐国内社区与中文一手资料"),
            ):
                if extra_role in canonical_niche_map and not any(w and w["role"] == extra_role for w in workflow):
                    workflow.append(step(extra_phase, "investigate", extra_role, extra_desc, optional=True))
    elif task_type == "writing":
        workflow.append(step("事实底账核对", "investigate", "scanner", "先核准一手事实与数据坐标", optional=True))
        workflow.append(step("高语感主笔精修成稿", "build", "writer", "由中文与规划能力最强的模型独立打磨结构与表达"))
        if has_complex_hetero and reviewer_hetero:
            workflow.append(step("异源挑刺审查", "review", "reviewer-eng", "用不同高能力大脑专门查逻辑硬伤与口径矛盾"))
    elif task_type == "review":
        workflow.append(step("高能力工程/逻辑硬伤审查", "review", "reviewer-eng", "带 diff 或定稿核查确定性硬伤，禁止弱模型灌水"))
        if archetype == "multi-specialist":
            workflow.append(step("红队极端反例压测", "review", "reviewer-red", "独立攻防压测，不放过隐性假设", optional=True))
    else:
        if has_complex_hetero and (advisor_hetero or reviewer_hetero):
            if advisor_hetero:
                workflow.append(step("高复杂前置异源督导", "advise", "advisor", "仅命中架构/不可逆/卡壳2轮触发器时展开", optional=True))
            else:
                workflow.append(step("高复杂前置隔离督导", "advise", "advisor", "仅命中架构/不可逆/卡壳2轮触发器时由强核隔离复核（明示同脑）", optional=True))
            workflow.append(step("按复杂度分层构建", "build", "builder-fast", "常规分片交给敏捷主力，复杂核心代码直派 builder-deep"))
            if reviewer_hetero:
                workflow.append(step("交付前异源审查", "review", "reviewer-eng", "实质改动前执行高能力异源独立硬伤核查"))
            else:
                workflow.append(step("交付前隔离上下文审查", "review", "reviewer-eng", "实质改动前由强核隔离复核边界（明示同脑）"))
        elif archetype == "solo-tiered" or complex_readiness in {"single-brain", "dual-hetero", "multi-hetero"}:
            workflow.append(step("轻快分片扫读", "investigate", "scanner", "把并发扫读卸载给轻快档，禁止轻快档介入复杂决策"))
            workflow.append(step("强核统筹与隔离终审", "review", "reviewer-eng", "高复杂度任务与终审锁定最强旗舰"))
        else:
            workflow.append(step("单核直出（物理并行按需展开）", "build", "builder-fast", "常规任务主控直接解决，避免无意义多代理空转"))
        if hybrid_local:
            workflow.append(step("批量苦力本地卸载", "investigate", "local-worker", "遇到大批量低门槛重复处理时走零 Token 本地模型", optional=True))

    workflow = [w for w in workflow if w is not None]

    scanner_assigned = None
    scanner_target = canonical_niche_map.get("scanner")
    if scanner_target and scanner_target.get("providerInstanceId") and scanner_target.get("model"):
        scanner_assigned = f"{scanner_target['providerInstanceId']}/{scanner_target['model']}"

    quota_warnings = []
    for ex in fleet["excludedAgents"]:
        if ex.get("excludedReason") in BLOCKING_STATUSES:
            label = ex.get("quotaRule") or ex.get("key") or f"{ex.get('providerInstanceId')}/{ex.get('model')}"
            quota_warnings.append(
                f"{label} 已在本机标记 {ex['excludedReason']}"
                + (f"（{ex['detail']}）" if ex.get("detail") else "")
            )
    for agent in fleet["activeAgents"]:
        if agent.get("quotaStatus") == "limited":
            if scanner_assigned == agent["key"]:
                quota_warnings.append(f"{agent['key']} 已标记 limited（额度紧张），因无其他非紧张备选仍承担轻任务，但已自动切轻档参数")
            else:
                quota_warnings.append(f"{agent['key']} 已标记 limited（额度紧张），已优先留给高价值位并自动切轻档参数")

    max_p = registry["policies"]["maxParallel"]
    per_p = registry["policies"].get("perProviderMaxParallel") or {"default": 6, "limited": 2}
    allow_same_vendor = bool(registry["policies"].get("allowSameVendorParallel", True))
    concurrency_policy = {
        "allowSameVendorParallel": allow_same_vendor,
        "maxReadonly": max_p["readonly"],
        "maxWrite": max_p["write"],
        "maxAdvisor": max_p["advisor"],
        "maxPerProviderDefault": per_p.get("default", 6),
        "maxPerProviderLimited": per_p.get("limited", 2),
        "principle": (
            "模型选型与并发路数正交：并发数由物理独立子任务切片数决定（可按需突破 4 路），"
            "显式允许同厂牌同模型多实例并发；仅对 limited 接口自动收窄每通道并发。"
        ),
    }

    return {
        "name": name,
        "archetype": archetype,
        "complexReadiness": complex_readiness,
        "hybridLocal": hybrid_local,
        "taskType": task_type,
        "rationale": rationale,
        "concurrencyPolicy": concurrency_policy,
        "recommendedWorkflow": workflow,
        "avoidPatterns": avoid,
        "quotaWarnings": sorted(set(quota_warnings)),
    }


def suggest_substitutes(registry, fleet, *, only_impacted=True):
    """Recommend optimal ecological niche substitutes for quota-blocked or absent primary interfaces."""
    suggestions = []
    local_cfg = fleet["localConfig"]
    clean_fleet = dict(fleet, localConfig=dict(local_cfg, niches={}))

    for role, spec in registry["roles"].items():
        if role == "local-worker":
            continue
        primary_ok = _primary_is_active(registry, role, fleet)
        if only_impacted and primary_ok:
            continue

        primary_cand = spec["candidates"][0] if spec.get("candidates") else None
        primary_label = f"{primary_cand['provider']}/{primary_cand['model']}" if primary_cand else role
        existing = local_cfg.get("niches", {}).get(role)

        if primary_ok:
            suggestions.append({
                "role": role,
                "title": spec.get("title", role),
                "primary": primary_label,
                "primaryActive": True,
                "needsSubstitute": False,
                "reason": "primary_active",
                "recommended": None,
                "capabilityDelta": "当前生态位主力仍在线可用，本次仅影响备用候选，无需写入生态位替代。",
                "existingLocalBinding": existing,
            })
            continue

        blocked_reason = "not_connected"
        if primary_cand:
            q_status, q_key, _ = interface_status(
                local_cfg,
                provider=primary_cand["provider"],
                cli_id=primary_cand["cliId"],
                model=primary_cand["model"],
                registry=registry,
            )
            if q_status in BLOCKING_STATUSES:
                blocked_reason = f"{q_status} ({q_key})"
            else:
                for ex in fleet["excludedAgents"]:
                    if _candidate_matches_agent(primary_cand, ex, registry):
                        blocked_reason = ex.get("excludedReason", "unavailable")
                        break

        target, _ = resolve_niche(registry, role, clean_fleet, ignore_preset_pin=True)

        if spec.get("fallbackToCoordinatorSearch") and (target is None or target.get("coordinatorSearchRecommended")):
            recommended = {"kind": "coordinator-native", "note": f"原生态位 {primary_label} 不可用（{blocked_reason}），由主控原生联网检索承接"}
            delta = "无专精外部搜索代理（如 X/国内社区专有工具），改由主控原生联网检索。"
        elif role == "scanner" and fleet["localModels"] and not fleet["activeAgents"]:
            recommended = {"kind": "local-worker", "note": "无可用云端扫描模型，卸载至本地零 Token 模型"}
            delta = "本地模型执行初筛，关键结论须由主控核验。"
        elif target is not None and target.get("belowCapabilityFloor"):
            recommended = None
            delta = (
                f"当前在线模型（最强为 {target.get('providerInstanceId')}/{target.get('model')}，"
                f"{target.get('capabilityGrade')} 级）均未达到 {role}（{spec.get('complexity')} 复杂度）能力门槛，"
                "拒绝将一般模型固化为复杂位替代。"
            )
        elif target is not None and target.get("providerInstanceId") and target.get("model"):
            recommended = {
                "provider": target["providerInstanceId"] if target["driverKind"] == "acpRegistry" else target["driverKind"],
                "cliId": target["cliId"],
                "model": target["model"],
                "note": f"原主力 {primary_label} 不可用（{blocked_reason}），自动推选当前在线最优且达标的生态位替代",
            }
            if target.get("sameBrainFallback"):
                delta = "无可用高能力异源大脑，退化为高能力同脑隔离上下文替代（异源独立性下降）。"
            elif target.get("hasXTools") is False and primary_cand and primary_cand.get("hasXTools"):
                delta = "具备同源推理与红队能力，但不含原生 X/Twitter 实时工具。"
            else:
                delta = (
                    f"由在线达标接口 {target['providerInstanceId']}/{target['model']}"
                    f"（{target['brainFamily']} · {target.get('capabilityGrade')} 级）平稳接管该生态位。"
                )
        else:
            recommended = None
            delta = "当前设备无任何可接管该生态位的达标在线代理。"

        suggestions.append({
            "role": role,
            "title": spec.get("title", role),
            "primary": primary_label,
            "primaryActive": False,
            "needsSubstitute": recommended is not None,
            "reason": blocked_reason,
            "recommended": recommended,
            "capabilityDelta": delta,
            "existingLocalBinding": existing,
        })
    return suggestions


def plan_collaboration(
    registry,
    *,
    caps=None,
    discovered_clis=None,
    local_models=None,
    state=None,
    local_config=None,
    host=None,
    roles=None,
    task="",
    task_type=None,
    light=False,
):
    """Build a complete fleet-aware, capability-gated optimal collaboration plan and ecological niche map."""
    fleet = collect_fleet(
        registry,
        caps=caps,
        discovered_clis=discovered_clis,
        local_models=local_models,
        state=state,
        local_config=local_config,
        host=host,
    )
    summary = classify_fleet(fleet, registry=registry)
    inferred_type = infer_task_type(task, task_type)

    effective_fleet = with_effective_coordinator(registry, fleet, light=light)

    target_roles = list(roles) if roles else list(registry["roles"].keys())
    niche_map = {}
    canonical_niche_map = {}
    missing = []
    degraded = []
    vacant_or_substituted = []

    for role in target_roles:
        target, secondary = resolve_niche(registry, role, effective_fleet, light=light)
        if target is None:
            missing.append(role)
            continue
        niche_map[role] = target
        canonical_niche_map[canonical_role(role)] = target
        if secondary:
            degraded.append(role)
        if target.get("substituted") or target.get("nicheSource") in {
            "local_niche_substitute", "coordinator_native", "same_brain_fallback", "below_floor_fallback"
        }:
            vacant_or_substituted.append({
                "role": role,
                "nicheSource": target.get("nicheSource"),
                "assigned": (
                    "coordinator-native" if target.get("transport") == "coordinator-native"
                    else f"local/{target['model']}" if target.get("transport") == "local"
                    else f"{target['providerInstanceId']}/{target['model']}"
                ),
                "capabilityGrade": target.get("capabilityGrade"),
                "belowCapabilityFloor": bool(target.get("belowCapabilityFloor")),
                "note": target.get("capabilityWarning") or target.get("substituteNote") or target.get("disclosure") or "",
            })

    strategy = _build_strategy(registry, effective_fleet, summary, canonical_niche_map, inferred_type)
    suggestions = suggest_substitutes(registry, effective_fleet, only_impacted=True)

    primary_steps = [w for w in strategy["recommendedWorkflow"] if not w.get("optional")]
    has_executable_primary = any(
        not w.get("belowCapabilityFloor")
        and not (inferred_type == "research" and w.get("webTool") == "disabled" and w.get("role") != "local-worker")
        for w in primary_steps
    )
    degraded_workflow = summary["archetype"] != "unavailable" and not has_executable_primary
    return {
        "status": "DEGRADED_START" if (missing or degraded_workflow) else "READY",
        "benchmarkStatus": effective_fleet.get("benchmarkStatus"),
        "fleet": {
            "mode": effective_fleet["mode"],
            **summary,
            "coordinator": effective_fleet["coordinator"],
            "activeAgents": [
                {
                    "key": a["key"],
                    "providerInstanceId": a["providerInstanceId"],
                    "driverKind": a["driverKind"],
                    "cliId": a["cliId"],
                    "model": a["model"],
                    "brainFamily": a["brainFamily"],
                    "tier": a["tier"],
                    "grade": a["grade"],
                    "intelligence": a["intelligence"],
                    "effectiveIntelligence": a["effectiveIntelligence"],
                    "maxComplexity": a["maxComplexity"],
                    "tendencies": a["tendencies"],
                    "inclination": a["inclination"],
                    "ratingSource": a["ratingSource"],
                    "benchmarkDate": a.get("benchmarkDate", ""),
                    "runtimeHealth": a["runtimeHealth"],
                    "strengths": a["strengths"],
                    "webTool": a.get("webTool", "unknown"),
                    "quotaStatus": a["quotaStatus"],
                    "favorite": a.get("favorite", False),
                    "adaptiveDemoted": a.get("adaptiveDemoted", False),
                }
                for a in effective_fleet["activeAgents"]
            ],
            "excludedAgents": [
                {
                    "providerInstanceId": ex.get("providerInstanceId"),
                    "driverKind": ex.get("driverKind"),
                    "cliId": ex.get("cliId"),
                    "model": ex.get("model"),
                    "excludedReason": ex.get("excludedReason"),
                    "detail": ex.get("detail", ""),
                }
                for ex in effective_fleet["excludedAgents"]
            ],
            "unconfirmedChannels": effective_fleet["unconfirmedChannels"],
            "localModels": [
                {
                    "model": m["model"],
                    "endpoint": m["endpoint"],
                    "kind": m["kind"],
                    "tier": m.get("tier"),
                    "grade": m.get("grade"),
                    "maxComplexity": m.get("maxComplexity"),
                    "paramsB": m.get("paramsB"),
                }
                for m in effective_fleet["localModels"]
            ],
        },
        "strategy": strategy,
        "nicheMap": niche_map,
        "vacantOrSubstituted": vacant_or_substituted,
        "suggestedSubstitutes": suggestions,
        "missingRoles": missing,
        "degradedRoles": degraded,
        "localConfigActive": bool(
            fleet["localConfig"]["interfaces"]
            or fleet["localConfig"]["niches"]
            or fleet["localConfig"].get("modelRatings")
        ),
    }


def quota_impact_report(registry, interface_key, *, caps=None, host=None):
    """Preview affected niches and optimal substitutes for a given interface selector."""
    impacted = affected_niches(registry, interface_key)
    fleet = collect_fleet(registry, caps=caps, host=host)
    all_suggestions = {s["role"]: s for s in suggest_substitutes(registry, fleet, only_impacted=False)}
    enriched = []
    for item in impacted:
        s = all_suggestions.get(item["role"])
        enriched.append({
            **item,
            "primaryActive": s["primaryActive"] if s else False,
            "needsSubstitute": s["needsSubstitute"] if s else False,
            "recommended": s["recommended"] if s else None,
            "capabilityDelta": s["capabilityDelta"] if s else "",
        })
    return enriched


VALID_FAILOVER_REASONS = frozenset({"quota", "transient", "timeout", "stalled"})
_FAILOVER_SELECTOR_RE = re.compile(r"^[\w./:@*+-]+$")


def plan_failover(
    registry,
    *,
    failed,
    reason="quota",
    role=None,
    roles=None,
    caps=None,
    discovered_clis=None,
    local_models=None,
    local_config=None,
    host=None,
    scope="auto",
    seconds=None,
    error_text="",
    light=False,
):
    """Trip a scoped runtime cooldown for a failed interface and compute deterministic replacement targets."""
    from .registry import _caps_object
    from .transport_cli import error_kind

    raw_failed = str(failed or "").strip()
    if not raw_failed or not _FAILOVER_SELECTOR_RE.fullmatch(raw_failed) or ".." in raw_failed:
        raise ValueError(f"Invalid failed interface selector: {failed!r}")
    if "/" in raw_failed:
        raw_ch, raw_model = raw_failed.split("/", 1)
        raw_ch, raw_model = raw_ch.strip(), raw_model.strip()
        if not raw_ch or not raw_model:
            raise ValueError(f"Invalid failed interface selector: {failed!r}")
    else:
        raw_ch, raw_model = raw_failed, "*"

    if "*" in raw_ch:
        raise ValueError(f"Failover requires a concrete channel, not wildcard: {failed!r}")
    canon_ch = canonical_channel(raw_ch, registry)
    if not canon_ch or "*" in canon_ch:
        raise ValueError(f"Failover requires a concrete channel, not wildcard: {failed!r}")

    if reason not in VALID_FAILOVER_REASONS:
        raise ValueError(f"Invalid failover reason {reason!r}; expected one of {sorted(VALID_FAILOVER_REASONS)}")

    effective_reason = reason
    matched_err_line = str(error_text or "")
    if reason in ("timeout", "stalled") and error_text:
        from .transport_cli import error_detail
        detected, err_line, is_struct = error_detail(1, "", str(error_text), is_timeout=True)
        if detected != "quota":
            detected, err_line, is_struct = error_detail(1, str(error_text), "")
        if detected == "quota" and is_struct:
            effective_reason = "quota"
            matched_err_line = err_line or matched_err_line
    elif effective_reason == "quota" and error_text:
        from .transport_cli import error_detail
        _, err_line, _ = error_detail(1, str(error_text), "")
        if err_line:
            matched_err_line = err_line
        elif "\n" in matched_err_line or len(matched_err_line) > 300:
            matched_err_line = ""

    if seconds is not None:
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 < seconds <= 86400:
            raise ValueError("Failover cooldown seconds must be in (0, 86400]")
        cool_secs = float(seconds)
    else:
        parsed_retry = parse_retry_after_seconds(matched_err_line) if effective_reason == "quota" and matched_err_line else None
        if parsed_retry is not None:
            cool_secs = float(parsed_retry)
        else:
            policy_key = "quota" if effective_reason == "quota" else "transient"
            cool_secs = float(registry["policies"]["retryCooldownSeconds"][policy_key])

    # Pre-validate caps, scope, target roles, and impacted roles BEFORE mutating state.json.
    caps_obj = _caps_object(caps) if caps is not None else None

    if scope is not None and scope != "auto":
        from .state import VALID_COOLDOWN_SCOPES
        if scope not in VALID_COOLDOWN_SCOPES:
            raise ValueError(f"Invalid cooldown scope {scope!r}; expected one of {sorted(VALID_COOLDOWN_SCOPES)}")

    requested_roles = []
    if role:
        requested_roles.append(canonical_role(role))
    if roles:
        requested_roles.extend(canonical_role(r) for r in roles)
    for r in requested_roles:
        if r not in registry["roles"]:
            raise ValueError(f"Unknown role: {r}")

    # Resolve driverKind for custom named T3 provider instances (e.g. codex_work with driverKind=codex).
    matched_driver = None
    if caps_obj is not None:
        for p in caps_obj.get("providers", []):
            if str(p.get("providerInstanceId") or "").casefold() == raw_ch.casefold():
                matched_driver = p.get("driverKind")
                break

    if requested_roles:
        target_roles = list(dict.fromkeys(requested_roles))
    else:
        impact_ch = canonical_channel(matched_driver, registry) if matched_driver else canon_ch
        impact_selector = f"{impact_ch}/{raw_model}" if (raw_model != "*" and not raw_model.casefold().startswith("family:")) else f"{impact_ch}/*"
        impacted_roles = [item["role"] for item in affected_niches(registry, impact_selector)]
        core_roles = ["advisor", "builder-deep", "builder-fast", "reviewer-eng", "researcher", "writer", "scanner"]
        target_roles = list(dict.fromkeys([*impacted_roles, *core_roles]))

    cli_id = _infer_cli_for_provider(registry, raw_ch, raw_ch)
    if cli_id not in {row["id"] for row in registry.get("cliCatalog", [])}:
        cli_id = canon_ch or raw_ch
    fam = (
        raw_model.split(":", 1)[1].strip().casefold()
        if raw_model.casefold().startswith("family:")
        else (
            infer_brain_family(raw_model, provider=None, driver=None, cli_id=None, registry=registry)
            if raw_model != "*"
            else None
        )
    )
    if fam in {"unknown", "auto"}:
        fam = None
    failed_cand = {
        "cliId": raw_ch if matched_driver and raw_ch.casefold() != matched_driver.casefold() else cli_id,
        "provider": raw_ch,
        "providerInstanceId": raw_ch,
        **({"driverKind": matched_driver} if matched_driver else {}),
        "model": raw_model,
        **({"brainFamily": fam} if fam else {}),
    }

    cd_info = set_cooldown(
        failed_cand,
        effective_reason,
        cool_secs,
        registry=registry,
        scope=scope,
        note=str(error_text or "")[:200],
    )
    if raw_model != "*" and not raw_model.casefold().startswith("family:"):
        record_outcome(f"{failed_cand['cliId']}/{raw_model}", False, 0, effective_reason)

    updated_state = read_state()
    fleet = with_effective_coordinator(
        registry,
        collect_fleet(
            registry,
            caps=caps,
            discovered_clis=discovered_clis,
            local_models=local_models,
            state=updated_state,
            local_config=local_config,
            host=host,
        ),
        light=light,
    )

    replacements = {}
    degraded_roles = []
    missing_roles = []
    for r in target_roles:
        target, _ = resolve_niche(registry, r, fleet, light=light)
        replacements[r] = target
        if target is None:
            missing_roles.append(r)
        elif target.get("belowCapabilityFloor"):
            degraded_roles.append(r)

    strong_pool = [
        {
            "providerInstanceId": a.get("providerInstanceId"),
            "cliId": a.get("cliId"),
            "model": a.get("model"),
            "brainFamily": a.get("brainFamily"),
            "grade": a.get("grade"),
            "intelligence": a.get("effectiveIntelligence"),
            "inclination": a.get("inclination"),
            "quotaStatus": a.get("quotaStatus"),
        }
        for a in sorted(
            (u for u in fleet["activeAgents"] if not u.get("placeholder") and u.get("grade") in ("S", "A")),
            key=lambda u: (-u.get("effectiveIntelligence", 0), u["key"]),
        )
    ]

    eff_scope = cd_info["scope"]
    if eff_scope == "channel":
        guidance = (
            f"已对通道 {canon_ch}/* 触发账号级熔断（冷却 {int(round(cool_secs))}s，原因：{effective_reason}）；"
            "请立即对同批仍在运行或排队的同通道兄弟任务调用 task_cancel 止损，并直接按 replacements 重派至存活强核（优先主控多模型壳子麾下 S/A 强模）。"
        )
    elif eff_scope == "brainFamily":
        guidance = (
            f"已对 {canon_ch} 下的 {fam or '目标'} 模型家族触发熔断（冷却 {int(round(cool_secs))}s，原因：{effective_reason}），"
            "同壳其他大脑家族（如 Gemini）不受影响；请取消同批未完成的同家族兄弟任务并按 replacements 重派。"
        )
    else:
        guidance = (
            f"已对单模型 {cli_id}/{raw_model} 写入冷却（{int(round(cool_secs))}s，原因：{effective_reason}）；"
            "请按 replacements 重派失败分片。"
        )

    primary_replacement = replacements[target_roles[0]] if len(target_roles) == 1 else None
    all_missing = all(replacements[r] is None for r in target_roles)
    status = "DEGRADED" if (all_missing or (len(target_roles) == 1 and target_roles[0] in degraded_roles)) else "READY"

    return {
        "status": status,
        "failed": {
            "channel": raw_ch,
            "canonicalChannel": canon_ch,
            "cliId": cli_id,
            "model": raw_model,
            "brainFamily": fam,
        },
        "reason": reason,
        "effectiveReason": effective_reason,
        "effectiveScope": eff_scope,
        "cooldownSeconds": int(round(cool_secs)),
        "cooldownKeys": cd_info["keys"],
        "cancelSameChannel": eff_scope in ("channel", "brainFamily"),
        "cancelSameChannelGuidance": guidance,
        "coordinator": fleet.get("coordinator"),
        "primaryReplacement": primary_replacement,
        "replacements": replacements,
        "missingRoles": missing_roles,
        "degradedRoles": degraded_roles,
        "stillAvailableStrongPool": strong_pool,
        "activeCooldowns": active_cooldowns(updated_state),
    }
