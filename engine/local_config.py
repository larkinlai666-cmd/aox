"""Host-local quota status, model capability ratings, and ecological niche substitution configuration."""
import json
import re
import threading
import time

from .state import atomic_json, file_lock, state_dir

SCHEMA = "aox-local-config/4"
VALID_QUOTA_STATUSES = ("available", "limited", "no_quota", "disabled")
VALID_AUTO_UPDATE_MODES = ("notify", "stable", "main", "off")
BLOCKING_STATUSES = frozenset({"no_quota", "disabled"})
VALID_NICHE_MODES = ("fallback", "override")
SPECIAL_KINDS = frozenset({"coordinator-native", "local-worker"})
STATUS_SEVERITY = {"available": 0, "limited": 1, "disabled": 2, "no_quota": 3}

VALID_GRADES = ("S", "A", "B", "C")
GRADE_RANK = {"C": 0, "B": 1, "A": 2, "S": 3}
VALID_COMPLEXITIES = ("low", "medium", "high")
COMPLEXITY_RANK = {"low": 0, "medium": 1, "high": 2}
VALID_TENDENCIES = ("reasoning", "coding", "writing", "search")
VALID_DIMS = VALID_TENDENCIES
_LEGACY_DIM_MAP = {
    "architecture": "reasoning",
    "coding": "coding",
    "writing": "writing",
    "research": "search",
    "search": "search",
}

DEFAULT_ALIASES = {
    "agy": "antigravity",
    "claudeagent": "claude",
    "cursor-grok": "cursor",
    "kimi-code": "kimi",
}

_config_lock = threading.Lock()
_SAFE_TOKEN = re.compile(r"^[\w./:@*+-]+$")


def _aliases(registry=None):
    merged = dict(DEFAULT_ALIASES)
    if registry:
        for k, v in (registry.get("channelAliases") or {}).items():
            merged[str(k).casefold()] = str(v).casefold()
    return merged


def canonical_channel(name, registry=None):
    if not name:
        return ""
    low = str(name).strip().casefold()
    if low == "*":
        return "*"
    return _aliases(registry).get(low, low)


def canonical_role(role):
    if not isinstance(role, str) or not role.strip():
        raise ValueError("Expected a nonempty niche/role name")
    clean = role.strip()
    return "reviewer-eng" if clean == "review" else clean


def _strip_channel_prefix(channel, model, registry=None):
    low_model = str(model).strip().casefold()
    if "/" not in low_model or channel == "*":
        return low_model
    prefix, rest = low_model.split("/", 1)
    if rest and canonical_channel(prefix, registry) == channel:
        return rest
    return low_model


def normalize_interface_key(spec, registry=None):
    """Normalize interface selectors such as 'antigravity/claude-opus-5-5', 'grok', '*/opus'."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Expected a nonempty interface selector")
    raw = spec.strip()
    if not _SAFE_TOKEN.fullmatch(raw):
        raise ValueError(f"Invalid interface selector: {spec!r}")
    if "/" not in raw:
        ch = canonical_channel(raw, registry)
        if ch == "*":
            raise ValueError("Wildcard '*' alone is not a valid interface selector")
        return f"{ch}/*"
    raw_ch, raw_model = raw.split("/", 1)
    ch = canonical_channel(raw_ch, registry)
    model = raw_model.strip()
    if not ch or not model:
        raise ValueError(f"Invalid interface selector: {spec!r}")
    if ch == "*" and model == "*":
        raise ValueError("Wildcard '*/*' is not allowed")
    norm_model = "*" if model == "*" else _strip_channel_prefix(ch, model, registry)
    return f"{ch}/{norm_model}"


def _known_channels(registry=None):
    ch = set(DEFAULT_ALIASES.keys()) | set(DEFAULT_ALIASES.values()) | {"local", "codex", "grok", "kimi", "cursor", "antigravity", "claude"}
    if registry:
        for k, v in (registry.get("channelAliases") or {}).items():
            ch.add(str(k).casefold())
            ch.add(str(v).casefold())
        for row in registry.get("cliCatalog", []):
            for k in ("id", "kind", "driverKind"):
                if row.get(k):
                    ch.add(str(row[k]).casefold())
    return ch


def normalize_rating_key(spec, registry=None):
    """Normalize model rating selector: channel/model, channel/*, or bare model -> */model."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Expected a nonempty model/interface selector")
    raw = spec.strip()
    if not _SAFE_TOKEN.fullmatch(raw):
        raise ValueError(f"Invalid rating selector: {spec!r}")
    if "/" in raw:
        return normalize_interface_key(raw, registry)
    if raw == "*":
        raise ValueError("Wildcard '*' alone is not a valid rating selector")
    low = raw.casefold()
    if low in _known_channels(registry):
        return f"{canonical_channel(low, registry)}/*"
    return f"*/{low}"


def default_local_config():
    return {
        "schema": SCHEMA,
        "updatedAt": None,
        "interfaces": {},
        "niches": {},
        "modelRatings": {},
        "agents": {},
        "preferences": {
            "autoSuggestSubstitutes": True,
            "preferHeterogeneous": True,
            "preserveLimitedForPrimary": True,
            "enforceComplexityGates": True,
            "autoUpdate": "notify",
        },
    }


def _normalize_tendencies_dict(raw, *, allow_legacy=False, allow_empty_legacy=False):
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Rating tendencies must be a nonempty object")
    out = {}
    precedence = {}
    for k, val in raw.items():
        lk = str(k).strip().casefold()
        if allow_legacy and lk == "speed":
            continue
        mapped = _LEGACY_DIM_MAP.get(lk, lk) if allow_legacy else lk
        if mapped not in VALID_TENDENCIES:
            raise ValueError(f"Unknown capability tendency {k!r}; expected one of {VALID_TENDENCIES}")
        if type(val) not in (int, float) or not 0 <= val <= 100:
            raise ValueError(f"Capability tendency {mapped!r} must be between 0 and 100")
        rank = 2 if lk == mapped else 1
        if rank >= precedence.get(mapped, 0):
            out[mapped] = int(val) if float(val).is_integer() else round(float(val), 1)
            precedence[mapped] = rank
    if not out and not allow_empty_legacy:
        raise ValueError(f"Rating tendencies require at least one of {VALID_TENDENCIES}")
    return out


def _sanitize_legacy_rating_entry(entry):
    """Migrate v4.2 legacy `scores` field-by-field and normalize modern `tendencies` keys safely.

    Precedence per dimension is strictly deterministic and order-independent:
      modern `tendencies[dim]` > modern key `scores[dim]` > legacy alias (`scores.architecture`/`scores.research`).
    Invalid individual legacy score fields (e.g. null) are skipped without discarding valid
    constraints like `grade` or `maxComplexity`.
    """
    if not isinstance(entry, dict):
        return None
    cleaned = dict(entry)
    merged_tend = {}
    merged_prec = {}

    raw_scores = cleaned.pop("scores", None)
    if isinstance(raw_scores, dict):
        for k, val in raw_scores.items():
            lk = str(k).strip().casefold()
            if lk == "speed":
                continue
            mapped = _LEGACY_DIM_MAP.get(lk, lk)
            if mapped not in VALID_TENDENCIES:
                continue
            if type(val) not in (int, float) or not 0 <= val <= 100:
                continue
            rank = 2 if lk == mapped else 1
            if rank >= merged_prec.get(mapped, 0):
                merged_tend[mapped] = int(val) if float(val).is_integer() else round(float(val), 1)
                merged_prec[mapped] = rank

    raw_tend = cleaned.get("tendencies")
    if isinstance(raw_tend, dict):
        norm_modern = {}
        for k, val in raw_tend.items():
            lk = str(k).strip().casefold()
            if lk not in VALID_TENDENCIES:
                continue
            if type(val) not in (int, float) or not 0 <= val <= 100:
                continue
            norm_modern[lk] = int(val) if float(val).is_integer() else round(float(val), 1)
        merged_tend.update(norm_modern)
    elif raw_tend is not None:
        cleaned.pop("tendencies", None)

    if merged_tend:
        cleaned["tendencies"] = merged_tend
    else:
        cleaned.pop("tendencies", None)

    has_payload = any(cleaned.get(k) is not None for k in ("intelligence", "grade", "maxComplexity", "tendencies"))
    if not has_payload:
        return None
    return cleaned


def _validate_rating_entry(entry):
    if not isinstance(entry, dict):
        raise ValueError("Model rating entry must be a JSON object")
    has_field = False
    intel = None
    grade = None
    max_c = None
    if "intelligence" in entry and entry["intelligence"] is not None:
        val = entry["intelligence"]
        if type(val) not in (int, float) or not 0 <= val <= 100:
            raise ValueError("Capability intelligence must be between 0 and 100")
        intel = float(val)
        has_field = True
    if "grade" in entry and entry["grade"] is not None:
        if entry["grade"] not in VALID_GRADES:
            raise ValueError(f"Invalid grade {entry['grade']!r}; expected one of {VALID_GRADES}")
        grade = entry["grade"]
        has_field = True
    if "maxComplexity" in entry and entry["maxComplexity"] is not None:
        if entry["maxComplexity"] not in VALID_COMPLEXITIES:
            raise ValueError(f"Invalid maxComplexity {entry['maxComplexity']!r}; expected one of {VALID_COMPLEXITIES}")
        max_c = entry["maxComplexity"]
        has_field = True
    if "tendencies" in entry and entry["tendencies"] is not None:
        _normalize_tendencies_dict(entry["tendencies"], allow_legacy=False)
        has_field = True
    if "scores" in entry and entry["scores"] is not None:
        _normalize_tendencies_dict(entry["scores"], allow_legacy=True, allow_empty_legacy=False)
        has_field = True
    if not has_field:
        raise ValueError("Model rating requires at least one of intelligence, grade, maxComplexity, or tendencies")
    # Reject contradictory grade/maxComplexity/intelligence combinations (M7).
    if grade == "C":
        if max_c is not None and max_c != "low":
            raise ValueError("Contradictory rating: grade 'C' cannot allow maxComplexity above 'low'")
        if intel is not None and intel >= 74:
            raise ValueError("Contradictory rating: grade 'C' cannot pair with intelligence >= 74")
    elif grade == "B":
        if max_c == "high":
            raise ValueError("Contradictory rating: grade 'B' cannot allow maxComplexity 'high'")
        if intel is not None and not (74 <= intel < 85):
            raise ValueError("Contradictory rating: grade 'B' requires 74 <= intelligence < 85")
    elif grade == "A":
        if intel is not None and intel < 84:
            raise ValueError("Contradictory rating: grade 'A' requires intelligence >= 84")
    elif grade == "S":
        if intel is not None and intel < 90:
            raise ValueError("Contradictory rating: grade 'S' requires intelligence >= 90")
    if max_c == "high" and intel is not None and intel < 85:
        raise ValueError("Contradictory rating: maxComplexity 'high' requires intelligence >= 85")
    if max_c == "medium" and intel is not None and intel < 74:
        raise ValueError("Contradictory rating: maxComplexity 'medium' requires intelligence >= 74")


def _validate_substitute(entry, registry=None, role=None, allow_below_floor=False, local_cfg=None):
    if not isinstance(entry, dict):
        raise ValueError("Expected substitute entry to be a JSON object")
    if "allowBelowFloor" in entry and type(entry["allowBelowFloor"]) is not bool:
        raise ValueError("Substitute allowBelowFloor must be a boolean")
    effective_allow = bool(allow_below_floor) or (entry.get("allowBelowFloor") is True)
    kind = entry.get("kind")
    if kind is not None:
        if kind not in SPECIAL_KINDS:
            raise ValueError(f"Unsupported substitute kind: {kind!r}")
        if kind == "local-worker":
            if registry is not None and role and registry["roles"].get(role, {}).get("access") == "write":
                from .registry import PolicyError
                raise PolicyError(f"Read-only substitute 'local-worker' cannot be assigned to writable niche {role!r}")
            if registry is not None and role and not effective_allow:
                complexity = registry["roles"].get(role, {}).get("complexity", "low")
                gate = registry.get("capabilityGates", {}).get(complexity, {})
                if complexity != "low" and not gate.get("allowLocal", False):
                    from .registry import PolicyError
                    raise PolicyError(
                        f"Local zero-token substitute 'local-worker' does not meet {complexity}-complexity gate for niche {role!r} "
                        f"(use --force to explicitly override)"
                    )
            if entry.get("model") is not None:
                if not isinstance(entry["model"], str) or not entry["model"].strip():
                    raise ValueError("Local substitute model must be a nonempty string")
        return
    provider = entry.get("provider")
    model = entry.get("model")
    if not isinstance(provider, str) or not provider.strip():
        raise ValueError("Cloud substitute requires a nonempty provider")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Cloud substitute requires a nonempty model or '*'")
    if "options" in entry and not isinstance(entry["options"], dict):
        raise ValueError("Substitute options must be an object")
    if registry is not None:
        from .registry import PolicyError, check_policy
        cli_id = entry.get("cliId") or _infer_cli_id(provider, registry)
        raw_channels = _channel_variants(provider, cli_id, registry)
        if model == "*":
            policy = registry["policies"]
            if (raw_channels.intersection(policy["forbiddenDrivers"])
                    or raw_channels.intersection(policy["forbiddenCliIds"])
                    or cli_id in policy["forbiddenCliIds"]):
                raise PolicyError(f"Active policy forbids substitute channel: {provider}/{cli_id}")
        else:
            check_policy(registry, provider, cli_id, model)
            if provider != cli_id:
                check_policy(registry, provider, provider, model)
            if role and not effective_allow:
                from .planner import check_model_niche_gate
                cfg = read_local_config() if local_cfg is None else local_cfg
                ok, reason = check_model_niche_gate(
                    registry, role, model=model, provider=provider, cli_id=cli_id, local_config=cfg
                )
                if not ok:
                    raise PolicyError(reason)


def validate_local_config(data, registry=None):
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError(f"Expected {SCHEMA}")
    interfaces = data.get("interfaces", {})
    niches = data.get("niches", {})
    ratings = data.get("modelRatings", {})
    agents = data.get("agents", {})
    prefs = data.get("preferences", {})
    if (not isinstance(interfaces, dict) or not isinstance(niches, dict)
            or not isinstance(ratings, dict) or not isinstance(agents, dict)
            or not isinstance(prefs, dict)):
        raise ValueError("Invalid local_config sections")
    if "autoUpdate" in prefs and prefs["autoUpdate"] not in VALID_AUTO_UPDATE_MODES:
        raise ValueError(f"Invalid autoUpdate preference {prefs['autoUpdate']!r}; expected one of {VALID_AUTO_UPDATE_MODES}")
    for cli_id, entries in agents.items():
        if not isinstance(cli_id, str) or not cli_id.strip() or not _SAFE_TOKEN.fullmatch(cli_id.strip()):
            raise ValueError(f"Invalid agent harness cliId: {cli_id!r}")
        if not isinstance(entries, list):
            raise ValueError(f"Agent model list for {cli_id!r} must be a list")
        for item in entries:
            if not isinstance(item, dict):
                raise ValueError(f"Agent model entry for {cli_id!r} must be a JSON object")
            m = item.get("model")
            if not isinstance(m, str) or not m.strip() or "*" in m or not _SAFE_TOKEN.fullmatch(m.strip()):
                raise ValueError(f"Invalid concrete model ID {m!r} for agent {cli_id!r}")
    for key, entry in interfaces.items():
        normalize_interface_key(key, registry)
        if not isinstance(entry, dict) or entry.get("status") not in VALID_QUOTA_STATUSES:
            raise ValueError(f"Invalid interface quota entry for {key!r}")
    for key, entry in ratings.items():
        normalize_rating_key(key, registry)
        _validate_rating_entry(entry)
    for role, entry in niches.items():
        if registry is not None and role not in registry["roles"]:
            raise ValueError(f"Unknown ecological niche/role: {role!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid niche entry for {role!r}")
        mode = entry.get("mode", "fallback")
        if mode not in VALID_NICHE_MODES:
            raise ValueError(f"Invalid niche mode {mode!r} for {role!r}")
        subs = entry.get("substitutes")
        if not isinstance(subs, list) or not subs:
            raise ValueError(f"Niche {role!r} requires a nonempty substitutes list")
        for sub in subs:
            _validate_substitute(sub, registry=None)
    return data


def config_path():
    return state_dir() / "local_config.json"


def read_local_config():
    base = default_local_config()
    path = config_path()
    if not path.exists():
        return base
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and isinstance(raw.get("modelRatings"), dict):
        migrated_ratings = {}
        for k, v in raw["modelRatings"].items():
            cleaned = _sanitize_legacy_rating_entry(v)
            if cleaned is not None:
                migrated_ratings[k] = cleaned
        raw = dict(raw, modelRatings=migrated_ratings)
    validate_local_config(raw)
    base["updatedAt"] = raw.get("updatedAt")
    base["interfaces"] = dict(raw.get("interfaces", {}))
    base["niches"] = dict(raw.get("niches", {}))
    base["modelRatings"] = dict(raw.get("modelRatings", {}))
    base["agents"] = {k: list(v) for k, v in (raw.get("agents") or {}).items()}
    base["preferences"].update(raw.get("preferences", {}))
    return base


def _update_local_config(mutate):
    folder = state_dir()
    with _config_lock, file_lock(folder / ".local_config.lock"):
        cfg = read_local_config()
        mutate(cfg)
        cfg["updatedAt"] = time.time()
        validate_local_config(cfg)
        atomic_json(folder / "local_config.json", cfg)
        return cfg


def _channel_variants(provider, cli_id=None, registry=None):
    variants = set()
    for val in (provider, cli_id):
        if val:
            variants.add(str(val))
            variants.add(canonical_channel(val, registry))
    if registry:
        canon = {canonical_channel(v, registry) for v in variants if v}
        for row in registry.get("cliCatalog", []):
            row_canons = {canonical_channel(row.get(k), registry) for k in ("id", "kind", "driverKind") if row.get(k)}
            if canon & row_canons:
                for k in ("id", "kind", "driverKind"):
                    if row.get(k):
                        variants.add(row[k])
    return variants


def _infer_provider_and_cli(channel, registry):
    canon = canonical_channel(channel, registry)
    for row in registry.get("cliCatalog", []):
        row_canons = {canonical_channel(row.get(k), registry) for k in ("id", "kind", "driverKind") if row.get(k)}
        if canon in row_canons:
            provider = row.get("driverKind") or (
                "claudeAgent" if row["id"] == "claude" else
                "cursor" if row["id"] == "cursor-grok" else
                "antigravity" if row["id"] == "antigravity" else
                row["id"]
            )
            return provider, row["id"]
    return canon, canon


def _infer_cli_id(provider, registry):
    return _infer_provider_and_cli(provider, registry)[1]


def _registered_full_model(raw_spec, channel, registry):
    """Preserve slash-containing registered model IDs such as 'kimi-code/k3.1-pro'."""
    low = raw_spec.casefold()
    canon = canonical_channel(channel, registry)
    for spec in registry.get("roles", {}).values():
        for cand in spec.get("candidates", []):
            if canonical_channel(cand.get("provider"), registry) == canon and cand.get("model", "").casefold() == low:
                return cand["model"]
    return None


def parse_substitute_spec(spec, registry, note="", role=None, allow_below_floor=False, local_cfg=None):
    """Parse a CLI shorthand or dict into a validated ecological niche substitute entry."""
    if isinstance(spec, dict):
        entry = dict(spec)
        if note and not entry.get("note"):
            entry["note"] = note
        if allow_below_floor:
            entry["allowBelowFloor"] = True
        if not entry.get("kind") and entry.get("provider"):
            prov, cli_id = _infer_provider_and_cli(entry["provider"], registry)
            entry.setdefault("cliId", cli_id)
            if canonical_channel(entry["provider"], registry) == canonical_channel(prov, registry):
                if entry["provider"] not in registry["policies"]["forbiddenCliIds"]:
                    entry["provider"] = prov
        _validate_substitute(entry, registry=registry, role=role, allow_below_floor=allow_below_floor, local_cfg=local_cfg)
        return entry
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Expected nonempty substitute target")
    raw = spec.strip()
    low = raw.casefold()
    if low in {"coordinator-native", "native", "self", "coordinator"}:
        entry = {"kind": "coordinator-native"}
        if note:
            entry["note"] = note
        if allow_below_floor:
            entry["allowBelowFloor"] = True
        _validate_substitute(entry, registry=registry, role=role, allow_below_floor=allow_below_floor, local_cfg=local_cfg)
        return entry
    if low in {"local-worker", "local", "local/*"}:
        entry = {"kind": "local-worker"}
        if note:
            entry["note"] = note
        if allow_below_floor:
            entry["allowBelowFloor"] = True
        _validate_substitute(entry, registry=registry, role=role, allow_below_floor=allow_below_floor, local_cfg=local_cfg)
        return entry
    if low.startswith("local/"):
        model = raw.split("/", 1)[1].strip()
        if not model:
            raise ValueError("Local substitute requires a model name after 'local/'")
        entry = {"kind": "local-worker", "model": model}
        if note:
            entry["note"] = note
        if allow_below_floor:
            entry["allowBelowFloor"] = True
        _validate_substitute(entry, registry=registry, role=role, allow_below_floor=allow_below_floor, local_cfg=local_cfg)
        return entry
    if "/" not in raw:
        ch_raw, model_raw = raw, "*"
    else:
        ch_raw, model_raw = raw.split("/", 1)
    if not _SAFE_TOKEN.fullmatch(raw):
        raise ValueError(f"Invalid substitute target: {spec!r}")
    provider, cli_id = _infer_provider_and_cli(ch_raw, registry)
    full_model = _registered_full_model(raw, ch_raw, registry) if "/" in raw else None
    model = full_model or (model_raw.strip() or "*")
    entry = {"provider": ch_raw if ch_raw in registry["policies"]["forbiddenCliIds"] else provider,
             "cliId": cli_id, "model": model}
    if note:
        entry["note"] = note
    if allow_below_floor:
        entry["allowBelowFloor"] = True
    _validate_substitute(entry, registry=registry, role=role, allow_below_floor=allow_below_floor, local_cfg=local_cfg)
    return entry


def _match_keyed_table(table, *, provider=None, driver=None, cli_id=None, model=None, registry=None, normalizer=normalize_interface_key):
    if not table:
        return [], [], []
    channels = set()
    for val in (provider, driver, cli_id):
        if val and val != "acpRegistry":
            channels.add(str(val).casefold())
            channels.add(canonical_channel(val, registry))

    model_forms = set()
    if model:
        low_m = str(model).strip().casefold()
        model_forms.add(low_m)
        if "/" in low_m:
            prefix, rest = low_m.split("/", 1)
            if rest and (canonical_channel(prefix, registry) in channels or prefix in channels):
                model_forms.add(rest)

    norm_map = {}
    for raw_key, entry in table.items():
        try:
            norm_key = normalizer(raw_key, registry)
        except ValueError:
            norm_key = raw_key.casefold()
        norm_map[norm_key] = (raw_key, entry)

    exact = []
    for ch in sorted(channels):
        for mf in sorted(model_forms):
            hit = norm_map.get(f"{ch}/{mf}")
            if hit:
                exact.append(hit)
    model_wild = []
    for mf in sorted(model_forms):
        hit = norm_map.get(f"*/{mf}")
        if hit:
            model_wild.append(hit)
    channel_wild = []
    for ch in sorted(channels):
        hit = norm_map.get(f"{ch}/*")
        if hit:
            channel_wild.append(hit)
    return exact, model_wild, channel_wild


def interface_status(config, *, provider=None, driver=None, cli_id=None, model=None, registry=None):
    """Resolve effective local quota status with precedence: exact > model wildcard / channel wildcard."""
    exact, model_wild, channel_wild = _match_keyed_table(
        (config or {}).get("interfaces") or {},
        provider=provider, driver=driver, cli_id=cli_id, model=model, registry=registry,
        normalizer=normalize_interface_key,
    )
    if exact:
        raw_key, entry = exact[0]
        return entry["status"], raw_key, entry
    wildcards = [*model_wild, *channel_wild]
    if wildcards:
        raw_key, entry = max(wildcards, key=lambda item: STATUS_SEVERITY.get(item[1]["status"], 0))
        return entry["status"], raw_key, entry
    return "available", None, None


def lookup_model_rating(config, *, provider=None, driver=None, cli_id=None, model=None, registry=None):
    """Resolve local capability rating override: exact channel/model > */model > channel/*."""
    exact, model_wild, channel_wild = _match_keyed_table(
        (config or {}).get("modelRatings") or {},
        provider=provider, driver=driver, cli_id=cli_id, model=model, registry=registry,
        normalizer=normalize_rating_key,
    )
    for bucket in (exact, model_wild, channel_wild):
        if bucket:
            return bucket[0]
    return None, None


def is_interface_blocked(config, *, provider=None, driver=None, cli_id=None, model=None, registry=None):
    status, key, entry = interface_status(config, provider=provider, driver=driver,
                                          cli_id=cli_id, model=model, registry=registry)
    return status in BLOCKING_STATUSES, status, key, entry


def affected_niches(registry, interface_key):
    """Return all ecological niches where the given interface selector matches a registered candidate."""
    norm_key = normalize_interface_key(interface_key, registry)
    fake_cfg = {"interfaces": {norm_key: {"status": "no_quota"}}}
    impacted = []
    for role, spec in registry["roles"].items():
        matched_models = []
        for c in spec.get("candidates", []):
            blocked, _, _, _ = is_interface_blocked(
                fake_cfg, provider=c.get("provider"), cli_id=c.get("cliId"),
                model=c.get("model"), registry=registry,
            )
            if blocked:
                matched_models.append(c["model"])
        if matched_models:
            primary_hit = bool(spec.get("candidates")) and is_interface_blocked(
                fake_cfg, provider=spec["candidates"][0].get("provider"),
                cli_id=spec["candidates"][0].get("cliId"),
                model=spec["candidates"][0].get("model"), registry=registry,
            )[0]
            impacted.append({
                "role": role,
                "title": spec.get("title", role),
                "primaryImpacted": primary_hit,
                "matchedModels": matched_models,
            })
    return impacted


def set_interface_quota(interface, status, *, reason="", registry=None):
    if status not in VALID_QUOTA_STATUSES:
        raise ValueError(f"Quota status must be one of {VALID_QUOTA_STATUSES}")
    key = normalize_interface_key(interface, registry)

    def mutate(cfg):
        cfg["interfaces"][key] = {
            "status": status,
            "reason": str(reason or "").strip(),
            "updatedAt": time.time(),
        }

    cfg = _update_local_config(mutate)
    return key, cfg


def clear_interface_quota(interface, *, registry=None):
    key = normalize_interface_key(interface, registry)
    removed = []

    def mutate(cfg):
        for existing in list(cfg["interfaces"]):
            try:
                norm = normalize_interface_key(existing, registry)
            except ValueError:
                norm = existing.casefold()
            if norm == key or existing == interface:
                cfg["interfaces"].pop(existing, None)
                removed.append(existing)

    cfg = _update_local_config(mutate)
    return removed, cfg


def set_model_rating(target, *, intelligence=None, grade=None, max_complexity=None, tendencies=None, scores=None, reason="", registry=None):
    key = normalize_rating_key(target, registry)
    entry = {"updatedAt": time.time()}
    if intelligence is not None:
        if type(intelligence) not in (int, float) or not 0 <= intelligence <= 100:
            raise ValueError("Capability intelligence must be between 0 and 100")
        entry["intelligence"] = int(intelligence) if float(intelligence).is_integer() else round(float(intelligence), 1)
    if grade is not None:
        entry["grade"] = str(grade).strip().upper()
    if max_complexity is not None:
        entry["maxComplexity"] = str(max_complexity).strip().casefold()
    if tendencies is not None and scores is not None:
        raise ValueError("Specify either tendencies or legacy scores, not both")
    if tendencies is not None:
        entry["tendencies"] = _normalize_tendencies_dict(tendencies, allow_legacy=False)
    elif scores is not None:
        entry["tendencies"] = _normalize_tendencies_dict(scores, allow_legacy=True, allow_empty_legacy=False)
    if reason:
        entry["reason"] = str(reason).strip()
    _validate_rating_entry(entry)

    def mutate(cfg):
        cfg["modelRatings"][key] = entry

    cfg = _update_local_config(mutate)
    return key, entry, cfg


def clear_model_rating(target, *, registry=None):
    key = normalize_rating_key(target, registry)
    removed = []

    def mutate(cfg):
        for existing in list(cfg["modelRatings"]):
            try:
                norm = normalize_rating_key(existing, registry)
            except ValueError:
                norm = existing.casefold()
            if norm == key or existing == target:
                cfg["modelRatings"].pop(existing, None)
                removed.append(existing)

    cfg = _update_local_config(mutate)
    return removed, cfg


def set_niche_substitutes(role, substitutes, *, mode="fallback", note="", allow_below_floor=False, registry=None):
    from .registry import load_registry
    reg = load_registry() if registry is None else registry
    role = canonical_role(role)
    if role not in reg["roles"]:
        raise ValueError(f"Unknown ecological niche/role: {role!r}")
    if mode not in VALID_NICHE_MODES:
        raise ValueError(f"Niche mode must be one of {VALID_NICHE_MODES}")
    if not substitutes:
        raise ValueError("Expected at least one substitute target")
    current_cfg = read_local_config()
    parsed = [
        parse_substitute_spec(
            item, reg, note=note if i == 0 else "", role=role,
            allow_below_floor=allow_below_floor, local_cfg=current_cfg,
        )
        for i, item in enumerate(substitutes)
    ]

    def mutate(cfg):
        cfg["niches"][role] = {
            "mode": mode,
            "substitutes": parsed,
            "updatedAt": time.time(),
        }

    cfg = _update_local_config(mutate)
    return role, cfg["niches"][role], cfg


def apply_niche_substitutes_batch(bindings, *, mode="fallback", force=False, allow_below_floor=False, registry=None):
    """Atomically apply multiple niche substitute bindings, checking existing entries inside the lock."""
    from .registry import load_registry
    reg = load_registry() if registry is None else registry
    if mode not in VALID_NICHE_MODES:
        raise ValueError(f"Niche mode must be one of {VALID_NICHE_MODES}")
    current_cfg = read_local_config()
    prepared = []
    for role_raw, subs in bindings.items():
        role = canonical_role(role_raw)
        if role not in reg["roles"] or not subs:
            continue
        parsed = [
            parse_substitute_spec(
                item, reg, role=role, allow_below_floor=allow_below_floor, local_cfg=current_cfg
            )
            for item in subs
        ]
        prepared.append((role, parsed))

    applied = {}

    def mutate(cfg):
        now = time.time()
        for role, parsed in prepared:
            if role in cfg["niches"] and not force:
                continue
            cfg["niches"][role] = {"mode": mode, "substitutes": parsed, "updatedAt": now}
            applied[role] = cfg["niches"][role]

    cfg = _update_local_config(mutate)
    return applied, cfg


def clear_niche_substitutes(role):
    role = canonical_role(role)
    existed = [False]

    def mutate(cfg):
        existed[0] = cfg["niches"].pop(role, None) is not None

    cfg = _update_local_config(mutate)
    return existed[0], cfg


def registered_agent_models(local_cfg, cli_id=None):
    """Return host-local registered models for multi-model ACP/CLI harnesses (e.g. opencode, dsh)."""
    agents = (local_cfg or {}).get("agents") or {}
    if cli_id is not None:
        return list(agents.get(cli_id, []))
    return {k: list(v) for k, v in agents.items() if v}


def add_agent_models(cli_id, models, *, note="", registry=None):
    """Register one or more concrete model IDs hosted behind an installed CLI/ACP harness (e.g. opencode)."""
    from .registry import check_policy, load_registry
    reg = load_registry() if registry is None else registry
    cid = str(cli_id or "").strip().casefold()
    catalog = {row["id"]: row for row in reg.get("cliCatalog", [])}
    if cid not in catalog:
        raise ValueError(f"Unknown CLI/ACP agent harness {cli_id!r}; expected one of {sorted(catalog)}")
    row = catalog[cid]
    driver = row.get("driverKind", row["kind"])
    clean_models = []
    for raw in models:
        m = str(raw or "").strip()
        if not m or "*" in m or not _SAFE_TOKEN.fullmatch(m):
            raise ValueError(f"Invalid concrete model ID {raw!r} for agent {cid!r}")
        check_policy(reg, driver, cid, m)
        if cid != driver:
            check_policy(reg, cid, cid, m)
        if not any(x.casefold() == m.casefold() for x in clean_models):
            clean_models.append(m)
    if not clean_models:
        raise ValueError("Expected at least one model ID")

    def mutate(cfg):
        now = time.time()
        existing = list(cfg.setdefault("agents", {}).get(cid, []))
        for m in clean_models:
            entry = {"model": m, "note": str(note or "").strip(), "updatedAt": now}
            idx = next((i for i, item in enumerate(existing) if item["model"].casefold() == m.casefold()), None)
            if idx is None:
                existing.append(entry)
            else:
                existing[idx] = entry
        cfg["agents"][cid] = existing

    cfg = _update_local_config(mutate)
    return cid, list(cfg["agents"][cid]), cfg


def remove_agent_model(cli_id, model, *, registry=None):
    cid = str(cli_id or "").strip().casefold()
    target = str(model or "").strip().casefold()
    removed = [False]

    def mutate(cfg):
        items = list(cfg.setdefault("agents", {}).get(cid, []))
        kept = [item for item in items if item["model"].casefold() != target]
        removed[0] = len(kept) != len(items)
        if kept:
            cfg["agents"][cid] = kept
        else:
            cfg["agents"].pop(cid, None)

    cfg = _update_local_config(mutate)
    return cid, removed[0], cfg


def clear_agent_models(cli_id, *, registry=None):
    cid = str(cli_id or "").strip().casefold()
    existed = [False]

    def mutate(cfg):
        existed[0] = cfg.setdefault("agents", {}).pop(cid, None) is not None

    cfg = _update_local_config(mutate)
    return cid, existed[0], cfg


def set_auto_update_mode(mode):
    if mode not in VALID_AUTO_UPDATE_MODES:
        raise ValueError(f"autoUpdate mode must be one of {VALID_AUTO_UPDATE_MODES}")

    def mutate(cfg):
        cfg.setdefault("preferences", {})["autoUpdate"] = mode

    cfg = _update_local_config(mutate)
    return mode, cfg


def reset_local_config():
    folder = state_dir()
    with _config_lock, file_lock(folder / ".local_config.lock"):
        (folder / "local_config.json").unlink(missing_ok=True)
    return default_local_config()
