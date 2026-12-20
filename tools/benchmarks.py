"""Zero-dependency external benchmark fetcher, normalizer, and host-local cache.

Pulls objective intelligence & capability tendency signals from three official,
zero-auth public sources:
  1. Epoch AI ECI (https://epoch.ai/data/eci_scores.csv) -> Pure-model intelligence backbone
  2. LMArena official HF dataset (lmarena-ai/leaderboard-dataset) -> 4 converged tendencies
     (reasoning, coding, writing, search) + fast coverage for newly released frontier models
  3. Harbor Terminal-Bench 4.1.0 (harbor-framework/terminal-bench) -> Real-world
     (CLI Agent + Model) execution accuracy for coding/engineering work.

Runtime planning/dispatch NEVER makes external benchmark network calls; it reads
host-local benchmark_cache.json (outside Git and cloud-sync directories) and falls
back to the bundled registry snapshot when offline or stale.
"""
import concurrent.futures
import csv
import io
import json
import math
import os
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request

from engine.state import atomic_json, file_lock, state_dir

SCHEMA = "aox-benchmarks/3"
CACHE_FILE = "benchmark_cache.json"
LOCK_FILE = ".benchmark_cache.lock"
DEFAULT_TTL_DAYS = 7
USER_AGENT = "aox-benchmarks/1.0"

EPOCH_ECI_URL = "https://epoch.ai/data/eci_scores.csv"
HF_FILTER_BASE = "https://datasets-server.huggingface.co/filter"
LMARENA_DATASET = "lmarena-ai/leaderboard-dataset"
TBENCH_SUBMISSIONS_URL = "https://api.github.com/repos/harbor-framework/terminal-bench/contents/leaderboard/submissions"
TBENCH_RAW_HOST = "raw.githubusercontent.com"
TBENCH_RAW_PATH_PREFIX = "/harbor-framework/terminal-bench/"
TBENCH_RAW_SUBMISSIONS_SEG = "/leaderboard/submissions/"
TBENCH_VERSION_TOKEN = "-4-1-0-"

AGENT_CHANNEL_MAP = {
    "codex": "codex",
    "antigravity-cli": "antigravity",
    "antigravity": "antigravity",
    "agy": "antigravity",
    "claude-code": "claude",
    "claude": "claude",
    "claudeagent": "claude",
    "grok-build": "grok",
    "grok": "grok",
    "cursor": "cursor",
    "cursor-cli": "cursor",
    "cursor-grok": "cursor",
    "kimi": "kimi",
    "kimi-code": "kimi",
    "kimi-cli": "kimi",
    "opencode": "opencode",
    "dsh": "dsh",
}

# 7 compact slices from LMArena to feed the 4 converged tendencies (reasoning, coding, writing, search).
LMARENA_TRACKS = (
    {"id": "agent_capability", "config": "agent_capability", "where": "\"category\"='overall'", "field": "index_score", "slope": 0.06, "trait": "coding", "weight": 1.3},
    {"id": "webdev", "config": "webdev", "where": "\"category\"='overall'", "field": "rating", "slope": 0.09, "trait": "coding", "weight": 1.0},
    {"id": "text_coding", "config": "text", "where": "\"category\"='coding'", "field": "rating", "slope": 0.25, "trait": "coding", "weight": 1.0},
    {"id": "text_hard_prompts", "config": "text", "where": "\"category\"='hard_prompts'", "field": "rating", "slope": 0.25, "trait": "reasoning", "weight": 1.0},
    {"id": "text_creative_writing", "config": "text", "where": "\"category\"='creative_writing'", "field": "rating", "slope": 0.22, "trait": "writing", "weight": 1.0},
    {"id": "search", "config": "search", "where": "\"category\"='overall'", "field": "rating", "slope": 0.20, "trait": "search", "weight": 1.2},
    {"id": "search_factuality", "config": "search_factuality", "where": "\"category\"='overall'", "field": "rating", "slope": 0.20, "trait": "search", "weight": 1.0},
)

CORE_TENDENCIES = ("reasoning", "coding", "writing")
VALID_TENDENCIES = ("reasoning", "coding", "writing", "search")

_SAFE_PAREN_TOKEN = (
    r"(?:max|xhigh|high|medium|low|minimal|thinking|reasoning|search|grounding|preview|beta|"
    r"\d+k|effort[^,)]*|hosted[^,)]*|202\d(?:[-/]?\d{2}){1,2}|[a-z]{3}\s+\d{4}|\d{4})"
)
_EFFORT_PARENS_RE = re.compile(
    rf"\s*\({_SAFE_PAREN_TOKEN}(?:\s*,\s*{_SAFE_PAREN_TOKEN})*\)\s*",
    re.I,
)
_TRAILING_DATE_RE = re.compile(r"(?:[-_\s](?:202\d(?:[-_]?\d{2}){1,2}|\d{4}))+$")
_TRAILING_EFFORT_RE = re.compile(r"(?:[-_](?:xhigh|latest|preview|exp))+$", re.I)
_VERSION_DASH_RE = re.compile(r"(?<=\d)-(?=\d+(?:$|[^0-9bmk]))", re.I)
_WEAK_VARIANT_RE = re.compile(
    r"(?:distill|[-_:@](?:mini|nano|micro|tiny|lite|small)(?:$|[-_:@])|"
    r"[-_:@](?:0\.\d+|[1-9](?:\.\d+)?|1[0-4](?:\.\d+)?)b(?:$|[-_:@]))",
    re.I,
)
_CHANNEL_PREFIXES = frozenset({
    "openai", "anthropic", "google", "gemini", "xai", "moonshot", "moonshotai", "alibaba", "deepseek",
    "meta", "dashscope", "openrouter", "bedrock", "fireworks", "tencent", "xiaomi", "z-ai",
    "mistralai", "nvidia", "minimax", "thinkingmachines", "reflection",
    "codex", "antigravity", "antigravity-cli", "agy", "claude", "claude-code", "claudeagent",
    "cursor", "cursor-grok", "grok", "grok-build", "kimi", "kimi-code", "local",
})


def canonical_agent_channel(agent_name):
    low = str(agent_name or "").strip().casefold()
    if not low:
        return ""
    return AGENT_CHANNEL_MAP.get(low, low)


def cache_path():
    return state_dir() / CACHE_FILE


def _lock_path():
    return state_dir() / LOCK_FILE


def _valid_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _clamp(value, lo=0.0, hi=100.0):
    if not _valid_number(value):
        raise ValueError(f"Non-finite benchmark metric: {value!r}")
    return round(max(lo, min(hi, float(value))), 1)


def _strip_effort_and_dates(name):
    s = str(name or "").strip()
    # Strip trailing :latest tag while keeping parameter tags like :32b -> -32b
    s = re.sub(r":latest$", "", s, flags=re.I)
    s = re.sub(r":([0-9]+(?:\.[0-9]+)?b)\b", r"-\1", s, flags=re.I)
    # Remove known effort/date parentheticals repeatedly
    prev = None
    while prev != s:
        prev = s
        s = _EFFORT_PARENS_RE.sub(" ", s).strip()
    return s


def canonical_model_slug(raw_name, *, channel=None):
    """Normalize diverse provider/benchmark model names into a deterministic lookup slug.

    Preserves weakening/size tokens (mini, lite, flash, distill, 7b, 32b, etc.) so weak
    variants NEVER collide with flagship models.
    """
    s = _strip_effort_and_dates(raw_name).casefold()
    while "/" in s:
        prefix, rest = s.split("/", 1)
        if rest and (prefix in _CHANNEL_PREFIXES or (channel and prefix == str(channel).casefold())):
            s = rest
        else:
            break
    s = re.sub(r"^global\.", "", s)
    s = re.sub(r"[\s_]+", "-", s)
    s = re.sub(r"[^a-z0-9.\-+]+", "-", s)
    s = re.sub(r"-{2,}", "-", s).strip("-")

    # Strip trailing effort/preview tags and release dates BEFORE version-dash unification
    # so claude-opus-5-5-20260910 / gpt-6.3-astra-2026-09-10 / grok-4.7-0902-preview stay clean.
    s = _TRAILING_EFFORT_RE.sub("", s)
    s = re.sub(r"-202\d[-_]?(?:0[1-9]|1[0-2])(?:[-_]?(?:0[1-9]|[12]\d|3[01]))?$", "", s)
    s = re.sub(r"-(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])$", "", s)
    s = _TRAILING_EFFORT_RE.sub("", s)

    # Unify version dashes (claude-opus-5-5 -> claude-opus-5.5, gpt-6-3-astra -> gpt-6.3-astra)
    # while preserving parameter counts like 32b.
    s = _VERSION_DASH_RE.sub(".", s)

    # Normalize common brand/version spacing variants
    s = re.sub(r"^qwen(\d)", r"qwen-\1", s)
    s = re.sub(r"^glm(\d)", r"glm-\1", s)
    s = re.sub(r"^claude-(\d+(?:\.\d+)?)-(opus|sonnet|haiku|fable)$", r"claude-\2-\1", s)
    # Kimi shorthand in ACP/CLI (e.g. kimi-code/k3.1-pro -> kimi-k3.1-pro)
    if re.fullmatch(r"k\d+(?:\.\d+)?(?:-[a-z0-9.]+)?", s):
        s = f"kimi-{s}"

    s = re.sub(r"-{2,}", "-", s).strip("-")
    return s


def _normalize_scale(value, anchor, slope, anchor_score=97.5):
    """Map raw benchmark metric to 0-100 anchored to current frontier (top-3 median)."""
    if value >= anchor:
        # Gently reward clear #1 above top-3 median without crushing #2/#3
        return _clamp(anchor_score + (value - anchor) * (slope * 0.5), 0.0, 100.0)
    return _clamp(anchor_score - (anchor - value) * slope, 0.0, 100.0)


def derive_grade(intelligence):
    if intelligence >= 90:
        return "S"
    if intelligence >= 84:
        return "A"
    if intelligence >= 74:
        return "B"
    return "C"


def derive_max_complexity(intelligence, grade=None):
    g = grade or derive_grade(intelligence)
    if g in ("S", "A") and intelligence >= 85:
        return "high"
    if g in ("A", "B") and intelligence >= 74:
        return "medium"
    return "low"


def derive_inclination(tendencies, *, measured_traits=None):
    """Converge tendency scores into 1-2 intuitive inclination labels (or ['balanced']).

    When `measured_traits` is provided and `search` is NOT measured/explicitly calibrated,
    `search` is excluded from standout inclination labels so unmeasured backfills never
    create false `search` specialty tags (even after coding overlays shift averages).
    """
    include_search = measured_traits is None or "search" in measured_traits
    dims = VALID_TENDENCIES if include_search else CORE_TENDENCIES
    vals = {k: float(tendencies.get(k, 0)) for k in dims}
    avg = sum(vals.values()) / len(dims)
    ranked = sorted(vals.items(), key=lambda item: (-item[1], VALID_TENDENCIES.index(item[0])))
    standout = [k for k, v in ranked if v >= avg + 2.0][:2]
    return standout if standout else ["balanced"]


def _has_unsafe_path_segments(path):
    for candidate in (path, urllib.parse.unquote(path)):
        if "\\" in candidate:
            return True
        if any(seg in (".", "..") for seg in candidate.split("/")):
            return True
    return False


def _is_valid_tbench_listing_url(url):
    try:
        parsed = urllib.parse.urlsplit(str(url or "").strip())
    except ValueError:
        return False
    path = parsed.path or ""
    if _has_unsafe_path_segments(path):
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname == "api.github.com"
        and path.startswith("/repos/harbor-framework/terminal-bench/contents/leaderboard/submissions")
    )


def _is_valid_tbench_url(url):
    try:
        parsed = urllib.parse.urlsplit(str(url or "").strip())
    except ValueError:
        return False
    if parsed.scheme != "https" or parsed.hostname != TBENCH_RAW_HOST:
        return False
    path = parsed.path or ""
    if _has_unsafe_path_segments(path):
        return False
    if not path.startswith(TBENCH_RAW_PATH_PREFIX) or TBENCH_RAW_SUBMISSIONS_SEG not in path:
        return False
    filename = path.rsplit("/", 1)[-1]
    return TBENCH_VERSION_TOKEN in filename and filename.endswith(".json")


class _ValidatingRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, validator):
        self._validator = validator

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        if not self._validator(resolved):
            raise ValueError(f"Blocked unexpected redirect hop: {resolved}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _http_get(url, timeout=20, validate_final_url=None):
    if validate_final_url is not None and not validate_final_url(url):
        raise ValueError(f"Blocked invalid initial URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json, text/csv, */*"})
    opener = (
        urllib.request.build_opener(_ValidatingRedirectHandler(validate_final_url))
        if validate_final_url is not None
        else urllib.request.build_opener()
    )
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        if validate_final_url is not None and not validate_final_url(final_url):
            raise ValueError(f"Blocked unexpected redirect target: {final_url}")
        return resp.read().decode("utf-8", errors="replace")


def fetch_epoch_eci(timeout=20, fetcher=_http_get):
    """Fetch Epoch AI ECI CSV and return raw per-slug records + metadata."""
    text = fetcher(EPOCH_ECI_URL, timeout=timeout)
    rows = list(csv.DictReader(io.StringIO(text)))
    parsed = []
    dates = []
    for row in rows:
        name = (row.get("Model") or row.get("Display name") or "").strip()
        raw_val = (row.get("eci") or "").strip()
        if not name or not raw_val:
            continue
        try:
            eci = float(raw_val)
        except ValueError:
            continue
        if not math.isfinite(eci):
            continue
        date = (row.get("date") or "").strip()
        if date:
            dates.append(date)
        parsed.append({"rawName": name, "slug": canonical_model_slug(name), "eci": eci, "date": date, "org": (row.get("Organization") or "").strip()})

    if not parsed:
        raise ValueError("Epoch ECI CSV returned zero valid rows")

    top_vals = sorted((r["eci"] for r in parsed), reverse=True)[:3]
    anchor = statistics.median(top_vals)
    # Keep per-slug best (latest/highest) entry
    by_slug = {}
    for row in parsed:
        slug = row["slug"]
        if not slug:
            continue
        norm = _normalize_scale(row["eci"], anchor, slope=1.5, anchor_score=98.0)
        prev = by_slug.get(slug)
        if prev is None or (row["eci"] > prev["raw"] and not _WEAK_VARIANT_RE.search(row["rawName"])):
            by_slug[slug] = {
                "raw": round(row["eci"], 2),
                "norm": norm,
                "rawName": row["rawName"],
                "date": row["date"],
                "org": row["org"],
            }

    return {
        "source": "epoch-eci",
        "url": EPOCH_ECI_URL,
        "publishDate": max(dates) if dates else "",
        "anchor": round(anchor, 2),
        "count": len(by_slug),
        "models": by_slug,
    }


def _fetch_lmarena_track(track, *, timeout=20, page_size=100, max_rows=200, fetcher=_http_get):
    rows = []
    offset = 0
    while offset < max_rows:
        q = urllib.parse.urlencode({
            "dataset": LMARENA_DATASET,
            "config": track["config"],
            "split": "latest",
            "where": track["where"],
            "offset": offset,
            "length": min(page_size, max_rows - offset),
        })
        payload = json.loads(fetcher(f"{HF_FILTER_BASE}?{q}", timeout=timeout))
        batch = payload.get("rows") or []
        if not batch:
            break
        rows.extend(item.get("row") or {} for item in batch)
        total = payload.get("num_rows_total") or 0
        offset += len(batch)
        if offset >= total or len(batch) < page_size:
            break

    field = track["field"]
    valid = []
    dates = []
    for r in rows:
        name = (r.get("model_name") or "").strip()
        val = r.get(field)
        if not name or not _valid_number(val):
            continue
        date = str(r.get("leaderboard_publish_date") or "").strip()
        if date:
            dates.append(date)
        valid.append({"rawName": name, "slug": canonical_model_slug(name), "val": float(val), "rank": r.get("rank"), "date": date})

    if not valid:
        raise ValueError(f"LMArena track {track['id']} returned zero valid rows")

    top_vals = sorted((r["val"] for r in valid), reverse=True)[:3]
    anchor = statistics.median(top_vals)
    by_slug = {}
    for r in valid:
        slug = r["slug"]
        if not slug:
            continue
        norm = _normalize_scale(r["val"], anchor, slope=track["slope"], anchor_score=97.5)
        prev = by_slug.get(slug)
        if prev is None or r["val"] > prev["raw"]:
            by_slug[slug] = {
                "raw": round(r["val"], 2),
                "norm": norm,
                "rank": int(r["rank"]) if _valid_number(r.get("rank")) else None,
                "rawName": r["rawName"],
                "date": r["date"],
            }

    return {
        "track": track["id"],
        "trait": track["trait"],
        "weight": track["weight"],
        "publishDate": max(dates) if dates else "",
        "anchor": round(anchor, 2),
        "count": len(by_slug),
        "models": by_slug,
    }


def fetch_lmarena(timeout=20, fetcher=_http_get):
    """Fetch the 7 compact LMArena tracks concurrently to feed reasoning, coding, writing, and search."""
    tracks = {}
    errors = {}
    dates = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(LMARENA_TRACKS)) as pool:
        futs = {pool.submit(_fetch_lmarena_track, spec, timeout=timeout, fetcher=fetcher): spec for spec in LMARENA_TRACKS}
        for fut, spec in futs.items():
            try:
                data = fut.result()
                tracks[spec["id"]] = data
                if data["publishDate"]:
                    dates.append(data["publishDate"])
            except Exception as exc:
                errors[spec["id"]] = str(exc)
    if not tracks:
        raise RuntimeError(f"All LMArena tracks failed: {errors}")
    return {
        "source": "lmarena",
        "dataset": LMARENA_DATASET,
        "publishDate": max(dates) if dates else "",
        "tracks": tracks,
        "errors": errors,
    }


def fetch_terminal_bench(timeout=20, fetcher=_http_get):
    """Fetch official Harbor Terminal-Bench 4.1.0 (agent + model) execution leaderboard."""
    if fetcher is _http_get:
        listing_text = fetcher(TBENCH_SUBMISSIONS_URL, timeout=timeout, validate_final_url=_is_valid_tbench_listing_url)
    else:
        listing_text = fetcher(TBENCH_SUBMISSIONS_URL, timeout=timeout)
    listing = json.loads(listing_text)
    if not isinstance(listing, list):
        raise ValueError("Terminal-Bench submissions listing must be a JSON array")
    entries = [
        x for x in listing
        if isinstance(x, dict)
        and TBENCH_VERSION_TOKEN in str(x.get("name", ""))
        and str(x.get("name", "")).endswith(".json")
    ]
    urls = []
    for item in entries:
        raw_url = item.get("download_url")
        if not isinstance(raw_url, str):
            continue
        url = raw_url.strip()
        if _is_valid_tbench_url(url):
            urls.append(url)
    if not urls:
        raise ValueError("Terminal-Bench 4.1.0 returned zero valid official submission URLs")

    parsed = []
    dates = []
    errors = []

    def _pull(u):
        if fetcher is _http_get:
            raw = fetcher(u, timeout=timeout, validate_final_url=_is_valid_tbench_url)
        else:
            raw = fetcher(u, timeout=timeout)
        return json.loads(raw)

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(urls))) as pool:
        futs = {pool.submit(_pull, u): u for u in urls}
        for fut, u in futs.items():
            try:
                doc = fut.result()
                if not isinstance(doc, dict):
                    errors.append(f"{u.rsplit('/', 1)[-1]}: submission payload must be a JSON object")
                    continue
                sf = doc.get("source_filter")
                mt = doc.get("metrics")
                md = doc.get("metadata")
                if not isinstance(sf, dict) or not isinstance(mt, dict):
                    errors.append(f"{u.rsplit('/', 1)[-1]}: invalid source_filter or metrics object")
                    continue
                md = md if isinstance(md, dict) else {}
                raw_agent_val = sf.get("agent")
                raw_model_val = sf.get("model_name")
                if not isinstance(raw_agent_val, str) or not isinstance(raw_model_val, str):
                    errors.append(f"{u.rsplit('/', 1)[-1]}: agent and model_name must be strings")
                    continue
                raw_agent = raw_agent_val.strip()
                raw_model = raw_model_val.strip()
                acc = mt.get("accuracy")
                if not raw_agent or not raw_model or not _valid_number(acc) or not (0 <= acc <= 100):
                    continue
                slug = canonical_model_slug(raw_model)
                if not slug or slug in {"none", "null", "unknown"}:
                    continue
                agent_ch = canonical_agent_channel(raw_agent)
                if not agent_ch:
                    continue
                raw_date = md.get("date")
                date = raw_date.strip() if isinstance(raw_date, str) else ""
                if date:
                    dates.append(date)
                parsed.append({
                    "agent": agent_ch,
                    "rawAgent": raw_agent,
                    "rawModel": raw_model,
                    "slug": slug,
                    "accuracy": float(acc),
                    "date": date,
                })
            except Exception as exc:
                errors.append(f"{u.rsplit('/', 1)[-1]}: {exc}")
                continue

    if not parsed:
        raise ValueError("Terminal-Bench 4.1.0 returned zero valid scored submissions")

    top_vals = sorted((r["accuracy"] for r in parsed), reverse=True)[:3]
    anchor = statistics.median(top_vals)
    by_pair = {}
    unique_models = set()
    for row in parsed:
        norm = _normalize_scale(row["accuracy"], anchor, slope=1.0, anchor_score=98.0)
        pair_key = f"{row['agent']}/{row['slug']}"
        unique_models.add(row["slug"])
        prev_pair = by_pair.get(pair_key)
        if prev_pair is None or row["accuracy"] > prev_pair["raw"]:
            by_pair[pair_key] = {
                "agent": row["agent"],
                "rawAgent": row["rawAgent"],
                "modelSlug": row["slug"],
                "rawModel": row["rawModel"],
                "raw": round(row["accuracy"], 2),
                "norm": norm,
                "date": row["date"],
            }

    return {
        "source": "terminal-bench",
        "url": TBENCH_SUBMISSIONS_URL,
        "publishDate": max(dates) if dates else "",
        "anchor": round(anchor, 2),
        "count": len(unique_models),
        "pairCount": len(by_pair),
        "pairs": by_pair,
        "errors": errors[:5],
    }


def compile_benchmark_snapshot(epoch_data=None, lmarena_data=None, tbench_data=None, *, fetched_at=None):
    """Fuse pure-model sources (Epoch ECI + LMArena) and keep Terminal-Bench strictly isolated in agentModels."""
    fetched_ts = int(time.time()) if fetched_at is None else int(fetched_at)
    epoch_models = (epoch_data or {}).get("models") or {}
    lm_tracks = (lmarena_data or {}).get("tracks") or {}
    tb_pairs = (tbench_data or {}).get("pairs") or {}

    # Pure-model layer is built ONLY from Epoch ECI + LMArena so Terminal-Bench (agent+model)
    # execution records NEVER leak into pure-model intelligence, reasoning, writing, or other channels.
    all_slugs = set(epoch_models.keys())
    for tr in lm_tracks.values():
        all_slugs.update(tr.get("models", {}).keys())

    compiled = {}
    lm_coding_by_slug = {}
    for slug in sorted(all_slugs):
        eci = epoch_models.get(slug)
        trait_buckets = {t: [] for t in VALID_TENDENCIES}
        raw_sources = {}
        display_name = eci["rawName"] if eci else ""
        dates = []

        if eci:
            raw_sources["epochEci"] = eci["raw"]
            if eci.get("date"):
                dates.append(eci["date"])

        for tid, tr in lm_tracks.items():
            hit = tr.get("models", {}).get(slug)
            if not hit:
                continue
            if not display_name:
                display_name = hit["rawName"]
            trait_buckets[tr["trait"]].append((hit["norm"], tr["weight"]))
            raw_sources[f"lm_{tid}"] = hit["raw"]
            if hit.get("date"):
                dates.append(hit["date"])

        lm_traits = {}
        for trait, pairs in trait_buckets.items():
            if pairs:
                wsum = sum(w for _, w in pairs)
                lm_traits[trait] = round(sum(v * w for v, w in pairs) / wsum, 1)
        if "coding" in lm_traits:
            lm_coding_by_slug[slug] = lm_traits["coding"]

        # Converged Intelligence: objective Epoch ECI backbone (70%) + core LMArena composite (30%).
        # Search Arena tracks feed the `search` tendency ONLY so search-only wrappers (absent from
        # Epoch ECI and core LMArena reasoning/coding/writing) never fabricate high general intelligence.
        core_lm_traits = {k: v for k, v in lm_traits.items() if k in CORE_TENDENCIES}
        lm_composite = round(sum(core_lm_traits.values()) / len(core_lm_traits), 1) if core_lm_traits else None
        sources_used = []
        if eci:
            sources_used.append("epoch-eci")
        if lm_traits:
            sources_used.append("lmarena")

        if eci and lm_composite is not None:
            intelligence = _clamp(0.70 * eci["norm"] + 0.30 * lm_composite)
        elif eci:
            intelligence = _clamp(eci["norm"])
        elif lm_composite is not None:
            intelligence = _clamp(lm_composite)
        else:
            continue

        measured_traits = set(lm_traits.keys())
        core_measured = set(core_lm_traits.keys())
        has_partial_core = bool(core_measured) and len(core_measured) < len(CORE_TENDENCIES)
        unmeasured_base = _clamp(intelligence - 5.0) if has_partial_core else intelligence

        if "reasoning" in lm_traits and eci:
            reasoning = _clamp(0.65 * lm_traits["reasoning"] + 0.35 * eci["norm"])
        elif "reasoning" in lm_traits:
            reasoning = _clamp(lm_traits["reasoning"])
        else:
            reasoning = _clamp(eci["norm"] if eci else unmeasured_base)

        coding = _clamp(lm_traits["coding"]) if "coding" in lm_traits else _clamp(unmeasured_base)
        writing = _clamp(lm_traits["writing"]) if "writing" in lm_traits else _clamp(unmeasured_base)
        # Search Arena covers a smaller subset of models; models absent from it never get a fake
        # `search` inclination (partial-core models use unmeasured_base; full-core models use core mean).
        if "search" in lm_traits:
            search = _clamp(lm_traits["search"])
        elif has_partial_core:
            search = _clamp(unmeasured_base)
        elif core_measured:
            search = _clamp((reasoning + coding + writing) / 3.0)
        else:
            search = _clamp(intelligence)

        tendencies = {"reasoning": reasoning, "coding": coding, "writing": writing, "search": search}
        grade = derive_grade(intelligence)
        max_complexity = derive_max_complexity(intelligence, grade)
        inclination = derive_inclination(tendencies, measured_traits=measured_traits)

        compiled[slug] = {
            "displayName": display_name or slug,
            "intelligence": intelligence,
            "grade": grade,
            "maxComplexity": max_complexity,
            "tendencies": tendencies,
            "inclination": inclination,
            "measuredTraits": sorted(measured_traits),
            "sources": sources_used,
            "latestDate": max(dates) if dates else "",
            "raw": raw_sources,
        }

    # Build exact (agentChannel/modelSlug) execution overrides strictly from Terminal-Bench 4.1.0.
    agent_models = {}
    for pair_key, pair in sorted(tb_pairs.items()):
        slug = pair["modelSlug"]
        lm_code = lm_coding_by_slug.get(slug)
        pair_coding = _clamp(0.60 * pair["norm"] + 0.40 * lm_code) if lm_code is not None else _clamp(pair["norm"])
        agent_models[pair_key] = {
            "agent": pair["agent"],
            "rawAgent": pair["rawAgent"],
            "modelSlug": slug,
            "tbenchAccuracy": pair["raw"],
            "tbenchNorm": pair["norm"],
            "coding": pair_coding,
            "date": pair["date"],
        }

    source_meta = {}
    if epoch_data:
        source_meta["epoch-eci"] = {
            "publishDate": epoch_data.get("publishDate", ""),
            "anchor": epoch_data.get("anchor"),
            "models": epoch_data.get("count", 0),
        }
    if lmarena_data:
        source_meta["lmarena"] = {
            "publishDate": lmarena_data.get("publishDate", ""),
            "tracks": {
                tid: {"publishDate": tr.get("publishDate", ""), "anchor": tr.get("anchor"), "models": tr.get("count", 0)}
                for tid, tr in lm_tracks.items()
            },
            "errors": lmarena_data.get("errors") or {},
        }
    if tbench_data:
        source_meta["terminal-bench"] = {
            "publishDate": tbench_data.get("publishDate", ""),
            "anchor": tbench_data.get("anchor"),
            "models": tbench_data.get("count", 0),
            "agentPairs": tbench_data.get("pairCount", 0),
            "errors": tbench_data.get("errors") or [],
        }

    return {
        "schema": SCHEMA,
        "fetchedAt": fetched_ts,
        "ttlDays": DEFAULT_TTL_DAYS,
        "sources": source_meta,
        "modelCount": len(compiled),
        "agentPairCount": len(agent_models),
        "models": compiled,
        "agentModels": agent_models,
    }


def _sanitize_cache(data):
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    raw_models = data.get("models")
    if not isinstance(raw_models, dict):
        return None
    fetched = data.get("fetchedAt")
    if not _valid_number(fetched) or fetched < 0:
        return None
    ttl = data.get("ttlDays", DEFAULT_TTL_DAYS)
    ttl_days = float(ttl) if _valid_number(ttl) and ttl > 0 else float(DEFAULT_TTL_DAYS)

    clean_models = {}
    for slug, rec in raw_models.items():
        if not isinstance(slug, str) or not slug.strip() or not isinstance(rec, dict):
            continue
        raw_int = rec.get("intelligence")
        if not _valid_number(raw_int) or not 0 <= raw_int <= 100:
            continue
        raw_tend = rec.get("tendencies")
        if not isinstance(raw_tend, dict):
            continue
        tend = {}
        bad_tend = False
        for dim in VALID_TENDENCIES:
            if dim not in raw_tend:
                bad_tend = True
                break
            v = raw_tend[dim]
            if not _valid_number(v) or not 0 <= v <= 100:
                bad_tend = True
                break
            tend[dim] = _clamp(v)
        if bad_tend:
            continue
        raw_sources = rec.get("sources")
        sources_list = [str(x) for x in raw_sources if isinstance(x, str)] if isinstance(raw_sources, list) else []
        raw_dict = rec.get("raw") if isinstance(rec.get("raw"), dict) else {}
        # Pure-model records must NEVER be contaminated by agent-specific Terminal-Bench records.
        if "terminal-bench" in sources_list or "tbenchAcc" in raw_dict or "tbenchAgent" in raw_dict:
            continue
        intelligence = _clamp(raw_int)
        grade = rec.get("grade") if rec.get("grade") in ("S", "A", "B", "C") else derive_grade(intelligence)
        max_c = rec.get("maxComplexity") if rec.get("maxComplexity") in ("low", "medium", "high") else derive_max_complexity(intelligence, grade)
        raw_incl = rec.get("inclination")
        measured_list = [str(x) for x in rec.get("measuredTraits", []) if isinstance(x, str)] if isinstance(rec.get("measuredTraits"), list) else []
        incl = (
            [str(x) for x in raw_incl if isinstance(x, str)]
            if isinstance(raw_incl, list) and raw_incl
            else derive_inclination(tend, measured_traits=measured_list or None)
        )
        clean_models[slug] = {
            "displayName": str(rec.get("displayName") or slug),
            "intelligence": intelligence,
            "grade": grade,
            "maxComplexity": max_c,
            "tendencies": tend,
            "inclination": incl,
            "measuredTraits": measured_list,
            "sources": sources_list,
            "latestDate": str(rec.get("latestDate") or ""),
            "raw": raw_dict,
        }
    clean_agent_models = {}
    raw_am = data.get("agentModels")
    if isinstance(raw_am, dict):
        for pkey, prec in raw_am.items():
            if not isinstance(pkey, str) or "/" not in pkey or not isinstance(prec, dict):
                continue
            key_ch_raw, key_slug_raw = pkey.split("/", 1)
            key_ch = canonical_agent_channel(key_ch_raw)
            key_slug = canonical_model_slug(key_slug_raw)
            if not key_ch or not key_slug or pkey != f"{key_ch}/{key_slug}":
                continue
            rec_agent = prec.get("agent")
            rec_slug = prec.get("modelSlug")
            if rec_agent is not None and canonical_agent_channel(str(rec_agent)) != key_ch:
                continue
            if rec_slug is not None and canonical_model_slug(str(rec_slug)) != key_slug:
                continue
            c_val = prec.get("coding")
            t_acc = prec.get("tbenchAccuracy")
            t_norm = prec.get("tbenchNorm")
            if not (_valid_number(c_val) and 0 <= c_val <= 100 and _valid_number(t_acc) and 0 <= t_acc <= 100):
                continue
            clean_agent_models[pkey] = {
                "agent": key_ch,
                "rawAgent": str(prec.get("rawAgent") or key_ch),
                "modelSlug": key_slug,
                "tbenchAccuracy": round(float(t_acc), 2),
                "tbenchNorm": _clamp(t_norm) if _valid_number(t_norm) and 0 <= t_norm <= 100 else _clamp(c_val),
                "coding": _clamp(c_val),
                "date": str(prec.get("date") or ""),
            }
    if not clean_models and not clean_agent_models:
        return None
    return {
        "schema": SCHEMA,
        "fetchedAt": int(fetched),
        "ttlDays": ttl_days,
        "sources": data.get("sources") if isinstance(data.get("sources"), dict) else {},
        "modelCount": len(clean_models),
        "agentPairCount": len(clean_agent_models),
        "models": clean_models,
        "agentModels": clean_agent_models,
    }


def read_benchmark_cache(path=None):
    target = cache_path() if path is None else path
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return _sanitize_cache(data)


def _is_cache_stale(data, *, now=None):
    if not data:
        return True
    now_ts = int(time.time()) if now is None else int(now)
    fetched = data.get("fetchedAt")
    ttl = data.get("ttlDays", DEFAULT_TTL_DAYS)
    if not _valid_number(fetched) or fetched <= 0:
        return True
    ttl_days = float(ttl) if _valid_number(ttl) and ttl > 0 else float(DEFAULT_TTL_DAYS)
    return (now_ts - int(fetched)) > (ttl_days * 86400.0)


def benchmark_cache_status(cache=None, *, now=None):
    data = read_benchmark_cache() if cache is None else _sanitize_cache(cache)
    if not data:
        return {
            "available": False,
            "stale": True,
            "path": str(cache_path()),
            "fetchedAt": None,
            "ageDays": None,
            "modelCount": 0,
            "sources": {},
            "note": "本机尚未拉取外部权威榜缓存（运行 aox bench refresh 获取），模型将以 unrated 展示由主控自主判断。",
        }
    now_ts = int(time.time()) if now is None else int(now)
    fetched = int(data["fetchedAt"])
    ttl = data["ttlDays"]
    ttl_label = int(ttl) if float(ttl).is_integer() else round(float(ttl), 2)
    age_sec = max(0, now_ts - fetched)
    age_days = round(age_sec / 86400.0, 2)
    stale = _is_cache_stale(data, now=now_ts)
    return {
        "available": True,
        "stale": stale,
        "path": str(cache_path()),
        "fetchedAt": fetched,
        "ageDays": age_days,
        "ttlDays": ttl_label,
        "modelCount": len(data["models"]),
        "agentPairCount": len(data.get("agentModels") or {}),
        "sources": data["sources"],
        "note": (
            f"外部权威榜缓存已超过 {ttl_label} 天（{age_days} 天），自动评级已回退至仓库离线快照；请运行 aox bench refresh 更新。"
            if stale else (
                f"已启用外部权威榜缓存（{len(data['models'])} 个模型 + {len(data.get('agentModels') or {})} 组 Agent+Model 实测，"
                f"缓存龄 {age_days} 天）。"
            )
        ),
    }


def lookup_benchmark(model, *, cache=None, channel=None, allow_stale=False, now=None, aliases=None):
    """Exact canonical-slug lookup in benchmark cache with strictly isolated (agentChannel + model) overlay.

    Never fuzzy-matches weak variants to flagships and never leaks one agent channel's
    Terminal-Bench execution score into pure-model ratings or other channels.
    """
    data = read_benchmark_cache() if cache is None else _sanitize_cache(cache)
    if not data or not model:
        return None, None
    if not allow_stale and _is_cache_stale(data, now=now):
        return None, None
    models = data["models"]
    agent_models = data.get("agentModels") or {}

    # Support explicit 'channel/model' query when channel is omitted (including custom channels in agentModels).
    eff_channel = channel
    if not eff_channel and "/" in str(model):
        pfx = str(model).split("/", 1)[0].strip().casefold()
        known_agent_channels = {k.split("/", 1)[0] for k in agent_models.keys() if "/" in k}
        if pfx in AGENT_CHANNEL_MAP or pfx in _CHANNEL_PREFIXES or pfx in known_agent_channels:
            eff_channel = pfx

    slug = canonical_model_slug(model, channel=eff_channel)
    if not slug:
        return None, None

    is_weak = bool(_WEAK_VARIANT_RE.search(str(model)))
    alt = None if is_weak else re.sub(r"-(?:preview|latest|exp|instruct)$", "", slug)
    alias_map = aliases if isinstance(aliases, dict) else {}

    matched_slug = None
    base_rec = None
    if slug in models:
        matched_slug, base_rec = slug, models[slug]
    elif not is_weak and slug in alias_map and alias_map[slug] in models:
        alias_slug = alias_map[slug]
        matched_slug, base_rec = alias_slug, models[alias_slug]
    elif alt and alt in models:
        matched_slug, base_rec = alt, models[alt]

    # Exact (agentChannel/modelSlug) Terminal-Bench 4.1.0 execution lookup — strictly channel-isolated.
    canon_agent = canonical_agent_channel(eff_channel) if eff_channel else ""
    pair_rec = None
    pair_slug = matched_slug or slug
    if canon_agent:
        if f"{canon_agent}/{pair_slug}" in agent_models:
            pair_rec = agent_models[f"{canon_agent}/{pair_slug}"]
        elif alt and f"{canon_agent}/{alt}" in agent_models:
            pair_slug = alt
            pair_rec = agent_models[f"{canon_agent}/{alt}"]

    if base_rec is not None:
        if pair_rec is not None:
            merged = dict(base_rec)
            tend = dict(base_rec["tendencies"])
            tend["coding"] = pair_rec["coding"]
            merged["tendencies"] = tend
            merged["inclination"] = derive_inclination(
                tend, measured_traits=base_rec.get("measuredTraits") if "measuredTraits" in base_rec else None
            )
            srcs = list(base_rec.get("sources") or [])
            if "terminal-bench" not in srcs:
                srcs.append("terminal-bench")
            merged["sources"] = srcs
            raw = dict(base_rec.get("raw") or {})
            raw["tbenchAcc"] = pair_rec["tbenchAccuracy"]
            raw["tbenchAgent"] = pair_rec["agent"]
            merged["raw"] = raw
            merged["agentMatched"] = True
            merged["agentChannel"] = pair_rec["agent"]
            return matched_slug, merged
        return matched_slug, base_rec

    # Model exists ONLY in Terminal-Bench for this exact agent channel (absent from Epoch/LMArena):
    # return an explicit coding-only overlay without fabricating intelligence, reasoning, or writing.
    if pair_rec is not None:
        return pair_slug, {
            "agentOnly": True,
            "agentMatched": True,
            "agentChannel": pair_rec["agent"],
            "modelSlug": pair_slug,
            "coding": pair_rec["coding"],
            "tbenchAccuracy": pair_rec["tbenchAccuracy"],
            "tbenchNorm": pair_rec["tbenchNorm"],
            "sources": ["terminal-bench"],
            "latestDate": pair_rec.get("date", ""),
            "raw": {"tbenchAcc": pair_rec["tbenchAccuracy"], "tbenchAgent": pair_rec["agent"]},
        }

    return None, None


def refresh_benchmarks(*, source="all", timeout=20, write=True, fetcher=_http_get):
    """Fetch external benchmarks, compile converged scores, and atomically persist to host-local cache."""
    if source not in ("all", "epoch", "lmarena", "tbench"):
        raise ValueError(f"Unsupported benchmark source: {source!r}")
    epoch_data = None
    lmarena_data = None
    tbench_data = None
    errors = {}

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        ep_fut = pool.submit(fetch_epoch_eci, timeout=timeout, fetcher=fetcher) if source in ("all", "epoch") else None
        lm_fut = pool.submit(fetch_lmarena, timeout=timeout, fetcher=fetcher) if source in ("all", "lmarena") else None
        tb_fut = pool.submit(fetch_terminal_bench, timeout=timeout, fetcher=fetcher) if source in ("all", "tbench") else None
        if ep_fut is not None:
            try:
                epoch_data = ep_fut.result()
            except Exception as exc:
                errors["epoch-eci"] = str(exc)
        if lm_fut is not None:
            try:
                lmarena_data = lm_fut.result()
            except Exception as exc:
                errors["lmarena"] = str(exc)
        if tb_fut is not None:
            try:
                tbench_data = tb_fut.result()
            except Exception as exc:
                errors["terminal-bench"] = str(exc)

    if not epoch_data and not lmarena_data and not tbench_data:
        raise RuntimeError(f"External benchmark refresh failed for all sources: {errors}")

    snapshot = compile_benchmark_snapshot(epoch_data, lmarena_data, tbench_data)
    snapshot["fetchErrors"] = errors
    if _sanitize_cache(snapshot) is None:
        raise RuntimeError(
            f"External benchmark refresh produced zero usable model or agent records (errors: {errors})"
        )

    if write:
        target = cache_path()
        with file_lock(_lock_path()):
            atomic_json(target, snapshot)
    return snapshot


def clear_benchmark_cache():
    target = cache_path()
    existed = False
    with file_lock(_lock_path()):
        if target.exists():
            target.unlink()
            existed = True
    return existed
