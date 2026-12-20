"""Read-only HTTP inference for Ollama and OpenAI-compatible local endpoints."""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .local_config import BLOCKING_STATUSES, interface_status, read_local_config
from .registry import PolicyError, check_policy, load_registry
from .state import record_event


DRAFT = "本地模型初稿，关键结论须由主控核验。"
UNAVAILABLE = {"status": "LOCAL_UNAVAILABLE", "exitCode": 0}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _request(url, timeout, payload=None):
    if urlsplit(url).scheme not in {"http", "https"}:
        raise ValueError("Local endpoints require HTTP or HTTPS")
    data = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    request = Request(url, data=data, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({}), _NoRedirect()).open(request, timeout=timeout) as response:
        return json.load(response)


def _size(value):
    match = re.search(r"(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", str(value))
    return float(match[1]) if match else None


def _tier(size):
    if size is None:
        return "unknown"
    if size < 16:
        return "small"
    return "medium" if size <= 40 else "large"


def _probe(endpoint, *, deadline=None):
    if isinstance(endpoint, str):
        endpoint = {"url": endpoint}
    try:
        base = endpoint["url"].rstrip("/")
        if base.endswith("/v1"):
            base = base[:-3]
        timeout = float(endpoint.get("probeTimeoutSec", 0.4))
        kind = endpoint.get("kind", "auto")
    except (AttributeError, KeyError, TypeError, ValueError):
        return []
    found = []
    for protocol, route, field in (("ollama", "/api/tags", "models"), ("openai", "/v1/models", "data")):
        if kind not in (protocol, "auto"):
            continue
        eff_timeout = timeout
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            eff_timeout = min(timeout, rem)
        try:
            rows = _request(base + route, eff_timeout)[field]
            for row in rows:
                if not isinstance(row, dict):
                    continue
                model = (row.get("name") or row.get("model")) if protocol == "ollama" else row.get("id")
                if not isinstance(model, str) or not model:
                    continue
                size = _size((row.get("details") or {}).get("parameter_size")) or _size(model)
                tier = _tier(size)
                found.append(dict(model=model, endpoint=base, kind=protocol, paramsB=size, tier=tier,
                                  transport="local", costClass="zero-token"))
            if found:
                break
        except HTTPError:
            continue
        except OSError:
            break
        except (HTTPException, ValueError, KeyError, TypeError, AttributeError):
            continue
    return found


def _endpoint_list(value):
    if isinstance(value, str):
        if value.lstrip().startswith("["):
            try:
                value = json.loads(value)
            except ValueError:
                return []
        else:
            value = [s.strip() for s in value.split(",") if s.strip()]
    return value if isinstance(value, (tuple, list)) else []


def discover_local_models(registry, extra_endpoints=None, *, deadline=None):
    if deadline is not None and time.monotonic() >= deadline:
        return []
    endpoints = [*registry.get("localEndpoints", []), *_endpoint_list(os.getenv("AOX_LOCAL_ENDPOINTS", "")),
                 *_endpoint_list(extra_endpoints)]
    endpoints = list({json.dumps(e, sort_keys=True): e for e in endpoints}.values())
    if not endpoints:
        return []
    found = {}
    with ThreadPoolExecutor(max_workers=min(8, len(endpoints))) as pool:
        for entries in pool.map(lambda ep: _probe(ep, deadline=deadline), endpoints):
            for entry in entries:
                found.setdefault((entry["endpoint"], entry["kind"], entry["model"]), entry)
    return list(found.values())


def select_model(entries, registry, model=None, local_config=None):
    tiers = registry.get("localPreferences", {}).get("preferTiers", ["large", "medium", "small"])
    order = {tier: i for i, tier in enumerate(tiers)}
    cfg = read_local_config() if local_config is None else local_config
    allowed = []
    for entry in entries:
        if model and entry["model"] != model:
            continue
        try:
            check_policy(registry, "local", "local", entry["model"])
        except PolicyError:
            continue
        q_status, _, _ = interface_status(
            cfg, provider="local", driver="local", cli_id="local", model=entry["model"], registry=registry
        )
        if q_status in BLOCKING_STATUSES:
            continue
        allowed.append(entry)
    return min(allowed, key=lambda e: (order.get(e.get("tier"), len(tiers)), -(e.get("paramsB") or 0)),
               default=None)


def run_local(model_entry, prompt, *, system_prompt="", timeout=120, local_config=None, record=True, deadline=None, registry=None):
    model, endpoint, kind = (model_entry[k] for k in ("model", "endpoint", "kind"))
    reg = load_registry() if registry is None else registry
    check_policy(reg, "local", "local", model)
    cfg = read_local_config() if local_config is None else local_config
    q_status, q_key, _ = interface_status(
        cfg, provider="local", driver="local", cli_id="local", model=model, registry=reg
    )
    if q_status in BLOCKING_STATUSES:
        raise PolicyError(f"Local model {model!r} is marked {q_status} ({q_key}) in local_config")
    started = time.monotonic()
    eff_timeout = timeout
    if deadline is not None:
        rem = deadline - started
        if rem <= 0:
            raise TimeoutError("Exceeded hard budget.maxSeconds before local HTTP request")
        eff_timeout = min(timeout, rem)
    reason = None
    try:
        messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
        messages.append({"role": "user", "content": prompt})
        payload = dict(model=model, messages=messages, stream=False)
        if kind == "ollama":
            output = _request(endpoint + "/api/chat", eff_timeout, payload)["message"]["content"]
        elif kind == "openai":
            response = _request(endpoint + "/v1/chat/completions", eff_timeout, payload)
            output = response["choices"][0]["message"]["content"]
        else:
            raise ValueError(f"Unknown HTTP protocol {kind}")
        if not isinstance(output, str) or not output.strip():
            raise ValueError("Model returned no text")
    except (OSError, HTTPException, ValueError, KeyError, TypeError, IndexError) as exc:
        output = str(exc)
        if isinstance(exc, TimeoutError) or isinstance(exc, URLError) and isinstance(exc.reason, TimeoutError):
            reason = "timeout"
        elif isinstance(exc, HTTPError) and exc.code == 429:
            reason = "quota"
        else:
            reason = "error"
    latency = round((time.monotonic() - started) * 1000)
    if record:
        record_event(
            "local/" + model,
            "success" if reason is None else reason,
            task_tag="local",
            latency_ms=latency,
            source="local",
            registry=reg,
        )
    return dict(
        exitCode=int(reason is not None),
        reason=reason,
        output=output,
        model=model,
        endpoint=endpoint,
        costClass="zero-token",
        tokensCost=0,
        latencyMs=latency,
        draftNotice=model_entry.get("draftNotice") or DRAFT,
    )


def offload_batch(items, instruction, *, registry=None, model=None, workers=None, timeout=120):
    registry = load_registry() if registry is None else registry
    entry = select_model(discover_local_models(registry), registry, model)
    if not entry:
        return dict(UNAVAILABLE, results=[])
    if not isinstance(items, list) or not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Expected an items array and a nonempty instruction")
    limit = registry["policies"]["maxParallel"]["localBatch"]
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("Expected positive worker count")

    def work(index_item):
        index, item = index_item
        identifier = item.get("id", index) if isinstance(item, dict) else index
        try:
            content = item.get("content") if isinstance(item, dict) else item
            if not isinstance(content, str):
                raise ValueError("Expected string content")
            result = run_local(entry, content, system_prompt=instruction, timeout=timeout)
        except Exception as exc:
            result = {"exitCode": 1, "output": str(exc)}
        return dict(result, id=identifier)

    with ThreadPoolExecutor(max_workers=workers or limit) as pool:
        results = list(pool.map(work, enumerate(items)))
    failed = any(r["exitCode"] for r in results)
    return dict(status="PARTIAL_FAILURE" if failed else "OK", exitCode=int(failed), results=results,
                costClass="zero-token", tokensCost=0)
