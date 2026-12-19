"""Local dispatch and bounded fan-out. The registry owns model selection."""
import concurrent.futures
from contextlib import contextmanager, nullcontext
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

from . import guardrails
from .local_config import BLOCKING_STATUSES, interface_status, read_local_config
from .modes import compose_prompt, load_modes
from .project_profile import is_protected_read_file, is_readonly_path, is_shared_ledger, load_profile, relative_name
from .registry import PolicyError, candidates, check_policy, discover_clis, load_registry
from .state import (
    cooling,
    parse_retry_after_seconds,
    read_machine_profile,
    read_state,
    record_outcome,
    record_round,
    set_cooldown,
)
from . import transport_local
from .transport_acp import kill_tree, run_acp, start_process


_STRUCTURED_PREFIX_RE = re.compile(
    r"^\s*(?:error|api\s+error|fatal|exception|http(?:\s+error)?\s*\d{3}|status(?:\s+code)?\s*[:=(]?\s*\d{3}|429\b"
    r"|resource_exhausted|rate[ -]?limit|usage\s+limit|weekly\s+limit|5-?hour\s+limit|quota\b|too\s+many\s+requests"
    r"|insufficient_quota|service\s+quota|credit\s+balance\s+is\s+too\s+low|out\s+of\s+credits|billing\s+(?:hard\s+)?limit"
    r"|you(?:'ve|\s+have)\s+(?:hit|reached|exceeded|exhausted)\s+your"
    r"|your\s+(?:[\w-]+\s+){0,3}(?:quota|usage\s+limit|weekly\s+limit|5-?hour\s+limit|rate\s+limit|credit\s+balance)"
    r"|额度|配额|请求过于频繁)",
    re.I,
)

_PROVIDER_QUOTA_LINE_RE = re.compile(
    r"(?:"
    r"(?:http(?:\s+error)?|status(?:\s+code)?|code|error)\s*[:=(\[]?\s*429\b|\[429\b|\b429\s+too\s+many"
    r"|insufficient_quota|resource_exhausted|too\s+many\s+requests"
    r"|rate[ -]?limit\s*(?:exceeded|reached|hit|error|:)"
    r"|usage\s+limit\s*(?:exceeded|reached|hit|:)"
    r"|(?:you(?:'ve|\s+have)|account)\s+(?:hit|reached|exceeded|exhausted)\s+(?:your\s+)?(?:[\w-]+\s+){0,3}(?:quota|usage\s+limit|weekly\s+limit|5-?hour\s+limit|rate\s+limit|limit)"
    r"|(?:your|service|api)\s+(?:[\w-]+\s+){0,2}(?:quota|usage\s+limit|weekly\s+limit|5-?hour\s+limit|rate\s+limit)\s+(?:has\s+been\s+)?(?:exceeded|exhausted|reached)"
    r"|quota\s+(?:exceeded|exhausted)|service\s+quota"
    r"|credit\s+balance\s+is\s+too\s+low|out\s+of\s+credits|billing\s+(?:hard\s+)?limit\s+reached"
    r"|(?:额度|配额)\s*(?:已用完|已耗尽|耗尽|不足|达上限)|请求过于频繁"
    r")",
    re.I,
)

_QUOTA_JSON_TYPES = frozenset({
    "rate_limit_error", "insufficient_quota", "quota_exceeded", "resource_exhausted", "too_many_requests",
})


def _json_error_kind(env):
    """Classify a parsed JSON {"error": ...} envelope strictly by provider error fields/message."""
    if not isinstance(env, dict) or not env.get("error"):
        return None, ""
    err = env["error"]
    if isinstance(err, dict):
        code_val = err.get("code")
        status_val = err.get("status")
        type_val = str(err.get("type") or err.get("error_type") or "").strip().casefold()
        msg = str(err.get("message") or "").strip()
        if (
            code_val in (429, "429")
            or status_val in (429, "429", "RESOURCE_EXHAUSTED", "resource_exhausted")
            or type_val in _QUOTA_JSON_TYPES
            or _PROVIDER_QUOTA_LINE_RE.search(msg)
        ):
            return "quota", msg or json.dumps(err, ensure_ascii=False)
        if code_val in (502, 503, 529, "502", "503", "529") or _TRANSIENT_ERR_RE.search(msg):
            return "transient", msg or json.dumps(err, ensure_ascii=False)
        return None, ""
    if isinstance(err, str):
        if _PROVIDER_QUOTA_LINE_RE.search(err):
            return "quota", err.strip()
        if _TRANSIENT_ERR_RE.search(err):
            return "transient", err.strip()
    return None, ""

_LOOSE_NONZERO_QUOTA_RE = re.compile(
    r"\b429\b|\bquota\b|rate[ -]?limit|usage\s+limit|weekly\s+limit|5-?hour\s+limit|too\s+many\s+requests"
    r"|insufficient_quota|resource_exhausted|credit\s+balance|out\s+of\s+credits|billing\s+limit"
    r"|额度|配额|请求过于频繁",
    re.I,
)

_TRANSIENT_ERR_RE = re.compile(r"\b(?:502|503|529)\b|overload|service unavailable|bad gateway", re.I)


def _decode_stream(val):
    if isinstance(val, bytes):
        return val.decode(errors="replace")
    return str(val or "")


def _find_structured_quota_line(text, *, max_tail_lines=None):
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if max_tail_lines is not None:
        lines = lines[-max_tail_lines:]
    for line in reversed(lines):
        if line.startswith("{") and len(line) <= 1200:
            try:
                env = json.loads(line)
                jkind, jmsg = _json_error_kind(env)
                if jkind == "quota":
                    return jmsg
            except ValueError:
                pass
        if _STRUCTURED_PREFIX_RE.search(line) and _PROVIDER_QUOTA_LINE_RE.search(line):
            return line
    return None


def _find_matching_line(text, pattern):
    for raw_line in reversed(text.splitlines()):
        line = raw_line.strip()
        if line and pattern.search(line):
            return line
    return None


def error_detail(code, stdout, stderr="", *, is_timeout=False):
    """Classify provider failure into (kind, matched_line, structured).

    `structured=True` is reserved for non-zero JSON error envelopes and anchored provider error lines so
    normal prose, exitCode=0 envelopes, or tool stdout/stderr during timeouts can never trip channel-wide cooldowns.
    """
    out_s = str(stdout or "").strip()
    err_s = str(stderr or "").strip()

    if is_timeout:
        tail = err_s[-2048:] if err_s else (out_s[-1024:] if len(out_s) <= 1200 else "")
        if not tail:
            return None, "", False
        # Inspect only the final few non-empty lines so earlier test/command output in stderr cannot masquerade
        # as a provider hang error.
        line = _find_structured_quota_line(tail, max_tail_lines=3)
        if line:
            return "quota", line, True
        return None, "", False

    # Unwrap short JSON error envelope even when CLI exited 0, but keep exitCode=0 strictly model-scoped
    # (`structured=False`) so model-authored JSON answers can never trip a channel-wide circuit breaker.
    orig_code = code
    body = (err_s + "\n" + out_s).strip()
    if not orig_code and len(body) <= 1200 and body.startswith("{"):
        try:
            envelope = json.loads(body)
            jkind, jmsg = _json_error_kind(envelope)
            if jkind:
                return jkind, jmsg, False
            return None, "", False
        except ValueError:
            pass

    if not orig_code:
        # Strict guard on exitCode=0: ignore long answers or prose discussing quota/limits.
        if len(body) > 300:
            return None, "", False
        non_empty = [ln.strip() for ln in body.splitlines() if ln.strip()]
        if not non_empty or len(non_empty) > 4:
            return None, "", False
        first = non_empty[0]
        if _STRUCTURED_PREFIX_RE.search(first) and _PROVIDER_QUOTA_LINE_RE.search(first):
            return "quota", first, False
        if _STRUCTURED_PREFIX_RE.search(first) and _TRANSIENT_ERR_RE.search(first):
            return "transient", first, False
        return None, "", False

    # Exit code != 0: prefer structured provider error lines from stderr tail, then stdout tail.
    for chunk in (err_s[-2048:], out_s[-2048:]):
        if not chunk:
            continue
        line = _find_structured_quota_line(chunk)
        if line:
            return "quota", line, True

    # Unstructured non-zero fallback: keep cooldown model-scoped (structured=False).
    for chunk in (err_s[-2048:], out_s[-600:] if len(out_s) <= 600 else ""):
        if not chunk:
            continue
        line = _find_matching_line(chunk, _LOOSE_NONZERO_QUOTA_RE)
        if line:
            return "quota", line, False

    for chunk in (err_s[-2048:], out_s[-2048:]):
        if not chunk:
            continue
        line = _find_matching_line(chunk, _TRANSIENT_ERR_RE)
        if line:
            return "transient", line, False
    return None, "", False


def error_kind(code, stdout, stderr=""):
    kind, _, _ = error_detail(code, stdout, stderr)
    return kind


WEB_RESEARCH_ROLES = frozenset({"researcher", "scout-global", "scout-cn"})
_CODE_FILE_RE = re.compile(
    r"(?:^|[\s`'\"(])[\w./-]+\.(?:py|js|ts|tsx|jsx|go|rs|java|c|cc|cpp|h|hpp|cs|rb|php|sh|ps1|json|ya?ml|toml|sql|css|html|md)\b",
    re.I,
)
_CODE_FORENSICS_CN = (
    "源码", "代码库", "单测", "测试失败", "报错", "堆栈", "重构", "脚本", "函数", "接口实现",
)
_CODE_FORENSICS_EN_RE = re.compile(
    r"\b(?:unit\s+test|failing\s+test|pytest|unittest|stack\s*trace|traceback|exception|"
    r"bug|diff|commit|git|repo|codebase|refactor|parser|function)\b",
    re.I,
)
_OPEN_WEB_CN = (
    "联网", "全网", "上网", "搜索", "查一下", "调研", "竞品", "市场", "财报", "研报", "行业",
    "舆情", "情报", "原文链接", "官网", "最新动态", "价格",
)
_OPEN_WEB_EN_RE = re.compile(
    r"\b(?:web\s+search|online|latest\s+news|earnings|financial\s+report|market\s+research|"
    r"competitor|benchmark|source\s+url|citation)\b",
    re.I,
)


def _infer_investigate_role(prompt, default_role):
    text = str(prompt or "").strip()
    if not text:
        return default_role
    low = text.casefold()
    has_web = any(tok in low for tok in _OPEN_WEB_CN) or bool(_OPEN_WEB_EN_RE.search(text))
    has_code = (
        bool(_CODE_FILE_RE.search(text))
        or any(tok in low for tok in _CODE_FORENSICS_CN)
        or bool(_CODE_FORENSICS_EN_RE.search(text))
    )
    if has_web and not has_code:
        return "researcher"
    return default_role


def _attach_web_tool_fields(target, role_spec, channel_label, prof):
    from .planner import web_tool_disclosure
    wt = prof.get("webTool", "unknown")
    target["webTool"] = wt
    wt_limited, wt_disc = web_tool_disclosure(role_spec, channel_label, wt)
    if wt_limited:
        target["webToolLimited"] = True
    if wt_disc:
        target["webToolDisclosure"] = wt_disc
    return target


def native_command(kind, executable, target, readonly, prompt, role=None):
    model = target.get("model") if kind == "claude" else target["model"]
    check_policy(load_registry(), kind, target.get("cliId", kind), model)
    opts = target.get("options", {})
    web_role = role in WEB_RESEARCH_ROLES
    if kind == "claude":
        args = [executable, "-p", "--output-format", "json"]
        if model:
            args.extend(["--model", model])
        if opts.get("effort"):
            args.extend(["--effort", opts["effort"]])
        if readonly:
            # Web-research roles explicitly allow read-only file + native WebSearch/WebFetch tools;
            # non-research review/advise stays strictly toolless for zero side effects.
            args.extend(["--tools", "Read,Grep,Glob,WebSearch,WebFetch" if web_role else ""])
        return args, prompt
    if kind == "codex":
        args = [executable, *(["--search"] if web_role else []),
                "exec", "-s", "read-only" if readonly else "workspace-write", "-m", model,
                "--skip-git-repo-check"]
        if opts.get("reasoningEffort"):
            args.extend(["-c", "model_reasoning_effort=" + json.dumps(opts["reasoningEffort"])])
        return [*args, "-"], prompt
    if kind == "agy":
        args = [executable, "--model", model, "--input-format", "stream-json", "--output-format", "stream-json"]
        if readonly:
            args.extend(["--mode", "plan"])
        if opts.get("thought_level"):
            args.extend(["--effort", opts["thought_level"]])
        data = json.dumps({"event": "user", "message": {"content": prompt}}) + "\n"
        return args, data
    if kind == "grok":
        args = [executable, "--model", model, "--no-subagents", "--no-memory"]
        if readonly:
            args.extend(["--permission-mode", "plan"])
        return [*args, "-p", prompt], None
    if kind == "cursor":
        return [executable, *(["--mode", "ask"] if readonly else []), "--model", model, "-p", prompt], None
    if kind == "kimi":
        return [executable, *(["--plan"] if readonly else []), "--model", model, "-p", prompt], None
    raise ValueError(f"Unknown CLI kind {kind}")


def execute(row, executable, target, folder, prompt, readonly, job):
    kind = row["kind"]
    if kind == "acp" or (kind == "kimi" and readonly):
        args = ([executable, "--plan", *row["acpArgs"]] if kind == "kimi"
                else [executable, *row.get("args", [])])
        opts = target.get("options", {})
        effort = next((opts[k] for k in ("thought_level", "reasoningEffort", "thinking") if k in opts), None)
        return run_acp(args, folder, prompt, model=target["model"], effort=effort, readonly=readonly,
                       session_id=job.get("sessionId"), timeout=job.get("timeout", 300),
                       write_paths=job.get("owned", []), profile=job.get("profile"))
    if job.get("sessionId"):
        raise ValueError("Session continuation requires ACP")
    argv, stdin = native_command(kind, executable, target, readonly, prompt, role=job.get("role"))
    attachment = None
    try:
        # Windows batch shims reparse argv in cmd.exe. Keep all prompt text
        # out of that shell, including quotes, percent expansions and newlines.
        if os.name == "nt" and Path(executable).suffix.lower() in {".cmd", ".bat"} and stdin is None:
            with tempfile.NamedTemporaryFile(prefix="aox-prompt-", suffix=".txt", delete=False) as f:
                attachment = Path(f.name)
                f.write(prompt.encode("utf-8"))
            if re.search(r'[%!^&|<>"\r\n()]', str(attachment)):
                raise PolicyError("Unsafe temporary path for Windows CLI shim")
            argv[-1] = "Read and follow the UTF-8 task brief at " + str(attachment)
        with start_process(argv, folder) as proc:
            try:
                out, err = proc.communicate(None if stdin is None else stdin.encode(), timeout=job.get("timeout", 300))
            finally:
                kill_tree(proc)
        output, errors = out.decode(errors="replace").strip(), err.decode(errors="replace").strip()
        code = proc.returncode
        if kind == "claude":
            try:
                envelope = json.loads(output)
            except ValueError:
                envelope = {}
            if isinstance(envelope, dict):
                if envelope.get("is_error"):
                    code = code or 1
                if isinstance(envelope.get("result"), str):
                    output = envelope["result"]
        if kind == "agy":
            for line in output.splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("event") == "result":
                    result = event["result"]
                    output = result.get("response") or str(result.get("error", ""))
                    if result.get("status") == "ERROR":
                        code = code or 1
        return {"exitCode": code, "output": output, "stderr": errors}
    finally:
        if attachment:
            attachment.unlink(missing_ok=True)


_ADVISOR_VENDOR_PREFIXES = frozenset({
    "openai", "anthropic", "google", "gemini", "xai", "moonshot", "moonshotai",
    "alibaba", "deepseek", "openrouter", "bedrock", "vertex", "antigravity",
    "codex", "claude", "grok", "kimi", "cursor", "opencode", "dsh",
})


def _strip_vendor_prefix_only(model):
    low = str(model or "").strip().casefold()
    if "/" in low:
        pfx, rest = low.split("/", 1)
        if rest and pfx in _ADVISOR_VENDOR_PREFIXES:
            return rest
    return low


def _is_registered_acp_advisor_model(registry, model):
    low = str(model or "").strip().casefold()
    stripped = _strip_vendor_prefix_only(model)
    for cand in registry["roles"]["advisor"]["candidates"]:
        cand_low = str(cand["model"]).strip().casefold()
        if low == cand_low or stripped == cand_low:
            return True
    return False


def _uses_acp_for_role(row, registry, role):
    if not row:
        return False
    kind = row.get("kind")
    readonly = registry["roles"][role]["access"] == "read"
    return kind == "acp" or (kind == "kimi" and readonly)


def _check_acp_advisor_registration(registry, catalog, role, cli_id, model):
    row = catalog.get(cli_id)
    if role != "advisor" or not _uses_acp_for_role(row, registry, role):
        return
    if not _is_registered_acp_advisor_model(registry, model):
        raise PolicyError("ACP advisor requires a registered advisor model")


def _enforce_explicit_capability_gate(registry, role, *, provider, driver, cli_id, model, local_cfg, metrics, allow_below_floor=False):
    from .planner import passes_niche_gate, profile_model

    spec = registry["roles"][role]
    complexity = spec.get("complexity", "low")
    prof = profile_model(
        registry,
        model=model,
        provider=provider,
        driver=driver,
        cli_id=cli_id,
        transport="cli",
        local_config=local_cfg,
        metrics=metrics,
    )
    unit = {**prof, "model": model, "provider": provider, "transport": "cli"}
    if spec.get("requiresWebTool") and prof.get("webTool") == "disabled":
        raise PolicyError(
            f"{model} 当前通道已禁用联网检索工具（webTool=disabled），物理工具缺失不可通过 --force 绕过"
        )
    gate_ok, gate_reason = passes_niche_gate(registry, role, unit, local_config=local_cfg)
    if not gate_ok and not allow_below_floor:
        raise PolicyError(
            f"{gate_reason}（显式指定模型不得绕过复杂度门禁；若确需越级执行请加 --force 或先用 aox config rate 校准能力）"
        )
    return prof, gate_ok, gate_reason


def local_targets(job, registry, role, state, catalog, local_config=None, discovered=None):
    local_cfg = read_local_config() if local_config is None else local_config
    metrics = state["metrics"] if "metrics" in state else read_machine_profile()["metrics"]
    raw_allow = job.get("allowBelowFloor", False)
    if type(raw_allow) is not bool:
        raise ValueError("allowBelowFloor must be a boolean")
    allow_below = raw_allow
    cli, model = job.get("cli"), job.get("model")
    if cli:
        if cli in registry["policies"]["forbiddenCliIds"]:
            raise PolicyError("Forbidden CLI: " + cli)
        row = catalog[cli]
        provider = row.get("driverKind", row["kind"])
        if model:
            check_policy(registry, row["kind"], cli, model)
            q_status, _, _ = interface_status(
                local_cfg, provider=provider, driver=row["kind"],
                cli_id=cli, model=model, registry=registry,
            )
            if q_status in BLOCKING_STATUSES:
                return
            prof, gate_ok, gate_reason = _enforce_explicit_capability_gate(
                registry, role, provider=provider, driver=row["kind"], cli_id=cli,
                model=model, local_cfg=local_cfg, metrics=metrics, allow_below_floor=allow_below,
            )
            _check_acp_advisor_registration(registry, catalog, role, cli, model)
        if row["kind"] == "acp":
            if not model or not re.fullmatch(r"[\w./:@+-]+", model):
                raise PolicyError("An explicit ACP catalog model is required")
            spec = registry["roles"][role]
            matched = next((c for c in spec["candidates"] if c["model"] == model), {})
            q_status, _, _ = interface_status(
                local_cfg, provider=provider, driver=row["kind"],
                cli_id=cli, model=model, registry=registry,
            )
            use_light = bool(job.get("light") or q_status == "limited")
            options = matched.get("options", {})
            target = {**matched, "cliId": cli, "model": model, "quotaStatus": q_status,
                      "capabilityGrade": prof.get("grade"),
                      "intelligence": prof.get("effectiveIntelligence"),
                      "capabilityScore": prof.get("effectiveIntelligence"),
                      "inclination": prof.get("inclination"),
                      "options": matched.get("lightOptions", options) if use_light else options}
            _attach_web_tool_fields(target, spec, cli, prof)
            if not gate_ok:
                target["belowCapabilityFloor"] = True
                target["forcedBelowFloor"] = True
                target["capabilityWarning"] = f"已按 --force 强制越级执行 {model}（{gate_reason}）。"
            if target.get("sameBrainFallback"):
                target["disclosure"] = spec["sameBrainDisclosure"]
            if not cooling(target, state, registry=registry):
                yield target
            return
        if model:
            if not re.fullmatch(r"[\w./:@+-]+", model):
                raise PolicyError("Invalid explicit CLI model")
            matched = next(
                (c for c in registry["roles"][role]["candidates"] if c["cliId"] == cli and c["model"] == model),
                {},
            )
            q_status, _, _ = interface_status(
                local_cfg, provider=provider, driver=row["kind"],
                cli_id=cli, model=model, registry=registry,
            )
            use_light = bool(job.get("light") or q_status == "limited")
            base_opts = matched.get("lightOptions", matched.get("options", {})) if use_light else matched.get("options", {})
            target = {
                **matched,
                "cliId": cli,
                "model": model,
                "options": base_opts,
                "quotaStatus": q_status,
                "capabilityGrade": prof.get("grade"),
                "intelligence": prof.get("effectiveIntelligence"),
                "capabilityScore": prof.get("effectiveIntelligence"),
                "inclination": prof.get("inclination"),
            }
            _attach_web_tool_fields(target, registry["roles"][role], cli, prof)
            if matched.get("sameBrainFallback"):
                target["disclosure"] = registry["roles"][role]["sameBrainDisclosure"]
            if not gate_ok:
                target["belowCapabilityFloor"] = True
                target["forcedBelowFloor"] = True
                target["capabilityWarning"] = f"已按 --force 强制越级执行 {model}（{gate_reason}）。"
            if not cooling(target, state, registry=registry):
                yield target
            return
    if model and not cli:
        if not re.fullmatch(r"[\w./:@+-]+", model):
            raise PolicyError("Invalid explicit CLI model")
        # Resolve matching CLI for bare --model BEFORE candidates() so --force works even when
        # stronger models exist on the same machine, and honor local niche bindings + ACP advisor rules (L2).
        from .planner import infer_brain_family, same_model
        matched_cands = []
        seen_cm = set()
        # 1. Include local niche substitutes explicitly binding this model for the current role.
        niche_cfg = local_cfg.get("niches", {}).get(role) or {}
        for sub in niche_cfg.get("substitutes", []):
            if sub.get("kind") or not sub.get("model") or sub.get("model") == "*":
                continue
            prov = sub.get("provider") or sub.get("cliId")
            cid = sub.get("cliId") or prov
            if prov and cid and same_model(prov, sub["model"], prov, model, registry):
                sig = (cid, sub["model"])
                if sig not in seen_cm:
                    seen_cm.add(sig)
                    matched_cands.append({
                        "provider": prov, "cliId": cid, "model": sub["model"],
                        "options": sub.get("options", {}),
                        "allowBelowFloor": sub.get("allowBelowFloor") is True,
                        "substituted": True, "nicheSource": "local_niche_substitute",
                    })
        # 1b. Include host-local registered multi-model agent entries (e.g. opencode/deepseek/deepseek-v4-pro).
        for agent_cli, entries in (local_cfg.get("agents") or {}).items():
            for item in entries:
                am = item.get("model")
                if am and same_model(agent_cli, am, agent_cli, model, registry):
                    sig = (agent_cli, am)
                    if sig not in seen_cm:
                        seen_cm.add(sig)
                        matched_cands.append({"provider": agent_cli, "cliId": agent_cli, "model": am, "options": {}})
        # 2. Include registered candidates from this role, then across all roles.
        for rspec in (registry["roles"][role], *[v for k, v in registry["roles"].items() if k != role]):
            for c in rspec.get("candidates", []):
                if same_model(c["provider"], c["model"], c["provider"], model, registry):
                    sig = (c["cliId"], c["model"])
                    if sig not in seen_cm:
                        seen_cm.add(sig)
                        matched_cands.append(c)
        if not matched_cands and discovered:
            fam = infer_brain_family(model, registry=registry)
            fam_cli = {"openai": "codex", "gemini": "antigravity", "claude": "claude",
                       "grok": "grok", "kimi": "kimi", "deepseek": "dsh", "qwen": "qwen"}.get(fam)
            if fam_cli and fam_cli in discovered and fam_cli in catalog:
                row = catalog[fam_cli]
                matched_cands.append({"provider": row.get("driverKind", row["kind"]), "cliId": fam_cli, "model": model})
        for c in matched_cands:
            cid = c["cliId"]
            if discovered is not None and cid not in discovered:
                continue
            if cid in registry["policies"]["forbiddenCliIds"]:
                continue
            row = catalog.get(cid)
            if not row:
                continue
            _check_acp_advisor_registration(registry, catalog, role, cid, c["model"])
            prov = c.get("provider") or row.get("driverKind", row["kind"])
            check_policy(registry, prov, cid, c["model"])
            check_policy(registry, row["kind"], cid, c["model"])
            q_status, _, _ = interface_status(
                local_cfg, provider=prov, driver=row["kind"], cli_id=cid, model=c["model"], registry=registry
            )
            if q_status in BLOCKING_STATUSES:
                continue
            eff_allow = allow_below or (c.get("allowBelowFloor") is True)
            prof, gate_ok, gate_reason = _enforce_explicit_capability_gate(
                registry, role, provider=prov, driver=row["kind"], cli_id=cid,
                model=c["model"], local_cfg=local_cfg, metrics=metrics, allow_below_floor=eff_allow,
            )
            use_light = bool(job.get("light") or q_status == "limited")
            base_opts = c.get("lightOptions", c.get("options", {})) if use_light else c.get("options", {})
            target = {
                **c,
                "cliId": cid,
                "model": c["model"],
                "options": base_opts,
                "quotaStatus": q_status,
                "capabilityGrade": prof.get("grade"),
                "intelligence": prof.get("effectiveIntelligence"),
                "capabilityScore": prof.get("effectiveIntelligence"),
                "inclination": prof.get("inclination"),
            }
            _attach_web_tool_fields(target, registry["roles"][role], cid, prof)
            if c.get("sameBrainFallback"):
                target["disclosure"] = registry["roles"][role].get("sameBrainDisclosure", "异源独立性下降")
            if not gate_ok:
                target["belowCapabilityFloor"] = True
                target["forcedBelowFloor"] = True
                target["capabilityWarning"] = f"已按 --force 强制越级执行 {c['model']}（{gate_reason}）。"
            if not cooling(target, state, registry=registry):
                yield target
        return

    scoped_discovered = ({cli: discovered[cli]} if (cli and discovered and cli in discovered) else discovered)
    for c in candidates(registry, role, state, job.get("light", False), local_config=local_cfg, discovered=scoped_discovered):
        if c.get("transport") in {"coordinator-native", "local"}:
            if not cli and not model:
                yield c
            continue
        if (not cli or c["cliId"] == cli) and (not model or model == c["model"]):
            _check_acp_advisor_registration(registry, catalog, role, c["cliId"], c["model"])
            if registry["roles"][role].get("requiresWebTool") and c.get("webTool") == "disabled":
                raise PolicyError(
                    f"{c['model']} 当前通道已禁用联网检索工具（webTool=disabled），物理工具缺失不可通过 --force 绕过"
                )
            if c.get("belowCapabilityFloor") and not allow_below and not c.get("forcedBelowFloor"):
                raise PolicyError(
                    f"{c.get('capabilityWarning') or (c['cliId'] + '/' + c['model'] + ' 未达到 ' + role + ' 复杂度门禁')} "
                    "（未达复杂度门禁，禁止一般模型自动介入复杂任务；若确需越级执行请显式加 --force 或先用 aox config rate 校准能力）"
                )
            if c.get("belowCapabilityFloor") and allow_below and not c.get("forcedBelowFloor"):
                c = dict(c, forcedBelowFloor=True)
            yield c


def prepare(job, registry, cards):
    card = cards[job["mode"]]
    if job.get("role"):
        role = job["role"]
    elif job["mode"] == "investigate":
        role = _infer_investigate_role(job.get("prompt", ""), card["default_role"])
    else:
        role = card["default_role"]
    access = registry["roles"][role]["access"]
    if card["access"] == "write" and access != "write":
        raise PolicyError("Read-only role cannot run writable mode")
    folder = Path(job.get("folder", ".")).resolve(strict=True)
    if not folder.is_dir() or not isinstance(job.get("prompt"), str) or not job["prompt"].strip():
        raise ValueError("A job needs a folder and nonempty prompt")
    if not isinstance(job.get("timeout", 300), (float, int)) or not 0 < job.get("timeout", 300) <= 86400:
        raise ValueError("Invalid job timeout")
    if "allowBelowFloor" in job and type(job["allowBelowFloor"]) is not bool:
        raise ValueError("allowBelowFloor must be a boolean")
    profile = load_profile(folder, registry)
    paths = job.get("writePaths", [])
    if not isinstance(paths, list):
        raise ValueError("writePaths must be a list")
    names = [(folder / relative_name(p)).relative_to(profile.root).as_posix() for p in paths]
    if card["access"] == "write":
        guardrails.validate_write_paths([names], profile)
    elif paths:
        raise PolicyError("Read-only job declared writable paths")
    workspace = guardrails.detect_workspace_kind(folder)
    if job.get("isolation") == "worktree" and (workspace["kind"] != "git" or workspace["dirty"]):
        raise PolicyError("Worktree job requires a clean prepared Git worktree")
    return {**job, "folder": folder, "card": card, "role": role, "profile": profile,
            "owned": [folder / p for p in paths], "workspace": workspace}


def _violations(before, after, allowed, profile):
    bad = []
    for name in guardrails.changed_paths(before, after):
        path = (Path(before["root"]) / name).resolve()
        if not any(path == p or path.is_relative_to(p) for p in allowed):
            bad.append(name)
        elif path.is_relative_to(profile.root):
            rel = path.relative_to(profile.root).as_posix()
            if is_shared_ledger(rel, profile) or is_readonly_path(rel, profile) or is_protected_read_file(rel, profile):
                bad.append(name)
    return bad


def dispatch(job, registry, discovered, allowed, *, slot_allocator=None):
    card, role, folder = job["card"], job["role"], job["folder"]
    readonly = card["access"] == "read"
    catalog = {row["id"]: row for row in registry["cliCatalog"]}
    local_cfg = read_local_config()
    attempts = []
    diff = guardrails.collect_diff(folder, job.get("diffBase"), job["profile"]) if card["diff"] else None
    try:
        prompt = compose_prompt(card, job["prompt"], job["profile"], diff,
                                job.get("round", 1), job.get("writePaths", []))
        result = {"exitCode": 2, "output": "No available registered target", "status": "DEGRADED_START"}
        route_role = role
        requested = job.get("target") or {}
        local = registry["roles"][role].get("transport") == "local" or requested.get("transport") == "local"
        local_niche_cfg = local_cfg.get("niches", {}).get(role) if local else None
        local_override_targets = []
        if local:
            if not readonly:
                raise PolicyError("Local inference requires a read-only mode")
            role_complexity = registry["roles"][role].get("complexity", "low")
            gate = (registry.get("capabilityGates") or {}).get(role_complexity, {})
            if requested.get("transport") == "local" and role_complexity != "low" and not gate.get("allowLocal", False):
                if not job.get("allowBelowFloor"):
                    raise PolicyError(
                        f"本地零 Token 传输不满足 {role}（{role_complexity} 复杂度）能力门禁；"
                        "能力一般的本地模型不得介入中高复杂度工作（若确需越级请显式传 allowBelowFloor=true）"
                    )
            # Shared 4-step order for local-worker: override -> live local -> fallback -> fallbackRole
            if local_niche_cfg and local_niche_cfg.get("mode") == "override":
                from .registry import _expand_niche_substitutes_for_cli
                local_override_targets = _expand_niche_substitutes_for_cli(
                    registry, role, local_niche_cfg, read_state(), local_cfg, job.get("light", False),
                    discovered=discovered,
                )
        cloud_targets = []
        if local and local_override_targets:
            cloud_targets.extend(local_override_targets)
        if local and not cloud_targets:
            models = transport_local.discover_local_models(registry)
            if requested.get("endpoint"):
                models = [m for m in models if m["endpoint"] == requested["endpoint"]]
            entry = transport_local.select_model(models, registry, requested.get("model") or job.get("model"),
                                                 local_config=local_cfg)
            if entry:
                entry = dict(entry, draftNotice=registry["roles"][role].get("draftNotice"))
                local_ctx = slot_allocator("local", entry["model"], None) if slot_allocator is not None else nullcontext()
                with local_ctx:
                    result = transport_local.run_local(entry, prompt, timeout=job.get("timeout", 120),
                                                       local_config=local_cfg)
                result["transport"] = "local"
                attempts.append({"cliId": "local", "model": entry["model"], "exitCode": result["exitCode"]})
            else:
                result.update(localUnavailable=True)
                if local_niche_cfg and local_niche_cfg.get("mode") == "fallback":
                    from .registry import _expand_niche_substitutes_for_cli
                    cloud_targets.extend(_expand_niche_substitutes_for_cli(
                        registry, role, local_niche_cfg, read_state(), local_cfg, job.get("light", False),
                        discovered=discovered,
                    ))
                route_role = registry["roles"][role].get("fallbackRole", role)
                result["fallbackRole"] = route_role
                cloud_targets.extend(local_targets(
                    dict(job, model=None), registry, route_role, read_state(), catalog,
                    local_config=local_cfg, discovered=discovered,
                ))
        elif not local:
            cloud_targets = list(local_targets(
                job, registry, route_role, read_state(), catalog,
                local_config=local_cfg, discovered=discovered,
            ))
        elif local and local_override_targets:
            # Append live local & fallbackRole behind override targets in case override fails or is unavailable
            models = transport_local.discover_local_models(registry)
            entry = transport_local.select_model(models, registry, requested.get("model") or job.get("model"),
                                                 local_config=local_cfg)
            if entry:
                cloud_targets.append({"transport": "local", "model": entry["model"], "nicheSource": "local_worker"})
            route_role = registry["roles"][role].get("fallbackRole", role)
            cloud_targets.extend(local_targets(
                dict(job, model=None), registry, route_role, read_state(), catalog,
                local_config=local_cfg, discovered=discovered,
            ))
        from .registry import _dedupe_targets
        cloud_targets = _dedupe_targets(cloud_targets)
        timed_out_clis = set()
        for target in cloud_targets:
            if target.get("transport") == "coordinator-native":
                if not readonly:
                    result = {
                        "exitCode": 4,
                        "status": "COORDINATOR_ACTION_REQUIRED",
                        "transport": "coordinator-native",
                        "handledByCoordinator": True,
                        "completed": False,
                        "substituted": True,
                        "nicheSource": "coordinator_native",
                        "output": target.get("substituteNote") or "该生态位已配置为 coordinator-native，写任务无法由引擎静默跳过，需主控亲自执行对应文件变更。",
                        "substituteNote": target.get("substituteNote"),
                    }
                else:
                    result = {
                        "exitCode": 0,
                        "status": "COORDINATOR_HANDOFF",
                        "transport": "coordinator-native",
                        "handledByCoordinator": True,
                        "substituted": True,
                        "nicheSource": "coordinator_native",
                        "output": target.get("substituteNote") or "按本机生态位配置由主控原生能力直接承接。",
                        "substituteNote": target.get("substituteNote"),
                    }
                if target.get("coordinatorCapabilityUnverified"):
                    result["coordinatorCapabilityUnverified"] = True
                attempts.append({"cliId": "coordinator-native", "model": "native", "exitCode": result["exitCode"]})
                break
            if target.get("transport") == "local":
                if not readonly:
                    continue
                models = transport_local.discover_local_models(registry)
                entry = transport_local.select_model(models, registry, target.get("model"), local_config=local_cfg)
                if not entry:
                    continue
                entry = dict(entry, draftNotice=registry["roles"]["local-worker"].get("draftNotice"))
                local_ctx = slot_allocator("local", entry["model"], None) if slot_allocator is not None else nullcontext()
                with local_ctx:
                    result = transport_local.run_local(entry, prompt, timeout=job.get("timeout", 120),
                                                       local_config=local_cfg)
                result.update(
                    transport="local",
                    substituted=bool(target.get("substituted", False)),
                    nicheSource=target.get("nicheSource", "local_niche_substitute"),
                    substituteNote=target.get("substituteNote"),
                )
                for key in ("belowCapabilityFloor", "forcedBelowFloor", "capabilityWarning"):
                    if target.get(key):
                        result[key] = target[key]
                attempts.append({"cliId": "local", "model": entry["model"], "exitCode": result["exitCode"]})
                break
            cli, model = target["cliId"], target["model"]
            if cli not in discovered or cli in timed_out_clis or cooling(target, read_state(), registry=registry):
                continue
            row = catalog[cli]
            check_policy(registry, row["kind"], cli, model)
            _check_acp_advisor_registration(registry, catalog, role, cli, model)
            executable = discovered[cli]
            stem = Path(executable).stem.casefold()
            for actual in catalog.values():
                if stem in {name.casefold() for name in (*actual["find"], actual["id"], actual.get("driverKind", ""))}:
                    check_policy(registry, actual["kind"], actual["id"], model)
            slot_ctx = (
                slot_allocator(cli, model, target.get("quotaStatus"))
                if slot_allocator is not None
                else nullcontext()
            )
            with slot_ctx:
                before = guardrails.snapshot(job["profile"].root)
                start = time.monotonic()
                reason = None
                err_line = ""
                err_structured = False
                try:
                    result = execute(row, executable, target, folder, prompt, readonly, job)
                except Exception as exc:
                    # Even malformed provider output must pass the post-run audit.
                    if isinstance(exc, subprocess.TimeoutExpired):
                        tout_out = _decode_stream(exc.stdout).strip()
                        tout_err = _decode_stream(exc.stderr).strip()
                        detected, err_line, err_structured = error_detail(1, tout_out, tout_err, is_timeout=True)
                        reason = detected if detected == "quota" else "timeout"
                        result = {"exitCode": 1, "output": tout_out or str(exc), "stderr": tout_err}
                    elif isinstance(exc, TimeoutError):
                        detected, err_line, err_structured = error_detail(1, "", str(exc), is_timeout=True)
                        reason = detected if detected == "quota" else "timeout"
                        result = {"exitCode": 1, "output": str(exc)}
                    else:
                        result = {"exitCode": 1, "output": str(exc)}
                latency = round((time.monotonic() - start) * 1000)
                after = guardrails.snapshot(job["profile"].root)
                bad = _violations(before, after, allowed, job["profile"])
            result.update(cliId=cli, model=model, latencyMs=latency)
            if local and not local_override_targets:
                result.update(localUnavailable=True, fallbackRole=route_role)
            for key in (
                "adaptiveDemoted", "substituted", "nicheSource", "substituteNote", "quotaStatus",
                "capabilityGrade", "capabilityScore", "belowCapabilityFloor", "forcedBelowFloor", "capabilityWarning",
                "webTool", "webToolLimited", "webToolDisclosure",
            ):
                if target.get(key):
                    result[key] = target[key]
            if "hasXTools" in target:
                result["hasXTools"] = target["hasXTools"]
            if target.get("sameBrainFallback"):
                result.update(sameBrainFallback=True, disclosure=target["disclosure"])
            attempts.append({"cliId": cli, "model": model, "exitCode": result["exitCode"]})
            if not reason:
                reason, err_line, err_structured = error_detail(
                    result["exitCode"], result["output"], result.get("stderr", "")
                )
            if bad:
                result.update(exitCode=3, violations=bad)
                reason = "violation"
            record_outcome(cli + "/" + model, not reason and result["exitCode"] == 0, latency, reason)
            if reason == "quota":
                hits = read_machine_profile().get("metrics", {}).get(cli + "/" + model, {}).get("quotaHits", 0)
                if hits >= 2:
                    result["quotaHint"] = (
                        f"该接口已累计 {hits} 次触发额度上限；若本机无此接口额度，可执行 "
                        f"aox config quota set {cli}/{model} no_quota --auto-substitute 永久避让并设定替代生态位。"
                    )
            if reason not in ("transient", "quota", "timeout"):
                if reason:
                    result["reason"] = reason
                break
            if reason == "timeout":
                timed_out_clis.add(cli)
                attempts[-1]["reason"] = reason
                result.update(exitCode=result["exitCode"] or 1, reason=reason)
                if not readonly and guardrails.changed_paths(before, after):
                    result["recoveryRequired"] = True
                    break
                if job.get("cli"):
                    break
                set_cooldown(target, "transient", registry["policies"]["retryCooldownSeconds"]["transient"],
                             registry=registry, scope="model")
                if len(attempts) > registry["roles"][route_role].get("maxRetries", len(catalog)):
                    break
                continue
            cd_secs = (
                parse_retry_after_seconds(err_line)
                if (reason == "quota" and err_structured and err_line)
                else None
            ) or registry["policies"]["retryCooldownSeconds"]["quota" if reason == "quota" else "transient"]
            # Only structured provider quota signals may trip channel/brainFamily circuit breakers;
            # heuristic / unstructured matches stay safely scoped to the single model.
            cd_scope = None if (reason == "quota" and err_structured) else "model"
            cd_info = set_cooldown(target, reason, cd_secs, registry=registry, scope=cd_scope)
            attempts[-1]["reason"] = reason
            attempts[-1]["cooldownScope"] = cd_info["scope"]
            result.update(exitCode=result["exitCode"] or 1, reason=reason,
                          cooldownKeys=cd_info["keys"], cooldownScope=cd_info["scope"])
            if not readonly and guardrails.changed_paths(before, after):
                result["recoveryRequired"] = True
                break
            if len(attempts) > registry["roles"][route_role].get("maxRetries", len(catalog)):
                break
        key = uuid.uuid4().hex
        record_round(key, {"role": role, "mode": card["id"], "round": job.get("round", 1),
                           "attempts": attempts, "exitCode": result["exitCode"],
                           "sessionId": result.get("sessionId")})
        return dict(result, role=role, attempts=attempts, roundId=key)
    finally:
        if diff and diff.get("path"):
            Path(diff["path"]).unlink(missing_ok=True)


def _discovered(registry):
    cached = {k: p for k, p in read_state()["discoveredClis"].items() if Path(p).is_file()}
    return {**cached, **discover_clis(registry)}


def run_job(job):
    registry = load_registry()
    ready = prepare(job, registry, load_modes(registry))
    return dispatch(ready, registry, _discovered(registry), ready["owned"])


def run_plan(plan):
    if isinstance(plan, list):
        plan = {"jobs": plan}
    if not isinstance(plan.get("jobs"), list) or not plan["jobs"]:
        raise ValueError("Plan requires nonempty jobs")
    registry = load_registry()
    cards, limits = load_modes(registry), registry["policies"]["maxParallel"]
    prepared, writers, results = [], [], [None] * len(plan["jobs"])
    for i, job in enumerate(plan["jobs"]):
        try:
            ready = prepare(job, registry, cards)
        except (KeyError, ValueError, OSError, TypeError) as exc:
            results[i] = {"exitCode": 2, "output": str(exc)}
            continue
        prepared.append((i, ready))
        if ready["card"]["access"] == "write":
            writers.append(ready)
    if len(writers) > 1:
        if not plan.get("contract") or not plan.get("acceptance"):
            raise PolicyError("Parallel writers need contract and acceptance")
        owned = []
        for job in writers:
            if job["workspace"]["dirty"]:
                raise PolicyError("Parallel writers require a clean Git baseline")
            for path in job["owned"]:
                key = Path(str(path).casefold())
                if any(key.is_relative_to(other) or other.is_relative_to(key) for other in owned):
                    raise PolicyError(f"Overlapping writePaths: {path}")
                if job["workspace"]["kind"] != "git" or job["workspace"]["oneDrive"]:
                    if path.is_dir() or (not path.exists() and not path.suffix):
                        raise PolicyError("Non-Git/OneDrive parallel writes require independent file paths")
                    if job["profile"].get("allow_non_git_parallel_docs") is False:
                        raise PolicyError("Project disables parallel document writes")
                owned.append(key)
            job["prompt"] += "\n" + json.dumps({k: plan[k] for k in ("contract", "acceptance")}, ensure_ascii=False)
    discovered = _discovered(registry)
    local_cfg = read_local_config()
    allow_same_vendor = bool(registry["policies"].get("allowSameVendorParallel", True))
    per_prov = registry["policies"].get("perProviderMaxParallel") or {"default": 6, "limited": 2}
    per_prov_default = 1 if not allow_same_vendor else max(1, int(per_prov.get("default", 6)))
    per_prov_limited = 1 if not allow_same_vendor else max(1, min(per_prov_default, int(per_prov.get("limited", 2))))
    advisor_slots = threading.Semaphore(limits["advisor"])
    provider_slots = {}
    provider_slots_guard = threading.Lock()

    @contextmanager
    def _allocate_attempt_slots(cli_id, model_id, quota_status=None):
        from .local_config import canonical_channel
        ch = canonical_channel(cli_id, registry)
        q_status = quota_status
        if q_status != "limited":
            q_status, _, _ = interface_status(
                local_cfg, provider=cli_id, cli_id=cli_id, model=model_id or "*", registry=registry
            )
        with provider_slots_guard:
            base_key = (ch, "all")
            if base_key not in provider_slots:
                provider_slots[base_key] = threading.Semaphore(per_prov_default)
            base_sem = provider_slots[base_key]
            lim_sem = None
            if q_status == "limited":
                lim_key = (ch, "limited")
                if lim_key not in provider_slots:
                    provider_slots[lim_key] = threading.Semaphore(per_prov_limited)
                lim_sem = provider_slots[lim_key]
        with base_sem:
            if lim_sem is not None:
                with lim_sem:
                    yield
            else:
                yield

    def work(job, allowed):
        if job["role"] == "advisor":
            with advisor_slots:
                return dispatch(job, registry, discovered, allowed, slot_allocator=_allocate_attempt_slots)
        return dispatch(job, registry, discovered, allowed, slot_allocator=_allocate_attempt_slots)

    # Separate read and write phases so a sibling writer cannot invalidate
    # a read-only snapshot. In a shared workspace only group attribution is possible.
    for access, limit in (("read", limits["readonly"]), ("write", limits["write"])):
        with concurrent.futures.ThreadPoolExecutor(max_workers=limit) as pool:
            futures = {}
            for i, job in prepared:
                if job["card"]["access"] != access:
                    continue
                allowed = [p for w in writers for p in w["owned"]] if access == "write" else []
                futures[pool.submit(work, job, allowed)] = i
            for future in concurrent.futures.as_completed(futures):
                i = futures[future]
                try:
                    results[i] = future.result()
                except Exception as exc:
                    results[i] = {"exitCode": 1, "output": str(exc)}
    codes = [r["exitCode"] for r in results]
    return {"exitCode": 3 if 3 in codes else next((c for c in codes if c), 0), "jobs": results}
