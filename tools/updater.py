"""Safe self-update checking, staged 5-guard fast-forward upgrades, and lightweight OS auto-update scheduling."""
import http.client
import io
import json
import math
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from engine import ROOT
from engine.local_config import VALID_AUTO_UPDATE_MODES, read_local_config
from engine.state import atomic_json, atomic_write, file_lock, is_cloud_root, read_state, state_dir, update_state
from engine.transport_acp import kill_tree

DEFAULT_GITHUB_REPO = "larkinlai666-cmd/aox"
DEFAULT_CHECK_TTL_SECONDS = 43200  # 12 hours
USER_AGENT = "aox-updater/1.0"
VALID_UPDATE_CHANNELS = ("stable", "main")

_STABLE_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")
_ANY_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")
_GITHUB_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_ALLOWED_API_HOSTS = frozenset({"api.github.com", "github.com"})
_UNSAFE_WIN_PATH_RE = re.compile(r'[%!^&|<>"\r\n()]')
_MAC_LAUNCHD_LABEL = "com.aox.autoupdate"
_WIN_TASK_NAME = "AOX-AutoUpdate"


def update_cache_path():
    return state_dir() / "update_check.json"


def parse_semver(raw, *, allow_prerelease=False):
    """Parse a SemVer string into (major, minor, patch, prerelease_or_None) or None."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not allow_prerelease:
        m = _STABLE_SEMVER_RE.fullmatch(text)
        if not m:
            return None
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)), None)
    m = _ANY_SEMVER_RE.fullmatch(text)
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4))


def is_newer_version(candidate, current):
    """True strictly when candidate is a newer stable SemVer than current."""
    cand = parse_semver(candidate, allow_prerelease=False)
    cur = parse_semver(current, allow_prerelease=True)
    if cand is None or cur is None:
        return False
    cand_core = cand[:3]
    cur_core = cur[:3]
    if cand_core != cur_core:
        return cand_core > cur_core
    return cur[3] is not None


def installed_version(root=ROOT):
    path = Path(root) / "registry/providers.json"
    return json.loads(path.read_text(encoding="utf-8-sig"))["version"]


def is_cloud_synced_path(path):
    """True if path lies inside OneDrive, macOS Library/CloudStorage, or iCloud Mobile Documents."""
    candidates = []
    try:
        raw = Path(path).expanduser()
        candidates.append(raw)
        candidates.append(raw.resolve())
    except OSError:
        return False
    for cand in candidates:
        for anc in (cand, *cand.parents):
            if is_cloud_root(anc):
                return True
            if anc.name in {"CloudStorage", "Mobile Documents"} and anc.parent.name == "Library":
                return True
    return False


def _win_creationflags(*, new_group=False):
    if os.name != "nt":
        return 0
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if new_group:
        flags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return flags


def _has_custom_git_ssh(repo):
    if os.environ.get("GIT_SSH") or os.environ.get("GIT_SSH_COMMAND"):
        return True
    try:
        res = subprocess.run(
            ["git", "-C", str(repo), "config", "--get", "core.sshCommand"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=3.0,
            creationflags=_win_creationflags(),
        )
        return res.returncode == 0 and bool(res.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        return False


def _git_env(repo=None, *, network=False):
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GCM_INTERACTIVE"] = "never"
    if network and repo is not None and not _has_custom_git_ssh(repo):
        env["GIT_SSH_COMMAND"] = "ssh -o BatchMode=yes -o ConnectTimeout=10"
    return env


def _run_git_raw(repo, args, *, timeout=15.0, network=False):
    """Run git in an isolated process group and kill the entire process tree on timeout (Windows & POSIX)."""
    argv = ["git", "-C", str(repo), *args]
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_git_env(repo, network=network),
        start_new_session=(os.name != "nt"),
        creationflags=_win_creationflags(new_group=True),
    )
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_tree(proc)
        raise
    except Exception:
        kill_tree(proc)
        raise
    return subprocess.CompletedProcess(argv, proc.returncode, out, err)


def _run_git(repo, args, *, timeout=15.0, network=False):
    res = _run_git_raw(repo, args, timeout=timeout, network=network)
    return subprocess.CompletedProcess(
        res.args,
        res.returncode,
        res.stdout.decode("utf-8", errors="replace"),
        res.stderr.decode("utf-8", errors="replace"),
    )


def _is_valid_aox_git_repo(path):
    try:
        raw = Path(path).expanduser()
        if raw.is_symlink():
            return False
        resolved = raw.resolve()
    except OSError:
        return False
    if is_cloud_synced_path(resolved):
        return False
    return (
        resolved.is_dir()
        and (resolved / ".git").exists()
        and (resolved / "registry/providers.json").is_file()
        and (resolved / "engine/cli.py").is_file()
        and (resolved / "SKILL.md").is_file()
    )


def resolve_source_repo(explicit_repo=None, *, root=ROOT, state=None):
    """Locate the local non-cloud AOX Git clone from --repo, current ROOT, or state.json['sourceRepo']."""
    if explicit_repo:
        cand = Path(explicit_repo).expanduser()
        if is_cloud_synced_path(cand):
            raise ValueError(f"Refusing cloud-synced AOX Git repository: {explicit_repo}")
        if not _is_valid_aox_git_repo(cand):
            raise ValueError(f"Not a valid AOX Git repository: {explicit_repo}")
        return cand.resolve()
    if _is_valid_aox_git_repo(root):
        return Path(root).resolve()
    st = read_state() if state is None else state
    saved = st.get("sourceRepo")
    if isinstance(saved, str) and saved.strip() and _is_valid_aox_git_repo(saved):
        return Path(saved).expanduser().resolve()
    return None


def parse_github_slug(remote_url):
    """Extract 'owner/repo' from a GitHub HTTPS or SSH remote URL, or None for non-GitHub remotes."""
    if not isinstance(remote_url, str):
        return None
    raw = remote_url.strip()
    m = re.match(
        r"^(?:git@github\.com:|ssh://git@github\.com/|https://github\.com/)([^/\s]+/[^/\s]+?)(?:\.git)?/?$",
        raw,
        re.I,
    )
    if not m:
        return None
    slug = m.group(1)
    return slug if _GITHUB_SLUG_RE.fullmatch(slug) else None


def _detect_github_slug(repo):
    if repo is not None and _is_valid_aox_git_repo(repo):
        try:
            res = _run_git(repo, ["remote", "get-url", "origin"], timeout=3.0)
            if res.returncode == 0:
                url = res.stdout.strip()
                slug = parse_github_slug(url)
                return slug, url
        except (OSError, subprocess.SubprocessError):
            pass
    return DEFAULT_GITHUB_REPO, None


def _validate_origin_remote(remote_url, *, auto=False, allow_local_remote=False):
    """Enforce transport security on git origin before fetching executable code."""
    if not isinstance(remote_url, str) or not remote_url.strip():
        return False, "源仓库未配置 origin 远端地址。"
    url = remote_url.strip()
    low = url.casefold()
    if low.startswith(("http://", "git://")):
        return False, f"拒绝从非加密协议拉取代码：{url}"
    slug = parse_github_slug(url)
    if slug is not None:
        return True, None
    # Local filesystem paths are allowed for explicit local/test remotes (or when allow_local_remote=True).
    is_local_fs = (
        not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url)
        and not re.match(r"^[^/\s]+@[^/\s]+:", url)
        and Path(url).expanduser().exists()
    )
    if auto:
        if allow_local_remote and is_local_fs:
            return True, None
        return False, f"自动更新模式仅允许从官方 GitHub HTTPS/SSH 远端拉取代码（当前 origin={url}）。"
    if low.startswith(("https://", "ssh://")) or re.match(r"^[^/\s]+@[^/\s]+:", url) or is_local_fs:
        return True, None
    return False, f"不受支持的 origin 远端协议：{url}"


def _validate_api_url(url):
    parsed = urlsplit(str(url))
    if parsed.scheme != "https":
        raise ValueError(f"Refusing non-HTTPS update URL: {url}")
    if parsed.username or parsed.password:
        raise ValueError(f"Refusing credentials in update URL: {url}")
    if parsed.port not in (None, 443):
        raise ValueError(f"Refusing non-standard port in update URL: {url}")
    host = (parsed.hostname or "").casefold()
    if host not in _ALLOWED_API_HOSTS:
        raise ValueError(f"Refusing untrusted update host: {host}")
    if ".." in parsed.path.split("/"):
        raise ValueError(f"Refusing path traversal in update URL: {url}")
    return parsed


class _ValidatedRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        resolved = urljoin(req.full_url, newurl)
        _validate_api_url(resolved)
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def _http_get_json(url, timeout=3.0):
    _validate_api_url(url)
    opener = urllib.request.build_opener(_ValidatedRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
    )
    with opener.open(req, timeout=timeout) as resp:
        _validate_api_url(resp.geturl())
        raw = resp.read(262144).decode("utf-8-sig", errors="replace")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from GitHub releases API")
    return data


def read_update_cache():
    path = update_cache_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("checkedAt"), (int, float)):
        return None
    return data


def _write_update_cache(payload):
    folder = state_dir()
    with file_lock(folder / ".update_cache.lock"):
        atomic_json(folder / "update_check.json", payload)


def cached_update_notice(cur_version=None, *, local_config=None, root=ROOT, ttl=DEFAULT_CHECK_TTL_SECONDS, now=None):
    """Zero-network read-only update notice from local update_check.json (returns None if up-to-date or disabled)."""
    cfg = read_local_config() if local_config is None else local_config
    mode = (cfg.get("preferences") or {}).get("autoUpdate", "notify")
    if mode == "off":
        return None
    cache = read_update_cache()
    if not cache:
        return None
    latest = cache.get("latestVersion")
    cur = installed_version(root) if cur_version is None else cur_version
    if not latest or not is_newer_version(latest, cur):
        return None
    ts = time.time() if now is None else now
    checked_at = cache.get("checkedAt", 0)
    age = max(0.0, ts - checked_at)
    tag = cache.get("latestTag") or f"v{latest}"
    release_url = cache.get("releaseUrl") or f"https://github.com/{DEFAULT_GITHUB_REPO}/releases/tag/{tag}"
    if mode in ("stable", "main"):
        action_hint = "本机已开启自动追新，可执行 engine/cli.py update --auto 自动安全升级并同步本机全部技能目录。"
    else:
        action_hint = "可执行 engine/cli.py update 安全升级并自动同步本机全部技能目录。"
    return {
        "updateAvailable": True,
        "installedVersion": cur,
        "latestVersion": latest,
        "latestTag": tag,
        "releaseUrl": release_url,
        "checkedAt": checked_at,
        "stale": age > ttl,
        "autoUpdateMode": mode,
        "message": f"发现 AOX 新版本 {tag}（当前 v{cur}）；{action_hint}",
    }


def _list_remote_stable_tags(repo, timeout=10.0):
    """List remote stable vX.Y.Z tags sorted descending by SemVer, peeling annotated tags to commit SHA."""
    res = _run_git(repo, ["ls-remote", "--tags", "origin"], timeout=timeout, network=True)
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout or "git ls-remote failed").strip())
    direct = {}
    peeled = {}
    for line in res.stdout.splitlines():
        parts = line.strip().split()
        if len(parts) < 2 or not parts[1].startswith("refs/tags/"):
            continue
        sha, ref = parts[0], parts[1][len("refs/tags/"):]
        if ref.endswith("^{}"):
            peeled[ref[:-3]] = sha
        else:
            direct[ref] = sha
    candidates = []
    for tag, d_sha in direct.items():
        parsed = parse_semver(tag, allow_prerelease=False)
        if parsed is not None:
            commit_sha = peeled.get(tag, d_sha)
            ver = f"{parsed[0]}.{parsed[1]}.{parsed[2]}"
            candidates.append((parsed[:3], ver, tag, commit_sha))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return [(ver, tag, sha) for _, ver, tag, sha in candidates]


def _fetch_latest_via_git_tags(repo, timeout=5.0):
    tags = _list_remote_stable_tags(repo, timeout=timeout)
    if not tags:
        return None
    ver, tag, sha = tags[0]
    return {"latestVersion": ver, "latestTag": tag, "commitSha": sha, "source": "git_ls_remote"}


def check_for_update(
    *,
    repo=None,
    root=ROOT,
    timeout=3.0,
    force=False,
    ttl=DEFAULT_CHECK_TTL_SECONDS,
    fetcher=None,
    local_config=None,
    now=None,
):
    """Check whether a newer stable AOX release exists (3s timeout, silent on offline, 12h cached)."""
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 0 < timeout <= 60:
        raise ValueError("Update check timeout must be in (0, 60]")
    cfg = read_local_config() if local_config is None else local_config
    mode = (cfg.get("preferences") or {}).get("autoUpdate", "notify")
    cur = installed_version(root)
    ts = time.time() if now is None else now

    if mode == "off":
        return {
            "status": "DISABLED",
            "autoUpdateMode": mode,
            "installedVersion": cur,
            "updateAvailable": False,
        }

    cache = read_update_cache()
    if cache and not force and (ts - cache.get("checkedAt", 0)) < ttl and cache.get("latestVersion"):
        latest = cache["latestVersion"]
        tag = cache.get("latestTag") or f"v{latest}"
        avail = is_newer_version(latest, cur)
        return {
            "status": "UPDATE_AVAILABLE" if avail else "UP_TO_DATE",
            "cached": True,
            "autoUpdateMode": mode,
            "installedVersion": cur,
            "latestVersion": latest,
            "latestTag": tag,
            "releaseUrl": cache.get("releaseUrl", ""),
            "checkedAt": cache["checkedAt"],
            "updateAvailable": avail,
            "source": cache.get("source", "cache"),
        }

    src_repo = resolve_source_repo(repo, root=root) if (repo or _is_valid_aox_git_repo(root) or read_state().get("sourceRepo")) else None
    slug, remote_url = _detect_github_slug(src_repo)
    errors = []
    info = None

    if slug is not None:
        api_url = f"https://api.github.com/repos/{slug}/releases/latest"
        try:
            get_fn = _http_get_json if fetcher is None else fetcher
            data = get_fn(api_url, timeout=timeout)
            if isinstance(data, dict) and not data.get("draft") and not data.get("prerelease"):
                tag = str(data.get("tag_name") or "").strip()
                parsed = parse_semver(tag, allow_prerelease=False)
                if parsed is not None:
                    ver = f"{parsed[0]}.{parsed[1]}.{parsed[2]}"
                    html_url = str(data.get("html_url") or f"https://github.com/{slug}/releases/tag/{tag}")
                    info = {
                        "latestVersion": ver,
                        "latestTag": tag,
                        "releaseUrl": html_url,
                        "publishedAt": str(data.get("published_at") or ""),
                        "source": "github_releases_api",
                    }
        except (OSError, ValueError, RuntimeError, urllib.error.URLError, http.client.HTTPException) as exc:
            errors.append(f"github_api: {exc}")

    if info is None and src_repo is not None:
        try:
            git_info = _fetch_latest_via_git_tags(src_repo, timeout=max(timeout, 5.0))
            if git_info is not None:
                release_url = (
                    f"https://github.com/{slug}/releases/tag/{git_info['latestTag']}"
                    if slug
                    else (remote_url or "")
                )
                info = {**git_info, "releaseUrl": release_url}
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            errors.append(f"git_tags: {exc}")

    if info is None:
        return {
            "status": "OFFLINE_OR_UNREACHABLE",
            "cached": False,
            "autoUpdateMode": mode,
            "installedVersion": cur,
            "updateAvailable": False,
            "errors": errors,
        }

    avail = is_newer_version(info["latestVersion"], cur)
    payload = {
        "checkedAt": ts,
        "installedVersion": cur,
        "latestVersion": info["latestVersion"],
        "latestTag": info["latestTag"],
        "releaseUrl": info.get("releaseUrl", ""),
        "publishedAt": info.get("publishedAt", ""),
        "source": info["source"],
        "lastAutoAttemptAt": (cache or {}).get("lastAutoAttemptAt"),
    }
    _write_update_cache(payload)
    return {
        "status": "UPDATE_AVAILABLE" if avail else "UP_TO_DATE",
        "cached": False,
        "autoUpdateMode": mode,
        "installedVersion": cur,
        "latestVersion": info["latestVersion"],
        "latestTag": info["latestTag"],
        "releaseUrl": info.get("releaseUrl", ""),
        "checkedAt": ts,
        "updateAvailable": avail,
        "source": info["source"],
    }


def _run_updated_cli(repo, args, *, home=None, timeout=30.0):
    env = os.environ.copy()
    env.pop("AOX_ACTIVE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    if home is not None:
        env["HOME"] = str(home)
        if os.name == "nt":
            env["USERPROFILE"] = str(home)
    return subprocess.run(
        [sys.executable, "-B", "-X", "utf8", str(repo / "engine/cli.py"), *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
        creationflags=_win_creationflags(),
    )


def _stage_and_self_check(repo, target_sha, *, home=None, timeout=30.0):
    """Extract tracked files of target_sha via `git archive` into a clean temp dir and run its self-check.

    Validating BEFORE modifying HEAD eliminates both ignored-file false positives (__pycache__/.venv)
    and any destructive `git reset --hard` rollback window on the live repository.
    """
    with tempfile.TemporaryDirectory(prefix="aox-stage-") as td:
        stage = Path(td).resolve()
        arch = _run_git_raw(repo, ["archive", "--format=tar", target_sha], timeout=15.0)
        if arch.returncode != 0:
            return False, {"error": arch.stderr.decode("utf-8", errors="replace").strip() or "git archive failed"}
        try:
            with tarfile.open(fileobj=io.BytesIO(arch.stdout), mode="r:") as tf:
                members = tf.getmembers()
                for member in members:
                    if member.name.startswith("/") or "\\" in member.name or ".." in Path(member.name).parts:
                        return False, {"error": f"Refusing unsafe archive path: {member.name}"}
                    if not (member.isdir() or member.isfile()):
                        return False, {"error": f"Refusing special archive entry: {member.name}"}
                    dest = (stage / member.name).resolve()
                    if not dest.is_relative_to(stage):
                        return False, {"error": f"Refusing escaping archive path: {member.name}"}
                for member in members:
                    dest = (stage / member.name).resolve()
                    if member.isdir():
                        dest.mkdir(parents=True, exist_ok=True)
                    else:
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        src_f = tf.extractfile(member)
                        if src_f is None:
                            return False, {"error": f"Unreadable archive member: {member.name}"}
                        with src_f, open(dest, "wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
        except (tarfile.TarError, OSError) as exc:
            return False, {"error": f"Archive extraction failed: {exc}"}
        try:
            res = _run_updated_cli(stage, ["self-check"], home=home, timeout=timeout)
            data = json.loads(res.stdout) if res.stdout.strip() else {}
            ok = res.returncode == 0 and isinstance(data, dict) and data.get("ok") is True
            return ok, (data if data else {"stderr": res.stderr.strip()})
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return False, {"error": str(exc)}


def perform_update(
    *,
    channel=None,
    repo=None,
    root=ROOT,
    auto=False,
    dry_run=False,
    force=False,
    timeout=15.0,
    home=None,
    local_config=None,
    ttl=DEFAULT_CHECK_TTL_SECONDS,
    now=None,
    allow_local_remote=False,
):
    """Execute the 5-guard safe update pipeline (clean worktree, main branch, staged self-check, ff-only, sync)."""
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError("Update timeout must be in (0, 120]")
    cfg = read_local_config() if local_config is None else local_config
    mode = (cfg.get("preferences") or {}).get("autoUpdate", "notify")
    ts = time.time() if now is None else now

    if channel is not None and channel not in VALID_UPDATE_CHANNELS:
        raise ValueError(f"Invalid update channel {channel!r}; expected one of {VALID_UPDATE_CHANNELS}")

    if auto:
        # In --auto mode, mode='off' or 'notify' is ALWAYS respected (--force only bypasses the 12h throttle).
        if mode not in ("stable", "main"):
            return {
                "status": "SKIPPED_MODE",
                "autoUpdateMode": mode,
                "updated": False,
                "exitCode": 0,
                "reason": f"本机 autoUpdate 模式为 {mode!r}，未开启自动更新。",
            }
        eff_channel = channel or mode
    else:
        eff_channel = channel or "stable"

    if auto and not force and not dry_run:
        cache = read_update_cache()
        st_snapshot = read_state()
        has_pending_sync = bool(st_snapshot.get("pendingSyncRepo"))
        if cache and not has_pending_sync:
            last_auto = cache.get("lastAutoAttemptAt") or 0
            ver_root = repo if (repo and _is_valid_aox_git_repo(repo)) else root
            cur_v = installed_version(ver_root)
            latest_v = cache.get("latestVersion")
            has_known_newer = bool(latest_v and is_newer_version(latest_v, cur_v))
            if (ts - last_auto) < ttl and not has_known_newer:
                return {
                    "status": "UP_TO_DATE_CACHED",
                    "autoUpdateMode": mode,
                    "channel": eff_channel,
                    "installedVersion": cur_v,
                    "updated": False,
                    "exitCode": 0,
                }

    lock_path = state_dir() / ".update.lock"
    with file_lock(lock_path):
        # Guard 0: locate valid local non-cloud AOX Git repository
        try:
            src_repo = resolve_source_repo(repo, root=root)
        except ValueError as exc:
            return {"status": "INVALID_REPO", "updated": False, "exitCode": 2, "reason": str(exc)}
        if src_repo is None:
            return {
                "status": "NON_GIT_INSTALL",
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": "未定位到本机 AOX Git 克隆仓（可在源仓运行一次 setup 登记 sourceRepo，或用 --repo 指定）。",
            }

        old_version = installed_version(src_repo)

        # Guard 0b: verify origin remote transport security BEFORE fetching any code!
        try:
            rem_res = _run_git(src_repo, ["remote", "get-url", "origin"], timeout=5.0)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"status": "GIT_ERROR", "repo": str(src_repo), "updated": False, "exitCode": 0 if auto else 2, "reason": str(exc)}
        remote_url = rem_res.stdout.strip() if rem_res.returncode == 0 else ""
        rem_ok, rem_reason = _validate_origin_remote(remote_url, auto=auto, allow_local_remote=allow_local_remote)
        if not rem_ok:
            return {
                "status": "UNTRUSTED_REMOTE",
                "repo": str(src_repo),
                "origin": remote_url,
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": rem_reason,
            }

        # Guard 1: strictly require clean working tree (protect active local development)
        try:
            st_res = _run_git(src_repo, ["status", "--porcelain"], timeout=timeout)
        except (OSError, subprocess.SubprocessError) as exc:
            return {"status": "GIT_ERROR", "repo": str(src_repo), "updated": False, "exitCode": 0 if auto else 2, "reason": str(exc)}
        if st_res.returncode != 0:
            return {
                "status": "GIT_ERROR",
                "repo": str(src_repo),
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": (st_res.stderr or st_res.stdout or "git status failed").strip(),
            }
        if st_res.stdout.strip():
            return {
                "status": "SKIPPED_DIRTY_WORKTREE",
                "repo": str(src_repo),
                "installedVersion": old_version,
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": "源仓库工作区存在未提交改动，已安全跳过自动更新以保护开发现场。",
            }

        # Guard 2: strictly require default branch 'main' (protect feature branches / detached HEAD)
        br_res = _run_git(src_repo, ["symbolic-ref", "--short", "HEAD"], timeout=timeout)
        branch = br_res.stdout.strip() if br_res.returncode == 0 else ""
        if branch != "main":
            return {
                "status": "SKIPPED_NON_MAIN",
                "repo": str(src_repo),
                "branch": branch or "HEAD(detached)",
                "installedVersion": old_version,
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": f"当前检出分支为 {branch or 'detached HEAD'} 而非 main，已跳过自动更新。",
            }

        old_sha_res = _run_git(src_repo, ["rev-parse", "HEAD"], timeout=timeout)
        if old_sha_res.returncode != 0:
            return {"status": "GIT_ERROR", "repo": str(src_repo), "updated": False, "exitCode": 2, "reason": "git rev-parse HEAD failed"}
        old_sha = old_sha_res.stdout.strip()

        # Pure read-only dry-run: query origin via `ls-remote` ONLY (never mutates .git/objects or refs!)
        if dry_run:
            try:
                head_res = _run_git(src_repo, ["ls-remote", "--heads", "origin", "refs/heads/main"], timeout=timeout, network=True)
                if head_res.returncode != 0 or not head_res.stdout.strip():
                    raise RuntimeError((head_res.stderr or head_res.stdout or "origin/main unreachable").strip())
                remote_main_sha = head_res.stdout.splitlines()[0].split()[0]
                if eff_channel == "stable":
                    remote_tags = _list_remote_stable_tags(src_repo, timeout=timeout)
                    if not remote_tags:
                        return {
                            "status": "NO_STABLE_RELEASE",
                            "dryRun": True,
                            "repo": str(src_repo),
                            "installedVersion": old_version,
                            "updated": False,
                            "exitCode": 0,
                        }
                    latest_ver, latest_tag, target_sha = remote_tags[0]
                    if not is_newer_version(latest_ver, old_version) or target_sha == old_sha:
                        return {
                            "status": "UP_TO_DATE",
                            "dryRun": True,
                            "repo": str(src_repo),
                            "channel": eff_channel,
                            "installedVersion": old_version,
                            "latestVersion": latest_ver,
                            "latestTag": latest_tag,
                            "updated": False,
                            "exitCode": 0,
                        }
                    return {
                        "status": "UPDATE_AVAILABLE",
                        "dryRun": True,
                        "repo": str(src_repo),
                        "channel": eff_channel,
                        "installedVersion": old_version,
                        "latestVersion": latest_ver,
                        "targetRef": latest_tag,
                        "oldSha": old_sha,
                        "targetSha": target_sha,
                        "updated": False,
                        "exitCode": 0,
                    }
                if remote_main_sha == old_sha:
                    return {
                        "status": "UP_TO_DATE",
                        "dryRun": True,
                        "repo": str(src_repo),
                        "channel": eff_channel,
                        "installedVersion": old_version,
                        "sha": old_sha,
                        "updated": False,
                        "exitCode": 0,
                    }
                return {
                    "status": "UPDATE_AVAILABLE",
                    "dryRun": True,
                    "repo": str(src_repo),
                    "channel": eff_channel,
                    "installedVersion": old_version,
                    "targetRef": "origin/main",
                    "oldSha": old_sha,
                    "targetSha": remote_main_sha,
                    "updated": False,
                    "exitCode": 0,
                }
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                return {
                    "status": "OFFLINE_OR_UNREACHABLE",
                    "dryRun": True,
                    "repo": str(src_repo),
                    "installedVersion": old_version,
                    "updated": False,
                    "exitCode": 0 if auto else 2,
                    "reason": str(exc),
                }

        # L7: If a previous update ended in SYNC_PARTIAL, heal local skill sync BEFORE requiring network fetch!
        repaired_early = _heal_pending_sync(
            src_repo, old_version, old_version, f"v{old_version}", eff_channel, old_sha, home, ts
        )
        if repaired_early is not None:
            return repaired_early

        # Separate local mutating git timeout from network timeout so short --timeout never kills `git merge` mid-flight.
        local_timeout = max(float(timeout), 120.0)

        # Fetch origin/main WITHOUT `--tags` so upstream force-retagged tags can NEVER clobber & break fetch!
        try:
            fetch_res = _run_git(src_repo, ["fetch", "--no-tags", "origin", "main", "--prune"], timeout=timeout, network=True)
        except (OSError, subprocess.SubprocessError) as exc:
            return {
                "status": "OFFLINE_OR_UNREACHABLE",
                "repo": str(src_repo),
                "installedVersion": old_version,
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": str(exc),
            }
        if fetch_res.returncode != 0:
            return {
                "status": "OFFLINE_OR_UNREACHABLE",
                "repo": str(src_repo),
                "installedVersion": old_version,
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": (fetch_res.stderr or fetch_res.stdout or "git fetch failed").strip(),
            }

        origin_main_res = _run_git(src_repo, ["rev-parse", "origin/main"], timeout=local_timeout)
        if origin_main_res.returncode != 0:
            return {
                "status": "GIT_ERROR",
                "repo": str(src_repo),
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": "无法解析 origin/main",
            }
        origin_main_sha = origin_main_res.stdout.strip()

        # Guard 3: resolve target commit (highest remote stable tag on origin/main, or origin/main) & verify ff-only
        latest_ver, latest_tag = None, None
        if eff_channel == "stable":
            try:
                remote_tags = _list_remote_stable_tags(src_repo, timeout=timeout)
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                return {
                    "status": "OFFLINE_OR_UNREACHABLE",
                    "repo": str(src_repo),
                    "installedVersion": old_version,
                    "updated": False,
                    "exitCode": 0 if auto else 2,
                    "reason": str(exc),
                }
            if not remote_tags:
                return {
                    "status": "NO_STABLE_RELEASE",
                    "repo": str(src_repo),
                    "installedVersion": old_version,
                    "updated": False,
                    "exitCode": 0,
                    "reason": "远端暂无正式语义化 Release Tag（vX.Y.Z）。",
                }
            # Walk remote stable tags from highest to lowest, picking the highest tag reachable on origin/main.
            chosen = None
            skipped_off_main = []
            for ver, tag, commit_sha in remote_tags:
                on_main = _run_git(src_repo, ["merge-base", "--is-ancestor", commit_sha, origin_main_sha], timeout=local_timeout)
                if on_main.returncode == 0:
                    chosen = (ver, tag, commit_sha)
                    break
                skipped_off_main.append(tag)
            if chosen is None:
                return {
                    "status": "SKIPPED_TAG_NOT_ON_MAIN",
                    "repo": str(src_repo),
                    "skippedTags": skipped_off_main[:5],
                    "updated": False,
                    "exitCode": 0 if auto else 2,
                    "reason": "远端正式标签均不在 origin/main 主干上，拒绝签出。",
                }
            latest_ver, latest_tag, target_sha = chosen
            target_ref = latest_tag
            if not is_newer_version(latest_ver, old_version):
                _record_auto_attempt(old_version, latest_ver, latest_tag, src_repo, ts)
                return {
                    "status": "UP_TO_DATE",
                    "repo": str(src_repo),
                    "channel": eff_channel,
                    "installedVersion": old_version,
                    "latestVersion": latest_ver,
                    "latestTag": latest_tag,
                    "updated": False,
                    "exitCode": 0,
                }
        else:
            target_sha = origin_main_sha
            target_ref = "origin/main"

        if target_sha == old_sha:
            _record_auto_attempt(old_version, latest_ver or old_version, latest_tag or f"v{old_version}", src_repo, ts)
            return {
                "status": "UP_TO_DATE",
                "repo": str(src_repo),
                "channel": eff_channel,
                "installedVersion": old_version,
                "latestTag": latest_tag,
                "updated": False,
                "exitCode": 0,
            }

        ff_check = _run_git(src_repo, ["merge-base", "--is-ancestor", old_sha, target_sha], timeout=local_timeout)
        if ff_check.returncode != 0:
            return {
                "status": "SKIPPED_DIVERGED",
                "repo": str(src_repo),
                "installedVersion": old_version,
                "targetRef": target_ref,
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": "本地 main 分支存在未推送提交或与目标版本分叉，拒绝非快进覆盖。",
            }

        # Guard 4: validate target_sha in a clean `git archive` staging dir BEFORE ever modifying HEAD!
        sc_ok, sc_json = _stage_and_self_check(src_repo, target_sha, home=home, timeout=30.0)
        if not sc_ok:
            return {
                "status": "BLOCKED_SELF_CHECK",
                "repo": str(src_repo),
                "channel": eff_channel,
                "oldVersion": old_version,
                "targetRef": target_ref,
                "headUntouched": True,
                "selfCheck": sc_json,
                "updated": False,
                "exitCode": 1,
                "reason": "目标版本在隔离预检中未通过 self-check，源仓 HEAD 未做任何修改。",
            }

        # Re-check worktree cleanliness right before fast-forward merge to close any race window.
        st_recheck = _run_git(src_repo, ["status", "--porcelain"], timeout=local_timeout)
        if st_recheck.returncode != 0 or st_recheck.stdout.strip():
            return {
                "status": "SKIPPED_DIRTY_WORKTREE",
                "repo": str(src_repo),
                "installedVersion": old_version,
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": "预检期间检测到源仓库出现新改动，已安全中止合并。",
            }

        merge_res = _run_git(src_repo, ["merge", "--ff-only", target_sha], timeout=local_timeout)
        if merge_res.returncode != 0:
            return {
                "status": "SKIPPED_DIVERGED",
                "repo": str(src_repo),
                "updated": False,
                "exitCode": 0 if auto else 2,
                "reason": (merge_res.stderr or merge_res.stdout or "git merge --ff-only failed").strip(),
            }

        new_version = installed_version(src_repo)
        update_state(lambda s: s.update(sourceRepo=str(src_repo)))

        # Guard 5: atomically distribute updated skill files to all local agent skill directories.
        # Source repo is already verified & cleanly fast-forwarded; on partial sync failure we do NOT
        # rollback HEAD (which would widen drift with already-synced targets), instead returning SYNC_PARTIAL.
        try:
            sync_res = _run_updated_cli(src_repo, ["sync", "--apply"], home=home, timeout=30.0)
            sync_json = json.loads(sync_res.stdout) if sync_res.stdout.strip() else []
            sync_ok = sync_res.returncode == 0 and isinstance(sync_json, list)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            sync_ok = False
            sync_json = {"error": str(exc)}
            sync_res = None

        if not sync_ok:
            update_state(lambda s: s.update(sourceRepo=str(src_repo), pendingSyncRepo=str(src_repo)))
            return {
                "status": "SYNC_PARTIAL",
                "repo": str(src_repo),
                "channel": eff_channel,
                "oldVersion": old_version,
                "newVersion": new_version,
                "oldSha": old_sha,
                "newSha": target_sha,
                "targetRef": target_ref,
                "syncError": sync_json if isinstance(sync_json, dict) else (sync_res.stderr if sync_res else ""),
                "updated": True,
                "syncComplete": False,
                "exitCode": 1,
                "reason": "源仓已安全升级并通过自检，但部分技能目录同步失败；重新执行 engine/cli.py sync --apply 或下次 update 即可幂等修复。",
            }

        update_state(lambda s: (s.pop("pendingSyncRepo", None), s.update(sourceRepo=str(src_repo))))
        _record_auto_attempt(new_version, latest_ver or new_version, latest_tag or f"v{new_version}", src_repo, ts)
        return {
            "status": "UPDATED",
            "repo": str(src_repo),
            "channel": eff_channel,
            "oldVersion": old_version,
            "newVersion": new_version,
            "oldSha": old_sha,
            "newSha": target_sha,
            "targetRef": target_ref,
            "syncedTargets": len(sync_json),
            "synced": sync_json,
            "updated": True,
            "syncComplete": True,
            "exitCode": 0,
        }


def _heal_pending_sync(src_repo, cur_ver, latest_ver, latest_tag, eff_channel, sha, home, ts):
    """If a previous update ended in SYNC_PARTIAL, idempotently retry sync --apply on the next update call."""
    if read_state().get("pendingSyncRepo") != str(src_repo):
        return None
    try:
        sync_res = _run_updated_cli(src_repo, ["sync", "--apply"], home=home, timeout=30.0)
        sync_json = json.loads(sync_res.stdout) if sync_res.stdout.strip() else []
        sync_ok = sync_res.returncode == 0 and isinstance(sync_json, list)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sync_ok = False
        sync_json = {"error": str(exc)}
        sync_res = None
    if not sync_ok:
        return {
            "status": "SYNC_PARTIAL",
            "repo": str(src_repo),
            "channel": eff_channel,
            "installedVersion": cur_ver,
            "sha": sha,
            "syncError": sync_json if isinstance(sync_json, dict) else (sync_res.stderr if sync_res else ""),
            "updated": False,
            "syncComplete": False,
            "exitCode": 1,
            "reason": "重试技能目录同步仍未完全成功；请检查磁盘空间/文件占用后再次执行 sync --apply。",
        }
    update_state(lambda s: s.pop("pendingSyncRepo", None))
    _record_auto_attempt(cur_ver, latest_ver, latest_tag, src_repo, ts)
    return {
        "status": "SYNC_REPAIRED",
        "repo": str(src_repo),
        "channel": eff_channel,
        "installedVersion": cur_ver,
        "sha": sha,
        "syncedTargets": len(sync_json),
        "synced": sync_json,
        "updated": True,
        "syncComplete": True,
        "exitCode": 0,
    }


def _record_auto_attempt(cur_ver, latest_ver, latest_tag, src_repo, ts):
    slug, remote_url = _detect_github_slug(src_repo)
    release_url = f"https://github.com/{slug}/releases/tag/{latest_tag}" if slug else (remote_url or "")
    prev = read_update_cache() or {}
    payload = {
        **prev,
        "checkedAt": ts,
        "lastAutoAttemptAt": ts,
        "installedVersion": cur_ver,
        "latestVersion": latest_ver,
        "latestTag": latest_tag,
        "releaseUrl": release_url,
        "source": prev.get("source") or "git_fetch",
    }
    _write_update_cache(payload)


def _stable_python_executable(platform_name):
    """Keep stable symlink path (e.g. /opt/homebrew/bin/python3) instead of versioned Cellar path; prefer pythonw on Windows."""
    exe = os.path.abspath(sys.executable)
    if platform_name.startswith("win"):
        p = Path(exe)
        if p.name.casefold() == "python.exe":
            pythonw = p.with_name("pythonw.exe")
            if pythonw.is_file():
                return str(pythonw)
    return exe


def _posix_schedule_path():
    parts = []
    git_bin = shutil.which("git")
    if git_bin:
        parts.append(str(Path(git_bin).parent))
    py_dir = str(Path(os.path.abspath(sys.executable)).parent)
    parts.append(py_dir)
    for d in ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"):
        parts.append(d)
    return ":".join(dict.fromkeys(p for p in parts if p))


def _escape_systemd_exec_arg(val):
    if any(ch in val for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Unsafe control character in systemd path: {val!r}")
    escaped = val.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$")
    return f'"{escaped}"'


def _escape_systemd_env_pair(val):
    """Escape a systemd Environment= KEY=VAL assignment (systemd does NOT expand $ in Environment=)."""
    if any(ch in val for ch in ("\r", "\n", "\x00")):
        raise ValueError(f"Unsafe control character in systemd env: {val!r}")
    escaped = val.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return f'"{escaped}"'


def _macos_plist_path(home=None):
    return Path(home or Path.home()).expanduser().resolve() / "Library/LaunchAgents" / f"{_MAC_LAUNCHD_LABEL}.plist"


def _build_macos_plist(
    python_exe, cli_path, log_path, interval_seconds=DEFAULT_CHECK_TTL_SECONDS, path_env=None, state_dir_override=None
):
    env_vars = {"PATH": path_env or _posix_schedule_path()}
    if state_dir_override:
        env_vars["AOX_STATE_DIR"] = str(state_dir_override)
    return plistlib.dumps(
        {
            "Label": _MAC_LAUNCHD_LABEL,
            "ProgramArguments": [str(python_exe), "-B", "-X", "utf8", str(cli_path), "update", "--auto"],
            "EnvironmentVariables": env_vars,
            "RunAtLoad": True,
            "StartInterval": int(interval_seconds),
            "StandardOutPath": str(log_path),
            "StandardErrorPath": str(log_path),
        },
        fmt=plistlib.FMT_XML,
        sort_keys=True,
    )


def _build_windows_schtasks_args(python_exe, cli_path, hours=12):
    for p in (str(python_exe), str(cli_path)):
        if _UNSAFE_WIN_PATH_RE.search(p):
            raise ValueError(f"Unsafe character in scheduled task path: {p!r}")
    tr = f'"{python_exe}" -B -X utf8 "{cli_path}" update --auto'
    hrs = int(hours)
    if hrs <= 23:
        sc_args = ["/SC", "HOURLY", "/MO", str(hrs)]
    else:
        days = max(1, math.ceil(hrs / 24))
        sc_args = ["/SC", "DAILY", "/MO", str(days)]
    return [
        "schtasks", "/Create", "/TN", _WIN_TASK_NAME,
        *sc_args,
        "/RL", "LIMITED", "/F", "/TR", tr,
    ]


def install_update_schedule(
    *,
    repo=None,
    root=ROOT,
    home=None,
    dry_run=False,
    platform_override=None,
    interval_hours=12,
):
    """Install a lightweight OS background schedule (macOS LaunchAgent / Windows Task Scheduler / Linux systemd user)."""
    if type(interval_hours) is not int or not 1 <= interval_hours <= 168:
        raise ValueError("Schedule interval_hours must be an integer in [1, 168]")
    src_repo = resolve_source_repo(repo, root=root)
    cli_path = (src_repo or Path(root).resolve()) / "engine/cli.py"
    plat = platform_override or ("win32" if os.name == "nt" else sys.platform)
    python_exe = _stable_python_executable(plat)

    state_dir_override = os.environ.get("AOX_STATE_DIR") or None

    if plat == "darwin":
        plist_path = _macos_plist_path(home)
        log_path = state_dir() / "logs/autoupdate.log"
        path_env = _posix_schedule_path()
        plist_bytes = _build_macos_plist(
            python_exe,
            cli_path,
            log_path,
            interval_seconds=interval_hours * 3600,
            path_env=path_env,
            state_dir_override=state_dir_override,
        )
        if dry_run:
            return {
                "status": "DRY_RUN",
                "platform": "darwin",
                "label": _MAC_LAUNCHD_LABEL,
                "plistPath": str(plist_path),
                "intervalHours": interval_hours,
                "content": plist_bytes.decode("utf-8"),
            }
        log_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(plist_path, plist_bytes, mode=0o644)
        uid = str(os.getuid())
        subprocess.run(["launchctl", "bootout", f"gui/{uid}/{_MAC_LAUNCHD_LABEL}"], capture_output=True, check=False)
        boot = None
        for attempt in range(3):
            boot = subprocess.run(
                ["launchctl", "bootstrap", f"gui/{uid}", str(plist_path)],
                capture_output=True, text=True, check=False,
            )
            if boot.returncode == 0 or attempt == 2:
                break
            time.sleep(0.25)
        return {
            "status": "INSTALLED" if boot.returncode == 0 else "WRITTEN_LOAD_PENDING",
            "platform": "darwin",
            "label": _MAC_LAUNCHD_LABEL,
            "plistPath": str(plist_path),
            "intervalHours": interval_hours,
            "loaded": boot.returncode == 0,
            "detail": (boot.stderr or boot.stdout).strip(),
        }

    if plat.startswith("win"):
        argv = _build_windows_schtasks_args(python_exe, cli_path, hours=interval_hours)
        if dry_run:
            return {
                "status": "DRY_RUN",
                "platform": "win32",
                "taskName": _WIN_TASK_NAME,
                "intervalHours": interval_hours,
                "command": argv,
            }
        res = subprocess.run(argv, capture_output=True, text=True, check=False)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or "schtasks /Create failed").strip())
        return {
            "status": "INSTALLED",
            "platform": "win32",
            "taskName": _WIN_TASK_NAME,
            "intervalHours": interval_hours,
            "detail": res.stdout.strip(),
        }

    base = Path(home or Path.home()).expanduser().resolve() / ".config/systemd/user"
    svc_path = base / "aox-autoupdate.service"
    tmr_path = base / "aox-autoupdate.timer"
    path_env = _posix_schedule_path()
    exec_line = f"{_escape_systemd_exec_arg(python_exe)} -B -X utf8 {_escape_systemd_exec_arg(str(cli_path))} update --auto"
    env_lines = [f"Environment={_escape_systemd_env_pair('PATH=' + path_env)}"]
    if state_dir_override:
        env_lines.append(f"Environment={_escape_systemd_env_pair('AOX_STATE_DIR=' + state_dir_override)}")
    svc_body = (
        "[Unit]\nDescription=AOX safe self-update check and fast-forward sync\n\n"
        "[Service]\nType=oneshot\n"
        + "\n".join(env_lines) + "\n"
        f"ExecStart={exec_line}\n"
    )
    if interval_hours <= 12:
        cal_expr = f"*-*-* 0/{interval_hours}:15:00"
    elif interval_hours <= 36:
        cal_expr = "daily"
    elif interval_hours <= 84:
        cal_expr = "Mon,Thu *-*-* 04:30:00"
    else:
        cal_expr = "weekly"
    tmr_body = (
        "[Unit]\nDescription=Run AOX safe auto-update periodically\n\n"
        "[Timer]\nOnBootSec=5min\n"
        f"OnCalendar={cal_expr}\nRandomizedDelaySec=10m\nPersistent=true\n\n"
        "[Install]\nWantedBy=timers.target\n"
    )
    if dry_run:
        return {
            "status": "DRY_RUN",
            "platform": plat,
            "servicePath": str(svc_path),
            "timerPath": str(tmr_path),
            "intervalHours": interval_hours,
            "service": svc_body,
            "timer": tmr_body,
        }
    atomic_write(svc_path, svc_body.encode("utf-8"), mode=0o644)
    atomic_write(tmr_path, tmr_body.encode("utf-8"), mode=0o644)
    subprocess.run(["systemctl", "--user", "daemon-reload"], capture_output=True, text=True, check=False)
    en = subprocess.run(["systemctl", "--user", "enable", "--now", "aox-autoupdate.timer"], capture_output=True, text=True, check=False)
    if en.returncode == 0:
        subprocess.run(["systemctl", "--user", "restart", "aox-autoupdate.timer"], capture_output=True, text=True, check=False)
    return {
        "status": "INSTALLED" if en.returncode == 0 else "WRITTEN_LOAD_PENDING",
        "platform": plat,
        "servicePath": str(svc_path),
        "timerPath": str(tmr_path),
        "intervalHours": interval_hours,
        "loaded": en.returncode == 0,
        "detail": (en.stderr or en.stdout).strip(),
    }


def uninstall_update_schedule(*, home=None, dry_run=False, platform_override=None):
    """Remove the lightweight OS auto-update schedule."""
    plat = platform_override or ("win32" if os.name == "nt" else sys.platform)
    if plat == "darwin":
        plist_path = _macos_plist_path(home)
        if dry_run:
            return {"status": "DRY_RUN", "platform": "darwin", "plistPath": str(plist_path), "exists": plist_path.exists()}
        uid = str(os.getuid())
        subprocess.run(["launchctl", "bootout", f"gui/{uid}/{_MAC_LAUNCHD_LABEL}"], capture_output=True, check=False)
        existed = plist_path.exists()
        plist_path.unlink(missing_ok=True)
        return {"status": "UNINSTALLED", "platform": "darwin", "plistPath": str(plist_path), "removed": existed}

    if plat.startswith("win"):
        argv = ["schtasks", "/Delete", "/TN", _WIN_TASK_NAME, "/F"]
        if dry_run:
            return {"status": "DRY_RUN", "platform": "win32", "taskName": _WIN_TASK_NAME, "command": argv}
        res = subprocess.run(argv, capture_output=True, text=True, check=False)
        return {"status": "UNINSTALLED", "platform": "win32", "taskName": _WIN_TASK_NAME, "removed": res.returncode == 0}

    base = Path(home or Path.home()).expanduser().resolve() / ".config/systemd/user"
    svc_path = base / "aox-autoupdate.service"
    tmr_path = base / "aox-autoupdate.timer"
    if dry_run:
        return {"status": "DRY_RUN", "platform": plat, "servicePath": str(svc_path), "timerPath": str(tmr_path)}
    subprocess.run(["systemctl", "--user", "disable", "--now", "aox-autoupdate.timer"], capture_output=True, check=False)
    removed = svc_path.exists() or tmr_path.exists()
    svc_path.unlink(missing_ok=True)
    tmr_path.unlink(missing_ok=True)
    return {"status": "UNINSTALLED", "platform": plat, "removed": removed}
