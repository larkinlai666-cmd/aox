"""Host-local discovery, cooldown and round records. All mutations are serialized."""
import json
import os
import re
import sys
import tempfile
import time
import threading
from contextlib import contextmanager
from pathlib import Path


_ONEDRIVE_ROOT = re.compile(r"onedrive(?:\s*\d+)?(?:\s*[-–—].*)?", re.I)


def is_cloud_root(path):
    if _ONEDRIVE_ROOT.fullmatch(path.name):
        return True
    return any(path == Path(value).resolve() for key, value in os.environ.items()
               if key.casefold() in {"onedrive", "onedrivecommercial", "onedriveconsumer"} and value)


def state_dir():
    folder = _configured_dir().resolve()
    boundaries = {Path(p).resolve() for p in os.environ.get("GIT_CEILING_DIRECTORIES", "").split(os.pathsep) if p}
    ancestors = (folder, *folder.parents)
    if any(is_cloud_root(path) for path in ancestors):
        raise ValueError("AOX state requires a local directory outside OneDrive")
    for path in ancestors:
        if (path / ".git").exists():
            raise ValueError("AOX state requires a directory outside the Git worktree")
        if path in boundaries:
            break
    return folder


def _configured_dir():
    override = os.environ.get("AOX_STATE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "aox"


_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS = {}


def _process_lock(path):
    key = os.path.normcase(str(Path(path).resolve()))
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[key] = lock
        return lock


@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _process_lock(path):
        with path.open("a+b") as handle:
            if os.name == "nt":
                import msvcrt
                deadline = time.monotonic() + 30.0
                while True:
                    handle.seek(0)
                    try:
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.01)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)


def atomic_write(path, data, mode=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + "-")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None:
            os.chmod(name, mode)
        for attempt in range(6):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if os.name != "nt" or attempt == 5:
                    raise
                time.sleep(0.025 * (2 ** attempt))
    finally:
        Path(name).unlink(missing_ok=True)


def atomic_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def read_state():
    result = {"discoveredClis": {}, "cooldowns": {}, "rounds": {}}
    path = state_dir() / "state.json"
    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict) or any(not isinstance(value.get(k, {}), dict) for k in result):
            raise ValueError("Invalid AOX state: " + str(path))
        result.update(value)
    return result


def update_state(mutate):
    folder = state_dir()
    with file_lock(folder / ".state.lock"):
        state = read_state()
        mutate(state)
        atomic_json(folder / "state.json", state)
        return state


_profile_lock = threading.Lock()


def read_machine_profile():
    path = state_dir() / "machine_profile.json"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {"observedAt": None, "discoveredClis": {}, "localModels": [], "metrics": {}}


def _update_profile(mutate):
    folder = state_dir()
    with _profile_lock, file_lock(folder / ".machine_profile.lock"):
        profile = read_machine_profile()
        mutate(profile)
        atomic_json(folder / "machine_profile.json", profile)
        return profile


def record_observation(discovered_clis, local_models):
    return _update_profile(lambda p: p.update(observedAt=time.time(), discoveredClis=discovered_clis,
                                               localModels=local_models))


def record_outcome(key, ok, latency_ms, reason=None):
    def update(profile):
        m = profile["metrics"].setdefault(key, dict(calls=0, successes=0, failures=0,
            consecutiveFailures=0, quotaHits=0, timeouts=0, totalLatencyMs=0))
        m["calls"] += 1
        m["successes" if ok else "failures"] += 1
        m["consecutiveFailures"] = 0 if ok else m["consecutiveFailures"] + 1
        m["quotaHits"] += int(reason == "quota")
        m["timeouts"] += int(reason == "timeout")
        m["totalLatencyMs"] += max(0, latency_ms)
        m["avgLatencyMs"] = round(m["totalLatencyMs"] / m["calls"], 2)
        m["lastStatus"] = "success" if ok else reason or "failure"
        m["lastSeenAt"] = time.time()
    _update_profile(update)


def cooldown_key(candidate):
    return candidate["cliId"] + "/" + candidate["model"]


def cooling(candidate, state):
    entry = state.get("cooldowns", {}).get(cooldown_key(candidate), {})
    return entry.get("expiresAt", 0) > time.time()


def set_cooldown(candidate, reason, seconds):
    def apply(state):
        key = cooldown_key(candidate)
        expiry = time.time() + seconds
        if expiry > state["cooldowns"].get(key, {}).get("expiresAt", 0):
            state["cooldowns"][key] = {"reason": reason, "expiresAt": expiry}
    update_state(apply)


def record_round(key, result):
    update_state(lambda state: state["rounds"].update({key: result}))
