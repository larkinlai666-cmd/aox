"""Line-delimited ACP v1 client. The server never receives host filesystem tools."""
import json
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path

from .guardrails import format_acp_ascii
from .project_profile import is_protected_read_file, is_readonly_path, is_shared_ledger
from .registry import PolicyError


def child_env():
    env = os.environ.copy()
    for key in ("ANTIGRAVITY_AGENT", "ANTIGRAVITY_CONVERSATION_ID", "CODEX_THREAD_ID",
                "CODEX_CI", "CODEX_SANDBOX", "CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT",
                "OPENCODE", "OPENCODE_SESSION_ID", "OPENCODE_CLIENT"):
        env.pop(key, None)
    env.update(AOX_ACTIVE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    return env


def start_process(argv, cwd):
    return subprocess.Popen(argv, cwd=cwd, env=child_env(), stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=os.name != "nt",
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)


def kill_tree(proc):
    if os.name == "nt":
        if proc.poll() is None:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        # Always attempt process-group kill even if leader exited, so lingering grandchildren die too.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if proc.poll() is None:
        proc.kill()
    proc.wait()


class RpcError(RuntimeError):
    def __init__(self, error):
        self.code = error.get("code")
        super().__init__(json.dumps(error, ensure_ascii=False))


class Client:
    def __init__(self, proc, timeout, readonly, folder, write_paths, profile, *, deadline=None):
        self.proc = proc
        now_m = time.monotonic()
        t_dead = now_m + timeout
        self.deadline = min(t_dead, deadline) if deadline is not None else t_dead
        self.readonly = readonly
        self.folder = Path(folder).resolve()
        self.write_paths = [Path(p).resolve() for p in write_paths]
        self.profile = profile
        self.incoming = queue.Queue()
        self.sequence = 0
        self.chunks = []
        self.errors = bytearray()
        self.session = None
        self.threads = [threading.Thread(target=fn, daemon=True) for fn in (self._stdout, self._stderr)]
        for thread in self.threads:
            thread.start()

    def _stdout(self):
        try:
            for line in self.proc.stdout:
                self.incoming.put(line)
        finally:
            self.incoming.put(None)

    def _stderr(self):
        for data in iter(lambda: self.proc.stderr.read(4096), b""):
            self.errors.extend(data)
            del self.errors[:-16000]

    def send(self, msg):
        try:
            self.proc.stdin.write((format_acp_ascii({"jsonrpc": "2.0", **msg}) + "\n").encode("ascii"))
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self.threads[1].join(timeout=0.2)
            raise RuntimeError("ACP disconnected: " + self.errors.decode(errors="replace")) from exc

    def request(self, method, params):
        if time.monotonic() >= self.deadline:
            raise TimeoutError(f"ACP deadline exceeded before {method}")
        self.sequence += 1
        seq = self.sequence
        self.send({"id": seq, "method": method, "params": params})
        while True:
            rem = self.deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"ACP timeout during {method}")
            try:
                line = self.incoming.get(timeout=rem)
            except queue.Empty as exc:
                raise TimeoutError(f"ACP timeout during {method}") from exc
            if line is None:
                self.threads[1].join(timeout=0.2)
                raise RuntimeError("ACP disconnected: " + self.errors.decode(errors="replace"))
            if time.monotonic() > self.deadline:
                raise TimeoutError(f"ACP timeout during {method}")
            msg = json.loads(line.decode("utf-8-sig"))
            if msg.get("jsonrpc") != "2.0":
                raise ValueError("Invalid ACP JSON-RPC version")
            if "method" in msg:
                self.handle_event(msg)
            elif msg.get("id") == seq:
                if "error" in msg:
                    raise RpcError(msg["error"])
                return msg["result"]

    def permit_edit(self, params):
        call = params.get("toolCall", {})
        if self.readonly or params.get("sessionId") != self.session or call.get("kind") != "edit":
            return False
        locations = call.get("locations", [])
        if not locations:
            return False
        root = getattr(self.profile, "root", self.folder)
        for location in locations:
            name = location.get("path")
            if not isinstance(name, str) or not name:
                return False
            path = (self.folder / name).resolve()
            if not path.is_relative_to(root) or not any(path.is_relative_to(p) for p in self.write_paths):
                return False
            relative = path.relative_to(root).as_posix()
            if (is_readonly_path(relative, self.profile) or is_shared_ledger(relative, self.profile)
                    or is_protected_read_file(relative, self.profile)):
                return False
        return True

    def handle_event(self, msg):
        method, params = msg["method"], msg.get("params", {})
        if method == "session/request_permission" and "id" in msg:
            kind = "allow_once" if self.permit_edit(params) else "reject_once"
            option = next((o for o in params.get("options", []) if o.get("kind") == kind), None)
            outcome = ({"outcome": "selected", "optionId": option["optionId"]} if option else
                       {"outcome": "cancelled"})
            self.send({"id": msg["id"], "result": {"outcome": outcome}})
        elif "id" in msg:
            self.send({"id": msg["id"], "error": {"code": -32601, "message": "Unsupported client method"}})
        elif method == "session/update" and params.get("sessionId") == self.session:
            update = params.get("update", {})
            content = update.get("content", {})
            if update.get("sessionUpdate") == "agent_message_chunk" and content.get("type") == "text":
                self.chunks.append(content["text"])

    def configure(self, session, model, effort):
        configs = session.get("configOptions", [])
        eff_model = None if model in {None, "", "default"} else model
        settings = [("model", [eff_model]), ("effort", [effort])]
        if self.readonly:
            settings.append(("mode", ["read-only", "readonly", "plan", "ask"]))
        for category, choices in settings:
            if not choices[0]:
                continue
            aliases = {"effort", "reasoning", "reasoning_effort", "thinking", "thought_level", "thought_level_id"}
            names = aliases if category == "effort" else {category}
            option = next((o for o in configs if o.get("category") in names or o.get("id") in names), None)
            if not option:
                if category == "effort":
                    continue
                legacy = session.get("modes" if category == "mode" else "models", {})
                values = [o.get("id", o.get("modelId")) for o in legacy.get(
                    "availableModes" if category == "mode" else "availableModels", [])]
                selected = next((v for v in choices if v in values), None)
                if not selected:
                    raise PolicyError(f"ACP cannot confirm requested {category}: {choices}")
                key = "modeId" if category == "mode" else "modelId"
                self.request("session/set_" + category, {"sessionId": self.session, key: selected})
                continue
            values = [item.get("value") for group in option.get("options", [])
                      for item in group.get("options", [group])]
            selected = next((v for v in choices if v in values or v == option.get("currentValue")), None)
            if not selected:
                raise PolicyError(f"ACP unsupported {category}: {choices}")
            if selected != option.get("currentValue"):
                response = self.request("session/set_config_option", {"sessionId": self.session,
                                        "configId": option["id"], "value": selected})
                configs = response["configOptions"]
                if not any(o["id"] == option["id"] and o.get("currentValue") == selected for o in configs):
                    raise PolicyError(f"ACP failed to confirm {category}")

    def turn(self, folder, prompt, model, effort, session_id):
        hello = self.request("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                            "clientInfo": {"name": "aox", "version": "4"}})
        if hello.get("protocolVersion") != 1:
            raise ValueError("Unsupported ACP protocol version")
        params = {"cwd": str(Path(folder).resolve()), "mcpServers": []}
        if session_id:
            params["sessionId"] = session_id
            try:
                session = self.request("session/resume", params)
            except RpcError as exc:
                if exc.code != -32601:
                    raise
                session = self.request("session/load", params)
        else:
            session = self.request("session/new", params)
        self.session = session.get("sessionId") or session_id
        if not self.session:
            raise ValueError("Missing ACP session id")
        self.configure(session, model, effort)
        result = self.request("session/prompt", {"sessionId": self.session,
                              "prompt": [{"type": "text", "text": prompt}]})
        return {"exitCode": 0 if result.get("stopReason") == "end_turn" else 1,
                "stopReason": result.get("stopReason"), "sessionId": self.session,
                "output": "".join(self.chunks)}


def run_acp(argv, folder, prompt, *, model, effort=None, readonly=True, session_id=None,
            timeout=300, write_paths=(), profile=None, deadline=None):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("ACP deadline exceeded before process launch")
    with start_process(argv, folder) as proc:
        if deadline is not None and time.monotonic() >= deadline:
            kill_tree(proc)
            raise TimeoutError("ACP deadline exceeded after process launch")
        client = Client(proc, timeout, readonly, folder, write_paths, profile, deadline=deadline)
        try:
            return client.turn(folder, prompt, model, effort, session_id)
        finally:
            kill_tree(proc)
            for thread in client.threads:
                thread.join(timeout=1)
