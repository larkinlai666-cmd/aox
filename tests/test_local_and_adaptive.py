"""Offline policy, learning and HTTP inference integration tests."""
import concurrent.futures
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from test_aox_v4 import CLI, Fixture, dump, run
from engine import modes, registry, state, transport_cli, transport_local as local


class HostFixture(Fixture):
    def cli(self, *args):
        proc = run([*CLI, *args], cwd=self.folder)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        return json.loads(proc.stdout)


class TestAdaptive(HostFixture):
    def test_presets_and_policy_on_all_routes(self):
        self.assertIn("local-first", self.cli("preset", "list"))
        self.assertEqual(self.cli("preset", "show", "agy-codex-opus")["schema"], "aox-user-policy/4")
        caps = {"providers": [{"driverKind": "claudeAgent", "models": ["novel"]},
                              {"driverKind": "cursor", "models": ["other"]}]}
        for active in (False, True, False):
            if active:
                self.cli("preset", "apply", "agy-codex-opus")
            else:
                self.cli("preset", "clear")
            reg = registry.load_registry()
            for provider in caps["providers"]:
                result = registry.resolve(reg, {"providers": [provider]}, ["advisor"])
                self.assertEqual(result["missingRoles"], ["advisor"] if active else [])
                self.assertEqual(result["status"], "DEGRADED_START" if active else "READY")
            if active:
                self.assertEqual(self.cli("preset", "show")["id"], "agy-codex-opus")
                self.assertIsNone(registry.load_registry(apply_policy=False)["activePreset"])
                approved = {"providers": [{"driverKind": "cursor", "models": ["grok-4.7"]}]}
                self.assertEqual(registry.resolve(reg, approved, ["advisor"])["status"], "READY")

    def test_preset_deep_merge_and_atomic_rejection(self):
        path = self.base / "custom.json"
        preset = dict(schema="aox-user-policy/4", id="custom", policies={"maxParallel": {"localBatch": 7}},
                      roleOverrides={"advisor": {"title": "custom", "candidates": []}},
                      localPreferences={"preferTiers": ["small"]},
                      localEndpoints=[{"id": "lmstudio", "probeTimeoutSec": 0.2}])
        registry.apply_preset(dump(path, preset))
        reg = registry.load_registry()
        self.assertEqual(reg["roles"]["advisor"]["candidates"], [])
        self.assertEqual(reg["policies"]["maxParallel"]["localBatch"], 7)
        self.assertEqual(reg["policies"]["maxParallel"]["write"], 6)
        self.assertEqual(reg["localEndpoints"][1]["kind"], "openai")
        for invalid in ({"schema": "bad"}, dict(preset, policies={"forbiddenDrivers": "bad"})):
            with self.assertRaises(registry.PolicyError):
                registry.apply_preset(dump(path, invalid))
            self.assertEqual(registry.load_registry(), reg)

    def test_adapt_online_heterogeneous_and_cooldown(self):
        caps = {"inheritedProviderInstanceId": "host", "providers": [
            {"driverKind": "future", "providerInstanceId": "host", "models": ["v9"]},
            {"driverKind": "future", "providerInstanceId": "second", "models": ["v9"]},
            {"driverKind": "unavailable", "online": False, "models": ["offline"]},
            {"driverKind": "blocked", "canRunChildTask": False, "models": ["nochild"]},
            {"driverKind": "other", "providerInstanceId": "foreign", "models": ["v10"]}]}
        result = registry.resolve(self.reg, {"structuredContent": caps}, ["advisor", "local-worker"], local_models=[])
        advisor = result["dispatchTargets"]["advisor"]
        self.assertTrue(advisor["adapted"])
        self.assertEqual(advisor["providerInstanceId"], "foreign")
        fallback = result["dispatchTargets"]["local-worker"]
        self.assertTrue(fallback["localUnavailable"])
        self.assertEqual(fallback["fallbackRole"], "scanner")
        self.assertFalse(result["missingRoles"])
        state.set_cooldown({"cliId": "other", "model": "v10"}, "quota", 15)
        again = registry.resolve(self.reg, caps, ["advisor"])
        self.assertEqual(again["dispatchTargets"]["advisor"]["providerInstanceId"], "second")

    def test_learning_thresholds_cooldown_and_recovery(self):
        spec = self.reg["roles"]["builder-fast"]
        first = spec["candidates"][0]
        key = state.cooldown_key(first)
        def ranked():
            return list(registry.candidates(self.reg, "builder-fast", state.read_state()))
        for reason in ("quota", "timeout"):
            state.record_outcome(key, False, 20, reason)
        self.assertTrue(ranked()[-1]["adaptiveDemoted"])
        self.assertEqual(ranked()[-1]["model"], first["model"])
        state.record_outcome(key, True, 5)
        self.assertTrue(ranked()[-1]["adaptiveDemoted"])
        m = state.read_machine_profile()["metrics"][key]
        self.assertEqual([m[k] for k in ("calls", "failures", "successes", "consecutiveFailures", "timeouts",
                                         "quotaHits", "avgLatencyMs", "lastStatus")], [3, 2, 1, 0, 1, 1, 15, "success"])
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: state.record_outcome(key, True, 10), range(6)))
        self.assertEqual(state.read_machine_profile()["metrics"][key]["calls"], 9)
        self.assertEqual(ranked()[0]["model"], first["model"])
        state.set_cooldown(first, "quota", 45)
        self.assertNotIn(key, [state.cooldown_key(t) for t in ranked()])

    def test_windows_custom_mode(self):
        path = state.state_dir() / "modes/windows.md"
        path.parent.mkdir(parents=True)
        path.write_bytes(("---\nid: windows\nname: Card\ndefault_role: scanner\naccess: read\noutput: facts\n"
                          "max_rounds: 2\nexec: false\ndiff: false\n---\nfirst\n=== 再来一轮 ===\nsecond\n")
                         .replace("\n", "\r\n").encode())
        card = modes.load_modes(self.reg)["windows"]
        self.assertEqual((card["body"], card["followup"]), ("first", "second"))


class TestLocal(HostFixture):
    def setUp(self):
        super().setUp()
        self.lock = threading.Lock()
        self.active = self.peak = 0
        self.gate = None
        self.gated_items = set()
        self.requests = []
        fixture = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, data):
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/ollama/api/tags":
                    self.reply({"models": [{"name": "named-7b", "details": {"parameter_size": "72.0B"}},
                                           {"name": "edge-16b"}, {"name": "tiny-7b"}]})
                elif self.path == "/compatible/v1/models":
                    self.reply({"data": [{"id": "edge-40b"}, {"id": "unknown"}]})
                else:
                    self.send_error(404)

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                content = data["messages"][-1]["content"]
                with fixture.lock:
                    fixture.active += 1
                    fixture.peak = max(fixture.active, fixture.peak)
                    fixture.requests.append((self.path, data))
                try:
                    if content in fixture.gated_items:
                        try:
                            fixture.gate.wait(timeout=8)
                        except threading.BrokenBarrierError:
                            self.send_error(503)
                            return
                    if content == "fail":
                        self.send_error(429)
                        return
                    message = {"content": "echo " + content}
                    if self.path == "/ollama/api/chat":
                        self.reply({"message": message})
                    elif self.path == "/compatible/v1/chat/completions":
                        self.reply({"choices": [{"message": message}]})
                    else:
                        self.send_error(404)
                finally:
                    with fixture.lock:
                        fixture.active -= 1

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = "http://127.0.0.1:" + str(server.server_port)
        endpoints = [{"id": "ollama", "url": self.url + "/ollama", "kind": "ollama"},
                     {"id": "lmstudio", "url": self.url + "/compatible/v1", "kind": "openai"}]
        registry.apply_preset(dump(self.base / "http.json", dict(schema="aox-user-policy/4", id="mock",
                                                                 localEndpoints=endpoints)))
        self.reg = registry.load_registry()

    def test_discovery_protocols_tiers_and_execution(self):
        models = local.discover_local_models(self.reg)
        values = {m["model"]: (m["tier"], m["paramsB"]) for m in models}
        self.assertEqual(values, {"named-7b": ("large", 72), "edge-16b": ("medium", 16),
                                  "tiny-7b": ("small", 7), "edge-40b": ("medium", 40), "unknown": ("unknown", None)})
        for model in ("named-7b", "edge-40b"):
            entry = local.select_model(models, self.reg, model)
            result = local.run_local(entry, "试题", system_prompt="test")
            self.assertEqual((result["exitCode"], result["tokensCost"], result["output"]), (0, 0, "echo 试题"))
            self.assertEqual(result["costClass"], "zero-token")
            self.assertTrue(result["draftNotice"])
            payload = self.requests[-1][1]
            self.assertEqual(set(payload), {"model", "messages", "stream"})
            self.assertFalse(payload["stream"])
            self.assertEqual(payload["messages"][0]["role"], "system")
        caps = {"providers": []}
        for order, expected in ((["large", "small"], "named-7b"), (["small"], "tiny-7b")):
            self.reg["localPreferences"] = {"preferTiers": order}
            target = registry.resolve(self.reg, caps, ["local-worker"], local_models=models)["dispatchTargets"]
            self.assertEqual((target["local-worker"]["transport"], target["local-worker"]["model"]), ("local", expected))
        only_env = dict(self.reg, localEndpoints=[])
        for env in (self.url + "/ollama," + self.url + "/compatible",
                    json.dumps([self.url + "/ollama", self.url + "/compatible"])):
            with patch.dict(os.environ, {"AOX_LOCAL_ENDPOINTS": env}):
                self.assertEqual(local.discover_local_models(only_env), models)

    def test_http_batch_isolation_concurrency_and_profile(self):
        items = [{"id": "a", "content": "ok"}, "fail", "other", 42, "last"]
        self.gate = threading.Barrier(2)
        self.gated_items = {"ok", "fail"}
        result = local.offload_batch(items, "summarize", registry=self.reg)
        self.assertEqual(self.peak, 2)
        self.assertEqual([r["id"] for r in result["results"]], ["a", 1, 2, 3, 4])
        self.assertEqual([r["exitCode"] for r in result["results"]], [0, 1, 0, 1, 0])
        self.assertEqual(result["tokensCost"], 0)
        profile = state.read_machine_profile()["metrics"]["local/named-7b"]
        self.assertEqual((profile["calls"], profile["successes"], profile["quotaHits"]), (4, 3, 1))
        self.peak = 0
        self.gate = threading.Barrier(3)
        self.gated_items = {"one", "two", "three"}
        local.offload_batch(["one", "two", "three"], "extract", registry=self.reg, workers=3)
        self.assertEqual(self.peak, 3)

    def test_cli_observation_and_normal_dispatch(self):
        for action in ("setup", "show"):
            obs = self.cli(action)
            self.assertEqual(obs["activePreset"], "mock")
            self.assertEqual(obs["localModels"], state.read_machine_profile()["localModels"])
            self.assertTrue(obs["machineProfile"]["observedAt"])
        self.assertEqual(len(self.cli("local", "probe")["localModels"]), 5)
        self.assertEqual(self.cli("local", "run", "--model", "edge-40b", "--prompt", "hi")["output"], "echo hi")
        inputs = dump(self.base / "items.json", ["one", "two"])
        result = self.cli("local", "batch", "--input", str(inputs), "--workers", "1", "--instruction", "work")
        self.assertEqual([r["output"] for r in result["results"]], ["echo one", "echo two"])
        result = self.cli("run", "investigate", ".", "摘要", "--role", "local-worker")
        self.assertEqual(result["transport"], "local")
        self.assertIn("摘要", result["output"])

    def test_unavailable_then_scanner_fallback(self):
        with socket.socket() as bound:
            bound.bind(("127.0.0.1", 0))
            self.reg["localEndpoints"] = [{"url": "http://127.0.0.1:" + str(bound.getsockname()[1])}]
            start = time.monotonic()
            result = local.offload_batch(["x"], "test", registry=self.reg)
            self.assertLess(time.monotonic() - start, 2)
        self.assertEqual(result, {"status": "LOCAL_UNAVAILABLE", "results": [], "exitCode": 0})
        self.install_mock("codex", "print('scanner')")
        with patch.object(local, "discover_local_models", return_value=[]):
            result = transport_cli.run_job(dict(mode="investigate", role="local-worker",
                                                folder=str(self.folder), prompt="summary"))
        self.assertEqual((result["exitCode"], result["output"], result["localUnavailable"]), (0, "scanner", True))
