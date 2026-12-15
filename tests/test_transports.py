import json
import os
import shutil
import sys
from pathlib import Path
from unittest.mock import patch

from test_aox_v4 import CLI, PY, ROOT, Fixture, dump, run, write
from engine import registry, state, sync, transport_cli as transport
from engine.transport_acp import run_acp


NATIVE = r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
assert os.getenv("AOX_ACTIVE") == "1"
assert os.getenv("PYTHONDONTWRITEBYTECODE") == "1"
assert not any(k in os.environ for k in ("ANTIGRAVITY_AGENT", "ANTIGRAVITY_CONVERSATION_ID",
               "CODEX_THREAD_ID", "CODEX_CI", "CODEX_SANDBOX", "CLAUDECODE"))
kind = Path(__file__).stem
if kind == "agy":
    assert args[args.index("--mode") + 1] == "plan"
    assert json.loads(sys.stdin.readline())["message"]["content"]
    if "claude-opus-5-5" in args:
        print(os.environ.get("MOCK_ERROR", "429 quota exceeded"))
        sys.exit(int(os.environ.get("MOCK_CODE", "0")))
    print(json.dumps({"event":"result","result":{"response":"顾问完成"}}))
elif kind == "grok":
    assert "--no-memory" in args and "--no-subagents" in args
    assert args[args.index("--permission-mode") + 1] == "plan"
    print("503 service unavailable", file=sys.stderr)
    sys.exit(1)
elif kind == "cursor-agent":
    assert args[args.index("--model") + 1] == "grok-4.7"
    assert args[args.index("--mode") + 1] == "ask"
    print("cursor complete")
else:
    data = sys.stdin.read()
    if "MUTATE" in data:
        Path("unexpected.md").write_text("oops")
    if "WRITE-A" in data:
        Path("a.md").write_text("done")
    if "WRITE-B" in data:
        Path("b.md").write_text("done")
    if "FAIL" in data:
        print("mock failed")
        sys.exit(1)
    print("ok")
'''

ACP = r'''
import json, os, sys
from pathlib import Path
def respond(payload):
    print(json.dumps({"jsonrpc":"2.0", **payload}), flush=True)
def option(key, values, current):
    return {"id":key,"category":key,"currentValue":current,
            "type":"select","options":[{"value":v, "name":v} for v in values]}
configs = [option("model",["m","other"],"other"),option("effort",["high","low"],"low"),
           option("mode",["edit","plan"],"edit")]
session = {"sessionId":"saved","configOptions":configs}
for line in sys.stdin:
    assert line.isascii()
    msg = json.loads(line)
    method, params = msg["method"], msg["params"]
    if method == "initialize":
        assert params["protocolVersion"] == 1 and params["clientCapabilities"] == {}
        result = {"protocolVersion":1,"agentCapabilities":{"loadSession":True}}
    elif method in ("session/new","session/load","session/resume"):
        assert Path(params["cwd"]) == Path.cwd() and params["mcpServers"] == []
        if method == "session/resume" and os.environ.get("MOCK_LOAD"):
            respond({"id":msg["id"],"error":{"code":-32601,"message":"no resume"}})
            continue
        if method != "session/new": assert params["sessionId"] == "saved"
        result = session
    elif method == "session/set_config_option":
        for o in configs:
            if o["id"] == params["configId"]: o["currentValue"] = params["value"]
        result = {"configOptions":configs}
    elif method == "session/prompt":
        assert all(o["currentValue"] == v for o,v in zip(configs,["m","high","plan"]))
        assert params["prompt"][0]["text"] == "中文"
        respond({"id":99,"method":"session/request_permission","params":{
            "sessionId":"saved","options":[{"kind":"allow_once","optionId":"go"},{"kind":"reject_once","optionId":"no"}]}})
        answer = json.loads(sys.stdin.readline())
        assert answer["id"] == 99 and answer["result"]["outcome"]["optionId"] == "no"
        respond({"method":"session/update","params":{"sessionId":"saved","update":{
            "sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"回执"}}}})
        result = {"stopReason":"end_turn"}
    else:
        raise ValueError(method)
    respond({"id":msg["id"],"result":result})
'''


class TestTransport(Fixture):
    def run_cli(self, *args):
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
                                     "CODEX_THREAD_ID": "fixture", "ANTIGRAVITY_AGENT": "fixture",
                                     "CLAUDECODE": "fixture"}):
            result = run([*CLI, *args], cwd=self.folder)
        self.assertTrue(result.stdout, result.stderr)
        return result.returncode, json.loads(result.stdout)

    def test_advisor_quota_and_false_success(self):
        registry.apply_preset("agy-codex-opus")
        self.install_mock("agy", NATIVE)
        for code in ("0", "1"):
            with patch.dict(os.environ, {"MOCK_CODE": code}):
                state.update_state(lambda s: s["cooldowns"].clear())
                rc, res = self.run_cli("run", "advise", ".", "review")
                self.assertEqual(rc, 0, res)
                self.assertEqual(res["output"], "顾问完成")
                self.assertEqual([a["model"] for a in res["attempts"]], ["claude-opus-5-5", "gemini-4-neon"])
                self.assertTrue(res["sameBrainFallback"])
                self.assertTrue(res["disclosure"])
                self.assertEqual(res["attempts"][0]["reason"], "quota")
                self.assertEqual(res["attempts"][0]["exitCode"], int(code))
                self.assertIn("antigravity/claude-opus-5-5", state.read_state()["cooldowns"])
                rc, res = self.run_cli("run", "advise", ".", "review")
                self.assertEqual(len(res["attempts"]), 1)
                self.assertTrue(res["sameBrainFallback"])
        metric = state.read_machine_profile()["metrics"]["antigravity/claude-opus-5-5"]
        self.assertEqual(metric["quotaHits"], 2)
        self.assertIsNone(transport.error_kind(0, "The code handles 429 correctly."))
        for answer in ('{"error":{"message":"rate limit exceeded","code":429}}',
                       "You've reached your usage limit.", "Service quota exceeded."):
            self.assertEqual(transport.error_kind(0, answer), "quota")

    def test_claude_policy_readonly_audit_and_timeout_metrics(self):
        self.install_mock("claude", """import json, sys, time
from pathlib import Path
args = sys.argv[1:]
assert "-p" in args and args[args.index("--output-format") + 1] == "json"
assert args[args.index("--effort") + 1] == "high" and "--tools" in args
task = sys.stdin.read()
assert "工作区严格只读" in task
if "MUTATE" in task: Path("bad.md").write_text("oops")
if "DELAY" in task: time.sleep(3)
print(json.dumps({"result": "done"}))
""")
        argv, stdin = transport.native_command("claude", "claude", {}, True, "read")
        self.assertNotIn("--model", argv)
        self.assertEqual(stdin, "read")
        base = ("run", "investigate", ".")
        flags = ("--role", "advisor", "--cli", "claude")
        rc, result = self.run_cli(*base, "review", *flags)
        self.assertEqual((rc, result["output"]), (0, "done"))
        rc, result = self.run_cli(*base, "MUTATE", *flags)
        self.assertEqual((rc, result["violations"]), (3, ["bad.md"]))
        rc, result = self.run_cli(*base, "DELAY", *flags, "--timeout", ".2")
        self.assertEqual(result["reason"], "timeout")
        metric = state.read_machine_profile()["metrics"]["claude/claude-opus-5-5"]
        self.assertEqual((metric["calls"], metric["failures"], metric["timeouts"]), (3, 2, 1))
        registry.apply_preset("agy-codex-opus")
        with self.assertRaises(registry.PolicyError):
            transport.run_job(dict(mode="investigate", folder=str(self.folder), prompt="review",
                                   role="advisor", cli="claude"))

    def test_native_sandbox_and_violation(self):
        for kind, flag, value in (("codex", "-s", "read-only"), ("agy", "--mode", "plan"),
                                  ("grok", "--permission-mode", "plan"), ("cursor", "--mode", "ask"),
                                  ("kimi", "--plan", None)):
            argv, _ = transport.native_command(kind, kind, {"model": "grok-4.7"}, True, "task")
            self.assertIn(flag, argv)
            if value:
                self.assertEqual(argv[argv.index(flag) + 1], value)
        self.install_mock("codex", NATIVE)
        code, result = self.run_cli("run", "investigate", ".", "MUTATE")
        self.assertEqual(code, 3, result)
        self.assertEqual(result["violations"], ["unexpected.md"])

    def test_grok_to_cursor_and_kimi_zero_retries(self):
        self.install_mock("grok", NATIVE)
        self.install_mock("cursor-agent", NATIVE)
        rc, res = self.run_cli("run", "investigate", ".", "search", "--role", "scout-global")
        self.assertEqual(rc, 0, res)
        self.assertEqual(res["output"], "cursor complete")
        self.assertEqual([a["cliId"] for a in res["attempts"]], ["grok", "cursor-grok"])
        self.assertEqual(res["attempts"][0]["reason"], "transient")
        self.install_mock("kimi", "import sys\nprint('429 quota exceeded', file=sys.stderr)\nsys.exit(1)")
        rc, res = self.run_cli("run", "investigate", ".", "国内", "--role", "scout-cn")
        self.assertNotEqual(rc, 0)
        self.assertEqual(len(res["attempts"]), 1)
        self.assertEqual(res["attempts"][0]["reason"], "quota")

    def test_acp_resume_load_and_refusal(self):
        script = write(self.base / "rpc.py", ACP)
        for sid, use_load in ((None, ""), ("saved", ""), ("saved", "1")):
            with patch.dict(os.environ, {"MOCK_LOAD": use_load}):
                result = run_acp([*PY, str(script)], self.folder, "中文", readonly=True,
                                 model="m", effort="high", session_id=sid, timeout=10)
            self.assertEqual(result, {"exitCode": 0, "sessionId": "saved", "stopReason": "end_turn", "output": "回执"})
        with self.assertRaises(registry.PolicyError):
            run_acp([*PY, str(script)], self.folder, "中文", model="missing", timeout=5)
        write(script, ACP.replace('["edit","plan"]', '["edit"]'))
        with self.assertRaises(registry.PolicyError):
            run_acp([*PY, str(script)], self.folder, "中文", model="m", timeout=5)

    def test_acp_single_edit_permission_obeys_ownership(self):
        base = ACP.replace('["m","high","plan"]', '["m","high","edit"]')
        for name, expected in (("owned.txt", "go"), ("peer.txt", "no"), ("README.md", "no")):
            call = '"toolCall":{"kind":"edit","locations":[{"path":' + json.dumps(name) + '}]},'
            script = write(self.base / "write-rpc.py", base.replace('"sessionId":"saved","options":',
                           call + '"sessionId":"saved","options":').replace('== "no"', '== "' + expected + '"'))
            result = run_acp([*PY, str(script)], self.folder, "中文", model="m", effort="high", readonly=False,
                             write_paths=[self.folder / "owned.txt", self.folder / "README.md"], timeout=5)
            self.assertEqual(result["exitCode"], 0)

    def test_generic_acp_catalog_entry_and_kimi_plan(self):
        agent = ACP.replace('params["prompt"][0]["text"] == "中文"', '"中文" in params["prompt"][0]["text"]')
        self.install_mock("gemini", agent.replace('["high","low"],"low"', '["high","low"],"high"'))
        code, result = self.run_cli("run", "investigate", ".", "中文", "--cli", "gemini", "--model", "m")
        self.assertEqual(code, 0, result)
        self.assertEqual(result["sessionId"], "saved")
        self.assertEqual(state.read_machine_profile()["metrics"]["gemini/m"]["successes"], 1)
        self.install_mock("kimi", agent.replace('"m"', '"k3d1-agent"').replace(
            'for line in sys.stdin:', 'assert "--plan" in sys.argv and "acp" in sys.argv\nfor line in sys.stdin:'))
        code, result = self.run_cli("run", "investigate", ".", "中文", "--role", "scout-cn")
        self.assertEqual(code, 0, result)
        self.assertEqual(result["cliId"], "kimi")

    def test_timeout_kills_child(self):
        script = write(self.base / "wait.py", "import time\ntime.sleep(15)")
        with self.assertRaises(TimeoutError):
            run_acp([*PY, str(script)], self.folder, "x", model="m", timeout=.25)

    def test_plan_isolation_and_exclusive_writers(self):
        self.install_mock("codex", NATIVE)
        jobs = [dict(mode="investigate", folder=str(self.folder), prompt=p) for p in ("good", "FAIL")]
        plan = self.base / "plan.json"
        dump(plan, {"jobs": jobs})
        rc, result = self.run_cli("run", "--plan", str(plan))
        self.assertEqual(rc, 1)
        self.assertEqual([r["exitCode"] for r in result["jobs"]], [0, 1])
        jobs = [dict(mode="build", folder=str(self.folder), prompt="WRITE-" + n,
                     writePaths=[n.lower() + ".md"]) for n in ("A", "B")]
        doc = {"jobs": jobs, "contract": "Independent files", "acceptance": "both contain done"}
        dump(plan, doc)
        rc, result = self.run_cli("run", "--plan", str(plan))
        self.assertEqual(rc, 0, result)
        self.assertEqual([(self.folder / p).read_text() for p in ("a.md", "b.md")], ["done", "done"])
        jobs[1]["writePaths"] = ["a.md"]
        with self.assertRaises(registry.PolicyError):
            transport.run_plan(doc)


class TestDistribution(Fixture):
    def setUp(self):
        super().setUp()
        self.source = self.base / "source"
        self.source.mkdir()
        for name in sync.FILES:
            shutil.copyfile(ROOT / name, self.source / name)
        for tree in sync.TREES:
            shutil.copytree(ROOT / tree, self.source / tree)
        self.dest = self.base / "installed/aox"
        self.home = self.base / "home"

    def test_manifest_sync_drift_stale_and_legacy(self):
        payload = sync.payload(self.source)
        self.assertNotIn("tests/test_aox_v4.py", payload)
        self.assertIn("presets/local-first.json", payload)
        auto = self.home / ".codex/skills/aox"
        auto.parent.mkdir(parents=True)
        legacy = self.base / "workspace/.agents/skills/old"
        write(legacy / "SKILL.md", "---\nname: aox\n---\nlegacy")
        write(self.source / "engine/old.py", "old = 1")
        r = sync.sync([self.dest], source=self.source, home=self.home)
        self.assertFalse(self.dest.exists())
        self.assertEqual(len(r), 2)
        sync.sync([self.dest], apply=True, source=self.source, home=self.home)
        def reports():
            return {Path(row["path"]): row["status"] for row in sync.doctor(
                [self.dest], [self.base / "workspace"], source=self.source, home=self.home)}
        self.assertEqual(reports()[self.dest], "IN_SYNC")
        self.assertEqual(reports()[auto], "IN_SYNC")
        self.assertIn("MISSING", reports().values())
        self.assertEqual(reports()[legacy], "LEGACY_SHADOW")
        stray = write(self.dest / "engine/shadow.py", "extra = True")
        self.assertEqual(reports()[self.dest], "DRIFTED")
        stray.unlink()
        write(self.dest / "engine/cli.py", "edited")
        self.assertEqual(reports()[self.dest], "DRIFTED")
        (self.source / "engine/old.py").unlink()
        write(self.dest / "my-note.txt", "mine")
        sync.sync([self.dest], apply=True, source=self.source, home=self.home)
        self.assertFalse((self.dest / "engine/old.py").exists())
        self.assertTrue((self.dest / "my-note.txt").is_file())
        self.assertEqual(reports()[self.dest], "IN_SYNC")

    def test_self_check_validates_preset_models_and_readme(self):
        from engine.cli import self_check
        preset = self.source / "presets/extra.json"
        dump(preset, {"schema": "invalid"})
        self.assertFalse(self_check(self.source)["ok"])
        dump(preset, {"schema": "aox-user-policy/4", "policies": {"driverModelAllowlist": {"device": ["new-v98"]}}})
        for doc in ("SKILL.md", "modes/review.md"):
            path = self.source / doc
            write(path, path.read_text(encoding="utf-8") + "\nnew-v98")
        readme = self.source / "README.md"
        write(readme, readme.read_text(encoding="utf-8") + "\n" + "E" + ":\\aox")
        report = self_check(self.source)
        issues = "\n".join(report["issues"])
        for text in ("Concrete model new-v98 in SKILL.md", "Concrete model new-v98 in modes/review.md",
                     "Machine-specific path in README.md"):
            self.assertIn(text, issues)
        self.assertEqual(report["documentedInstallExamples"], [])

    def test_installer_orders_preset_before_setup(self):
        scripts = self.base / "scripts"
        scripts.mkdir()
        trace = self.base / "calls.txt"
        if os.name == "nt":
            script = scripts / "install.ps1"
            shutil.copyfile(ROOT / "bin/install.ps1", script)
            write(scripts / "aox.ps1", "($args -join ' ') | Add-Content $env:AOX_TEST_TRACE\nexit 0")
            runner = [str(Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"),
                      "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)]
            flag = "-Preset"
        else:
            script = scripts / "install.sh"
            shutil.copyfile(ROOT / "bin/install.sh", script)
            write(scripts / "aox.sh", 'echo "$*" >> "$AOX_TEST_TRACE"')
            runner = ["/bin/sh", str(script)]
            flag = "--preset"
        for args in ([], [flag, "local-first"]):
            trace.write_bytes(b"")
            proc = run([*runner, *args], env={**os.environ, "PATH": os.defpath,
                                               "AOX_TEST_TRACE": str(trace)})
            self.assertEqual(proc.returncode, 0, proc.stderr)
            expected = ["self-check", "sync --apply"]
            if args:
                expected.append("preset apply local-first")
            self.assertEqual(trace.read_text().splitlines(), [*expected, "setup", "doctor"])

    def test_hostile_manifest_and_partial_sync(self):
        sync.sync([self.dest], apply=True, source=self.source, home=self.home)
        manifest = self.dest / sync.MANIFEST
        before = manifest.read_bytes()
        write(self.source / "engine/one.py", "x=1")
        with patch.object(sync, "atomic_write", side_effect=PermissionError("busy")):
            with self.assertRaises(PermissionError):
                sync.sync([self.dest], apply=True, source=self.source, home=self.home)
        self.assertEqual(manifest.read_bytes(), before)
        dump(manifest, {"files": {"../user-file": "old"}})
        with self.assertRaises(ValueError):
            sync.sync([self.dest], apply=True, source=self.source, home=self.home)

    def test_sync_skips_cloud_placeholder_case_rename_and_cleans_legacy_v3(self):
        # 1. Legacy v3 cleanup on first manifest upgrade without touching unrelated user files
        write(self.dest / "SKILL.md", "v3")
        write(self.dest / "scripts/aox_preflight.py", "old")
        write(self.dest / "references/work_order_templates.md", "old")
        write(self.dest / "keep-me.txt", "keep")
        res = sync.sync([self.dest], apply=True, source=self.source, home=self.home)
        self.assertIn("scripts/aox_preflight.py", res[0]["removed"])
        self.assertFalse((self.dest / "scripts/aox_preflight.py").exists())
        self.assertFalse((self.dest / "references/work_order_templates.md").exists())
        self.assertTrue((self.dest / "keep-me.txt").is_file())

        # 2. Cloud placeholder file is flagged without reading/hydrating it
        target_cli = self.dest / "engine/cli.py"
        with patch.object(sync, "cloud_placeholder", side_effect=lambda p: Path(p) == target_cli):
            with patch.object(Path, "read_bytes", side_effect=AssertionError("should not hydrate placeholder")) as _:
                self.assertIsNone(sync._hash(target_cli))
            rows = {Path(r["path"]): r for r in sync.doctor([self.dest], source=self.source, home=self.home)}
            self.assertEqual(rows[self.dest]["status"], "DRIFTED")
            self.assertIn("engine/cli.py (cloud placeholder)", rows[self.dest]["differences"])

        # 3. Case-only rename on Windows/macOS must not delete the newly written file
        if os.name == "nt" or sys.platform == "darwin":
            write(self.source / "engine/CaseTest.py", "v = 1\n")
            sync.sync([self.dest], apply=True, source=self.source, home=self.home)
            (self.source / "engine/CaseTest.py").unlink()
            write(self.source / "engine/casetest.py", "v = 2\n")
            sync.sync([self.dest], apply=True, source=self.source, home=self.home)
            self.assertTrue((self.dest / "engine/casetest.py").is_file())
            self.assertEqual((self.dest / "engine/casetest.py").read_text(), "v = 2\n")

    def test_sync_deduplicates_t3_link_pointing_into_home_gemini_skills(self):
        gemini_skills = self.home / ".gemini/config/skills"
        gemini_skills.mkdir(parents=True)
        t3_config = self.home / ".t3/userdata/providers/antigravity/hash123/config"
        t3_config.mkdir(parents=True)
        t3_skills = t3_config / "skills"
        if os.name == "nt":
            proc = run(["cmd", "/c", "mklink", "/J", str(t3_skills), str(gemini_skills)])
            self.assertEqual(proc.returncode, 0, proc.stderr)
        else:
            t3_skills.symlink_to(gemini_skills)
        res = sync.sync([], apply=True, source=self.source, home=self.home)
        paths = [Path(r["path"]) for r in res]
        self.assertEqual(paths, [gemini_skills.resolve() / "aox"])
        rows = {Path(r["path"]): r["status"] for r in sync.doctor([], source=self.source, home=self.home)}
        self.assertEqual(rows[gemini_skills.resolve() / "aox"], "IN_SYNC")
