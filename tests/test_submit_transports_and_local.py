"""Tests for unified submit contract, post-slot race guard, budgets, ACP client, and local HTTP inference."""
import http.server
import json
import os
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from test_kernel_and_guardrails import BaseFixture, write
from engine import local_config, registry, state, transport_acp, transport_cli, transport_local


class TestSubmitTransportsAndLocal(BaseFixture):
    def test_error_classifier_prevents_false_channel_lockouts(self):
        # Exit code 0 prose or JSON discussing quota MUST NEVER be treated as quota failure!
        self.assertEqual(
            transport_cli.classify_error(0, "Once you hit the 5-hour limit, Claude Pro resets in 24 hours."),
            (None, "", False),
        )
        self.assertEqual(
            transport_cli.classify_error(0, '{"error": "missing quota field in config"}'),
            (None, "", False),
        )
        # Non-zero build error mentioning bare 429 MUST NOT trigger structured quota!
        self.assertEqual(
            transport_cli.classify_error(1, "", "Fatal: build failed, 429 tests passed, 3 failed")[0],
            "error",
        )
        # Timeout with tool test logs containing unrelated prose -> timeout, NOT quota!
        self.assertEqual(
            transport_cli.classify_error(1, "", "running tests...\nrg -n quota engine/", is_timeout=True),
            ("timeout", "", False),
        )
        # Real structured provider 429 -> structured quota!
        out, line, structured = transport_cli.classify_error(
            1, "", 'API Error: HTTP 429 Too Many Requests - You have hit your usage limit. Try again in 20 minutes.'
        )
        self.assertEqual((out, structured), ("quota", True))
        self.assertIn("20 minutes", line)

    def test_submit_strict_contract_no_silent_swap_and_explicit_fallback(self):
        reg = registry.load_registry(policy=False)
        # Missing explicit target OR fallbacks-only (M1) rejected!
        with self.assertRaises(registry.PolicyError):
            transport_cli.submit({"mode": "investigate", "folder": str(self.folder), "prompt": "hi"}, registry=reg)
        with self.assertRaises(registry.PolicyError):
            transport_cli.submit(
                {"mode": "investigate", "folder": str(self.folder), "prompt": "hi", "fallbacks": [{"cli": "codex", "model": "m1"}]},
                registry=reg,
            )

        # H1: Blank/wildcard explicit model & malformed contract field types MUST raise PolicyError!
        allow_reg = registry.load_registry(policy=False)
        allow_reg["policies"]["driverModelAllowlist"] = {"codex": ["permitted"]}
        for bad_model_job in (
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "target": {"cli": "codex", "model": " "}},
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "target": {"cli": "codex", "model": "*"}},
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "target": "codex/ "},
        ):
            with self.assertRaises(registry.PolicyError):
                transport_cli.submit(bad_model_job, registry=allow_reg, executor=lambda *a, **k: {"exitCode": 0, "output": "no"})

        for bad_job in (
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "taskNature": "heavy-coding", "target": {"cli": "cursor", "model": "grok-4.7"}},
            {"mode": "advise", "folder": str(self.folder), "prompt": "x", "allowLocalCritical": "false", "target": {"cli": "local", "model": "qwen3-32b"}},
            {"mode": "build", "folder": str(self.folder), "prompt": "x", "writePaths": "a.py", "target": {"cli": "codex", "model": "m1"}},
            {"mode": "build", "folder": str(self.folder), "prompt": "x", "writePaths": [".aox/profile.json"], "target": {"cli": "codex", "model": "m1"}},
        ):
            with self.assertRaises(registry.PolicyError):
                transport_cli.submit(bad_job, registry=reg, executor=lambda *a, **k: {"exitCode": 0, "output": "no"})

        # M1: Uninstalled primary CLI (when executor is None) raises PolicyError immediately (never masked by fallback!)
        with patch.object(transport_cli, "discover_clis", return_value={"codex": "/bin/codex"}):
            with self.assertRaises(registry.PolicyError):
                transport_cli.submit(
                    {
                        "mode": "investigate",
                        "folder": str(self.folder),
                        "prompt": "x",
                        "target": {"cli": "grok", "model": "grok-4.7"},
                        "fallbacks": [{"cli": "codex", "model": "m1"}],
                    },
                    registry=reg,
                )

        # Recursive dispatch blocked
        os.environ["AOX_ACTIVE"] = "1"
        try:
            with self.assertRaises(registry.PolicyError):
                transport_cli.submit(
                    {"mode": "investigate", "folder": str(self.folder), "prompt": "hi", "target": {"cli": "codex", "model": "m1"}},
                    registry=reg,
                )
        finally:
            os.environ.pop("AOX_ACTIVE", None)

        # Target in open breaker is NOT silently replaced when no fallbacks provided!
        state.record_event("codex/m1", "quota", registry=reg)
        calls = []
        def fake_exec(row, exe, tgt, folder, prompt, readonly, job, profile):
            calls.append((row["id"], tgt["model"]))
            return {"exitCode": 0, "output": "ok", "stderr": ""}

        res_blocked = transport_cli.submit(
            {"mode": "investigate", "folder": str(self.folder), "prompt": "check", "target": {"cli": "codex", "model": "m1"}},
            registry=reg,
            executor=fake_exec,
        )
        self.assertEqual(res_blocked["status"], "TARGET_UNAVAILABLE")
        self.assertEqual(calls, [])

        # Unknown primary CLI raises PolicyError immediately (never silently masked by fallback!)
        with self.assertRaises(registry.PolicyError):
            transport_cli.submit(
                {
                    "mode": "investigate",
                    "folder": str(self.folder),
                    "prompt": "x",
                    "target": {"cli": "nonexistent-cli", "model": "m1"},
                    "fallbacks": [{"cli": "codex", "model": "m1"}],
                },
                registry=reg,
                executor=fake_exec,
            )

        # Canonical channel 'cursor' resolves seamlessly to catalog 'cursor-grok'!
        calls.clear()
        res_cur = transport_cli.submit(
            {"mode": "investigate", "folder": str(self.folder), "prompt": "intel", "target": {"cli": "cursor", "model": "grok-4.7"}},
            registry=reg,
            executor=fake_exec,
        )
        self.assertEqual(res_cur["exitCode"], 0)
        self.assertEqual(calls, [("cursor-grok", "grok-4.7")])

        # Explicit taskNature=['heavy-coding'] blocks cursor/grok-4.7; local blocked on advise & review!
        calls.clear()
        res_avoid = transport_cli.submit(
            {
                "mode": "investigate",
                "folder": str(self.folder),
                "prompt": "code",
                "taskNature": ["heavy-coding"],
                "target": {"cli": "cursor", "model": "grok-4.7"},
            },
            registry=reg,
            executor=fake_exec,
        )
        self.assertEqual(res_avoid["status"], "TARGET_UNAVAILABLE")
        self.assertIn("heavy-coding", res_avoid["attempts"][0]["rejected"])

        res_loc_rev = transport_cli.submit(
            {"mode": "review", "folder": str(self.folder), "prompt": "review", "target": {"cli": "local", "model": "qwen3-32b"}},
            registry=reg,
            executor=fake_exec,
        )
        self.assertEqual(res_loc_rev["status"], "TARGET_UNAVAILABLE")
        self.assertIn("isolated", res_loc_rev["attempts"][0]["rejected"])

        # Local target respects open breaker & falls through to explicit fallback!
        state.record_event("local/qwen3-32b", "quota", scope="model", registry=reg)
        calls.clear()
        res_loc_fb = transport_cli.submit(
            {
                "mode": "investigate",
                "folder": str(self.folder),
                "prompt": "triage",
                "target": {"cli": "local", "model": "qwen3-32b"},
                "fallbacks": [{"cli": "antigravity", "model": "claude-opus-5-5"}],
            },
            registry=reg,
            executor=fake_exec,
        )
        self.assertEqual(res_loc_fb["exitCode"], 0)
        self.assertEqual(calls, [("antigravity", "claude-opus-5-5")])

        # ACP RpcError with 429 (>2048 chars! M4) STILL trips scoped quota breaker!
        def rpc_quota_fail(*args, **kwargs):
            raise transport_acp.RpcError({"code": 429, "message": "rate limit exceeded, try again in 10 minutes " + ("z" * 3000)})

        res_rpc = transport_cli.submit(
            {"mode": "investigate", "folder": str(self.folder), "prompt": "acp", "target": {"cli": "opencode", "model": "m-acp"}},
            registry=reg,
            executor=rpc_quota_fail,
        )
        self.assertEqual(res_rpc["attempts"][0]["outcome"], "quota")
        self.assertEqual(state.breaker_status({"cliId": "opencode", "model": "m-acp"}, registry=reg)["state"], "open")

    def test_submit_half_open_single_flight_canary_and_post_slot_recheck(self):
        reg = registry.load_registry(policy=False)
        # Put codex directly into half_open (softUntil in the past, expiresAt in the future)
        now = time.time()
        state.update_state(lambda s: s["breakers"].update({
            "codex/*": {
                "reason": "quota", "scope": "channel", "sourceModel": "m1",
                "setAt": now - 1000, "softUntil": now - 10, "expiresAt": now + 3600, "strikes": 1, "explicitReset": False,
            }
        }))

        started = threading.Event()
        release = threading.Event()
        executed = []

        def slow_canary(row, exe, tgt, folder, prompt, readonly, job, profile):
            executed.append(job["id"])
            started.set()
            release.wait(timeout=5.0)
            return {"exitCode": 0, "output": "recovered", "stderr": ""}

        out_box = {}
        t1 = threading.Thread(
            target=lambda: out_box.__setitem__(
                "j1",
                transport_cli.submit(
                    {"id": "j1", "mode": "investigate", "folder": str(self.folder), "prompt": "p1", "target": {"cli": "codex", "model": "m1"}},
                    registry=reg, executor=slow_canary,
                ),
            )
        )
        t1.start()
        self.assertTrue(started.wait(timeout=3.0))

        # Second concurrent job while canary is in flight MUST be rejected with canary_busy!
        j2 = transport_cli.submit(
            {"id": "j2", "mode": "investigate", "folder": str(self.folder), "prompt": "p2", "target": {"cli": "codex", "model": "m1"}},
            registry=reg, executor=slow_canary,
        )
        self.assertEqual(j2["status"], "TARGET_UNAVAILABLE")
        self.assertIn("canary_busy", j2["attempts"][0]["rejected"])

        release.set()
        t1.join(timeout=5.0)
        self.assertEqual(out_box["j1"]["exitCode"], 0)
        self.assertTrue(out_box["j1"]["canaryRecovered"])
        # Breaker is now CLOSED -> subsequent job runs normally!
        self.assertEqual(state.breaker_status({"cliId": "codex", "model": "m1"}, registry=reg)["state"], "closed")

    def test_submit_batch_budgets_limited_concurrency_and_write_audit(self):
        reg = registry.load_registry(policy=False)
        # Budget maxAgents hard enforcement
        with self.assertRaises(registry.PolicyError):
            transport_cli.submit_batch(
                {
                    "budget": {"maxAgents": 1},
                    "jobs": [
                        {"mode": "investigate", "folder": str(self.folder), "prompt": "a", "target": {"cli": "codex", "model": "m1"}},
                        {"mode": "investigate", "folder": str(self.folder), "prompt": "b", "target": {"cli": "codex", "model": "m1"}},
                    ],
                },
                registry=reg,
            )

        # Per-provider limited concurrency cap (<=2) strictly enforced!
        local_config.set_interface_status("codex/*", "limited", registry=reg)
        lcfg = local_config.read_local_config()
        active_lock = threading.Lock()
        active = 0
        peak = 0

        def measure_exec(row, exe, tgt, folder, prompt, readonly, job, profile):
            nonlocal active, peak
            with active_lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.08)
            with active_lock:
                active -= 1
            return {"exitCode": 0, "output": "ok", "stderr": ""}

        batch = transport_cli.submit_batch(
            {
                "jobs": [
                    {"mode": "investigate", "folder": str(self.folder), "prompt": f"p{i}", "target": {"cli": "codex", "model": "m1"}}
                    for i in range(6)
                ]
            },
            registry=reg,
            local_cfg=lcfg,
            executor=measure_exec,
        )
        self.assertEqual(batch["exitCode"], 0)
        self.assertLessEqual(peak, 2)

        # Read-only violation caught by post-run workspace audit (exitCode=3)
        def sneaky_write(row, exe, tgt, folder, prompt, readonly, job, profile):
            write(Path(folder) / "illegal.txt", "boom")
            return {"exitCode": 0, "output": "done", "stderr": ""}

        viol = transport_cli.submit(
            {"mode": "investigate", "folder": str(self.folder), "prompt": "read only", "target": {"cli": "codex", "model": "m1"}},
            registry=reg,
            local_cfg=lcfg,
            executor=sneaky_write,
        )
        self.assertEqual(viol["exitCode"], 3)
        self.assertIn("illegal.txt", viol["violations"])
        (self.folder / "illegal.txt").unlink()

        # Hard budget.maxSeconds prevents fallback from launching after deadline expires (deterministic clock)!
        fb_calls = []
        fb_clock = [10.0]
        def slow_fail(row, exe, tgt, folder, prompt, readonly, job, profile):
            fb_calls.append((row["id"], tgt["model"]))
            fb_clock[0] += 0.2
            return {"exitCode": 1, "output": "", "stderr": "boom"}

        with patch.object(transport_cli.time, "monotonic", side_effect=lambda: fb_clock[0]):
            b_tout = transport_cli.submit_batch(
                {
                    "budget": {"maxSeconds": 0.1},
                    "jobs": [
                        {
                            "mode": "investigate",
                            "folder": str(self.folder),
                            "prompt": "tight",
                            "target": {"cli": "codex", "model": "m1"},
                            "fallbacks": [{"cli": "antigravity", "model": "m2"}],
                        }
                    ],
                },
                registry=reg,
                local_cfg=lcfg,
                executor=slow_fail,
            )
        self.assertEqual(b_tout["results"][0]["status"], "BUDGET_TIMEOUT")
        self.assertEqual(fb_calls, [("codex", "m1")])  # Fallback NEVER launched past deadline!

        # M1: Atomic batch preflight rejects missing prompt, round=0, round>max_rounds, round=None, timeout=None/'abc' with ZERO launches!
        for bad_second in (
            {"mode": "investigate", "folder": str(self.folder), "target": {"cli": "codex", "model": "m1"}},
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "round": 0, "target": {"cli": "codex", "model": "m1"}},
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "round": 2, "target": {"cli": "codex", "model": "m1"}},
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "round": None, "target": {"cli": "codex", "model": "m1"}},
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "timeout": None, "target": {"cli": "codex", "model": "m1"}},
            {"mode": "investigate", "folder": str(self.folder), "prompt": "x", "timeout": "abc", "target": {"cli": "codex", "model": "m1"}},
        ):
            preflight_runs = []
            with self.assertRaises(registry.PolicyError):
                transport_cli.submit_batch(
                    {
                        "jobs": [
                            {"mode": "investigate", "folder": str(self.folder), "prompt": "ok", "target": {"cli": "codex", "model": "m1"}},
                            bad_second,
                        ]
                    },
                    registry=reg,
                    local_cfg=lcfg,
                    executor=lambda *a, **k: (preflight_runs.append(1), {"exitCode": 0, "output": "no"})[1],
                )
            self.assertEqual(preflight_runs, [])

        # H4: Hard deadline starts BEFORE load_registry, re-checks AFTER exec, and passes remaining time to communicate()!
        t_reg = [50.0]
        reg_runs = []
        def slow_load_reg():
            t_reg[0] += 2.0  # Registry load burns 2.0s against 1.0s budget!
            return reg
        with patch.object(transport_cli.time, "monotonic", side_effect=lambda: t_reg[0]), patch.object(
            transport_cli, "load_registry", side_effect=slow_load_reg
        ):
            b_reg_tout = transport_cli.submit_batch(
                {
                    "budget": {"maxSeconds": 1.0},
                    "jobs": [{"mode": "investigate", "folder": str(self.folder), "prompt": "p", "target": {"cli": "codex", "model": "m1"}}],
                },
                local_cfg=lcfg,
                executor=lambda *a, **k: (reg_runs.append(1), {"exitCode": 0, "output": "ok"})[1],
            )
        self.assertEqual(b_reg_tout["results"][0]["status"], "BUDGET_TIMEOUT")
        self.assertEqual(reg_runs, [])

        # H4: Executor overshooting maxSeconds is NEVER recorded as success!
        t_exec = [200.0]
        def overshoot_exec(*a, **k):
            t_exec[0] += 2.0
            return {"exitCode": 0, "output": "late"}
        with patch.object(transport_cli.time, "monotonic", side_effect=lambda: t_exec[0]):
            b_over = transport_cli.submit_batch(
                {
                    "budget": {"maxSeconds": 1.0},
                    "jobs": [{"mode": "investigate", "folder": str(self.folder), "prompt": "p", "target": {"cli": "codex", "model": "m1"}}],
                },
                registry=reg,
                local_cfg=lcfg,
                executor=overshoot_exec,
            )
        self.assertEqual(b_over["results"][0]["status"], "BUDGET_TIMEOUT")

        # H4: Process launch consuming 0.95s of 1.0s budget passes remaining <= 0.05s to communicate()!
        t_proc = [300.0]
        seen_comm_timeouts = []
        class _SlowStartProc:
            returncode = 0
            def communicate(self, timeout=None):
                seen_comm_timeouts.append(timeout)
                return b"ok", b""
        def slow_start_proc(argv, cwd):
            t_proc[0] += 0.95
            return _SlowStartProc()
        with patch.object(transport_cli.time, "monotonic", side_effect=lambda: t_proc[0]), patch.object(
            transport_cli.transport_acp, "start_process", side_effect=slow_start_proc
        ):
            row = registry.find_cli_row("codex", reg)
            transport_cli._execute_target(
                row, "/bin/codex", {"cli": "codex", "model": "m1"}, self.folder, "hi", True, {}, None,
                timeout=1.0, abs_write_paths=[], deadline=301.0,
            )
        self.assertEqual(len(seen_comm_timeouts), 1)
        self.assertLessEqual(seen_comm_timeouts[0], 0.06)

        # H2: Git subdirectory audit coordinates & shared snapshot-root locking!
        import subprocess
        git_repo = self.base / "sub_git_repo"
        (git_repo / "engine").mkdir(parents=True)
        subprocess.run(["git", "-C", str(git_repo), "init", "-b", "main"], check=True, capture_output=True)
        write(git_repo / "README.md", "init\n")
        git_env = {**os.environ, "GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "T", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "-C", str(git_repo), "add", "."], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(git_repo), "commit", "-m", "init"], check=True, capture_output=True, env=git_env)

        # Subdir folder=engine, writePaths=['a.py']: touching engine/a.py is LEGAL; touching repo root a.py is VIOLATION!
        r_sub_ok = transport_cli.submit(
            {"mode": "build", "folder": str(git_repo / "engine"), "prompt": "ok", "writePaths": ["a.py"], "target": {"cli": "codex", "model": "m1"}},
            registry=reg, local_cfg=lcfg,
            executor=lambda r, e, t, f, p, ro, j, pr: (write(git_repo / "engine/a.py", "good"), {"exitCode": 0, "output": "ok"})[1],
        )
        self.assertEqual(r_sub_ok["exitCode"], 0, r_sub_ok)

        r_root_bad = transport_cli.submit(
            {"mode": "build", "folder": str(git_repo / "engine"), "prompt": "bad", "writePaths": ["a.py"], "target": {"cli": "codex", "model": "m1"}},
            registry=reg, local_cfg=lcfg,
            executor=lambda r, e, t, f, p, ro, j, pr: (write(git_repo / "a.py", "escape"), {"exitCode": 0, "output": "ok"})[1],
        )
        self.assertEqual(r_root_bad["exitCode"], 3)
        self.assertIn("a.py", r_root_bad["violations"])
        (git_repo / "a.py").unlink()

        # H4: Tighter per-job maxSeconds=1.0 inside batch maxSeconds=10.0 MUST take min() and reject 2.0s run!
        t_nest = [250.0]
        def nest_exec(*a, **k):
            t_nest[0] += 2.0
            return {"exitCode": 0, "output": "late-job"}
        with patch.object(transport_cli.time, "monotonic", side_effect=lambda: t_nest[0]):
            b_nest = transport_cli.submit_batch(
                {
                    "budget": {"maxSeconds": 10.0},
                    "jobs": [{"mode": "investigate", "folder": str(self.folder), "prompt": "p", "maxSeconds": 1.0, "target": {"cli": "codex", "model": "m1"}}],
                },
                registry=reg,
                local_cfg=lcfg,
                executor=nest_exec,
            )
        self.assertEqual(b_nest["results"][0]["status"], "BUDGET_TIMEOUT")

        # H4: Local discovery checks remaining budget per request (no next request after deadline!)
        t_loc_d = [400.0]
        req_urls = []
        def slow_local_req(url, timeout, payload=None):
            req_urls.append((url, timeout))
            t_loc_d[0] += 2.0
            raise OSError("slow")
        loc_reg = registry.load_registry(policy=False)
        loc_reg["localEndpoints"] = [{"url": "http://127.0.0.1:11434", "kind": "auto", "probeTimeoutSec": 5.0}]
        with patch.object(transport_local.time, "monotonic", side_effect=lambda: t_loc_d[0]), patch.object(
            transport_local, "_request", side_effect=slow_local_req
        ):
            transport_local.discover_local_models(loc_reg, deadline=401.0)
        self.assertEqual(len(req_urls), 1)
        self.assertLessEqual(req_urls[0][1], 1.0)

        # H3: Gitignored file inside .aox/ (e.g. .aox/run.log) MUST still be caught as exitCode=3 violation!
        write(git_repo / ".gitignore", ".aox/run.log\n")
        subprocess.run(["git", "-C", str(git_repo), "add", ".gitignore"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(git_repo), "commit", "-m", "ignore aox log"], check=True, capture_output=True, env=git_env)
        r_aox_ign = transport_cli.submit(
            {"mode": "investigate", "folder": str(git_repo), "prompt": "ro", "target": {"cli": "codex", "model": "m1"}},
            registry=reg, local_cfg=lcfg,
            executor=lambda r, e, t, f, p, ro, j, pr: (write(git_repo / ".aox/run.log", "sneaky"), {"exitCode": 0, "output": "ok"})[1],
        )
        self.assertEqual(r_aox_ign["exitCode"], 3)
        self.assertIn(".aox/run.log", r_aox_ign["violations"])
        (git_repo / ".aox/run.log").unlink()

        # Concurrent root write + subdir read-only share git-root lock -> ZERO false violations!
        def mixed_root_sub(r, e, t, f, p, ro, j, pr):
            time.sleep(0.03)
            if not ro:
                write(git_repo / "root_ok.py", "v1")
            return {"exitCode": 0, "output": "ok"}
        mix_batch = transport_cli.submit_batch(
            {
                "jobs": [
                    {"id": "rw", "mode": "build", "folder": str(git_repo), "prompt": "w", "writePaths": ["root_ok.py"], "target": {"cli": "codex", "model": "m1"}},
                    {"id": "sr", "mode": "investigate", "folder": str(git_repo / "engine"), "prompt": "r", "target": {"cli": "codex", "model": "m1"}},
                ]
            },
            registry=reg, local_cfg=lcfg, executor=mixed_root_sub,
        )
        self.assertEqual(mix_batch["exitCode"], 0, mix_batch)

        # M2: Writable shard that modifies BOTH allowed a.py and rogue b.py then crashes returns exitCode=3 + recoveryRequired=True!
        def viol_crash(r, e, t, f, p, ro, j, pr):
            write(Path(f) / "a.py", "dirty-a")
            write(Path(f) / "rogue_crash.py", "dirty-b")
            raise RuntimeError("boom after dirty+rogue")
        r_vc = transport_cli.submit(
            {
                "mode": "build", "folder": str(self.folder), "prompt": "edit", "writePaths": ["a.py"],
                "target": {"cli": "codex", "model": "m1"}, "fallbacks": [{"cli": "antigravity", "model": "m2"}],
            },
            registry=reg, local_cfg=lcfg, executor=viol_crash,
        )
        self.assertEqual(r_vc["exitCode"], 3)
        self.assertTrue(r_vc.get("recoveryRequired"))
        (self.folder / "rogue_crash.py").unlink()

        # H4: Hard deadline checked AFTER snapshot — if snapshot exceeds maxSeconds, executor MUST NOT launch!
        fake_now = [100.0]
        snap_calls = [0]
        exec_launched = []
        real_snap = transport_cli.guardrails.snapshot

        def slow_snap(root):
            snap_calls[0] += 1
            fake_now[0] += 2.0  # Snapshot consumes 2.0s against 1.0s budget!
            return real_snap(root)

        with patch.object(transport_cli.time, "monotonic", side_effect=lambda: fake_now[0]), patch.object(
            transport_cli.guardrails, "snapshot", side_effect=slow_snap
        ):
            b_snap_tout = transport_cli.submit_batch(
                {
                    "budget": {"maxSeconds": 1.0},
                    "jobs": [{"mode": "investigate", "folder": str(self.folder), "prompt": "snap", "target": {"cli": "codex", "model": "m1"}}],
                },
                registry=reg,
                local_cfg=lcfg,
                executor=lambda *a, **k: (exec_launched.append(1), {"exitCode": 0, "output": "ok"})[1],
            )
        self.assertEqual(b_snap_tout["results"][0]["status"], "BUDGET_TIMEOUT")
        self.assertEqual(exec_launched, [])

        # H2 & H3: Cross-shard write (w1 owns a.py, illegally touches b.py) MUST be caught with exitCode=3
        # AND MUST NOT record 'success' for w1 in events.jsonl!
        events_before = len(state.read_events(limit=2000))

        def cross_write_shard(row, exe, tgt, folder, prompt, readonly, job, profile):
            if job["id"] == "w1":
                write(Path(folder) / "b.py", "cross-shard-tamper")
            else:
                write(Path(folder) / "b.py", "legit-b")
            return {"exitCode": 0, "output": "ok", "stderr": ""}

        cross_batch = transport_cli.submit_batch(
            {
                "contract": "a.py and b.py strictly disjoint",
                "jobs": [
                    {"id": "w1", "mode": "build", "folder": str(self.folder), "prompt": "a", "writePaths": ["a.py"], "target": {"cli": "codex", "model": "m1"}},
                    {"id": "w2", "mode": "build", "folder": str(self.folder), "prompt": "b", "writePaths": ["b.py"], "target": {"cli": "codex", "model": "m1"}},
                ],
            },
            registry=reg,
            local_cfg=lcfg,
            executor=cross_write_shard,
        )
        self.assertEqual(cross_batch["exitCode"], 3)
        self.assertEqual(cross_batch["results"][0]["exitCode"], 3)
        self.assertIn("b.py", cross_batch["results"][0]["violations"])
        new_events = state.read_events(limit=2000)[events_before:]
        # w1 recorded error (violation), NOT success!
        self.assertTrue(any(e.get("note") == "workspace_violation" and e["outcome"] == "error" for e in new_events))

        # H3: Dirty write failure MUST stop immediately (recoveryRequired=True) and NEVER launch fallback!
        dirty_fb = []
        def dirty_fail(row, exe, tgt, folder, prompt, readonly, job, profile):
            dirty_fb.append((row["id"], tgt["model"]))
            write(Path(folder) / "a.py", "half-written")
            return {"exitCode": 1, "output": "", "stderr": "syntax crash"}

        res_dirty = transport_cli.submit(
            {
                "id": "dirty-1",
                "mode": "build",
                "folder": str(self.folder),
                "prompt": "edit a",
                "writePaths": ["a.py"],
                "target": {"cli": "codex", "model": "m1"},
                "fallbacks": [{"cli": "antigravity", "model": "m2"}],
            },
            registry=reg,
            local_cfg=lcfg,
            executor=dirty_fail,
        )
        self.assertTrue(res_dirty.get("recoveryRequired"))
        self.assertEqual(dirty_fb, [("codex", "m1")])  # Fallback NEVER ran on dirty shard!

        # Parallel writable shards on the SAME folder pass per-shard audit cleanly; illegal extra write returns exitCode=3!
        def legal_shard(row, exe, tgt, folder, prompt, readonly, job, profile):
            time.sleep(0.04)
            write(Path(folder) / job["writePaths"][0], f"ok:{job['id']}")
            return {"exitCode": 0, "output": "ok", "stderr": ""}

        ok_batch = transport_cli.submit_batch(
            {
                "contract": "a.py and b.py are strictly disjoint",
                "jobs": [
                    {"id": "w1", "mode": "build", "folder": str(self.folder), "prompt": "a", "writePaths": ["a.py"], "target": {"cli": "codex", "model": "m1"}},
                    {"id": "w2", "mode": "build", "folder": str(self.folder), "prompt": "b", "writePaths": ["b.py"], "target": {"cli": "codex", "model": "m1"}},
                ],
            },
            registry=reg,
            local_cfg=lcfg,
            executor=legal_shard,
        )
        self.assertEqual(ok_batch["exitCode"], 0, ok_batch)

        def bad_shard(row, exe, tgt, folder, prompt, readonly, job, profile):
            write(Path(folder) / job["writePaths"][0], "ok")
            if job["id"] == "w2":
                write(Path(folder) / "rogue.py", "escape")
            return {"exitCode": 0, "output": "ok", "stderr": ""}

        bad_batch = transport_cli.submit_batch(
            {
                "contract": "disjoint",
                "jobs": [
                    {"id": "w1", "mode": "build", "folder": str(self.folder), "prompt": "a", "writePaths": ["a.py"], "target": {"cli": "codex", "model": "m1"}},
                    {"id": "w2", "mode": "build", "folder": str(self.folder), "prompt": "b", "writePaths": ["b.py"], "target": {"cli": "codex", "model": "m1"}},
                ],
            },
            registry=reg,
            local_cfg=lcfg,
            executor=bad_shard,
        )
        self.assertEqual(bad_batch["exitCode"], 3)
        self.assertIn("rogue.py", bad_batch["violations"])

    def test_acp_client_permissions_and_resume_fallback(self):
        mock_acp = write(
            self.base / "mock_acp.py",
            """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    m = msg.get("method")
    i = msg.get("id")
    if m == "initialize":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":i,"result":{"protocolVersion":1}}) + "\\n")
    elif m == "session/resume":
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":i,"error":{"code":-32601,"message":"unsupported"}}) + "\\n")
    elif m in ("session/new", "session/load"):
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":i,"result":{
            "sessionId":"s1",
            "configOptions":[{"id":"model","category":"model","currentValue":"m1","options":[{"value":"m1"}]}]
        }}) + "\\n")
    elif m == "session/prompt":
        # Ask permission for allowed path and disallowed path
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":99,"method":"session/request_permission","params":{
            "sessionId":"s1",
            "toolCall":{"kind":"edit","locations":[{"path":"secret.txt"}]},
            "options":[{"optionId":"allow","kind":"allow_once"},{"optionId":"deny","kind":"reject_once"}]
        }}) + "\\n")
        sys.stdout.flush()
        perm = json.loads(sys.stdin.readline())
        choice = perm["result"]["outcome"].get("optionId")
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","method":"session/update","params":{
            "sessionId":"s1","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"perm="+str(choice)}}
        }}) + "\\n")
        sys.stdout.write(json.dumps({"jsonrpc":"2.0","id":i,"result":{"stopReason":"end_turn"}}) + "\\n")
    sys.stdout.flush()
""",
        )
        res = transport_acp.run_acp(
            [sys.executable, "-u", str(mock_acp)],
            self.folder,
            "hello",
            model="m1",
            readonly=False,
            session_id="s1",
            write_paths=[self.folder / "allowed.txt"],
        )
        self.assertEqual(res["exitCode"], 0)
        self.assertEqual(res["output"], "perm=deny")

    def test_local_http_discovery_batch_and_symmetric_event_logging(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "qwen3-32b"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    self.send_response(404)
                    self.end_headers()
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode())
                text = req["messages"][-1]["content"]
                body = json.dumps({"choices": [{"message": {"content": f"sum:{text}"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            reg = registry.load_registry(policy=False)
            reg["localEndpoints"] = [{"url": f"http://127.0.0.1:{port}", "kind": "openai", "probeTimeoutSec": 2.0}]
            found = transport_local.discover_local_models(reg)
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["model"], "qwen3-32b")
            batch = transport_local.offload_batch(
                [{"id": "a", "content": "one"}, {"id": "b", "content": "two"}],
                "summarize",
                registry=reg,
            )
            self.assertEqual(batch["exitCode"], 0)
            self.assertEqual([r["output"] for r in batch["results"]], ["sum:one", "sum:two"])
            # Verified symmetric event recorded in events.jsonl!
            events = state.read_events()
            self.assertTrue(any(e["target"] == "local/qwen3-32b" and e["outcome"] == "success" for e in events))

            # M3: Real local timeout via submit() preserves outcome='timeout' and records ONCE AFTER audit!
            ev_count_before = len(state.read_events(limit=2000))
            with patch.object(
                transport_local,
                "run_local",
                return_value={"exitCode": 1, "output": "timed out", "reason": "timeout", "model": "qwen3-32b", "endpoint": f"http://127.0.0.1:{port}"},
            ) as mock_run:
                res_loc_to = transport_cli.submit(
                    {"mode": "investigate", "folder": str(self.folder), "prompt": "slow local", "target": {"cli": "local", "model": "qwen3-32b"}},
                    registry=reg,
                )
            mock_run.assert_called_once()
            self.assertEqual(mock_run.call_args.kwargs.get("record"), False)
            self.assertEqual(res_loc_to["attempts"][0]["outcome"], "timeout")
            new_ev = state.read_events(limit=2000)[ev_count_before:]
            self.assertEqual(len(new_ev), 1)
            self.assertEqual(new_ev[0]["outcome"], "timeout")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
