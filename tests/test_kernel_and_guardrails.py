"""Core kernel, self-check anti-bloat guard, policy redlines, project profile, guardrails, and config tests."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLI = [sys.executable, "-B", "-X", "utf8", str(ROOT / "engine/cli.py")]

from engine import cli, guardrails, local_config, modes, project_profile, registry, state


def run(argv, *, cwd=None, env=None, stdin_text=None):
    run_env = os.environ.copy() if env is None else dict(env)
    run_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    run_env.setdefault("PYTHONUTF8", "1")
    return subprocess.run(
        argv,
        cwd=str(cwd) if cwd else None,
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=run_env,
    )


def write(path, text):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


class BaseFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="aox-v1-test-")
        self.base = Path(self._tmp.name).resolve()
        self.state_path = self.base / "state"
        self.folder = self.base / "workspace"
        self.folder.mkdir(parents=True, exist_ok=True)
        self._old_state = os.environ.get("AOX_STATE_DIR")
        self._old_sensor = os.environ.get("AOX_QUOTA_SENSOR_FILE")
        self._old_active = os.environ.get("AOX_ACTIVE")
        os.environ["AOX_STATE_DIR"] = str(self.state_path)
        os.environ.pop("AOX_QUOTA_SENSOR_FILE", None)
        os.environ.pop("AOX_ACTIVE", None)

    def tearDown(self):
        if self._old_state is None:
            os.environ.pop("AOX_STATE_DIR", None)
        else:
            os.environ["AOX_STATE_DIR"] = self._old_state
        if self._old_sensor is None:
            os.environ.pop("AOX_QUOTA_SENSOR_FILE", None)
        else:
            os.environ["AOX_QUOTA_SENSOR_FILE"] = self._old_sensor
        if self._old_active is None:
            os.environ.pop("AOX_ACTIVE", None)
        else:
            os.environ["AOX_ACTIVE"] = self._old_active
        self._tmp.cleanup()

    def cli_json(self, *args, expect_ok=True, stdin_text=None, env=None):
        res = run([*CLI, *args], cwd=self.folder, env=env, stdin_text=stdin_text)
        if expect_ok:
            self.assertEqual(res.returncode, 0, f"cmd={args}\nstdout={res.stdout}\nstderr={res.stderr}")
            return json.loads(res.stdout)
        self.assertNotEqual(res.returncode, 0, f"expected failure for {args}, stdout={res.stdout}")
        return res


class TestKernelAndGuardrails(BaseFixture):
    def test_self_check_anti_bloat_and_model_neutrality(self):
        sc = self.cli_json("self-check")
        self.assertTrue(sc["ok"], sc)
        self.assertEqual(sc["version"], "1.0.0")
        self.assertLessEqual(sc["skillBytes"], sc["skillBudgetBytes"])
        self.assertEqual(sc["issues"], [])

        # Expanded model-ID guard catches gpt-4o, gemini-2.5-pro, qwen3-32b, claude-3-5-sonnet, claude-fable-1, o3-mini
        for leaked in ("gpt-4o", "gemini-2.5-pro", "qwen3-32b", "claude-3-5-sonnet", "claude-fable-1", "o3-mini"):
            self.assertIsNotNone(cli._MODEL_ID_GUARD_RE.search(f"use {leaked} here"), leaked)

        # Stage a bloated SKILL.md and concrete model leak -> self_check must reject both!
        staged = self.base / "staged_bad"
        staged.mkdir(parents=True, exist_ok=True)
        for rel in ("SKILL.md", "README.md", "LICENSE"):
            shutil.copy2(ROOT / rel, staged / rel)
        for tree in ("registry", "modes", "presets"):
            shutil.copytree(ROOT / tree, staged / tree)
        write(staged / "SKILL.md", (staged / "SKILL.md").read_text(encoding="utf-8") + "\n" + ("x" * 5000) + "\ngpt-6.3-astra\n")
        bad_sc = cli.self_check(root=staged)
        self.assertFalse(bad_sc["ok"])
        joined = "\n".join(bad_sc["issues"])
        self.assertIn("anti-bloat", joined)
        self.assertIn("SKILL.md", joined)

    def test_single_source_brain_family_and_policy_redlines(self):
        reg = registry.load_registry(policy=False)
        self.assertEqual(registry.infer_brain_family("claude-fable-1", registry=reg), "claude")
        self.assertEqual(registry.infer_brain_family("kimi-k2-thinking", registry=reg), "kimi")
        self.assertEqual(registry.infer_brain_family("gpt-6.3-astra", registry=reg), "openai")
        self.assertEqual(registry.infer_brain_family("gemini-4-neon", registry=reg), "gemini")
        self.assertEqual(registry.infer_brain_family("deepseek/deepseek-v4-pro", registry=reg), "deepseek")
        # Multi-model proxy shell with opaque default model stays honestly unknown!
        self.assertEqual(registry.infer_brain_family("default", provider="antigravity", registry=reg), "unknown")
        # Native single-family channel resolves cleanly
        self.assertEqual(registry.infer_brain_family("default", provider="codex", registry=reg), "openai")

        # Preset policy redlines enforce forbiddenDrivers / forbiddenCliIds / driverModelAllowlist
        self.cli_json("preset", "apply", "agy-codex-opus")
        pol_reg = registry.load_registry(policy=True)
        self.assertEqual(pol_reg["activePreset"], "agy-codex-opus")
        with self.assertRaises(registry.PolicyError):
            registry.check_policy(pol_reg, "claudeAgent", "claude", "claude-opus-5-5")
        with self.assertRaises(registry.PolicyError):
            registry.check_policy(pol_reg, "cursor", "cursor-grok", "gpt-6.3-astra")
        self.assertTrue(registry.check_policy(pol_reg, "cursor", "cursor-grok", "grok-4.7"))
        self.assertTrue(registry.check_policy(pol_reg, "antigravity", "antigravity", "claude-opus-5-5"))

        # Round-4 H1: Cross-vendor prefix MUST NOT bypass driverModelAllowlist!
        codex_pol = registry.load_registry(policy=False)
        codex_pol["policies"]["driverModelAllowlist"] = {"codex": ["permitted"]}
        self.assertTrue(registry.check_policy(codex_pol, "codex", "codex", "permitted"))
        self.assertTrue(registry.check_policy(codex_pol, "codex", "codex", "codex/permitted"))
        with self.assertRaises(registry.PolicyError):
            registry.check_policy(codex_pol, "codex", "codex", "grok/permitted")

        self.cli_json("preset", "clear")
        self.assertIsNone(registry.load_registry(policy=True)["activePreset"])

        # Declarative policy.json can add new brainFamilies & familyTraits without Python release!
        custom_pol = write(
            self.base / "custom_family.json",
            json.dumps({
                "schema": "aox-user-policy/5",
                "id": "custom-fam",
                "brainFamilies": {"nova": ["nova-"]},
                "familyTraits": {"nova": {"specialties": ["video"], "avoidFor": ["heavy-coding"]}},
            }),
        )
        self.cli_json("preset", "apply", str(custom_pol))
        creg = registry.load_registry(policy=True)
        self.assertEqual(registry.infer_brain_family("nova-2-pro", registry=creg), "nova")
        self.assertIn("heavy-coding", registry.effective_traits("opencode", "nova", creg)["avoidFor"])
        self.cli_json("preset", "clear")

    def test_local_config_v4_migration_and_crud(self):
        # Simulate an existing v0.7 aox-local-config/4 file with agents, channel wildcard, and */<model> wildcard (H8)
        v4_payload = {
            "schema": "aox-local-config/4",
            "interfaces": {
                "grok/*": {"status": "no_quota", "reason": "unsubscribed", "updatedAt": 100},
                "*/legacy-model": {"status": "disabled", "reason": "deprecated", "updatedAt": 100},
                "codex/*": {"status": "limited", "reason": "tight", "updatedAt": 100},
            },
            "agents": {"opencode": [{"model": "deepseek/deepseek-v4-pro", "note": "kept", "updatedAt": 100}]},
            "niches": {"advisor": {"targets": ["codex/*"]}},
            "modelRatings": {"codex/x": {"intelligence": 99}},
            "preferences": {"autoUpdate": "stable"},
        }
        v4_path = write(self.state_path / "local_config.json", json.dumps(v4_payload))
        cfg = local_config.read_local_config()
        self.assertEqual(cfg["interfaces"]["grok/*"]["status"], "no_quota")
        self.assertEqual(cfg["agents"]["opencode"][0]["model"], "deepseek/deepseek-v4-pro")
        self.assertEqual(cfg["preferences"]["autoUpdate"], "stable")
        self.assertNotIn("niches", cfg)
        self.assertNotIn("modelRatings", cfg)

        # H8: Legacy */<model> wildcard STILL blocks codex/legacy-model with v0.7 severity precedence!
        reg = registry.load_registry(policy=False)
        st_leg, key_leg, _ = local_config.interface_status(cfg, cli_id="codex", provider="codex", model="legacy-model", registry=reg)
        self.assertEqual((st_leg, key_leg), ("disabled", "*/legacy-model"))
        # More severe channel wildcard (no_quota) beats less severe model wildcard (limited)
        cfg_sev = {
            "interfaces": {
                "codex/*": {"status": "no_quota", "reason": "ch"},
                "*/m1": {"status": "limited", "reason": "mod"},
            }
        }
        self.assertEqual(local_config.interface_status(cfg_sev, cli_id="codex", model="m1", registry=reg)[0], "no_quota")

        # H9: If v4 backup fails with OSError, migration MUST abort and leave original v4 file untouched!
        from unittest.mock import patch
        real_atomic = local_config.atomic_json
        def fail_bak(path, data):
            if "bak" in str(path):
                raise OSError("disk full during backup")
            return real_atomic(path, data)
        with patch.object(local_config, "atomic_json", side_effect=fail_bak):
            with self.assertRaises(OSError):
                local_config.set_interface_status("kimi/*", "limited", reason="should abort")
        still_v4 = json.loads(v4_path.read_text(encoding="utf-8"))
        self.assertEqual(still_v4["schema"], "aox-local-config/4")
        self.assertIn("modelRatings", still_v4)

        # H7: Prefixed model wildcard MUST NOT early-break past a stricter short-name rule!
        cfg_pfx = {
            "interfaces": {
                "*/legacy-model": {"status": "disabled", "reason": "global-off"},
                "*/codex/legacy-model": {"status": "available", "reason": "less-severe"},
            }
        }
        self.assertEqual(
            local_config.interface_status(cfg_pfx, cli_id="codex", provider="codex", model="codex/legacy-model", registry=reg)[0],
            "disabled",
        )
        # Foreign vendor prefix (not matching channel) must NOT accidentally strip to short name!
        self.assertEqual(
            local_config.interface_status(
                {"interfaces": {"*/legacy-model": {"status": "disabled"}}},
                cli_id="opencode", provider="opencode", model="vendorx/legacy-model", registry=reg,
            )[0],
            "available",
        )

        # H9 + L1: Existing mismatched local_config.v4.bak.json triggers distinct non-colliding backups even within same ns!
        write(self.state_path / "local_config.v4.bak.json", json.dumps({"schema": "aox-local-config/4", "old": True}))
        with patch.object(local_config.time, "time_ns", return_value=1799999999000000000):
            local_config.set_interface_status("kimi/*", "limited", reason="tight quota")
            # Simulate a second distinct v4 migration at the exact same nanosecond
            write(v4_path, json.dumps({**v4_payload, "extra": "second-v4"}))
            local_config.set_interface_status("kimi/*", "limited", reason="second")
        alt_baks = sorted(self.state_path.glob("local_config.v4.bak.1799999999000000000*.json"))
        self.assertEqual(len(alt_baks), 2, f"same-ns migrations must never overwrite prior backup: {alt_baks}")
        bak_data = json.loads(alt_baks[0].read_text(encoding="utf-8"))
        self.assertIn("modelRatings", bak_data)
        self.assertIn("niches", bak_data)
        # Re-confirm */legacy-model still works via normalize_selector & CLI CRUD
        self.assertEqual(local_config.normalize_selector("*/legacy-model", reg), "*/legacy-model")
        self.cli_json("config", "agent", "add", "dsh", "deepseek-v4-pro", "--note", "official")
        sensor_file = write(self.base / "quota.json", json.dumps({"channels": {}}))
        self.cli_json("config", "sensor", "set", "keeper", "--file", str(sensor_file), "--ttl", "300")
        shown = self.cli_json("config", "show")["localConfig"]
        self.assertEqual(shown["schema"], "aox-local-config/5")
        self.assertEqual(shown["interfaces"]["kimi/*"]["status"], "limited")
        self.assertEqual(shown["agents"]["dsh"][0]["model"], "deepseek-v4-pro")
        self.assertEqual(shown["quotaSensors"]["keeper"]["ttlSeconds"], 300)

        self.cli_json("config", "quota", "clear", "kimi/*")
        self.cli_json("config", "agent", "remove", "dsh", "deepseek-v4-pro")
        self.cli_json("config", "sensor", "remove", "keeper")
        shown2 = self.cli_json("config", "show")["localConfig"]
        self.assertNotIn("kimi/*", shown2["interfaces"])
        self.assertNotIn("dsh", shown2["agents"])
        self.assertNotIn("keeper", shown2["quotaSensors"])

    def test_project_profile_exclusive_write_paths_and_guardrails_diff(self):
        # Reject state dir inside OneDrive or Git worktree
        git_ws = self.base / "git_ws"
        git_ws.mkdir()
        subprocess.run(["git", "-C", str(git_ws), "init", "-b", "main"], check=True, capture_output=True)
        write(git_ws / "a.txt", "v1\n")
        subprocess.run(
            ["git", "-C", str(git_ws), "add", "."],
            check=True, capture_output=True,
        )
        git_env = {**os.environ, "GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "T", "GIT_COMMITTER_EMAIL": "t@t"}
        subprocess.run(["git", "-C", str(git_ws), "commit", "-m", "init"], check=True, capture_output=True, env=git_env)

        write(
            git_ws / ".aox/profile.json",
            json.dumps({
                "schema": "aox-project-profile/4",
                "id": "demo",
                "readonly_paths": ["vendor/"],
                "protected_read_globs": ["*.secret"],
                "shared_ledgers": ["docs/INDEX.md"],
            }),
        )
        prof = project_profile.load_profile(git_ws)
        self.assertEqual(prof["id"], "demo")
        self.assertTrue(project_profile.validate_write_paths([{"writePaths": ["src/a.py"]}, {"writePaths": ["src/b.py"]}], prof))
        for bad_shards in (
            [{"writePaths": ["vendor/lib.py"]}],
            [{"writePaths": ["docs/INDEX.md"]}],
            [{"writePaths": ["README.md"]}],
            [{"writePaths": ["src/a.py"]}, {"writePaths": ["src"]}],
            [{"writePaths": [".git/config"]}],
            [{"writePaths": [".aox/profile.json"]}],
            [{"writePaths": [".aox/rules.md"]}],
        ):
            with self.assertRaises(registry.PolicyError):
                project_profile.validate_write_paths(bad_shards, prof)
        self.assertTrue(project_profile.is_readonly_path(".aox/profile.json", prof))

        # Diff collection respects protected_read_globs
        write(git_ws / "a.txt", "v2\n")
        write(git_ws / "keys.secret", "TOP_SECRET_VALUE\n")
        diff_res = guardrails.collect_diff(git_ws, project_profile=prof)
        self.assertTrue(diff_res["git"])
        self.assertIn("v2", diff_res["diff"])
        self.assertNotIn("TOP_SECRET_VALUE", diff_res["diff"])

        # State rejects OneDrive and git worktree
        os.environ["AOX_STATE_DIR"] = str(self.base / "OneDrive - Personal/aox_state")
        with self.assertRaises(ValueError):
            state.state_dir()
        os.environ["AOX_STATE_DIR"] = str(git_ws / ".aox_state")
        with self.assertRaises(ValueError):
            state.state_dir()
        os.environ["AOX_STATE_DIR"] = str(self.state_path)

    def test_modes_loading_and_compose_prompt(self):
        cards = modes.load_modes()
        self.assertEqual(set(cards), {"advise", "investigate", "build", "review"})
        p_read = modes.compose_prompt(cards["review"], "Check changes", diff={"diff": "+hello"})
        self.assertIn("工作区严格只读", p_read)
        self.assertIn("+hello", p_read)
        p_write = modes.compose_prompt(cards["build"], "Implement X", write_paths=["src/x.py"])
        self.assertIn("src/x.py", p_write)


if __name__ == "__main__":
    unittest.main()
