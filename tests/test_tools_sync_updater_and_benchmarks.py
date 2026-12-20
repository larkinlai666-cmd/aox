"""Offline tests for decoupled peripheral tools: sync, updater (5-guard staged), and benchmarks."""
import http.client
import json
import os
import plistlib
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_kernel_and_guardrails import BaseFixture, ROOT, run, write
from engine import state
from tools import benchmarks, sync, updater


def _git(cwd, *args):
    env = os.environ.copy()
    env.update(
        GIT_AUTHOR_NAME="AOX Test",
        GIT_AUTHOR_EMAIL="test@example.invalid",
        GIT_COMMITTER_NAME="AOX Test",
        GIT_COMMITTER_EMAIL="test@example.invalid",
        GIT_TERMINAL_PROMPT="0",
    )
    res = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=env)
    if res.returncode != 0:
        raise AssertionError(f"git {args} failed: {res.stderr or res.stdout}")
    return res.stdout.strip()


def _copy_managed_aox(dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for fn in (*sync.FILES, ".gitignore"):
        if (ROOT / fn).is_file():
            shutil.copy2(ROOT / fn, dest / fn)
    for tree in sync.TREES:
        shutil.copytree(
            ROOT / tree,
            dest / tree,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        )


def _bump_repo_version(repo, new_version):
    p = Path(repo) / "registry/providers.json"
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    data["version"] = new_version
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _git_object_files(repo):
    obj_dir = Path(repo) / ".git/objects"
    return sorted(str(p.relative_to(obj_dir)) for p in obj_dir.rglob("*") if p.is_file())


class TestToolsSyncUpdaterAndBenchmarks(BaseFixture):
    def setUp(self):
        super().setUp()
        self.fake_home = self.base / "fake_home"
        (self.fake_home / ".agents/skills").mkdir(parents=True, exist_ok=True)

    def _make_remote_and_clone(self):
        bare = self.base / "origin.git"
        bare.mkdir()
        _git(bare, "init", "--bare", "-b", "main")

        seed = self.base / "seed"
        _copy_managed_aox(seed)
        _git(seed, "init", "-b", "main")
        _git(seed, "add", ".")
        _git(seed, "commit", "-m", "initial 1.0.0")
        _git(seed, "tag", "-a", "v1.0.0", "-m", "v1.0.0")
        _git(seed, "remote", "add", "origin", str(bare))
        _git(seed, "push", "origin", "main", "v1.0.0")

        clone = self.base / "clone"
        subprocess.run(["git", "clone", "-b", "main", str(bare), str(clone)], check=True, capture_output=True)
        return bare, seed, clone

    def test_sync_deploys_tools_cleans_removed_files_and_blocks_symlink_escape(self):
        dest = self.fake_home / ".agents/skills/aox"
        # Seed a stale deleted legacy file (engine/planner.py) in manifest to verify automatic cleanup!
        sync.sync([dest], apply=True, home=self.fake_home)
        self.assertTrue((dest / "tools/updater.py").is_file())
        self.assertTrue((dest / "engine/observe.py").is_file())

        # Simulate prior v0.7 manifest owning engine/planner.py -> next sync removes it cleanly!
        m_path = dest / sync.MANIFEST
        m_data = json.loads(m_path.read_text(encoding="utf-8"))
        write(dest / "engine/planner.py", "# old v0.7 planner\n")
        m_data["files"]["engine/planner.py"] = "deadbeef"
        m_path.write_text(json.dumps(m_data), encoding="utf-8")

        res = sync.sync([dest], apply=True, home=self.fake_home)
        self.assertIn("engine/planner.py", res[0]["removed"])
        self.assertFalse((dest / "engine/planner.py").exists())
        doc = sync.doctor([dest], home=self.fake_home)
        self.assertEqual(doc[0]["status"], "IN_SYNC")
        self.assertEqual(doc[0]["installedVersion"], "1.0.0")

        # Symlink target inside standard skill parent must be skipped (never overwrite external project!)
        if os.name != "nt":
            ext = self.base / "other_project"
            ext.mkdir()
            write(ext / "README.md", "keep me")
            codex_parent = self.fake_home / ".codex/skills"
            codex_parent.mkdir(parents=True, exist_ok=True)
            os.symlink(ext, codex_parent / "aox")
            sync.sync([], apply=True, home=self.fake_home)
            self.assertEqual((ext / "README.md").read_text(encoding="utf-8"), "keep me")

    def test_updater_five_guards_staged_precheck_sync_partial_retag_and_schedules(self):
        bare, seed, clone = self._make_remote_and_clone()

        # Publish v1.1.0 on origin/main + off-main orphan tag v9.9.9
        _bump_repo_version(seed, "1.1.0")
        _git(seed, "add", "registry/providers.json")
        _git(seed, "commit", "-m", "release 1.1.0")
        _git(seed, "tag", "-a", "v1.1.0", "-m", "v1.1.0")
        _git(seed, "push", "origin", "main", "v1.1.0")

        _git(seed, "checkout", "-b", "side-exp")
        _bump_repo_version(seed, "9.9.9")
        _git(seed, "add", "registry/providers.json")
        _git(seed, "commit", "-m", "off-main")
        _git(seed, "tag", "-a", "v9.9.9", "-m", "orphan")
        _git(seed, "push", "origin", "v9.9.9")
        _git(seed, "checkout", "main")

        # Ignored __pycache__ and .venv in live clone MUST NOT cause false self-check failure!
        (clone / "engine/__pycache__").mkdir(parents=True, exist_ok=True)
        (clone / "engine/__pycache__/stale.pyc").write_bytes(b"\x00")
        (clone / ".venv/lib").mkdir(parents=True, exist_ok=True)
        (clone / ".venv/lib/site.py").write_text("# ignored\n", encoding="utf-8")

        # Pure read-only dry-run adds ZERO git objects
        objs_before = _git_object_files(clone)
        dry = updater.perform_update(repo=clone, channel="main", dry_run=True, home=self.fake_home)
        self.assertEqual(dry["status"], "UPDATE_AVAILABLE")
        self.assertEqual(_git_object_files(clone), objs_before)

        # Happy path: skips orphan v9.9.9, ignores __pycache__/.venv, updates to v1.1.0!
        upd = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(upd["status"], "UPDATED", upd)
        self.assertEqual(upd["newVersion"], "1.1.0")

        # Force-retag v1.1.0 upstream + publish v1.1.1 -> --no-tags fetch succeeds cleanly!
        _git(clone, "tag", "v1.1.0")
        _bump_repo_version(seed, "1.1.1")
        _git(seed, "add", "registry/providers.json")
        _git(seed, "commit", "-m", "release 1.1.1")
        _git(seed, "tag", "-f", "v1.1.0")
        _git(seed, "tag", "-a", "v1.1.1", "-m", "v1.1.1")
        _git(seed, "push", "-f", "origin", "refs/tags/v1.1.0")
        _git(seed, "push", "origin", "main", "v1.1.1")
        self.assertEqual(updater.perform_update(repo=clone, channel="stable", home=self.fake_home)["newVersion"], "1.1.1")

        # Bad v1.1.2 failing self-check is blocked BEFORE touching HEAD!
        sha_before = _git(clone, "rev-parse", "HEAD")
        _bump_repo_version(seed, "1.1.2")
        orig_skill = (seed / "SKILL.md").read_text(encoding="utf-8")
        (seed / "SKILL.md").write_text(orig_skill + "\nleaked gpt-6.3-astra\n", encoding="utf-8")
        _git(seed, "add", ".")
        _git(seed, "commit", "-m", "bad")
        _git(seed, "tag", "-a", "v1.1.2", "-m", "bad")
        _git(seed, "push", "origin", "main", "v1.1.2")
        blocked = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(blocked["status"], "BLOCKED_SELF_CHECK")
        self.assertTrue(blocked["headUntouched"])
        self.assertEqual(_git(clone, "rev-parse", "HEAD"), sha_before)

        # SYNC_PARTIAL -> offline SYNC_REPAIRED!
        (seed / "SKILL.md").write_text(orig_skill, encoding="utf-8")
        _bump_repo_version(seed, "1.1.3")
        _git(seed, "add", ".")
        _git(seed, "commit", "-m", "good 1.1.3")
        _git(seed, "tag", "-a", "v1.1.3", "-m", "good 1.1.3")
        _git(seed, "push", "origin", "main", "v1.1.3")

        real_cli = updater._run_updated_cli
        def fail_sync(rp, cli_args, *, home=None, timeout=30.0):
            if cli_args[:2] == ["sync", "--apply"]:
                return subprocess.CompletedProcess(cli_args, 1, "", "disk full")
            return real_cli(rp, cli_args, home=home, timeout=timeout)

        with patch.object(updater, "_run_updated_cli", side_effect=fail_sync):
            partial = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(partial["status"], "SYNC_PARTIAL")
        self.assertEqual(updater.installed_version(clone), "1.1.3")

        orig_remote = _git(clone, "remote", "get-url", "origin")
        _git(clone, "remote", "set-url", "origin", "https://github.com/larkinlai666-cmd/offline-only.git")
        repaired = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        _git(clone, "remote", "set-url", "origin", orig_remote)
        self.assertEqual(repaired["status"], "SYNC_REPAIRED")
        self.assertTrue(repaired["syncComplete"])

        # Cross-platform schedule dry-runs + AOX_STATE_DIR + systemd escaping + core.sshCommand preservation
        mac = updater.install_update_schedule(repo=clone, home=self.fake_home, dry_run=True, platform_override="darwin")
        plist = plistlib.loads(mac["content"].encode("utf-8"))
        self.assertEqual(plist["EnvironmentVariables"]["AOX_STATE_DIR"], os.environ["AOX_STATE_DIR"])
        win = updater.install_update_schedule(repo=clone, home=self.fake_home, dry_run=True, platform_override="win32", interval_hours=36)
        self.assertEqual(win["command"][4:8], ["/SC", "DAILY", "/MO", "2"])
        lin = updater.install_update_schedule(repo=clone, home=self.fake_home, dry_run=True, platform_override="linux", interval_hours=12)
        self.assertIn("OnCalendar=*-*-* 0/12:15:00", lin["timer"])
        self.assertEqual(updater._escape_systemd_env_pair('PATH=/a$b%c'), '"PATH=/a$b%%c"')

        _git(clone, "config", "core.sshCommand", "ssh -i custom")
        self.assertNotIn("GIT_SSH_COMMAND", updater._git_env(clone, network=True))
        _git(clone, "config", "--unset", "core.sshCommand")

        # Cloud & untrusted remote guards + HTTPException handling
        self.assertTrue(updater.is_cloud_synced_path(self.base / "Library/CloudStorage/OneDrive-Test/aox"))
        self.cli_json("config", "auto-update", "stable")
        self.assertEqual(
            updater.perform_update(repo=clone, auto=True, force=True, home=self.fake_home)["status"],
            "UNTRUSTED_REMOTE",
        )
        self.cli_json("config", "auto-update", "off")
        self.assertEqual(updater.check_for_update(fetcher=lambda u, timeout=3.0: {}, force=True)["status"], "DISABLED")
        self.cli_json("config", "auto-update", "notify")
        with patch.object(updater, "_fetch_latest_via_git_tags", return_value=None):
            def boom(u, timeout=3.0):
                raise http.client.RemoteDisconnected("closed")
            self.assertEqual(updater.check_for_update(fetcher=boom, force=True)["status"], "OFFLINE_OR_UNREACHABLE")

        # Installer script rejects invalid --auto-update BEFORE invoking aox.sh
        if os.name != "nt":
            scripts = self.base / "inst"
            scripts.mkdir()
            trace = self.base / "trace.txt"
            shutil.copyfile(ROOT / "bin/install.sh", scripts / "install.sh")
            write(scripts / "aox.sh", 'echo "$*" >> "$AOX_TEST_TRACE"')
            bad = run(["/bin/sh", str(scripts / "install.sh"), "--auto-update", "bad"], env={**os.environ, "PATH": os.defpath, "AOX_TEST_TRACE": str(trace)})
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse(trace.exists())

    def test_benchmarks_tool_slug_normalization_url_security_and_cli_refresh(self):
        self.assertEqual(benchmarks.canonical_model_slug("DeepSeek-V4-Pro (High, 20260813)"), "deepseek-v4-pro")
        self.assertNotEqual(benchmarks.canonical_model_slug("gpt-6.3-astra-mini"), "gpt-6.3-astra")
        self.assertTrue(benchmarks._is_valid_tbench_listing_url(benchmarks.TBENCH_SUBMISSIONS_URL))
        for bad_url in (
            "http://api.github.com/repos/harbor-framework/terminal-bench/contents/leaderboard/submissions",
            "https://evil.example.com/repos/harbor-framework/terminal-bench/contents/leaderboard/submissions",
            "https://api.github.com/repos/harbor-framework/terminal-bench/../evil",
        ):
            self.assertFalse(benchmarks._is_valid_tbench_listing_url(bad_url))
        # Verify CLI `bench refresh` calls real `refresh_benchmarks` (no AttributeError!)
        from engine import cli
        fake_cache = {"schema": benchmarks.SCHEMA, "fetchedAt": 1_800_000_000, "models": {}, "agentModels": {}, "sources": {}}
        with patch.object(benchmarks, "refresh_benchmarks", return_value=fake_cache) as mock_ref:
            rc = cli.main(["bench", "refresh", "--timeout", "5"])
        self.assertEqual(rc, 0)
        mock_ref.assert_called_once_with(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
