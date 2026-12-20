"""Offline tests for AOX self-update checks, staged 5-guard fast-forward upgrades, and OS schedules."""
import http.client
import json
import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

from test_aox_v4 import CLI, Fixture, ROOT, run, write
from engine import state, sync, updater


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
    return sorted(
        str(p.relative_to(obj_dir))
        for p in obj_dir.rglob("*")
        if p.is_file()
    )


class TestUpdaterAndSchedules(Fixture):
    def setUp(self):
        super().setUp()
        self.fake_home = self.base / "fake_home"
        (self.fake_home / ".agents/skills").mkdir(parents=True, exist_ok=True)

    def cli(self, *args, expect_ok=True, env=None):
        res = run([*CLI, *args], cwd=self.folder, env=env)
        if expect_ok:
            self.assertEqual(res.returncode, 0, f"cmd={args} stderr={res.stderr} stdout={res.stdout}")
            return json.loads(res.stdout)
        self.assertNotEqual(res.returncode, 0, f"expected failure for {args}, got stdout={res.stdout}")
        return res

    def _make_remote_and_clone(self):
        bare = self.base / "origin.git"
        bare.mkdir()
        _git(bare, "init", "--bare", "-b", "main")

        seed = self.base / "seed"
        _copy_managed_aox(seed)
        _git(seed, "init", "-b", "main")
        _git(seed, "add", ".")
        _git(seed, "commit", "-m", "initial 0.7.0")
        _git(seed, "tag", "-a", "v0.7.0", "-m", "v0.7.0")
        _git(seed, "remote", "add", "origin", str(bare))
        _git(seed, "push", "origin", "main", "v0.7.0")

        clone = self.base / "clone"
        subprocess.run(["git", "clone", "-b", "main", str(bare), str(clone)], check=True, capture_output=True)
        return bare, seed, clone

    def test_semver_url_validation_cache_and_zero_network_notice(self):
        # 1. SemVer parsing & pre-release isolation
        self.assertTrue(updater.is_newer_version("0.8.0", "0.7.0"))
        self.assertTrue(updater.is_newer_version("v0.7.0", "0.7.0-rc.1"))
        self.assertFalse(updater.is_newer_version("0.7.0", "0.7.0"))
        self.assertFalse(updater.is_newer_version("0.6.9", "0.7.0"))
        self.assertFalse(updater.is_newer_version("0.8.0-rc.1", "0.7.0"))
        self.assertFalse(updater.is_newer_version("v0.8.0;id", "0.7.0"))

        # 2. GitHub slug & strict HTTPS API URL allowlist validation
        self.assertEqual(updater.parse_github_slug("git@github.com:larkinlai666-cmd/aox.git"), "larkinlai666-cmd/aox")
        self.assertEqual(updater.parse_github_slug("https://github.com/larkinlai666-cmd/aox.git"), "larkinlai666-cmd/aox")
        self.assertIsNone(updater.parse_github_slug("https://evil.example.com/a/b.git"))
        updater._validate_api_url("https://api.github.com/repos/larkinlai666-cmd/aox/releases/latest")
        for bad_url in (
            "http://api.github.com/repos/a/b/releases/latest",
            "https://evil.example.com/repos/a/b/releases/latest",
            "https://api.github.com/repos/a/../b/releases/latest",
            "https://evil.com@api.github.com/repos/a/b/releases/latest",
            "https://api.github.com:8443/repos/a/b/releases/latest",
        ):
            with self.assertRaises(ValueError):
                updater._validate_api_url(bad_url)

        # 3. check_for_update: caches 12h, surfaces zero-network updateNotice in show/assess
        calls = []
        def fake_fetch(url, timeout=3.0):
            calls.append(url)
            return {
                "tag_name": "v0.8.0",
                "html_url": "https://github.com/larkinlai666-cmd/aox/releases/tag/v0.8.0",
                "draft": False,
                "prerelease": False,
                "published_at": "2026-12-21T00:00:00Z",
            }
        chk = updater.check_for_update(fetcher=fake_fetch, force=True)
        self.assertEqual(chk["status"], "UPDATE_AVAILABLE")
        self.assertTrue(chk["updateAvailable"])
        self.assertEqual(chk["latestVersion"], "0.8.0")
        self.assertFalse(chk["cached"])
        self.assertEqual(len(calls), 1)

        # Second check within TTL hits cache with ZERO network calls
        chk2 = updater.check_for_update(fetcher=fake_fetch)
        self.assertTrue(chk2["cached"])
        self.assertEqual(len(calls), 1)

        # Zero-network notice appears in show & assess when cache has newer version
        notice = updater.cached_update_notice()
        self.assertIsNotNone(notice)
        self.assertEqual(notice["latestTag"], "v0.8.0")
        show_out = self.cli("show")
        self.assertEqual(show_out["updateNotice"]["latestVersion"], "0.8.0")
        assess_out = self.cli("assess")
        self.assertEqual(assess_out["updateNotice"]["latestVersion"], "0.8.0")

        # Setting autoUpdate=off suppresses notice AND check_for_update even with force=True!
        self.cli("config", "auto-update", "off")
        self.assertIsNone(updater.cached_update_notice())
        disabled = updater.check_for_update(fetcher=fake_fetch, force=True)
        self.assertEqual(disabled["status"], "DISABLED")
        self.cli("config", "auto-update", "notify")

        # Prerelease & HTTPException fail cleanly without corrupting prior cache
        def fake_prerelease(url, timeout=3.0):
            return {"tag_name": "v0.9.0-rc.1", "draft": False, "prerelease": True}
        with patch.object(updater, "_fetch_latest_via_git_tags", return_value=None):
            off = updater.check_for_update(fetcher=fake_prerelease, force=True)
        self.assertEqual(off["status"], "OFFLINE_OR_UNREACHABLE")
        self.assertEqual(updater.read_update_cache()["latestVersion"], "0.8.0")

        def fake_http_exc(url, timeout=3.0):
            raise http.client.RemoteDisconnected("peer closed")
        with patch.object(updater, "_fetch_latest_via_git_tags", return_value=None):
            off2 = updater.check_for_update(fetcher=fake_http_exc, force=True)
        self.assertEqual(off2["status"], "OFFLINE_OR_UNREACHABLE")
        self.assertEqual(updater.read_update_cache()["latestVersion"], "0.8.0")

    def test_five_guards_staged_precheck_ignored_files_sync_partial_and_retag(self):
        bare, seed, clone = self._make_remote_and_clone()

        # Publish v0.8.0 on origin/main AND an off-main higher tag v9.9.9 on a side branch!
        _bump_repo_version(seed, "0.8.0")
        _git(seed, "add", "registry/providers.json")
        _git(seed, "commit", "-m", "release 0.8.0")
        _git(seed, "tag", "-a", "v0.8.0", "-m", "v0.8.0")
        _git(seed, "push", "origin", "main", "v0.8.0")

        _git(seed, "checkout", "-b", "side-exp")
        _bump_repo_version(seed, "9.9.9")
        _git(seed, "add", "registry/providers.json")
        _git(seed, "commit", "-m", "off-main 9.9.9")
        _git(seed, "tag", "-a", "v9.9.9", "-m", "off-main v9.9.9")
        _git(seed, "push", "origin", "v9.9.9")
        _git(seed, "checkout", "main")

        # Plant a stale deleted local tag v4.4.0 AND ignored __pycache__/.venv files in live clone!
        _git(clone, "tag", "v4.4.0")
        (clone / "engine/__pycache__").mkdir(parents=True, exist_ok=True)
        (clone / "engine/__pycache__/stale.pyc").write_bytes(b"\x00\x01")
        (clone / ".venv/lib").mkdir(parents=True, exist_ok=True)
        (clone / ".venv/lib/site.py").write_text("# ignored venv residue\n", encoding="utf-8")

        # Guard 1: dirty worktree is safely skipped (exitCode 0 in --auto, 2 in manual)
        self.cli("config", "auto-update", "stable")
        (clone / "UNTRACKED_DEV_WORK.txt").write_text("wip", encoding="utf-8")
        dirty_auto = updater.perform_update(
            repo=clone, auto=True, force=True, home=self.fake_home, allow_local_remote=True
        )
        self.assertEqual(dirty_auto["status"], "SKIPPED_DIRTY_WORKTREE")
        self.assertEqual(dirty_auto["exitCode"], 0)
        dirty_man = updater.perform_update(repo=clone, auto=False, home=self.fake_home)
        self.assertEqual(dirty_man["status"], "SKIPPED_DIRTY_WORKTREE")
        self.assertEqual(dirty_man["exitCode"], 2)
        (clone / "UNTRACKED_DEV_WORK.txt").unlink()

        # Guard 2: feature branch is safely skipped
        _git(clone, "checkout", "-b", "feat/dev")
        non_main = updater.perform_update(repo=clone, auto=False, home=self.fake_home)
        self.assertEqual(non_main["status"], "SKIPPED_NON_MAIN")
        self.assertEqual(non_main["branch"], "feat/dev")
        _git(clone, "checkout", "main")

        # Pure read-only dry-run: must NOT fetch or add any objects into .git/objects!
        objs_before = _git_object_files(clone)
        dry = updater.perform_update(repo=clone, channel="main", dry_run=True, home=self.fake_home)
        self.assertEqual(dry["status"], "UPDATE_AVAILABLE")
        self.assertEqual(dry["targetRef"], "origin/main")
        self.assertEqual(_git_object_files(clone), objs_before)
        self.assertEqual(updater.installed_version(clone), "0.7.0")

        # H1 + M1 happy path: ignores live __pycache__/.venv, skips off-main v9.9.9, updates to on-main v0.8.0!
        upd = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(upd["status"], "UPDATED", upd)
        self.assertTrue(upd["updated"])
        self.assertTrue(upd["syncComplete"])
        self.assertEqual((upd["oldVersion"], upd["newVersion"]), ("0.7.0", "0.8.0"))
        self.assertEqual(upd["targetRef"], "v0.8.0")
        self.assertEqual(updater.installed_version(clone), "0.8.0")
        self.assertEqual(state.read_state().get("sourceRepo"), str(clone.resolve()))
        synced_manifest = json.loads((self.fake_home / ".agents/skills/aox" / sync.MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(synced_manifest["version"], "0.8.0")

        # M1 force-retag resilience: upstream force-retags v0.8.0 AND publishes v0.8.1 -> --no-tags fetch NEVER clobbers!
        _git(clone, "tag", "v0.8.0")  # simulate local cached tag conflicting with upstream force-retag
        _bump_repo_version(seed, "0.8.1")
        _git(seed, "add", "registry/providers.json")
        _git(seed, "commit", "-m", "release 0.8.1")
        _git(seed, "tag", "-f", "v0.8.0")
        _git(seed, "tag", "-a", "v0.8.1", "-m", "v0.8.1")
        _git(seed, "push", "-f", "origin", "refs/tags/v0.8.0")
        _git(seed, "push", "origin", "main", "v0.8.1")

        upd_retag = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(upd_retag["status"], "UPDATED", upd_retag)
        self.assertEqual(upd_retag["newVersion"], "0.8.1")

        # Up-to-date check immediately returns UP_TO_DATE
        noop = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(noop["status"], "UP_TO_DATE")
        self.assertFalse(noop["updated"])

        # Guard 4 (H1/M3): bad upstream v0.8.2 failing self-check is blocked BEFORE touching HEAD!
        sha_before_bad = _git(clone, "rev-parse", "HEAD")
        _bump_repo_version(seed, "0.8.2")
        skill_seed = seed / "SKILL.md"
        orig_skill = skill_seed.read_text(encoding="utf-8")
        skill_seed.write_text(orig_skill + "\nleaked gpt-6.3-astra\n", encoding="utf-8")
        _git(seed, "add", ".")
        _git(seed, "commit", "-m", "bad release 0.8.2")
        _git(seed, "tag", "-a", "v0.8.2", "-m", "v0.8.2")
        _git(seed, "push", "origin", "main", "v0.8.2")

        blocked = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(blocked["status"], "BLOCKED_SELF_CHECK", blocked)
        self.assertTrue(blocked["headUntouched"])
        self.assertFalse(blocked["updated"])
        self.assertEqual(blocked["exitCode"], 1)
        self.assertEqual(_git(clone, "rev-parse", "HEAD"), sha_before_bad)
        self.assertEqual(updater.installed_version(clone), "0.8.1")

        # H2: fix SKILL.md -> v0.8.3; simulate sync --apply failure -> returns SYNC_PARTIAL (HEAD stays on 0.8.3),
        # then next update call automatically heals via SYNC_REPAIRED!
        skill_seed.write_text(orig_skill, encoding="utf-8")
        _bump_repo_version(seed, "0.8.3")
        _git(seed, "add", ".")
        _git(seed, "commit", "-m", "fixed release 0.8.3")
        _git(seed, "tag", "-a", "v0.8.3", "-m", "v0.8.3")
        _git(seed, "push", "origin", "main", "v0.8.3")

        real_run_updated = updater._run_updated_cli
        def fail_sync_once(repo_path, cli_args, *, home=None, timeout=30.0):
            if cli_args[:2] == ["sync", "--apply"]:
                return subprocess.CompletedProcess(cli_args, 1, "", "simulated disk full during sync")
            return real_run_updated(repo_path, cli_args, home=home, timeout=timeout)

        with patch.object(updater, "_run_updated_cli", side_effect=fail_sync_once):
            partial = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        self.assertEqual(partial["status"], "SYNC_PARTIAL", partial)
        self.assertTrue(partial["updated"])
        self.assertFalse(partial["syncComplete"])
        self.assertEqual(partial["exitCode"], 1)
        self.assertEqual(updater.installed_version(clone), "0.8.3")
        self.assertEqual(state.read_state().get("pendingSyncRepo"), str(clone.resolve()))

        # Next update idempotently repairs pending sync EVEN OFFLINE (before git fetch) without rolling back HEAD!
        orig_remote = _git(clone, "remote", "get-url", "origin")
        _git(clone, "remote", "set-url", "origin", "https://github.com/larkinlai666-cmd/unreachable-offline.git")
        repaired = updater.perform_update(repo=clone, channel="stable", home=self.fake_home)
        _git(clone, "remote", "set-url", "origin", orig_remote)
        self.assertEqual(repaired["status"], "SYNC_REPAIRED", repaired)
        self.assertTrue(repaired["syncComplete"])
        self.assertEqual(repaired["exitCode"], 0)
        self.assertIsNone(state.read_state().get("pendingSyncRepo"))
        synced_manifest2 = json.loads((self.fake_home / ".agents/skills/aox" / sync.MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(synced_manifest2["version"], "0.8.3")

        # L5: user-defined core.sshCommand must NOT be overridden by default GIT_SSH_COMMAND
        _git(clone, "config", "core.sshCommand", "ssh -i custom_key")
        self.assertNotIn("GIT_SSH_COMMAND", updater._git_env(clone, network=True))
        _git(clone, "config", "--unset", "core.sshCommand")
        self.assertIn("BatchMode=yes", updater._git_env(clone, network=True).get("GIT_SSH_COMMAND", ""))

        # Guard 3b: diverged local unpushed commit refuses non-ff merge (zero data loss!)
        (clone / "LOCAL_ONLY.md").write_text("local commit\n", encoding="utf-8")
        _git(clone, "add", "LOCAL_ONLY.md")
        _git(clone, "commit", "-m", "unpushed local work")
        div = updater.perform_update(repo=clone, channel="main", home=self.fake_home)
        self.assertEqual(div["status"], "SKIPPED_DIVERGED", div)
        self.assertTrue((clone / "LOCAL_ONLY.md").is_file())

    def test_auto_mode_security_guards_schedules_cli_and_installer(self):
        bare, seed, clone = self._make_remote_and_clone()

        # Default notify mode skips --auto cleanly with exit 0 EVEN when force=True!
        skip = updater.perform_update(
            repo=clone, auto=True, force=True, home=self.fake_home, allow_local_remote=True
        )
        self.assertEqual(skip["status"], "SKIPPED_MODE")
        self.assertEqual(skip["exitCode"], 0)

        # M5: sync.sync() must NEVER silently overwrite sourceRepo
        sync.sync([self.fake_home / ".agents/skills/aox"], apply=True, source=clone, home=self.fake_home)
        self.assertIsNone(state.read_state().get("sourceRepo"))

        # M5: cloud-synced paths (OneDrive / macOS CloudStorage / iCloud) are strictly rejected
        self.assertTrue(updater.is_cloud_synced_path(self.base / "OneDrive - Personal/aox"))
        self.assertTrue(updater.is_cloud_synced_path(self.base / "Library/CloudStorage/OneDrive-Test/aox"))
        self.assertTrue(updater.is_cloud_synced_path(self.base / "Library/Mobile Documents/com~apple~CloudDocs/aox"))
        with self.assertRaises(ValueError):
            updater.resolve_source_repo(self.base / "OneDrive - Personal/aox")

        # M5: untrusted / insecure origin remotes rejected
        self.cli("config", "auto-update", "stable")
        untrusted_auto = updater.perform_update(repo=clone, auto=True, home=self.fake_home)
        self.assertEqual(untrusted_auto["status"], "UNTRUSTED_REMOTE")
        self.assertEqual(untrusted_auto["exitCode"], 0)
        for bad_origin in ("http://github.com/larkinlai666-cmd/aox.git", "git://github.com/larkinlai666-cmd/aox.git"):
            ok, _ = updater._validate_origin_remote(bad_origin, auto=False)
            self.assertFalse(ok)
        ok_gh, _ = updater._validate_origin_remote("https://github.com/larkinlai666-cmd/aox.git", auto=True)
        self.assertTrue(ok_gh)
        ok_ssh, _ = updater._validate_origin_remote("git@github.com:larkinlai666-cmd/aox.git", auto=True)
        self.assertTrue(ok_ssh)

        # Record sourceRepo explicitly (as `aox setup` does) -> synced skill copy resolves it and auto-updates!
        state.update_state(lambda s: s.update(sourceRepo=str(clone.resolve())))
        resolved_from_skill = updater.resolve_source_repo(root=self.fake_home / ".agents/skills/aox")
        self.assertEqual(resolved_from_skill, clone.resolve())

        _bump_repo_version(seed, "0.8.0")
        _git(seed, "add", "registry/providers.json")
        _git(seed, "commit", "-m", "release 0.8.0")
        _git(seed, "tag", "-a", "v0.8.0", "-m", "v0.8.0")
        _git(seed, "push", "origin", "main", "v0.8.0")

        auto_ok = updater.perform_update(
            root=self.fake_home / ".agents/skills/aox",
            auto=True,
            home=self.fake_home,
            allow_local_remote=True,
        )
        self.assertEqual(auto_ok["status"], "UPDATED", auto_ok)
        self.assertEqual(auto_ok["newVersion"], "0.8.0")
        auto_cached = updater.perform_update(
            root=self.fake_home / ".agents/skills/aox",
            auto=True,
            home=self.fake_home,
            allow_local_remote=True,
        )
        self.assertEqual(auto_cached["status"], "UP_TO_DATE_CACHED", auto_cached)

        # M2 + M4: Cross-platform OS schedule dry-runs (macOS plistlib, Windows schtasks, Linux systemd)
        mac = updater.install_update_schedule(repo=clone, home=self.fake_home, dry_run=True, platform_override="darwin")
        parsed_plist = plistlib.loads(mac["content"].encode("utf-8"))
        self.assertEqual(parsed_plist["Label"], "com.aox.autoupdate")
        self.assertTrue(parsed_plist["RunAtLoad"])
        self.assertEqual(parsed_plist["StartInterval"], 43200)
        self.assertEqual(parsed_plist["ProgramArguments"][0], os.path.abspath(sys.executable))
        self.assertEqual(parsed_plist["ProgramArguments"][-2:], ["update", "--auto"])
        self.assertIn("/usr/bin", parsed_plist["EnvironmentVariables"]["PATH"])
        self.assertEqual(parsed_plist["EnvironmentVariables"]["AOX_STATE_DIR"], os.environ["AOX_STATE_DIR"])

        win12 = updater.install_update_schedule(
            repo=clone, home=self.fake_home, dry_run=True, platform_override="win32", interval_hours=12
        )
        self.assertEqual(win12["command"][:8], ["schtasks", "/Create", "/TN", "AOX-AutoUpdate", "/SC", "HOURLY", "/MO", "12"])
        win24 = updater.install_update_schedule(
            repo=clone, home=self.fake_home, dry_run=True, platform_override="win32", interval_hours=24
        )
        self.assertEqual(win24["command"][4:8], ["/SC", "DAILY", "/MO", "1"])
        win36 = updater.install_update_schedule(
            repo=clone, home=self.fake_home, dry_run=True, platform_override="win32", interval_hours=36
        )
        self.assertEqual(win36["command"][4:8], ["/SC", "DAILY", "/MO", "2"])
        with self.assertRaises(ValueError):
            updater._build_windows_schtasks_args("bad&dir/python.exe", "aox/engine/cli.py")

        lin = updater.install_update_schedule(
            repo=clone, home=self.fake_home, dry_run=True, platform_override="linux", interval_hours=12
        )
        self.assertIn("OnCalendar=*-*-* 0/12:15:00", lin["timer"])
        self.assertIn("RandomizedDelaySec=10m", lin["timer"])
        self.assertIn("Persistent=true", lin["timer"])
        self.assertIn('Environment="PATH=', lin["service"])
        self.assertIn('Environment="AOX_STATE_DIR=', lin["service"])
        self.assertIn("update --auto", lin["service"])
        self.assertEqual(updater._escape_systemd_exec_arg('a\\b"c%d$e'), '"a\\\\b\\"c%%d$$e"')
        self.assertEqual(updater._escape_systemd_env_pair('PATH=/a$b%c'), '"PATH=/a$b%%c"')

        # CLI update --set-mode & strict mutually-exclusive flags checks
        res_mode = self.cli("update", "--set-mode", "notify")
        self.assertEqual(res_mode["autoUpdate"], "notify")
        self.cli("update", "--check", "--install-schedule", expect_ok=False)
        self.cli("update", "--check", "--auto", expect_ok=False)
        self.cli("update", "--set-mode", "stable", "--dry-run", expect_ok=False)
        self.cli("update", "--interval-hours", "12", expect_ok=False)

        # Installer script: rejects invalid --auto-update UPFRONT before running self-check/sync,
        # and runs full setup + config + install-schedule sequence on valid --auto-update stable!
        if os.name != "nt":
            scripts = self.base / "inst_scripts"
            scripts.mkdir()
            trace = self.base / "inst_trace.txt"
            shutil.copyfile(ROOT / "bin/install.sh", scripts / "install.sh")
            write(scripts / "aox.sh", 'echo "$*" >> "$AOX_TEST_TRACE"')

            bad_inst = run(
                ["/bin/sh", str(scripts / "install.sh"), "--auto-update", "bogus"],
                env={**os.environ, "PATH": os.defpath, "AOX_TEST_TRACE": str(trace)},
            )
            self.assertNotEqual(bad_inst.returncode, 0)
            self.assertFalse(trace.exists(), "invalid --auto-update must fail before invoking aox.sh")

            proc = run(
                ["/bin/sh", str(scripts / "install.sh"), "--preset", "local-first", "--auto-update", "stable"],
                env={**os.environ, "PATH": os.defpath, "AOX_TEST_TRACE": str(trace)},
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(
                trace.read_text().splitlines(),
                [
                    "self-check",
                    "sync --apply",
                    "preset apply local-first",
                    "setup",
                    "doctor",
                    "config auto-update stable",
                    "update --install-schedule",
                ],
            )
