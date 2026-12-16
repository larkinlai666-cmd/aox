"""Offline tests. All mock providers are child processes of the test runner."""
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from engine import guardrails as guard, modes, project_profile as profiles, registry, state, sync
from engine import transport_cli as transport
from engine.cli import self_check
from engine.transport_acp import run_acp

PY = [sys.executable, "-B", "-X", "utf8"]
CLI = [*PY, str(ROOT / "engine/cli.py")]


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def dump(path, obj):
    return write(path, json.dumps(obj))


def run(argv, **kwargs):
    return subprocess.run(argv, capture_output=True, text=True, encoding="utf-8", **kwargs)


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="aox-test-", dir=ROOT / "tests")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.folder = self.base / "project"
        self.folder.mkdir()
        self.bin = self.base / "mock-bin"
        self.bin.mkdir()
        # Keep real provider executables and LAN endpoints out of offline tests.
        git = shutil.which("git")
        if os.name == "nt":
            search = os.pathsep.join([str(self.bin), str(Path(git).parent),
                                      str(Path(os.environ["SystemRoot"]) / "System32")])
        else:
            (self.bin / "git").symlink_to(git)
            search = str(self.bin)
        env = {"PATH": search, "AOX_LOCAL_ENDPOINTS": "", "AOX_STATE_DIR": str(self.base / "state"), "AOX_ACTIVE": "0",
               "AOX_DISABLE_GUI_PATH_FALLBACK": "1",
               "ANTIGRAVITY_AGENT": "", "ANTIGRAVITY_CONVERSATION_ID": "",
               "CODEX_THREAD_ID": "", "CODEX_CI": "", "CODEX_SANDBOX": "",
               "CLAUDECODE": "", "CLAUDE_CODE_ENTRYPOINT": "",
               "OPENCODE": "", "OPENCODE_SESSION_ID": "", "OPENCODE_CLIENT": "",
               "GIT_CEILING_DIRECTORIES": str(self.base), "GIT_CONFIG_NOSYSTEM": "1",
               "HOME": str(self.base / "home"), "USERPROFILE": str(self.base / "home"),
               "TEMP": tmp.name, "TMP": tmp.name, "TMPDIR": tmp.name, "LC_ALL": "C"}
        self.enter(patch.dict(os.environ, env))
        self.enter(patch.object(tempfile, "tempdir", tmp.name))
        self.reg = registry.load_registry()

    def enter(self, manager):
        item = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return item

    def install_mock(self, name, script):
        provider = write(self.bin / (name + ".py"), script)
        if os.name == "nt":
            shim = write(self.bin / (name + ".cmd"), '@echo off\n"' + sys.executable +
                         '" -B -X utf8 "' + str(provider) + '" %*\n')
        else:
            import shlex
            shim = write(self.bin / name, '#!/bin/sh\nexec ' + shlex.join([*PY, str(provider)]) + ' "$@"\n')
            shim.chmod(0o755)
        return str(shim)

    def git(self, *args):
        result = run(["git", "-C", str(self.folder), *args])
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout


class TestPolicy(Fixture):
    def test_real_self_check_and_recursive_lock(self):
        result = run([*CLI, "self-check"])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["ok"])
        self.assertEqual(report["documentedInstallExamples"], [])
        for argv in ([*CLI, "self-check"], [*PY, "-m", "engine", "run", "--bad-argument"]):
            result = run(argv, cwd=ROOT, env={**os.environ, "AOX_ACTIVE": "1"})
            self.assertEqual(result.returncode, 5)
            self.assertIn("AOX_ACTIVE", result.stderr)

    def test_redlines_and_capabilities(self):
        registry.apply_preset("agy-codex-opus")
        self.reg = registry.load_registry()
        advisor = self.reg["roles"]["advisor"]["candidates"]
        provider = {"driverKind": "antigravity", "providerInstanceId": "live-agy",
                    "canRunChildTask": True, "models": [{"id": c["model"]} for c in advisor]}
        caps = {"providers": [dict(provider, driverKind="claudeAgent"), provider]}
        for wrapper in (caps, {"structuredContent": caps}, {"content": [{"type": "text", "text": json.dumps(caps)}]}):
            r = registry.resolve(self.reg, wrapper, ["advisor"], light=True)
            self.assertEqual(r["status"], "READY")
            self.assertEqual(r["dispatchTargets"]["advisor"]["model"], "claude-opus-5-5")
            self.assertEqual(r["dispatchTargets"]["advisor"]["options"], {"thought_level": "medium"})
        state.set_cooldown(advisor[0], "quota", 60)
        r = registry.resolve(self.reg, caps, ["advisor", "builder-fast"])
        self.assertEqual(r["status"], "READY")
        self.assertFalse(r["missingRoles"])
        self.assertIn("builder-fast", r["dispatchTargets"])
        target = r["dispatchTargets"]["advisor"]
        self.assertEqual(target["model"], "gemini-4-neon")
        self.assertTrue(target["sameBrainFallback"])
        self.assertIn("独立性下降", target["disclosure"])
        for driver, cli, model in (("cursor", "cursor-grok", "other"), ("claudeAgent", "x", "allowed"),
                                   ("antigravity", "claude", "allowed")):
            with self.assertRaises(registry.PolicyError):
                registry.check_policy(self.reg, driver, cli, model)
        with self.assertRaises(registry.PolicyError):
            transport.run_job(dict(mode="review", folder=str(self.folder), prompt="test", role="reviewer-red",
                                   cli="cursor-grok", model="unapproved"))

    def test_provider_options_and_unavailable(self):
        role = self.reg["roles"]["builder-fast"]["candidates"][0]
        caps = {"providers": [{"driverKind": "codex", "providerInstanceId": "unit", "models": [
            {"id": role["model"], "options": [{"id": "reasoningEffort", "values": ["low"]}]}]}]}
        r = registry.resolve(self.reg, caps, ["builder-fast"])
        self.assertEqual(r["dispatchTargets"]["builder-fast"]["options"], {})
        caps["providers"][0]["canRunChildTask"] = False
        self.assertFalse(registry.resolve(self.reg, caps, ["builder-fast"])["dispatchTargets"])

    def test_cli_glob_natural_version(self):
        for ver in ("1.9", "1.10"):
            write(Path.home() / ver / "tool", "").chmod(0o755)
        reg = {"cliCatalog": [{"find": [], "id": "tool", "paths": ["~/*/tool"]}]}
        self.assertEqual(Path(registry.discover_clis(reg)["tool"]).parent.name, "1.10")

    def test_profile_boundaries_and_invalid_fields(self):
        parent = self.folder
        dump(parent / ".aox/profile.json", {"id": "parent"})
        cloud = parent / "oNEdriVe"
        repo = parent / "repo"
        (repo / ".git").mkdir(parents=True)
        for boundary in (cloud, repo):
            folder = boundary / "child"
            folder.mkdir(parents=True)
            self.assertNotIn("id", profiles.load_profile(folder))
        config = repo / ".aox/profile.json"
        for bad in ("roles", "models", "routing", "providers", "policies", "other"):
            dump(config, {bad: {}})
            with self.assertRaises(ValueError):
                profiles.load_profile(repo)
        for bad in ("C" + ":\\host", "/" + "Users/name/private/", "/" + "home/name/private/"):
            dump(config, {"notes": [bad]})
            with self.assertRaises(ValueError):
                profiles.load_profile(repo)
        dump(config, {"id": "local"})
        self.assertEqual(profiles.load_profile(repo / "child")["id"], "local")

    def test_project_profile_and_exclusive_paths(self):
        data = {"schema": "aox-project-profile/4", "id": "sample-project", "title": "项目",
                "readonly_paths": ["LegacyEngine/", "source/legacy/"],
                "protected_read_globs": ["SecretConfig*"], "shared_ledgers": ["docs/ledger.md"],
                "allow_non_git_parallel_docs": True, "clone_forbidden": True,
                "linked_skills": ["design"], "verify_commands": ["check"],
                "handoff_commands": ["review"], "notes": ["归属清晰"]}
        dump(self.folder / ".aox/profile.json", data)
        write(self.folder / ".aox/rules.md", "规则")
        p = profiles.load_profile(self.folder)
        self.assertTrue(profiles.is_readonly_path("legacyengine/sub/foo", p))
        self.assertTrue(profiles.is_protected_read_file("a/SecretConfig42.json", p))
        self.assertTrue(profiles.is_shared_ledger("docs/ledger.md", p))
        for name in ("LegacyEngine/src", "source", "docs", "docs/ledger.md", "INDEX.md", "docs/SecretConfig01.csv",
                     "../escape", "docs/../../bad", "docs/.git/config"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                guard.validate_write_paths([[name]], p)
        for a, b in (("a", "a"), ("docs", "docs/one"), ("docs/one", "DOCS")):
            with self.assertRaises(ValueError):
                guard.validate_write_paths([{"writePaths": [a]}, {"writePaths": [b]}], p)
        self.assertTrue(guard.validate_write_paths([["a/b.md"], ["a/bc.md"]], p))

    def test_nested_globs_and_directory_ledgers(self):
        p = profiles.Profile(self.folder, {"protected_read_globs": ["**/SecretConfig*"]})
        self.assertTrue(profiles.validate_write_paths([["nested/allowed.md"]], p))
        with self.assertRaises(ValueError):
            profiles.validate_write_paths([["nested/SecretConfig001.json"]], p)
        write(self.folder / "package/README.md", "shared")
        with self.assertRaises(ValueError):
            profiles.validate_write_paths([["package"]], profiles.Profile(self.folder))

    def test_state_rejects_cloud_and_worktree(self):
        cloud = self.base / "OneDrive/cache"
        repo = self.base / "nested-repo"
        (repo / ".git").mkdir(parents=True)
        for unsafe in (cloud, repo / "cache"):
            with patch.dict(os.environ, {"AOX_STATE_DIR": str(unsafe)}), self.assertRaises(ValueError):
                state.record_round("example", {})
            self.assertFalse(unsafe.exists())

    def test_mode_override_and_followup(self):
        source = (ROOT / "modes/review.md").read_text(encoding="utf-8")
        write(state.state_dir() / "modes/custom.md", source.replace("id: review", "id: custom"))
        write(state.state_dir() / "modes/review.md", source.replace("独立硬伤", "替换硬伤"))
        cards = modes.load_modes(self.reg)
        prompt = modes.compose_prompt(cards["review"], "需求", profiles.Profile(self.folder, rules="项目规则"),
                                      {"diff": "+ change", "path": None}, 2)
        for phrase in ("替换硬伤", "运行约束", "禁止执行项目命令", "项目规则", "diff 附件", "+ change",
                       cards["review"]["followup"]):
            self.assertIn(phrase, prompt)
        self.assertIn("custom", cards)
        with self.assertRaises(ValueError):
            modes.compose_prompt(cards["review"], "third", round_number=3)
        write(state.state_dir() / "modes/bad.md", source)
        with self.assertRaises(ValueError):
            modes.load_modes(self.reg)


class TestGuardrails(Fixture):
    def test_diff_in_existing_repo_and_dirty_status(self):
        # A local temporary checkout supplies an existing HEAD without making a commit.
        result = run(["git", "clone", "--quiet", "--no-hardlinks", str(ROOT), str(self.folder)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(guard.detect_workspace_kind(self.folder)["dirty"])
        write(self.folder / "README.md", "tracked-change")
        write(self.folder / "新文件.txt", "untracked-change\n")
        first = guard.snapshot(self.folder)
        write(self.folder / "新文件.txt", "longer untracked-change\n")
        self.assertIn("新文件.txt", guard.changed_paths(first, guard.snapshot(self.folder)))
        self.assertTrue(guard.detect_workspace_kind(self.folder)["dirty"])
        output = guard.collect_diff(self.folder)
        self.assertIn("untracked-change", output["diff"])
        self.assertIn("tracked-change", output["diff"])
        ranged = guard.collect_diff(self.folder, "HEAD")
        self.assertNotIn("+tracked-change", ranged["diff"])
        write(self.folder / "SecretConfig42.json", "private-untracked")
        write(self.folder / "README.md", "private-tracked")
        profile = profiles.Profile(self.folder, {"protected_read_globs": ["README.md", "SecretConfig*"]})
        filtered = guard.collect_diff(self.folder, project_profile=profile)["diff"]
        self.assertNotIn("private-untracked", filtered)
        self.assertNotIn("private-tracked", filtered)
        with self.assertRaises(ValueError):
            transport.run_job({"mode": "build", "folder": str(self.folder), "prompt": "x",
                               "writePaths": ["new.txt"], "isolation": "worktree"})

    def test_diff_overflow_and_unborn_head(self):
        self.git("init", "-q")
        write(self.folder / "new.txt", "字" * 30000)
        result = guard.collect_diff(self.folder)
        path = Path(result["path"])
        self.assertEqual(path.stat().st_size, result["bytes"])
        self.assertGreater(result["bytes"], 60 * 1024)
        self.assertTrue(path.is_relative_to(self.base))
        self.assertIn("new file", path.read_text("utf-8"))

    def test_conflict_placeholder_scope_and_recovery(self):
        clean = write(self.folder / "sub/good.txt", "abc")
        write(self.folder / "sub/copy (conflicted copy).txt", "a")
        write(self.folder / "sub/cloud", "skip")
        write(self.folder / "sub/node_modules/tool", "skip")
        write(self.folder / "outside.txt", "x")
        with patch.object(guard, "cloud_placeholder", side_effect=lambda p: p.name == "cloud"):
            snap = guard.snapshot(self.folder, ["sub"])
        self.assertEqual(set(snap["files"]), {"sub/good.txt"})
        self.assertEqual(snap["files"]["sub/good.txt"], [3, clean.stat().st_mtime_ns])
        data, missing = guard.check_recovery(["sub/good.txt", "none"], self.folder)
        self.assertEqual(data["sha256"], hashlib.sha256(b"abc").hexdigest())
        self.assertTrue(data["recentChange"])
        self.assertFalse(missing["exists"])
        os.utime(clean, (1, 1))
        self.assertFalse(guard.check_recovery([clean])[0]["recentChange"])
        self.assertEqual(guard.detect_workspace_kind(self.folder)["kind"], "directory")
        cloud = self.folder / "OneDrive"
        cloud.mkdir()
        self.assertEqual(guard.detect_workspace_kind(cloud)["kind"], "onedrive")

    def test_ascii_and_atomic_state(self):
        for raw in ({"问": "答"}, '\ufeff{"问":"答"}', '\ufeff{"问":"答"}'.encode()):
            encoded = guard.format_acp_ascii(raw)
            self.assertTrue(encoded.isascii())
            self.assertEqual(json.loads(encoded), {"问": "答"})
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(lambda n: state.record_round(str(n), n), range(16)))
        self.assertEqual(len(state.read_state()["rounds"]), 16)
        target = self.reg["roles"]["advisor"]["candidates"][0]
        state.set_cooldown(target, "transient", -1)
        self.assertFalse(state.cooling(target, state.read_state()))
        state.set_cooldown(target, "quota", 200)
        state.set_cooldown(target, "transient", 10)
        self.assertEqual(state.read_state()["cooldowns"][state.cooldown_key(target)]["reason"], "quota")
