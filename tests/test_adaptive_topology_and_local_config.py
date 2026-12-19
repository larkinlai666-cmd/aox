"""Offline tests for fleet-aware optimal collaboration planning and local quota/niche config."""
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path
from unittest.mock import patch

from test_aox_v4 import CLI, Fixture, dump, run
from engine import benchmarks, local_config, planner, registry, state, transport_cli, transport_local as local


def real_world_t3_caps(inherited_provider="antigravity", inherited_model="gemini-4-neon"):
    return {
        "inheritedProviderInstanceId": inherited_provider,
        "inheritedModel": inherited_model,
        "providers": [
            {
                "providerInstanceId": "codex",
                "driverKind": "codex",
                "canRunChildTask": True,
                "models": [
                    {
                        "id": "gpt-6.3-astra",
                        "favorite": True,
                        "options": [{"id": "reasoningEffort", "values": ["low", "medium", "high", "xhigh", "max"]}],
                    },
                    {
                        "id": "gpt-6.2-sol",
                        "options": [{"id": "reasoningEffort", "values": ["low", "medium", "high", "xhigh"]}],
                    },
                    {
                        "id": "gpt-6.2-astra",
                        "options": [{"id": "reasoningEffort", "values": ["low", "medium", "high", "xhigh", "max"]}],
                    },
                ],
            },
            {
                "providerInstanceId": "claudeAgent",
                "driverKind": "claudeAgent",
                "canRunChildTask": False,
                "constraints": ["Provider instance is disabled."],
                "models": [{"id": "claude-opus-5-5"}],
            },
            {
                "providerInstanceId": "cursor",
                "driverKind": "cursor",
                "canRunChildTask": True,
                "models": [
                    {"id": "default"},
                    {
                        "id": "grok-4.7",
                        "favorite": True,
                        "options": [
                            {"id": "contextWindow", "values": ["256k", "500k"]},
                            {"id": "fastMode", "values": [False, True]},
                            {"id": "reasoning_effort", "values": ["low", "medium", "high", "xhigh"]},
                        ],
                    },
                    {"id": "claude-opus-5-5"},
                ],
            },
            {
                "providerInstanceId": "antigravity",
                "driverKind": "antigravity",
                "canRunChildTask": True,
                "models": [
                    {
                        "id": "gemini-4-neon",
                        "favorite": True,
                        "options": [{"id": "thought_level", "values": ["low", "medium", "high", "xhigh"]}],
                    },
                    {
                        "id": "gemini-4-carbon",
                        "options": [{"id": "thought_level", "values": ["low", "medium", "high"]}],
                    },
                    {
                        "id": "claude-opus-5-5",
                        "options": [{"id": "thought_level", "values": ["low", "medium", "high"]}],
                    },
                ],
            },
            {
                "providerInstanceId": "kimi-code",
                "driverKind": "acpRegistry",
                "canRunChildTask": True,
                "models": [
                    {
                        "id": "kimi-code/k3.1-pro",
                        "options": [
                            {"id": "mode", "values": ["default", "plan"]},
                            {"id": "thinking", "values": ["low", "high", "max"]},
                        ],
                    },
                    {
                        "id": "kimi-code/k3",
                        "options": [
                            {"id": "mode", "values": ["default", "plan"]},
                            {"id": "thinking", "values": ["low", "high", "max"]},
                        ],
                    },
                ],
            },
            {
                "providerInstanceId": "grok",
                "driverKind": "grok",
                "canRunChildTask": False,
                "constraints": ["The legacy Grok Build ACP integration was retired."],
                "models": [],
            },
        ],
    }


class HostCliFixture(Fixture):
    def isolated_path(self):
        """PATH containing only mock self.bin plus git/system utilities (never host agent CLIs)."""
        parts = [str(self.bin)]
        if os.name == "nt":
            git_exe = shutil.which("git")
            if git_exe:
                parts.append(str(Path(git_exe).parent))
            sysroot = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
            if sysroot:
                parts.append(str(Path(sysroot) / "System32"))
        else:
            if Path("/usr/bin/git").is_file():
                parts.append("/usr/bin")
            else:
                git_exe = shutil.which("git")
                if git_exe:
                    parts.append(str(Path(git_exe).parent))
        return os.pathsep.join(dict.fromkeys(parts))

    def cli(self, *args, expect_ok=True):
        proc = run([*CLI, *args], cwd=self.folder)
        if expect_ok:
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            return json.loads(proc.stdout)
        return proc


class TestAdaptiveTopology(HostCliFixture):
    def test_fleet_archetypes_and_non_formulaic_workflows(self):
        # 1. Unavailable
        plan_none = planner.plan_collaboration(self.reg, caps={"providers": []}, local_models=[])
        self.assertEqual(plan_none["fleet"]["archetype"], "unavailable")
        self.assertEqual(plan_none["strategy"]["recommendedWorkflow"], [])

        # 2. Local-only
        fake_local = [{"model": "qwen3:32b", "endpoint": "http://127.0.0.1:11434", "kind": "ollama",
                       "paramsB": 32.0, "tier": "medium", "transport": "local", "costClass": "zero-token"}]
        plan_local = planner.plan_collaboration(self.reg, caps={"providers": []}, local_models=fake_local)
        self.assertEqual(plan_local["fleet"]["archetype"], "local-only")
        self.assertFalse(plan_local["fleet"]["hybridLocal"])
        self.assertEqual(plan_local["nicheMap"]["local-worker"]["model"], "qwen3:32b")

        # 3. Solo-single (only codex/gpt-6.3-astra)
        solo_caps = {
            "inheritedProviderInstanceId": "codex",
            "inheritedModel": "gpt-6.3-astra",
            "providers": [{"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra"]}],
        }
        plan_solo = planner.plan_collaboration(self.reg, caps=solo_caps, local_models=[], task="系统架构设计")
        self.assertEqual(plan_solo["fleet"]["archetype"], "solo-single")
        self.assertEqual(plan_solo["strategy"]["taskType"], "architecture")
        self.assertTrue(plan_solo["nicheMap"]["advisor"]["sameBrainFallback"])
        self.assertTrue(any("马甲" in a or "同脑" in a or "异源" in a for a in plan_solo["strategy"]["avoidPatterns"]))

        # 4. Solo-tiered (only antigravity with neon flagship + flash fast)
        tiered_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [{"driverKind": "antigravity", "providerInstanceId": "antigravity",
                           "models": ["gemini-4-neon", "gemini-3-flash"]}],
        }
        plan_tiered = planner.plan_collaboration(self.reg, caps=tiered_caps, local_models=[], task="多模块调研")
        self.assertEqual(plan_tiered["fleet"]["archetype"], "solo-tiered")
        self.assertEqual(plan_tiered["nicheMap"]["scanner"]["model"], "gemini-3-flash")
        self.assertTrue(plan_tiered["nicheMap"]["advisor"]["sameBrainFallback"])

        # 5. Dual-hetero (AGY Gemini + Codex, NO Opus/Grok/Kimi) -> true heterogeneous advisor & review!
        dual_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon", "gemini-4-carbon"]},
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra", "gpt-6.2-sol"]},
            ],
        }
        plan_dual = planner.plan_collaboration(self.reg, caps=dual_caps, local_models=[], task="核心架构设计与重构")
        self.assertEqual(plan_dual["fleet"]["archetype"], "dual-hetero")
        self.assertEqual(plan_dual["nicheMap"]["advisor"]["providerInstanceId"], "codex")
        self.assertEqual(plan_dual["nicheMap"]["advisor"]["model"], "gpt-6.3-astra")
        self.assertTrue(plan_dual["nicheMap"]["advisor"]["heterogeneous"])
        self.assertNotIn("sameBrainFallback", plan_dual["nicheMap"]["advisor"])

        # 6. Multi-specialist + hybrid-local
        full_caps = real_world_t3_caps()
        plan_bulk = planner.plan_collaboration(self.reg, caps=full_caps, local_models=fake_local, task="大批量研报初筛与分类打标")
        self.assertEqual(plan_bulk["fleet"]["archetype"], "multi-specialist")
        self.assertTrue(plan_bulk["fleet"]["hybridLocal"])
        self.assertEqual(plan_bulk["strategy"]["taskType"], "bulk")
        self.assertEqual(plan_bulk["strategy"]["recommendedWorkflow"][0]["role"], "local-worker")

    def test_dynamic_heterogeneity_switches_with_coordinator(self):
        # Coordinator is Codex (openai) -> reviewer-eng & advisor must choose NON-openai heterogeneous model!
        caps = real_world_t3_caps(inherited_provider="codex", inherited_model="gpt-6.3-astra")
        registry.apply_preset("agy-codex-opus")
        reg = registry.load_registry()
        plan = planner.plan_collaboration(reg, caps=caps, local_models=[])
        self.assertEqual(plan["fleet"]["coordinator"]["brainFamily"], "openai")
        # Both advisor and reviewer-eng prefer heterogeneous; AGY hosts Opus (claude) and Neon (gemini)
        self.assertNotEqual(plan["nicheMap"]["advisor"]["brainFamily"], "openai")
        self.assertNotEqual(plan["nicheMap"]["reviewer-eng"]["brainFamily"], "openai")
        self.assertTrue(plan["nicheMap"]["reviewer-eng"]["heterogeneous"])

    def test_real_world_t3_models_and_unregistered_future_model_scoring(self):
        registry.apply_preset("agy-codex-opus")
        reg = registry.load_registry()
        caps = real_world_t3_caps()
        res = registry.resolve(reg, caps, ["advisor", "builder-deep", "scout-cn", "scout-global", "reviewer-eng"], local_models=[])
        self.assertEqual(res["status"], "READY")
        self.assertEqual(res["fleetArchetype"], "multi-specialist")
        # Advisor picks the strongest heterogeneous S-tier model (gpt-6.3-astra or claude-opus-5-5)
        self.assertIn(res["dispatchTargets"]["advisor"]["model"], {"gpt-6.3-astra", "claude-opus-5-5"})
        self.assertTrue(res["dispatchTargets"]["advisor"]["heterogeneous"])
        self.assertEqual(res["dispatchTargets"]["builder-deep"]["model"], "gpt-6.3-astra")
        self.assertEqual(res["dispatchTargets"]["builder-deep"]["options"], {"reasoningEffort": "max"})
        self.assertEqual(res["dispatchTargets"]["scout-cn"]["providerInstanceId"], "kimi-code")
        self.assertEqual(res["dispatchTargets"]["scout-cn"]["model"], "kimi-code/k3.1-pro")
        self.assertEqual(res["dispatchTargets"]["scout-global"]["providerInstanceId"], "cursor")
        self.assertEqual(res["dispatchTargets"]["scout-global"]["model"], "grok-4.7")

        # Unregistered brand-new model gets profiled and receives validated options (not empty {})
        future_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "codex", "providerInstanceId": "codex", "models": [
                    {"id": "gpt-6.4-astra", "favorite": True,
                     "options": [{"id": "reasoningEffort", "values": ["low", "medium", "high", "max"]}]},
                ]},
            ],
        }
        fut = registry.resolve(reg, future_caps, ["builder-deep"], local_models=[])
        target = fut["dispatchTargets"]["builder-deep"]
        self.assertEqual(target["model"], "gpt-6.4-astra")
        self.assertTrue(target["adapted"])
        self.assertEqual(target["options"], {"reasoningEffort": "high"})


class TestLocalQuotaAndNicheConfig(HostCliFixture):
    def test_quota_precedence_aliases_and_preset_survival(self):
        # Exact channel/model > */model & channel/*
        local_config.set_interface_quota("*/claude-opus-5-5", "no_quota", reason="全局无Opus", registry=self.reg)
        local_config.set_interface_quota("claude/claude-opus-5-5", "available", reason="仅直连可用", registry=self.reg)
        local_config.set_interface_quota("kimi-code/k3.1-pro", "no_quota", reason="K3.1无额", registry=self.reg)
        local_config.set_interface_quota("kimi/*", "limited", reason="Kimi额度紧", registry=self.reg)
        cfg = local_config.read_local_config()

        self.assertEqual(local_config.interface_status(cfg, provider="antigravity", model="claude-opus-5-5", registry=self.reg)[0], "no_quota")
        self.assertEqual(local_config.interface_status(cfg, provider="claudeAgent", cli_id="claude", model="claude-opus-5-5", registry=self.reg)[0], "available")
        self.assertEqual(local_config.interface_status(cfg, provider="kimi-code", driver="acpRegistry", cli_id="kimi", model="kimi-code/k3.1-pro", registry=self.reg)[0], "no_quota")
        self.assertEqual(local_config.interface_status(cfg, provider="kimi-code", driver="acpRegistry", cli_id="kimi", model="kimi-code/k3", registry=self.reg)[0], "limited")

        # Survives preset apply & clear
        self.cli("preset", "apply", "agy-codex-opus")
        self.assertEqual(local_config.read_local_config()["interfaces"]["kimi/k3.1-pro"]["status"], "no_quota")
        self.cli("preset", "clear")
        self.assertEqual(local_config.read_local_config()["interfaces"]["kimi/k3.1-pro"]["status"], "no_quota")

    def test_no_quota_and_limited_behavior_in_plan_and_resolve(self):
        caps_path = dump(self.base / "caps.json", real_world_t3_caps())
        self.cli("preset", "apply", "agy-codex-opus")

        # Mark antigravity/claude-opus-5-5 as no_quota with --auto-substitute -> advisor binds heterogeneous Codex!
        out = self.cli("config", "quota", "set", "antigravity/claude-opus-5-5", "no_quota",
                       "--reason", "此账号未开Opus", "--caps", str(caps_path), "--auto-substitute")
        self.assertIn("advisor", out["appliedSubstitutes"])
        self.assertEqual(out["appliedSubstitutes"]["advisor"]["substitutes"][0]["provider"], "codex")

        # Mark codex/gpt-6.2-sol as limited -> scanner avoids limited model in favor of abundant non-limited model
        self.cli("config", "quota", "set", "codex/gpt-6.2-sol", "limited", "--reason", "紧张")
        plan = self.cli("plan", "--caps", str(caps_path), "--task", "新架构设计")
        self.assertEqual(plan["nicheMap"]["advisor"]["providerInstanceId"], "codex")
        self.assertEqual(plan["nicheMap"]["advisor"]["nicheSource"], "local_niche_substitute")
        self.assertTrue(plan["nicheMap"]["advisor"]["heterogeneous"])
        self.assertNotEqual(plan["nicheMap"]["scanner"]["model"], "gpt-6.2-sol")
        self.assertTrue(any(e["model"] == "claude-opus-5-5" and e["excludedReason"] == "no_quota"
                            for e in plan["fleet"]["excludedAgents"]))

        # Clear no_quota -> fallback mode no longer triggers because primary AGY Claude Opus is active again!
        self.cli("config", "quota", "clear", "antigravity/claude-opus-5-5")
        plan_restored = self.cli("plan", "--caps", str(caps_path), "--roles", "advisor")
        self.assertNotEqual(plan_restored["nicheMap"]["advisor"]["nicheSource"], "local_niche_substitute")
        self.assertTrue(any(a["model"] == "claude-opus-5-5" for a in plan_restored["fleet"]["activeAgents"]))

    def test_niche_override_wildcard_special_targets_and_policy_redline(self):
        caps_path = dump(self.base / "caps.json", real_world_t3_caps())
        self.cli("preset", "apply", "agy-codex-opus")

        # Active preset forbids claudeAgent -> niche set targeting claude must be rejected immediately!
        bad = self.cli("config", "niche", "set", "advisor", "claude/claude-opus-5-5", expect_ok=False)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("Forbidden", bad.stderr)

        # Override mode pins codex/* even when Opus is available
        self.cli("config", "niche", "set", "advisor", "codex/*", "--mode", "override", "--note", "固定由Codex督导")
        self.cli("config", "niche", "set", "scout-global", "coordinator-native", "--mode", "override",
                 "--note", "无Grok额度，主控直搜")
        res = self.cli("resolve", "--input", str(caps_path), "--roles", "advisor,scout-global")
        self.assertEqual(res["dispatchTargets"]["advisor"]["providerInstanceId"], "codex")
        self.assertEqual(res["dispatchTargets"]["advisor"]["model"], "gpt-6.3-astra")
        self.assertEqual(res["dispatchTargets"]["scout-global"]["transport"], "coordinator-native")
        self.assertTrue(res["dispatchTargets"]["scout-global"]["handledByCoordinator"])

        # If a substitute was saved BEFORE a strict preset is applied, applying preset later skips it safely
        self.cli("preset", "clear")
        self.cli("config", "niche", "set", "advisor", "cursor/claude-opus-5-5", "--mode", "override")
        self.cli("preset", "apply", "agy-codex-opus")
        res_safe = self.cli("resolve", "--input", str(caps_path), "--roles", "advisor")
        self.assertNotEqual(res_safe["dispatchTargets"]["advisor"]["providerInstanceId"], "cursor")

    def test_config_suggest_apply_on_dual_fleet(self):
        # User only has AGY Gemini + Codex (no Grok, no Kimi, no Opus)
        dual_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon"]},
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra"]},
            ],
        }
        caps_path = dump(self.base / "dual.json", dual_caps)
        suggested = self.cli("config", "suggest", "--caps", str(caps_path), "--apply")
        self.assertEqual(suggested["fleetArchetype"], "dual-hetero")
        self.assertEqual(suggested["appliedSubstitutes"]["advisor"]["substitutes"][0]["provider"], "codex")
        self.assertEqual(suggested["appliedSubstitutes"]["scout-global"]["substitutes"][0]["kind"], "coordinator-native")
        self.assertEqual(suggested["appliedSubstitutes"]["scout-cn"]["substitutes"][0]["kind"], "coordinator-native")

        shown = self.cli("config", "show")
        self.assertIn("advisor", shown["localConfig"]["niches"])
        self.assertIn("scout-global", shown["localConfig"]["niches"])

    def test_cli_run_skips_no_quota_uses_substitute_and_emits_quota_hint(self):
        # 1. Mock agy & codex: mark AGY Opus no_quota + bind advisor -> codex/gpt-6.3-astra
        self.install_mock("agy", "import sys\nraise SystemExit('agy should not be called')")
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('codex advisor ok')")
        self.cli("config", "quota", "set", "antigravity/claude-opus-5-5", "no_quota")
        self.cli("config", "niche", "set", "advisor", "codex/gpt-6.3-astra", "--mode", "fallback")
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            proc = run([*CLI, "run", "advise", ".", "审查架构"], cwd=self.folder)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        res = json.loads(proc.stdout)
        self.assertEqual(res["cliId"], "codex")
        self.assertEqual(res["output"], "codex advisor ok")
        self.assertTrue(res["substituted"])

        # 2. coordinator-native short-circuits cleanly without invoking any CLI
        self.cli("config", "niche", "set", "scout-global", "coordinator-native", "--mode", "override")
        proc_nat = run([*CLI, "run", "investigate", ".", "查海外动态", "--role", "scout-global"], cwd=self.folder)
        self.assertEqual(proc_nat.returncode, 0, proc_nat.stdout + proc_nat.stderr)
        nat = json.loads(proc_nat.stdout)
        self.assertEqual(nat["transport"], "coordinator-native")
        self.assertTrue(nat["handledByCoordinator"])

        # 3. Repeated 429 quota hits produce an actionable quotaHint
        self.cli("config", "reset")
        self.install_mock("codex", "import sys\nprint('429 quota exceeded', file=sys.stderr)\nsys.exit(1)")
        for _ in range(2):
            state.update_state(lambda s: s["cooldowns"].clear())
            with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
                proc_q = run([*CLI, "run", "investigate", ".", "check", "--cli", "codex", "--model", "gpt-6.2-sol"], cwd=self.folder)
        qres = json.loads(proc_q.stdout)
        self.assertIn("quotaHint", qres)
        self.assertIn("no_quota", qres["quotaHint"])


class TestReviewRegressionGuards(HostCliFixture):
    def test_acp_raw_forbidden_cli_id_cannot_be_bypassed(self):
        preset = dump(self.base / "forbid-kimi-code.json", {
            "schema": "aox-user-policy/4",
            "id": "forbid-kimi-code",
            "policies": {"forbiddenCliIds": ["kimi-code"]},
        })
        registry.apply_preset(preset)
        reg = registry.load_registry()
        caps = {
            "providers": [{
                "providerInstanceId": "kimi-code",
                "driverKind": "acpRegistry",
                "canRunChildTask": True,
                "models": [{"id": "kimi-code/k3.1-pro"}],
            }]
        }
        res = registry.resolve(reg, caps, ["advisor"], local_models=[])
        self.assertEqual(res["status"], "DEGRADED_START")
        self.assertEqual(res["missingRoles"], ["advisor"])
        with self.assertRaises(registry.PolicyError):
            local_config.set_niche_substitutes("advisor", ["kimi-code/k3.1-pro"], registry=reg)

    def test_cli_dispatch_missing_cli_triggers_fallback_and_midflight_retry_uses_substitute(self):
        # 1. Machine only has codex; scout-global fallback -> coordinator-native must activate when grok/cursor absent
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('codex ok')")
        self.cli("config", "niche", "set", "scout-global", "coordinator-native", "--mode", "fallback")
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            proc = run([*CLI, "run", "investigate", ".", "search", "--role", "scout-global"], cwd=self.folder)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        res = json.loads(proc.stdout)
        self.assertEqual(res["transport"], "coordinator-native")
        self.assertEqual(res["status"], "COORDINATOR_HANDOFF")

        # 2. Under agy-codex-opus preset, primary agy hits 429 mid-flight -> transitions immediately to fallback substitute codex
        self.cli("config", "reset")
        self.cli("preset", "apply", "agy-codex-opus")
        self.install_mock("agy", "import sys\nprint('429 quota exceeded')\nsys.exit(1)")
        self.cli("config", "niche", "set", "advisor", "codex/gpt-6.3-astra", "--mode", "fallback")
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            proc2 = run([*CLI, "run", "advise", ".", "design"], cwd=self.folder)
        self.assertEqual(proc2.returncode, 0, proc2.stdout + proc2.stderr)
        res2 = json.loads(proc2.stdout)
        self.assertEqual([a["cliId"] for a in res2["attempts"]], ["antigravity", "codex"])
        self.assertEqual(res2["output"], "codex ok")
        self.cli("preset", "clear")

    def test_writable_niche_guards_local_worker_and_coordinator_native(self):
        # local-worker is read-only and must be rejected for writable niches
        bad = self.cli("config", "niche", "set", "builder-fast", "local-worker", expect_ok=False)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("Read-only", bad.stderr)

        # coordinator-native on writable build must NOT falsely report exitCode 0
        self.cli("config", "niche", "set", "builder-fast", "coordinator-native", "--mode", "override")
        proc = run([*CLI, "run", "build", ".", "edit file", "--write-path", "a.txt"], cwd=self.folder)
        self.assertEqual(proc.returncode, 4, proc.stdout + proc.stderr)
        res = json.loads(proc.stdout)
        self.assertEqual(res["status"], "COORDINATOR_ACTION_REQUIRED")
        self.assertFalse(res["completed"])

        # Same guard inside parallel run_plan
        plan_file = dump(self.base / "write-plan.json", {
            "contract": "independent", "acceptance": "written",
            "jobs": [
                {"mode": "build", "folder": str(self.folder), "prompt": "a", "writePaths": ["a.txt"]},
                {"mode": "build", "folder": str(self.folder), "prompt": "b", "writePaths": ["b.txt"]},
            ],
        })
        proc_plan = run([*CLI, "run", "--plan", str(plan_file)], cwd=self.folder)
        self.assertNotEqual(proc_plan.returncode, 0)

    def test_state_dir_rejects_macos_onedrive2_cloud_root(self):
        for name in ("OneDrive2-个人", "OneDrive-个人", "OneDrive - Company"):
            unsafe = self.base / name / "aox-state"
            with patch.dict(os.environ, {"AOX_STATE_DIR": str(unsafe)}), self.assertRaises(ValueError):
                local_config.set_interface_quota("grok/*", "no_quota")
            self.assertFalse(unsafe.exists())

    def test_bare_host_brain_default_placeholder_and_single_family_consistency(self):
        # Single Codex with 'default' + 'gpt-6.3-astra' must stay solo-single, NOT dual-hetero!
        single_codex_caps = {
            "providers": [{
                "providerInstanceId": "codex",
                "driverKind": "codex",
                "canRunChildTask": True,
                "models": [{"id": "default"}, {"id": "gpt-6.3-astra", "favorite": True}],
            }]
        }
        plan_bare = planner.plan_collaboration(self.reg, caps=single_codex_caps, local_models=[], host="codex")
        self.assertEqual(plan_bare["fleet"]["archetype"], "solo-single")
        self.assertEqual(plan_bare["fleet"]["coordinator"]["brainFamily"], "openai")
        self.assertTrue(plan_bare["nicheMap"]["reviewer-eng"]["sameBrainFallback"])
        self.assertFalse(plan_bare["nicheMap"]["reviewer-eng"]["heterogeneous"])

        # Without host, resolve() and plan() must both truthfully report sameBrainFallback on single-brain fleet
        res_no_host = registry.resolve(self.reg, single_codex_caps, ["reviewer-eng"], local_models=[])
        self.assertTrue(res_no_host["dispatchTargets"]["reviewer-eng"]["sameBrainFallback"])
        self.assertFalse(res_no_host["dispatchTargets"]["reviewer-eng"]["heterogeneous"])

        # Bare --host agy resolves to gemini, so AGY gemini-4-neon is same-brain while claude-opus-5-5 is heterogeneous
        agy_caps = {
            "providers": [{
                "providerInstanceId": "antigravity",
                "driverKind": "antigravity",
                "models": [{"id": "gemini-4-neon", "favorite": True}, {"id": "claude-opus-5-5"}],
            }]
        }
        plan_agy = planner.plan_collaboration(self.reg, caps=agy_caps, local_models=[], host="agy")
        self.assertEqual(plan_agy["fleet"]["coordinator"]["brainFamily"], "gemini")
        self.assertTrue(plan_agy["nicheMap"]["advisor"]["heterogeneous"])

    def test_special_coordinator_override_and_blocked_local_no_keyerror(self):
        caps = real_world_t3_caps()
        caps.pop("inheritedProviderInstanceId")
        caps.pop("inheritedModel")
        self.cli("config", "niche", "set", "coordinator", "coordinator-native", "--mode", "override")
        plan = planner.plan_collaboration(self.reg, caps=caps, local_models=[])
        self.assertEqual(plan["nicheMap"]["coordinator"]["transport"], "coordinator-native")

        # Disabled local model sharing a registered model name must not crash suggest_substitutes
        self.cli("config", "reset")
        self.cli("config", "quota", "set", "local/*", "disabled")
        colliding_local = [{"model": "claude-opus-5-5", "endpoint": "http://127.0.0.1:11434", "kind": "ollama",
                            "paramsB": 70.0, "tier": "large", "transport": "local", "costClass": "zero-token"}]
        plan2 = planner.plan_collaboration(self.reg, caps={"providers": []}, local_models=colliding_local)
        self.assertEqual(plan2["fleet"]["archetype"], "unavailable")
        self.assertTrue(any(e["excludedReason"] == "disabled" for e in plan2["fleet"]["excludedAgents"]))

    def test_unconfirmed_acp_cli_never_fabricates_model_id(self):
        self.install_mock("gemini", "print('acp')")
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            plan = self.cli("plan")
            suggest = self.cli("config", "suggest", "--apply")
        self.assertTrue(any(u["cliId"] == "gemini" for u in plan["fleet"]["unconfirmedChannels"]))
        self.assertFalse(any(a["model"] == "gemini-acp" for a in plan["fleet"]["activeAgents"]))
        for binding in suggest["appliedSubstitutes"].values():
            for sub in binding["substitutes"]:
                self.assertNotEqual(sub.get("model"), "gemini-acp")

    def test_wildcard_and_slash_model_parity_between_plan_and_cli(self):
        self.cli("config", "niche", "set", "builder-fast", "codex/*", "--mode", "override")
        self.cli("config", "niche", "set", "scout-cn", "kimi-code/k3.1-pro", "--mode", "override")
        cands_fast = list(registry.candidates(self.reg, "builder-fast", state.read_state()))
        self.assertEqual(cands_fast[0]["model"], "gpt-6.2-sol")
        cands_cn = list(registry.candidates(self.reg, "scout-cn", state.read_state()))
        self.assertEqual(cands_cn[0]["model"], "kimi-code/k3.1-pro")
        self.assertEqual(cands_cn[0]["options"].get("thinking"), "high")

    def test_local_quota_blocks_standalone_local_and_local_worker_fallback_parity(self):
        fake_local = [{"model": "qwen3:32b", "endpoint": "http://127.0.0.1:11434", "kind": "ollama",
                       "paramsB": 32.0, "tier": "medium", "transport": "local", "costClass": "zero-token"}]
        self.cli("config", "quota", "set", "local/*", "disabled")
        self.assertIsNone(local.select_model(fake_local, self.reg))
        with self.assertRaises(registry.PolicyError):
            local.run_local(fake_local[0], "hello")

        # When local is offline, local-worker's explicit fallback substitute runs before generic scanner!
        self.cli("config", "reset")
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('local fallback ok')")
        self.cli("config", "niche", "set", "local-worker", "codex/gpt-6.3-astra", "--mode", "fallback")
        with patch.object(local, "discover_local_models", return_value=[]):
            with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
                res = transport_cli.run_job(dict(mode="investigate", role="local-worker",
                                                 folder=str(self.folder), prompt="triage"))
        self.assertEqual(res["exitCode"], 0)
        self.assertEqual(res["model"], "gpt-6.3-astra")
        self.assertTrue(res["localUnavailable"])

    def test_cooling_primary_triggers_fallback_and_secondary_quota_no_self_substitute(self):
        caps = real_world_t3_caps()
        # Add another claude flagship on AGY to prove cooling primary is NOT masked by sibling flagship
        caps["providers"][3]["models"].append({"id": "claude-opus-5"})
        caps_path = dump(self.base / "sibling.json", caps)
        self.cli("config", "niche", "set", "advisor", "codex/gpt-6.3-astra", "--mode", "fallback")
        state.set_cooldown({"cliId": "antigravity", "model": "claude-opus-5-5"}, "quota", 120)
        res = registry.resolve(self.reg, caps, ["advisor"], local_models=[])
        self.assertEqual(res["dispatchTargets"]["advisor"]["providerInstanceId"], "codex")
        self.assertEqual(res["dispatchTargets"]["advisor"]["nicheSource"], "local_niche_substitute")

        # Blocking secondary gpt-6.2-astra when primary gpt-6.3-astra is active must NOT auto-write self-substitute
        state.update_state(lambda s: s["cooldowns"].clear())
        self.cli("config", "reset")
        out = self.cli("config", "quota", "set", "codex/gpt-6.2-astra", "no_quota",
                       "--caps", str(caps_path), "--auto-substitute")
        self.assertNotIn("builder-deep", out["appliedSubstitutes"])
        deep_row = next(r for r in out["affectedNiches"] if r["role"] == "builder-deep")
        self.assertTrue(deep_row["primaryActive"])
        self.assertFalse(deep_row["needsSubstitute"])

    def test_quota_set_invalid_caps_no_partial_write_and_review_alias_workflow(self):
        bad_caps = self.base / "broken.json"
        bad_caps.write_text("{not valid json", encoding="utf-8")
        proc = self.cli("config", "quota", "set", "grok/*", "no_quota", "--caps", str(bad_caps), expect_ok=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertEqual(local_config.read_local_config()["interfaces"], {})

        # review alias still populates recommendedWorkflow AND limited warning is truthful when only limited exists
        solo_limited = {
            "inheritedProviderInstanceId": "codex",
            "inheritedModel": "gpt-6.3-astra",
            "providers": [{"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra"]}],
        }
        self.cli("config", "quota", "set", "codex/gpt-6.3-astra", "limited")
        caps_path = dump(self.base / "solo-limited.json", solo_limited)
        plan = self.cli("plan", "--caps", str(caps_path), "--roles", "review,scanner", "--task-type", "review")
        self.assertTrue(plan["strategy"]["recommendedWorkflow"])
        self.assertEqual(plan["strategy"]["recommendedWorkflow"][0]["role"], "reviewer-eng")
        self.assertTrue(any("仍承担轻任务" in w for w in plan["strategy"]["quotaWarnings"]))

    def test_round2_placeholder_hetero_offline_local_fallback_and_dedupe(self):
        # 1. Placeholder cursor/default + real codex/gpt-6.3-astra must NOT treat cursor/default as heterogeneous!
        mixed_placeholder_caps = {
            "inheritedProviderInstanceId": "codex",
            "inheritedModel": "gpt-6.3-astra",
            "providers": [
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra"]},
                {"driverKind": "cursor", "providerInstanceId": "cursor", "models": ["default"]},
            ],
        }
        plan_mix = planner.plan_collaboration(self.reg, caps=mixed_placeholder_caps, local_models=[])
        self.assertEqual(plan_mix["fleet"]["archetype"], "solo-single")
        self.assertEqual(plan_mix["nicheMap"]["reviewer-eng"]["providerInstanceId"], "codex")
        self.assertTrue(plan_mix["nicheMap"]["reviewer-eng"]["sameBrainFallback"])

        # Two placeholders alone must stay solo-single (auto), NEVER dual-hetero
        two_placeholders = {
            "providers": [
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["default"]},
                {"driverKind": "cursor", "providerInstanceId": "cursor", "models": ["default"]},
            ],
        }
        self.assertEqual(planner.plan_collaboration(self.reg, caps=two_placeholders, local_models=[])["fleet"]["archetype"], "solo-single")

        # 2. Offline local-worker fallback on scout-global (requires --force since scout-global is medium) must still reach dynamic Codex adaptation
        self.cli("config", "reset")
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('dynamic codex ok')")
        bad_lw = self.cli("config", "niche", "set", "scout-global", "local-worker", "--mode", "fallback", expect_ok=False)
        self.assertNotEqual(bad_lw.returncode, 0)
        self.cli("config", "niche", "set", "scout-global", "local-worker", "--mode", "fallback", "--force")
        with patch.object(local, "discover_local_models", return_value=[]):
            with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
                res = transport_cli.run_job(dict(mode="investigate", role="scout-global",
                                                 folder=str(self.folder), prompt="search"))
        self.assertEqual(res["exitCode"], 0)
        self.assertEqual(res["cliId"], "codex")
        self.assertEqual(res["output"], "dynamic codex ok")

        # 3. local-worker fallback overlapping scanner must NOT retry the same cooled model twice
        self.cli("config", "reset")
        self.install_mock("codex", "import sys\nprint('429 quota exceeded', file=sys.stderr)\nsys.exit(1)")
        self.cli("config", "niche", "set", "local-worker", "codex/gpt-6.2-sol", "--mode", "fallback")
        with patch.object(local, "discover_local_models", return_value=[]):
            with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
                res2 = transport_cli.run_job(dict(mode="investigate", role="local-worker",
                                                  folder=str(self.folder), prompt="triage"))
        self.assertEqual(len(res2["attempts"]), 1)
        self.assertEqual(res2["attempts"][0]["model"], "gpt-6.2-sol")


class TestModelCapabilityAssessmentAndGates(HostCliFixture):
    def test_weak_heterogeneous_models_never_hijack_complex_niches(self):
        # One S-tier flagship (gemini-4-neon) + three mediocre/fast heterogeneous models
        caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity",
                 "models": [{"id": "gemini-4-neon", "favorite": True}, {"id": "gemini-3-flash"}]},
                {"driverKind": "claudeAgent", "providerInstanceId": "claudeAgent",
                 "models": [{"id": "claude-haiku-5-5"}]},
                {"driverKind": "codex", "providerInstanceId": "codex",
                 "models": [{"id": "gpt-6-luna"}]},
                {"driverKind": "acpRegistry", "providerInstanceId": "kimi-code",
                 "models": [{"id": "kimi-code/k3"}]},
            ],
        }
        plan = planner.plan_collaboration(self.reg, caps=caps, local_models=[], task="核心系统架构设计")
        self.assertEqual(plan["fleet"]["highCapableBrainFamilies"], ["gemini"])
        self.assertEqual(plan["fleet"]["complexReadiness"], "single-brain")
        self.assertIn("单强核主导", plan["strategy"]["name"])
        # Complex niches MUST stay on gemini-4-neon, NEVER handed to haiku/luna/k3 just for heterogeneity!
        for complex_role in ("advisor", "builder-deep", "reviewer-eng", "writer"):
            target = plan["nicheMap"][complex_role]
            self.assertEqual(target["model"], "gemini-4-neon", f"{complex_role} picked {target['model']}")
            self.assertFalse(target.get("belowCapabilityFloor", False))
        self.assertTrue(plan["nicheMap"]["advisor"]["sameBrainFallback"])
        self.assertTrue(plan["nicheMap"]["advisor"].get("blockedWeakModels"))
        # Meanwhile specialized medium/low niches still use the right lightweight/specialized models
        self.assertEqual(plan["nicheMap"]["scout-cn"]["model"], "kimi-code/k3")
        self.assertIn(plan["nicheMap"]["scanner"]["model"], {"gemini-3-flash", "claude-haiku-5-5", "gpt-6-luna"})

    def test_best_model_gets_most_suitable_important_niche(self):
        caps = real_world_t3_caps()
        self.cli("preset", "apply", "agy-codex-opus")
        reg = registry.load_registry()
        plan = planner.plan_collaboration(reg, caps=caps, local_models=[])
        niche = plan["nicheMap"]
        # S-tier heterogeneous advisor + coding champion on builder-deep/reviewer-eng + strong writing model on writer
        self.assertIn(niche["advisor"]["model"], {"gpt-6.3-astra", "claude-opus-5-5"})
        self.assertEqual(niche["advisor"]["capabilityGrade"], "S")
        self.assertEqual(niche["builder-deep"]["model"], "gpt-6.3-astra")
        self.assertIn(niche["writer"]["model"], {"gemini-4-neon", "gemini-4-carbon", "claude-opus-5-5"})
        self.assertEqual(niche["writer"]["capabilityGrade"], "S")
        self.assertEqual(niche["reviewer-eng"]["model"], "gpt-6.3-astra")
        self.assertEqual(niche["scout-global"]["model"], "grok-4.7")
        # Pure adversarial review prefers a much higher-intelligence heterogeneous model (S-tier) over a B-tier tag match
        self.assertEqual(niche["reviewer-red"]["capabilityGrade"], "S")
        self.assertTrue(niche["reviewer-red"]["heterogeneous"])
        self.assertEqual(niche["scout-cn"]["model"], "kimi-code/k3.1-pro")
        # Low-complexity scanner saves S-tier flagships by picking a lighter model (B/C tier)
        self.assertNotEqual(niche["scanner"]["capabilityGrade"], "S")

    def test_all_weak_fleet_degrades_transparently_and_refuses_auto_bind_to_complex(self):
        weak_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-3-flash",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-3-flash"]},
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6-luna"]},
            ],
        }
        caps_path = dump(self.base / "weak.json", weak_caps)
        plan = self.cli("plan", "--caps", str(caps_path), "--task", "复杂架构重构")
        self.assertEqual(plan["fleet"]["complexReadiness"], "none")
        self.assertTrue(plan["nicheMap"]["advisor"]["belowCapabilityFloor"])
        self.assertIn("capabilityWarning", plan["nicheMap"]["advisor"])

        # config suggest must NOT auto-bind weak models into high-complexity niches
        sug = self.cli("config", "suggest", "--caps", str(caps_path), "--apply")
        for high_role in ("advisor", "builder-deep", "reviewer-eng", "writer", "coordinator"):
            self.assertNotIn(high_role, sug["appliedSubstitutes"])

    def test_assess_local_rating_calibration_and_runtime_penalty(self):
        caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity",
                 "models": ["gemini-4-neon", "gemini-3-flash"]},
                {"driverKind": "codex", "providerInstanceId": "codex",
                 "models": ["gpt-6.3-astra"]},
                {"driverKind": "acme", "providerInstanceId": "acme",
                 "models": ["super-v9"]},
            ],
        }
        caps_path = dump(self.base / "assess.json", caps)

        # 1. Unknown model starts conservative (B/medium, blocked from high niches)
        rep1 = self.cli("assess", "--caps", str(caps_path))
        self.assertIn("antigravity/gemini-4-neon", rep1["tiers"]["complexReady"])
        self.assertIn("codex/gpt-6.3-astra", rep1["tiers"]["complexReady"])
        self.assertIn("antigravity/gemini-3-flash", rep1["tiers"]["lightOnly"])
        self.assertIn("acme/super-v9", rep1["tiers"]["standardReady"])
        acme_row = next(r for r in rep1["rankings"] if r["key"] == "acme/super-v9")
        self.assertTrue(acme_row["unassessed"])
        self.assertIn("advisor", acme_row["blockedComplexNiches"])

        # 2. User calibrates unknown model as S-tier high-complexity flagship -> wins advisor!
        self.cli("config", "rate", "set", "acme/super-v9", "--intelligence", "99",
                 "--tendencies", "reasoning=99,coding=99,writing=95", "--reason", "新模型实测封神")
        rep2 = self.cli("assess", "--caps", str(caps_path))
        self.assertIn("acme/super-v9", rep2["tiers"]["complexReady"])
        self.assertEqual(rep2["bestForEachNiche"]["advisor"]["assigned"], "acme/super-v9")

        # 3. User downgrades gpt-6.3-astra due to perceived regression -> evicted from complex work in BOTH plan & CLI!
        self.cli("config", "rate", "set", "codex/gpt-6.3-astra", "--grade", "C", "--max-complexity", "low",
                 "--reason", "近期降智，禁入复杂工作")
        plan_down = self.cli("plan", "--caps", str(caps_path), "--roles", "builder-deep,reviewer-eng")
        self.assertNotEqual(plan_down["nicheMap"]["builder-deep"]["model"], "gpt-6.3-astra")
        self.assertNotEqual(plan_down["nicheMap"]["reviewer-eng"]["model"], "gpt-6.3-astra")
        cli_cands = list(registry.candidates(self.reg, "builder-deep", state.read_state()))
        self.assertNotEqual(cli_cands[0]["model"], "gpt-6.3-astra")

        # 4. Runtime failure metrics degrade effective intelligence in assess
        self.cli("config", "rate", "clear", "codex/gpt-6.3-astra")
        for _ in range(2):
            state.record_outcome("codex/gpt-6.3-astra", False, 500, "timeout")
        rep3 = self.cli("assess", "--caps", str(caps_path))
        codex_row = next(r for r in rep3["rankings"] if r["key"] == "codex/gpt-6.3-astra")
        self.assertEqual(codex_row["runtimeHealth"], "degraded")
        self.assertEqual(codex_row["runtimePenalty"], -12)

    def test_niche_set_enforces_complexity_floor_unless_forced(self):
        # Weak model rejected for high-complexity advisor by default
        bad_weak = self.cli("config", "niche", "set", "advisor", "codex/gpt-6-luna", expect_ok=False)
        self.assertNotEqual(bad_weak.returncode, 0)
        self.assertIn("复杂度", bad_weak.stderr)

        # local-worker rejected for high-complexity advisor by default
        bad_local = self.cli("config", "niche", "set", "advisor", "local-worker", expect_ok=False)
        self.assertNotEqual(bad_local.returncode, 0)

        # local-worker allowed for low-complexity scanner WITHOUT --force
        ok_scan = self.cli("config", "niche", "set", "scanner", "local-worker")
        self.assertEqual(ok_scan["binding"]["substitutes"][0]["kind"], "local-worker")

        # --force explicitly allows override and records allowBelowFloor
        forced = self.cli("config", "niche", "set", "advisor", "codex/gpt-6-luna", "--force")
        self.assertTrue(forced["binding"]["substitutes"][0]["allowBelowFloor"])

    def test_v420_review_hardening_all_ten_boundaries(self):
        # H1: explicit --cli/--model and target.transport=local cannot bypass complexity gate without --force
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('ran')")
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            bad_explicit = run([*CLI, "run", "advise", ".", "arch", "--cli", "codex", "--model", "gpt-6-luna"], cwd=self.folder)
            self.assertNotEqual(bad_explicit.returncode, 0)
            self.assertIn("复杂度门禁", bad_explicit.stderr)
            ok_forced = run([*CLI, "run", "advise", ".", "arch", "--cli", "codex", "--model", "gpt-6-luna", "--force"], cwd=self.folder)
            self.assertEqual(ok_forced.returncode, 0, ok_forced.stdout + ok_forced.stderr)
            forced_res = json.loads(ok_forced.stdout)
            self.assertTrue(forced_res["belowCapabilityFloor"])
            self.assertTrue(forced_res["forcedBelowFloor"])
        with self.assertRaises(registry.PolicyError):
            transport_cli.run_job({
                "mode": "review", "role": "reviewer-eng", "folder": str(self.folder),
                "prompt": "audit", "target": {"transport": "local"},
            })

        # H2: (a) claude-only CLI picks top-ranked Opus for writer over Sonnet;
        #     (b) builder-deep stops cleanly after qualified candidates 503 instead of spilling to below-floor models
        self.cli("config", "reset")
        discovered_claude = {"claude": "/fake/claude"}
        writer_cands = list(registry.candidates(self.reg, "writer", state.read_state(), discovered=discovered_claude))
        self.assertEqual(writer_cands[0]["model"], "claude-opus-5-5")
        self.assertFalse(writer_cands[0].get("belowCapabilityFloor", False))

        # Downgrade gpt-6.2-sol to C/low so only Astras qualify on builder-deep -> 503 must NOT spill to Sol!
        self.cli("config", "rate", "set", "codex/gpt-6.2-sol", "--grade", "C", "--max-complexity", "low")
        self.install_mock("codex", "import sys\nprint('503 service unavailable', file=sys.stderr)\nsys.exit(1)")
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            res_deep = transport_cli.run_job({
                "mode": "build", "role": "builder-deep", "folder": str(self.folder),
                "prompt": "refactor", "writePaths": ["out.py"],
            })
        self.assertNotEqual(res_deep["exitCode"], 0)
        self.assertNotIn("gpt-6.2-sol", [a["model"] for a in res_deep["attempts"]])

        # H3: distilled / mini / lite variants NEVER get flagship high-complexity qualification
        for weak_variant in ("deepseek-r1-distill-qwen-1.5b", "gpt-6.3-astra-mini", "gemini-pro-lite"):
            prof = planner.profile_model(self.reg, model=weak_variant, provider="test", driver="test")
            self.assertEqual(prof["grade"], "C", weak_variant)
            self.assertEqual(prof["maxComplexity"], "low", weak_variant)

        # H4: coordinator-native override skipped when actual coordinator is weak (Luna) and qualified Neon exists
        self.cli("config", "reset")
        self.cli("config", "niche", "set", "advisor", "coordinator-native", "--mode", "override")
        weak_coord_caps = {
            "inheritedProviderInstanceId": "codex",
            "inheritedModel": "gpt-6-luna",
            "providers": [
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6-luna"]},
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon"]},
            ],
        }
        plan_h4 = planner.plan_collaboration(self.reg, caps=weak_coord_caps, local_models=[], task="系统架构设计")
        self.assertEqual(plan_h4["nicheMap"]["advisor"]["model"], "gemini-4-neon")

        # M1: when ALL models fail gate (Kimi K3.1 Pro 82 vs Gemini 3 Flash 68), pick stronger Kimi over weaker heterogeneous Flash
        self.cli("config", "reset")
        m1_caps = {
            "inheritedProviderInstanceId": "kimi-code",
            "inheritedModel": "kimi-code/k3.1-pro",
            "providers": [
                {"driverKind": "acpRegistry", "providerInstanceId": "kimi-code", "models": ["kimi-code/k3.1-pro"]},
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-3-flash"]},
            ],
        }
        plan_m1 = planner.plan_collaboration(self.reg, caps=m1_caps, local_models=[])
        self.assertEqual(plan_m1["nicheMap"]["advisor"]["model"], "kimi-code/k3.1-pro")
        self.assertTrue(plan_m1["nicheMap"]["advisor"]["belowCapabilityFloor"])

        # M2: model with intelligence=86 but all tendencies=75 (<80 minTrait) qualifies for 0 high niches -> NOT dual-hetero
        self.cli("config", "rate", "set", "acme/mid75", "--intelligence", "86",
                 "--tendencies", "reasoning=75,coding=75,writing=75,search=75")
        m2_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon"]},
                {"driverKind": "acme", "providerInstanceId": "acme", "models": ["mid75"]},
            ],
        }
        plan_m2 = planner.plan_collaboration(self.reg, caps=m2_caps, local_models=[], task="架构设计")
        self.assertEqual(plan_m2["fleet"]["highCapableBrainFamilies"], ["gemini"])
        self.assertEqual(plan_m2["fleet"]["complexReadiness"], "single-brain")

        # M3: assess, plan, and resolve agree on advisor when host/inherited is omitted
        self.cli("config", "reset")
        m3_caps = {
            "providers": [
                {"driverKind": "claudeAgent", "providerInstanceId": "claudeAgent", "models": ["claude-opus-5-5"]},
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra"]},
            ],
        }
        a_adv = planner.assess_fleet(self.reg, caps=m3_caps, local_models=[])["bestForEachNiche"]["advisor"]["assigned"]
        p_adv = planner.plan_collaboration(self.reg, caps=m3_caps, local_models=[])["nicheMap"]["advisor"]
        r_adv = registry.resolve(self.reg, m3_caps, ["advisor"], local_models=[])["dispatchTargets"]["advisor"]
        self.assertEqual(a_adv, f"{p_adv['providerInstanceId']}/{p_adv['model']}")
        self.assertEqual(p_adv["model"], r_adv["model"])
        self.assertEqual(p_adv["providerInstanceId"], r_adv["providerInstanceId"])

        # M4: calibrating ONLY tendencies must preserve baseline intelligence, grade, and maxComplexity
        self.cli("config", "rate", "set", "grok-4.7", "--tendencies", "coding=92")
        cfg_m4 = local_config.read_local_config()
        gk_prof = planner.profile_model(self.reg, model="grok-4.7", provider="grok", local_config=cfg_m4)
        self.assertEqual((gk_prof["grade"], gk_prof["maxComplexity"]), ("B", "medium"))
        self.assertEqual(gk_prof["tendencies"]["coding"], 92.0)
        self.assertIn("coding", gk_prof["inclination"])

        # M5: runtime failure metrics cannot be escaped via channel-prefixed model IDs
        self.cli("config", "reset")
        for _ in range(2):
            state.record_outcome("codex/gpt-6.3-astra", False, 300, "timeout")
        metrics = state.read_machine_profile()["metrics"]
        p_prefixed = planner.profile_model(self.reg, model="codex/gpt-6.3-astra", provider="codex", cli_id="codex", metrics=metrics)
        self.assertEqual(p_prefixed["runtimeHealth"], "degraded")
        self.assertEqual(p_prefixed["runtimePenalty"], -12)

        # L1: forced weak override displays explicit forced warning instead of falsely claiming no qualified model exists
        self.cli("config", "niche", "set", "advisor", "codex/gpt-6-luna", "--mode", "override", "--force")
        l1_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon"]},
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6-luna"]},
            ],
        }
        plan_l1 = planner.plan_collaboration(self.reg, caps=l1_caps, local_models=[])
        adv_l1 = plan_l1["nicheMap"]["advisor"]
        self.assertTrue(adv_l1["forcedBelowFloor"])
        self.assertIn("--force", adv_l1["capabilityWarning"])
        self.assertNotIn("当前设备未接入", adv_l1["capabilityWarning"])

    def test_v420_round2_six_edge_guards(self):
        # 1. H1: bare --cli without --force refuses below-floor candidate; JSON string "false" is rejected!
        self.cli("config", "reset")
        self.install_mock("grok", "import sys\n_ = sys.stdin.read()\nprint('ok')")
        with patch.dict(os.environ, {"PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}):
            bad_cli = run([*CLI, "run", "build", ".", "write doc", "--role", "writer", "--cli", "grok",
                           "--write-path", "doc.md"], cwd=self.folder)
            self.assertNotEqual(bad_cli.returncode, 0)
            self.assertIn("复杂度门禁", bad_cli.stderr)
        with self.assertRaises(ValueError):
            transport_cli.run_job({
                "mode": "advise", "folder": str(self.folder), "prompt": "arch",
                "cli": "codex", "model": "gpt-6-luna", "allowBelowFloor": "false",
            })

        # 2. H3: <1B and :tag variants must match weakening guard (C/low), never flagship
        for weak in ("gpt-6.3-astra-0.5b", "claude-opus-5-5-mini:latest", "gemini-4-neon-1.5b:latest"):
            prof = planner.profile_model(self.reg, model=weak, provider="test", driver="test")
            self.assertEqual((prof["grade"], prof["maxComplexity"]), ("C", "low"), weak)

        # 3. H4: coordinator-native --force persists allowBelowFloor, and CLI marks unverified coordinator
        self.cli("config", "reset")
        forced_cn = self.cli("config", "niche", "set", "advisor", "coordinator-native", "--mode", "override", "--force")
        self.assertTrue(forced_cn["binding"]["substitutes"][0]["allowBelowFloor"])
        weak_coord_caps = {
            "inheritedProviderInstanceId": "codex",
            "inheritedModel": "gpt-6-luna",
            "providers": [
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6-luna"]},
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon"]},
            ],
        }
        plan_cn = planner.plan_collaboration(self.reg, caps=weak_coord_caps, local_models=[])
        self.assertEqual(plan_cn["nicheMap"]["advisor"]["transport"], "coordinator-native")
        self.assertTrue(plan_cn["nicheMap"]["advisor"]["forcedBelowFloor"])
        cli_cn = list(registry.candidates(self.reg, "advisor", state.read_state()))
        self.assertTrue(cli_cn[0]["coordinatorCapabilityUnverified"])

        # 4. M1: when all fail gate, degraded Astra (82-12=70) still beats weaker Flash (68)
        self.cli("config", "reset")
        for _ in range(2):
            state.record_outcome("codex/gpt-6.3-astra", False, 100, "timeout")
        self.cli("config", "rate", "set", "codex/gpt-6.3-astra", "--intelligence", "82",
                 "--grade", "B", "--max-complexity", "medium", "--tendencies", "reasoning=82,coding=82,writing=82")
        m1_caps = {
            "inheritedProviderInstanceId": "codex",
            "inheritedModel": "gpt-6.3-astra",
            "providers": [
                {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra"]},
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-3-flash"]},
            ],
        }
        self.assertEqual(planner.plan_collaboration(self.reg, caps=m1_caps, local_models=[])["nicheMap"]["advisor"]["model"], "gpt-6.3-astra")

        # 5. M2: reasoning-only qualified model (coding=75 < 80) must NOT label coding workflow as strong-core locked
        self.cli("config", "reset")
        state.update_state(lambda s: s["cooldowns"].clear())
        self.cli("config", "rate", "set", "acme/arch-only", "--intelligence", "90",
                 "--tendencies", "reasoning=95,coding=75,writing=90")
        m2_caps = {
            "inheritedProviderInstanceId": "acme",
            "inheritedModel": "arch-only",
            "providers": [{"driverKind": "acme", "providerInstanceId": "acme", "models": ["arch-only"]}],
        }
        plan_code = planner.plan_collaboration(self.reg, caps=m2_caps, local_models=[], task_type="coding")
        self.assertNotIn("锁定强核", plan_code["strategy"]["recommendedWorkflow"][0]["phase"])

        # 6. L1: forced local-worker on advisor emits belowCapabilityFloor/forcedBelowFloor/capabilityWarning in BOTH Plan & CLI
        self.cli("config", "reset")
        self.cli("config", "niche", "set", "advisor", "local-worker", "--mode", "override", "--force")
        fake_local = [{"model": "qwen3:32b", "endpoint": "http://127.0.0.1:11434", "kind": "ollama",
                       "paramsB": 32.0, "tier": "medium", "transport": "local", "costClass": "zero-token"}]
        plan_lw = planner.plan_collaboration(self.reg, caps={"providers": []}, local_models=fake_local)
        self.assertTrue(plan_lw["nicheMap"]["advisor"]["belowCapabilityFloor"])
        self.assertTrue(plan_lw["nicheMap"]["advisor"]["forcedBelowFloor"])
        self.assertIn("--force", plan_lw["nicheMap"]["advisor"]["capabilityWarning"])
        cli_lw = list(registry.candidates(self.reg, "advisor", state.read_state()))
        self.assertTrue(cli_lw[0]["belowCapabilityFloor"])
        self.assertTrue(cli_lw[0]["forcedBelowFloor"])
        self.assertIn("--force", cli_lw[0]["capabilityWarning"])


class TestExternalBenchmarks(HostCliFixture):
    def _mock_fetcher(self):
        eci_csv = (
            "Model,Display name,eci,date,Organization\n"
            "Nova Ultra 2,Nova Ultra 2,175.0,2026-12-10,Acme\n"
            "Gemini 4 Neon,Gemini 4 Neon,171.0,2026-11-18,Google\n"
            "Claude Opus 5.5,Claude Opus 5.5,168.0,2026-09-22,Anthropic\n"
            "Qwen4-Max,Qwen4-Max,160.0,2026-11-16,Alibaba\n"
            "Grok 4.7,Grok 4.7,156.5,2026-09-21,xAI\n"
            "Qwen3-32B,Qwen3-32B,137.0,2025-04-29,Alibaba\n"
        )

        def fake_fetch(url, timeout=20):
            if "eci_scores.csv" in url:
                return eci_csv
            if "terminal-bench/contents/leaderboard/submissions" in url:
                base = "https://raw.githubusercontent.com/harbor-framework/terminal-bench/main/leaderboard/submissions"
                return json.dumps([
                    {"name": "2026-12-12-4-1-0-codex-nova.json",
                     "download_url": f"{base}/2026-12-12-4-1-0-codex-nova.json"},
                    {"name": "2026-12-12-4-1-0-agy-neon.json",
                     "download_url": f"{base}/2026-12-12-4-1-0-agy-neon.json"},
                    {"name": "2026-12-12-4-1-0-bad-host.json",
                     "download_url": "https://evil.example.com/2026-12-12-4-1-0-bad-host.json"},
                    {"name": "2026-12-12-4-1-0-other-repo.json",
                     "download_url": "https://raw.githubusercontent.com/evil-org/fake/main/leaderboard/submissions/2026-12-12-4-1-0-other-repo.json"},
                    {"name": "2026-12-12-3-0-0-old-ver.json",
                     "download_url": f"{base}/2026-12-12-3-0-0-old-ver.json"},
                    {"name": "2026-12-12-4-1-0-weak-agent.json",
                     "download_url": f"{base}/2026-12-12-4-1-0-weak-agent.json"},
                ])
            if url.endswith("2026-12-12-4-1-0-codex-nova.json"):
                return json.dumps({
                    "source_filter": {"agent": "codex", "model_name": "openai/nova-ultra-2"},
                    "metadata": {"date": "2026-12-12"},
                    "metrics": {"accuracy": 68.0},
                })
            if url.endswith("2026-12-12-4-1-0-agy-neon.json"):
                return json.dumps({
                    "source_filter": {"agent": "antigravity-cli", "model_name": "gemini/gemini-4-neon"},
                    "metadata": {"date": "2026-12-11"},
                    "metrics": {"accuracy": 64.0},
                })
            if url.endswith("2026-12-12-4-1-0-weak-agent.json"):
                return json.dumps({
                    "source_filter": {"agent": "cursor", "model_name": "openai/nova-ultra-2"},
                    "metadata": {"date": "2026-12-11"},
                    "metrics": {"accuracy": 35.0},
                })
            if "agent_capability" in url:
                return json.dumps({"num_rows_total": 3, "rows": [
                    {"row": {"model_name": "GPT-6.4 Forge (Max)", "index_score": 1440.0, "rank": 1, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Nova Ultra 2 (Max)", "index_score": 1400.0, "rank": 2, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Claude Opus 5.5 (Max)", "index_score": 1360.0, "rank": 3, "leaderboard_publish_date": "2026-12-14"}},
                ]})
            if "webdev" in url:
                return json.dumps({"num_rows_total": 3, "rows": [
                    {"row": {"model_name": "GPT-6.4 Forge (Max)", "rating": 1960.0, "rank": 1, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Nova Ultra 2 (Max)", "rating": 1820.0, "rank": 2, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Claude Opus 5.5 (Max)", "rating": 1815.0, "rank": 3, "leaderboard_publish_date": "2026-12-14"}},
                ]})
            if "hard_prompts" in url:
                return json.dumps({"num_rows_total": 3, "rows": [
                    {"row": {"model_name": "Nova Ultra 2 (High)", "rating": 1560.0, "rank": 1, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Gemini 4 Neon (High)", "rating": 1545.0, "rank": 2, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Claude Opus 5.5 (High)", "rating": 1530.0, "rank": 3, "leaderboard_publish_date": "2026-12-14"}},
                ]})
            if "creative_writing" in url:
                return json.dumps({"num_rows_total": 3, "rows": [
                    {"row": {"model_name": "Claude Opus 5.5 (High)", "rating": 1540.0, "rank": 1, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Gemini 4 Neon (High)", "rating": 1525.0, "rank": 2, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Nova Ultra 2 (High)", "rating": 1490.0, "rank": 3, "leaderboard_publish_date": "2026-12-14"}},
                ]})
            if "coding" in url:
                return json.dumps({"num_rows_total": 3, "rows": [
                    {"row": {"model_name": "Nova Ultra 2 (High)", "rating": 1565.0, "rank": 1, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Gemini 4 Neon (High)", "rating": 1555.0, "rank": 2, "leaderboard_publish_date": "2026-12-14"}},
                    {"row": {"model_name": "Claude Opus 5.5 (High)", "rating": 1542.0, "rank": 3, "leaderboard_publish_date": "2026-12-14"}},
                ]})
            if "config=search_factuality" in url:
                return json.dumps({"num_rows_total": 4, "rows": [
                    {"row": {"model_name": "Amazon-Web-Search-Agent", "rating": 1260.0, "rank": 1, "leaderboard_publish_date": "2026-11-19"}},
                    {"row": {"model_name": "Gemini 4 Neon (Grounding)", "rating": 1255.0, "rank": 2, "leaderboard_publish_date": "2026-11-19"}},
                    {"row": {"model_name": "Grok 4.7", "rating": 1245.0, "rank": 3, "leaderboard_publish_date": "2026-11-19"}},
                    {"row": {"model_name": "Claude Opus 5.5 (Medium)", "rating": 1210.0, "rank": 4, "leaderboard_publish_date": "2026-11-19"}},
                ]})
            if "config=search&" in url:
                return json.dumps({"num_rows_total": 4, "rows": [
                    {"row": {"model_name": "Amazon-Web-Search-Agent", "rating": 1265.0, "rank": 1, "leaderboard_publish_date": "2026-11-19"}},
                    {"row": {"model_name": "Gemini 4 Neon (Grounding)", "rating": 1258.0, "rank": 2, "leaderboard_publish_date": "2026-11-19"}},
                    {"row": {"model_name": "Grok 4.7", "rating": 1248.0, "rank": 3, "leaderboard_publish_date": "2026-11-19"}},
                    {"row": {"model_name": "Claude Opus 5.5 (Medium)", "rating": 1215.0, "rank": 4, "leaderboard_publish_date": "2026-11-19"}},
                ]})
            raise RuntimeError(f"Unexpected URL: {url}")

        return fake_fetch

    def test_slug_normalization_and_weak_variant_non_collision(self):
        self.assertEqual(benchmarks.canonical_model_slug("GPT-6.3 Astra (Max)"), "gpt-6.3-astra")
        self.assertEqual(benchmarks.canonical_model_slug("claude-opus-5-5"), "claude-opus-5.5")
        self.assertEqual(benchmarks.canonical_model_slug("Claude Opus 5.5 (High)"), "claude-opus-5.5")
        self.assertEqual(benchmarks.canonical_model_slug("kimi-code/k3.1-pro", channel="kimi"), "kimi-k3.1-pro")
        self.assertEqual(benchmarks.canonical_model_slug("Kimi K3.1 Pro"), "kimi-k3.1-pro")
        self.assertEqual(benchmarks.canonical_model_slug("Qwen4-Max"), "qwen-4-max")
        self.assertEqual(benchmarks.canonical_model_slug("qwen3:32b"), "qwen-3-32b")

        snap = benchmarks.refresh_benchmarks(write=True, fetcher=self._mock_fetcher())
        self.assertIsNotNone(benchmarks.lookup_benchmark("qwen4-max", cache=snap)[1])
        # Weak variants NEVER collide with flagship benchmark rows
        for weak in ("nova-ultra-2-mini", "claude-opus-5-5-mini:latest", "gpt-6.4-forge-0.5b", "nova-ultra-2-distill-7b"):
            self.assertIsNone(benchmarks.lookup_benchmark(weak, cache=snap)[1], weak)

    def test_external_benchmark_precedence_partial_inclination_and_cli_show_clear(self):
        snap = benchmarks.refresh_benchmarks(write=True, fetcher=self._mock_fetcher())
        self.assertTrue(benchmarks.cache_path().exists())

        # Coding-only new model (GPT-6.4 Forge) gets honest 'coding' inclination without inflating unmeasured writing
        _, forge = benchmarks.lookup_benchmark("gpt-6.4-forge", cache=snap)
        self.assertEqual(forge["grade"], "S")
        self.assertEqual(forge["inclination"], ["coding"])
        self.assertGreater(forge["tendencies"]["coding"], forge["tendencies"]["writing"])

        # External benchmark automatically elevates previously unknown 'acme/nova-ultra-2' to S/high!
        caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon"]},
                {"driverKind": "acme", "providerInstanceId": "acme", "models": ["nova-ultra-2"]},
            ],
        }
        rep = planner.assess_fleet(self.reg, caps=caps, local_models=[])
        self.assertTrue(rep["benchmarkStatus"]["available"])
        self.assertFalse(rep["benchmarkStatus"]["stale"])
        self.assertIn("acme/nova-ultra-2", rep["tiers"]["complexReady"])
        nova_row = next(r for r in rep["rankings"] if r["key"] == "acme/nova-ultra-2")
        self.assertEqual(nova_row["ratingSource"], "benchmark:epoch-eci+lmarena")
        self.assertEqual(rep["bestForEachNiche"]["advisor"]["assigned"], "acme/nova-ultra-2")

        # Local manual rating STILL overrides external benchmark cache
        self.cli("config", "rate", "set", "acme/nova-ultra-2", "--grade", "C", "--max-complexity", "low", "--reason", "本机禁用复杂任务")
        rep_override = planner.assess_fleet(self.reg, caps=caps, local_models=[])
        self.assertNotIn("acme/nova-ultra-2", rep_override["tiers"]["complexReady"])
        self.assertEqual(rep_override["bestForEachNiche"]["advisor"]["assigned"], "antigravity/gemini-4-neon")

        # CLI bench show & bench clear work cleanly offline
        show_one = self.cli("bench", "show", "nova-ultra-2")
        self.assertEqual(show_one["matchedSlug"], "nova-ultra-2")
        self.assertIn("epochEci", show_one["record"]["raw"])
        show_top = self.cli("bench", "show", "--top", "3")
        self.assertEqual(len(show_top["topModels"]), 3)
        clr = self.cli("bench", "clear")
        self.assertTrue(clr["cleared"])
        self.assertFalse(benchmarks.benchmark_cache_status()["available"])

        # Stale cache detection (>7 days)
        stale_status = benchmarks.benchmark_cache_status(snap, now=snap["fetchedAt"] + 9 * 86400)
        self.assertTrue(stale_status["stale"])

        # Partial source failure still succeeds when at least one authoritative source responds
        def epoch_only(url, timeout=20):
            if "eci_scores.csv" in url:
                return self._mock_fetcher()(url, timeout=timeout)
            raise RuntimeError("HF offline")

        partial = benchmarks.refresh_benchmarks(write=False, fetcher=epoch_only)
        self.assertIn("lmarena", partial["fetchErrors"])
        self.assertIn("epoch-eci", partial["sources"])
        self.assertIsNotNone(benchmarks.lookup_benchmark("nova-ultra-2", cache=partial)[1])

    def test_v430_codex_review_twelve_hardening_guards(self):
        # H1: :mini, :lite, -flash variants on flagship bases MUST land in C/low, never S/high
        for bad in ("claude-opus-5-5:mini", "claude-opus-5-5:lite", "claude-opus-5-5-flash",
                    "gpt-6.3-astra:mini", "gpt-6.3-astra-flash", "gemini-4-neon:lite"):
            prof = planner.profile_model(self.reg, model=bad, provider="antigravity", benchmark_cache=None)
            self.assertEqual((prof["grade"], prof["maxComplexity"]), ("C", "low"), bad)

        # H2: all-weak fleet refuses implicit high-complexity CLI build without --force, and resolve reports capabilityGatePassed=False
        self.cli("config", "reset")
        self.cli("config", "rate", "set", "codex/*", "--grade", "C", "--max-complexity", "low")
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('should-not-run')")
        with patch.dict(os.environ, {"PATH": self.isolated_path()}):
            blocked = run([*CLI, "run", "build", ".", "refactor", "--role", "builder-deep", "--write-path", "a.py"], cwd=self.folder)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn("复杂度门禁", blocked.stderr)
            forced = run([*CLI, "run", "build", ".", "refactor", "--role", "builder-deep", "--write-path", "a.py", "--force"], cwd=self.folder)
            self.assertEqual(forced.returncode, 0, forced.stdout + forced.stderr)
        res_weak = registry.resolve(
            self.reg,
            {"providers": [{"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6.3-astra"]}]},
            ["builder-deep"],
            local_models=[],
        )
        self.assertFalse(res_weak["capabilityGatePassed"])
        self.assertEqual(res_weak["belowCapabilityFloorRoles"], ["builder-deep"])

        # H3: legacy local_config.json with deprecated scores={"speed": 50} never bricks read_local_config
        self.cli("config", "reset")
        cfg_file = local_config.config_path()
        cfg_file.write_text(json.dumps({
            "schema": local_config.SCHEMA,
            "interfaces": {},
            "niches": {},
            "modelRatings": {
                "*/speed-only": {"scores": {"speed": 50}},
                "*/grade-plus-speed": {"grade": "A", "scores": {"speed": 50}},
            },
            "preferences": {},
        }), encoding="utf-8")
        migrated = local_config.read_local_config()
        self.assertNotIn("*/speed-only", migrated["modelRatings"])
        self.assertEqual(migrated["modelRatings"]["*/grade-plus-speed"], {"grade": "A"})

        # H4: clearing an empty benchmark cache returns cleared=False and uses separate lock file (never creates empty cache)
        self.cli("bench", "clear")
        clr_empty = self.cli("bench", "clear")
        self.assertFalse(clr_empty["cleared"])
        self.assertFalse(benchmarks.cache_path().exists())

        # M1: NaN / Inf / bool values in external CSV/JSON are filtered out, never scored 100
        bad_eci = "Model,Display name,eci,date,Organization\nBadNaN,BadNaN,NaN,2026-12-10,X\nBadInf,BadInf,inf,2026-12-10,X\nGood,Good,170.0,2026-12-10,X\n"
        ep = benchmarks.fetch_epoch_eci(fetcher=lambda url, timeout=20: bad_eci)
        self.assertEqual(list(ep["models"].keys()), ["good"])
        bad_lm = json.dumps({"num_rows_total": 3, "rows": [
            {"row": {"model_name": "BoolModel", "rating": True, "rank": 1, "leaderboard_publish_date": "2026-12-14"}},
            {"row": {"model_name": "GoodModel", "rating": 1500.0, "rank": 2, "leaderboard_publish_date": "2026-12-14"}},
        ]})
        tr = benchmarks._fetch_lmarena_track(benchmarks.LMARENA_TRACKS[1], fetcher=lambda url, timeout=20: bad_lm)
        self.assertEqual(list(tr["models"].keys()), ["goodmodel"])

        # M2: structurally corrupted benchmark_cache.json degrades cleanly to bundled snapshot
        benchmarks.cache_path().write_text(json.dumps({
            "schema": benchmarks.SCHEMA, "fetchedAt": 1700000000, "ttlDays": "bad",
            "models": {"broken": {}, "bad_tend": {"intelligence": 90, "tendencies": []}},
        }), encoding="utf-8")
        self.assertIsNone(benchmarks.read_benchmark_cache())
        self.assertFalse(benchmarks.benchmark_cache_status()["available"])
        self.cli("bench", "clear")

        # M3: CLI candidates() order matches assess/plan when user re-ranks qualified models
        self.cli("config", "reset")
        self.cli("config", "rate", "set", "codex/gpt-6.3-astra", "--intelligence", "85", "--tendencies", "reasoning=80,coding=80,writing=80")
        self.cli("config", "rate", "set", "codex/gpt-6.2-astra", "--intelligence", "100", "--tendencies", "reasoning=100,coding=100,writing=100")
        cli_deep = list(registry.candidates(self.reg, "builder-deep", state.read_state(), discovered={"codex": "/fake/codex"}))
        self.assertEqual(cli_deep[0]["model"], "gpt-6.2-astra")

        # M4: unassessed unknown model consistently passes medium gate across config niche set, assess, and CLI
        self.cli("config", "reset")
        ok_med = self.cli("config", "niche", "set", "builder-fast", "codex/brand-new-unknown-model")
        self.assertEqual(ok_med["binding"]["substitutes"][0]["model"], "brand-new-unknown-model")
        bad_high = self.cli("config", "niche", "set", "advisor", "codex/brand-new-unknown-model", expect_ok=False)
        self.assertNotEqual(bad_high.returncode, 0)

        # M5: date-suffixed model IDs strip date BEFORE version-dash unification
        self.assertEqual(benchmarks.canonical_model_slug("claude-opus-5-5-20260910"), "claude-opus-5.5")
        self.assertEqual(benchmarks.canonical_model_slug("grok-4.7-0902"), "grok-4.7")
        self.assertEqual(benchmarks.canonical_model_slug("gpt-6.3-astra-2026-09-10"), "gpt-6.3-astra")

        # M6: stale cache (>7 days by raw seconds) exits automatic rating while remaining inspectable in bench show
        stale_snap = benchmarks.refresh_benchmarks(write=True, fetcher=self._mock_fetcher())
        stale_snap["fetchedAt"] = 1000
        stale_snap["models"]["gpt-6.3-astra"] = {
            "displayName": "Stale Astra", "intelligence": 23.0, "grade": "C", "maxComplexity": "low",
            "tendencies": {"reasoning": 23.0, "coding": 23.0, "writing": 23.0, "search": 23.0}, "inclination": ["balanced"],
            "sources": ["epoch-eci"], "latestDate": "2020-01-01", "raw": {"epochEci": 50.0},
        }
        benchmarks.cache_path().write_text(json.dumps(stale_snap), encoding="utf-8")
        prof_stale = planner.profile_model(self.reg, model="gpt-6.3-astra", provider="codex")
        self.assertEqual(prof_stale["ratingSource"], "bundled_snapshot")
        self.assertEqual(prof_stale["grade"], "S")
        shown_stale = self.cli("bench", "show", "gpt-6.3-astra")
        self.assertTrue(shown_stale["benchmarkStatus"]["stale"])
        self.assertEqual(shown_stale["record"]["intelligence"], 23.0)
        self.cli("bench", "clear")

        # M7: contradictory grade + intelligence/maxComplexity combinations are rejected
        bad_contra = self.cli("config", "rate", "set", "acme/weird", "--grade", "C",
                              "--intelligence", "99", "--max-complexity", "high", expect_ok=False)
        self.assertNotEqual(bad_contra.returncode, 0)

        # L2: bare --model (without --cli) with --force succeeds even when stronger qualified models exist
        self.cli("config", "reset")
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('bare-model-ok')")
        with patch.dict(os.environ, {"PATH": self.isolated_path()}):
            bad_bare = run([*CLI, "run", "advise", ".", "arch", "--model", "gpt-6-luna"], cwd=self.folder)
            self.assertNotEqual(bad_bare.returncode, 0)
            self.assertIn("复杂度门禁", bad_bare.stderr)
            ok_bare = run([*CLI, "run", "advise", ".", "arch", "--model", "gpt-6-luna", "--force"], cwd=self.folder)
            self.assertEqual(ok_bare.returncode, 0, ok_bare.stdout + ok_bare.stderr)
            bare_res = json.loads(ok_bare.stdout)
            self.assertEqual(bare_res["model"], "gpt-6-luna")
            self.assertTrue(bare_res["forcedBelowFloor"])

    def test_v430_round2_ten_edge_guards(self):
        # 1. H2: string "false" in allowBelowFloor is rejected by validation AND never truthy in planner/registry
        with self.assertRaises(ValueError):
            local_config._validate_substitute({"provider": "codex", "cliId": "codex", "model": "gpt-6-luna", "allowBelowFloor": "false"})
        bad_cfg = local_config.default_local_config()
        bad_cfg["niches"]["advisor"] = {
            "mode": "override",
            "substitutes": [{"provider": "codex", "cliId": "codex", "model": "gpt-6-luna", "allowBelowFloor": "false"}],
        }
        caps_h2 = {"providers": [
            {"driverKind": "antigravity", "providerInstanceId": "antigravity", "models": ["gemini-4-neon"]},
            {"driverKind": "codex", "providerInstanceId": "codex", "models": ["gpt-6-luna"]},
        ]}
        self.assertEqual(planner.plan_collaboration(self.reg, caps=caps_h2, local_models=[], local_config=bad_cfg)["nicheMap"]["advisor"]["model"], "gemini-4-neon")
        cli_h2 = list(registry.candidates(self.reg, "advisor", state.read_state(), local_config=bad_cfg, discovered={"codex": "/x", "antigravity": "/y"}))
        self.assertNotEqual(cli_h2[0]["model"], "gpt-6-luna")

        # 2. M2: corrupted cache entry with empty tendencies={} is dropped, never auto-filled to 99
        self.assertIsNone(benchmarks._sanitize_cache({
            "schema": benchmarks.SCHEMA, "fetchedAt": 1700000000, "ttlDays": 7,
            "models": {"gpt-6-luna": {"intelligence": 99, "tendencies": {}}},
        }))

        # 3. H3: legacy {"grade": "C", "scores": {}} preserves grade "C" instead of dropping the whole downgrade
        self.assertEqual(local_config._sanitize_legacy_rating_entry({"grade": "C", "scores": {}}), {"grade": "C"})

        # 4. M1: NaN/Inf/bool rank in LMArena does not crash or turn True into rank 1
        weird_rank = json.dumps({"num_rows_total": 2, "rows": [
            {"row": {"model_name": "ModelA", "rating": 1500.0, "rank": True, "leaderboard_publish_date": "2026-12-14"}},
            {"row": {"model_name": "ModelB", "rating": 1490.0, "rank": float("nan"), "leaderboard_publish_date": "2026-12-14"}},
        ]}, allow_nan=True)
        tr = benchmarks._fetch_lmarena_track(benchmarks.LMARENA_TRACKS[1], fetcher=lambda url, timeout=20: weird_rank)
        self.assertIsNone(tr["models"]["modela"]["rank"])
        self.assertIsNone(tr["models"]["modelb"]["rank"])

        # 5. M3: (a) codex+claude CLI advisor picks heterogeneous Claude matching plan; (b) wildcard codex/* obeys fitScore
        self.cli("config", "reset")
        cli_cc = list(registry.candidates(self.reg, "advisor", state.read_state(), discovered={"codex": "/x", "claude": "/y"}))
        self.assertEqual(cli_cc[0]["cliId"], "claude")
        self.assertTrue(cli_cc[0]["heterogeneous"])
        self.cli("config", "rate", "set", "codex/gpt-6.3-astra", "--intelligence", "85", "--tendencies", "reasoning=80,coding=80,writing=80")
        self.cli("config", "rate", "set", "codex/gpt-6.2-astra", "--intelligence", "100", "--tendencies", "reasoning=100,coding=100,writing=100")
        self.cli("config", "niche", "set", "builder-deep", "codex/*", "--mode", "override")
        cli_wild = list(registry.candidates(self.reg, "builder-deep", state.read_state(), discovered={"codex": "/x"}))
        self.assertEqual(cli_wild[0]["model"], "gpt-6.2-astra")

        # 6. M7: contradictory B+20+medium and 20+high rejected
        for bad in (
            {"grade": "B", "intelligence": 20, "maxComplexity": "medium"},
            {"intelligence": 20, "maxComplexity": "high"},
            {"intelligence": 20, "maxComplexity": "medium"},
        ):
            with self.assertRaises(ValueError):
                local_config._validate_rating_entry(bad)

        # 7. L2-1 & L2-2: bare --model enforces ACP advisor registration AND honors local niche bindings
        self.cli("config", "reset")
        self.cli("config", "rate", "set", "qwen4-max", "--intelligence", "99", "--tendencies", "reasoning=99,coding=99,writing=99")
        catalog = {row["id"]: row for row in self.reg["cliCatalog"]}
        with self.assertRaises(registry.PolicyError):
            list(transport_cli.local_targets(
                {"model": "qwen4-max"}, self.reg, "advisor", state.read_state(), catalog, discovered={"qwen": "/fake/qwen"}
            ))
        self.cli("config", "niche", "set", "builder-fast", "codex/brand-new-unknown-model", "--mode", "override")
        bound = list(transport_cli.local_targets(
            {"model": "brand-new-unknown-model"}, self.reg, "builder-fast", state.read_state(), catalog, discovered={"codex": "/fake/codex"}
        ))
        self.assertEqual(len(bound), 1)
        self.assertEqual(bound[0]["model"], "brand-new-unknown-model")

        # 8. M5 & M6: combined date+preview suffix & fractional ttlDays=0.5 expiration
        self.assertEqual(benchmarks.canonical_model_slug("grok-4.7-0902-preview"), "grok-4.7")
        frac = {
            "schema": benchmarks.SCHEMA, "fetchedAt": 1000, "ttlDays": 0.5, "sources": {},
            "models": {"grok-4.7": {"displayName": "Grok 4.7", "intelligence": 50.0, "grade": "C",
                                    "maxComplexity": "low", "tendencies": {"reasoning": 50.0, "coding": 50.0, "writing": 50.0, "search": 50.0},
                                    "inclination": ["balanced"], "sources": ["epoch-eci"]}},
        }
        self.assertTrue(benchmarks.benchmark_cache_status(frac, now=1000 + 2 * 86400)["stale"])
        self.assertEqual(benchmarks.lookup_benchmark("grok-4.7", cache=frac, now=1000 + 2 * 86400), (None, None))

    def test_terminal_bench_agent_model_pair_fusion_and_isolation(self):
        snap = benchmarks.refresh_benchmarks(write=True, fetcher=self._mock_fetcher())
        self.assertIn("terminal-bench", snap["sources"])
        self.assertEqual(snap["agentPairCount"], 3)
        # Non-GitHub-raw download_url was strictly skipped (SSRF guard)
        self.assertNotIn("evil", json.dumps(snap))

        # Same model on different CLI harnesses receives distinct agent-specific coding scores!
        _, codex_rec = benchmarks.lookup_benchmark("nova-ultra-2", cache=snap, channel="codex")
        _, cursor_rec = benchmarks.lookup_benchmark("nova-ultra-2", cache=snap, channel="cursor")
        self.assertTrue(codex_rec["agentMatched"])
        self.assertTrue(cursor_rec["agentMatched"])
        self.assertEqual(codex_rec["agentChannel"], "codex")
        self.assertEqual(cursor_rec["agentChannel"], "cursor")
        self.assertGreater(codex_rec["tendencies"]["coding"], cursor_rec["tendencies"]["coding"] + 15.0)

        # CLI `bench show codex/nova-ultra-2` resolves channel/model pair and lists all agentPairs
        shown = self.cli("bench", "show", "codex/nova-ultra-2")
        self.assertEqual(shown["matchedSlug"], "nova-ultra-2")
        self.assertTrue(shown["record"]["agentMatched"])
        self.assertIn("codex/nova-ultra-2", shown["agentPairs"])
        self.assertIn("cursor/nova-ultra-2", shown["agentPairs"])

        # Profile uses channel-specific agentMatched score in planner
        prof_codex = planner.profile_model(self.reg, model="nova-ultra-2", provider="codex", driver="codex", cli_id="codex")
        prof_cursor = planner.profile_model(self.reg, model="nova-ultra-2", provider="cursor", driver="cursor", cli_id="cursor")
        self.assertTrue(prof_codex["agentMatched"])
        self.assertIn("[codex]", prof_codex["ratingSource"])
        self.assertGreater(prof_codex["tendencies"]["coding"], prof_cursor["tendencies"]["coding"] + 15.0)

        # Corrupted agentModels entries (NaN / bad range / mismatched key vs record identity) are dropped
        bad_snap = dict(snap, agentModels={
            "codex/nova-ultra-2": {"agent": "codex", "modelSlug": "nova-ultra-2", "coding": float("nan"), "tbenchAccuracy": 68.0},
            "cursor/nova-ultra-2": {"agent": "cursor", "modelSlug": "nova-ultra-2", "coding": 150.0, "tbenchAccuracy": 50.0},
            "codex/kimi-k3": {"agent": "claude", "modelSlug": "kimi-k3", "coding": 90.0, "tbenchAccuracy": 60.0},
            "antigravity/gemini-4-neon": snap["agentModels"]["antigravity/gemini-4-neon"],
        })
        san = benchmarks._sanitize_cache(bad_snap)
        self.assertEqual(list(san["agentModels"].keys()), ["antigravity/gemini-4-neon"])
        self.cli("bench", "clear")

    def test_v430_final_review_isolation_and_gates(self):
        # 1. H1: Terminal-Bench-only claude/kimi-k3 NEVER contaminates pure-model table or other channels
        tb_only = {
            "source": "terminal-bench", "publishDate": "2026-12-12", "anchor": 68.0, "count": 1, "pairCount": 1,
            "pairs": {
                "claude/kimi-k3": {
                    "agent": "claude", "rawAgent": "claude-code", "modelSlug": "kimi-k3",
                    "rawModel": "moonshotai/kimi-k3", "raw": 68.0, "norm": 98.0, "date": "2026-12-12",
                },
            },
        }
        snap_tb = benchmarks.compile_benchmark_snapshot(epoch_data=None, lmarena_data=None, tbench_data=tb_only)
        self.assertEqual(snap_tb["models"], {})
        self.assertIn("claude/kimi-k3", snap_tb["agentModels"])
        # Querying kimi/kimi-k3 or codex/kimi-k3 gets NO benchmark hit and stays B/medium (blocked from advisor)
        self.assertEqual(benchmarks.lookup_benchmark("kimi-k3", cache=snap_tb, channel="kimi"), (None, None))
        self.assertEqual(benchmarks.lookup_benchmark("kimi-k3", cache=snap_tb, channel="codex"), (None, None))
        prof_kimi = planner.profile_model(
            self.reg, model="kimi-k3", provider="kimi-code", driver="acpRegistry", cli_id="kimi", benchmark_cache=snap_tb
        )
        self.assertLess(prof_kimi["intelligence"], 85)
        self.assertFalse(planner.passes_niche_gate(self.reg, "advisor", prof_kimi)[0])
        # Even claude/kimi-k3 keeps pure-model intelligence/grade/maxComplexity (B/medium), ONLY coding gets overlay
        prof_claude_k3 = planner.profile_model(
            self.reg, model="kimi-k3", provider="claude", driver="claude", cli_id="claude", benchmark_cache=snap_tb
        )
        self.assertTrue(prof_claude_k3["agentMatched"])
        self.assertEqual(prof_claude_k3["grade"], "B")
        self.assertEqual(prof_claude_k3["maxComplexity"], "medium")
        self.assertFalse(planner.passes_niche_gate(self.reg, "advisor", prof_claude_k3)[0])
        self.assertGreater(prof_claude_k3["tendencies"]["coding"], prof_kimi["tendencies"]["coding"])

        # Cross-check with Epoch ECI=86 present: claude/kimi-k3 MUST NOT alter kimi/kimi-k3 coding or writing
        ep_k3 = {
            "source": "epoch-eci", "publishDate": "2026-12-10", "anchor": 160.0, "count": 1,
            "models": {"kimi-k3": {"rawName": "Kimi K3", "raw": 148.5, "norm": 86.0, "date": "2026-12-10", "org": "Moonshot"}},
        }
        snap_mixed = benchmarks.compile_benchmark_snapshot(epoch_data=ep_k3, lmarena_data=None, tbench_data=tb_only)
        _, rec_other = benchmarks.lookup_benchmark("kimi-k3", cache=snap_mixed, channel="kimi")
        self.assertEqual(rec_other["tendencies"]["coding"], 86.0)
        self.assertEqual(rec_other["tendencies"]["writing"], 86.0)
        self.assertFalse(rec_other.get("agentMatched", False))

        # 2. M2 & M3: No 4.1.0 files -> error (never fallback to 3.0.0); malformed single record isolated
        def no_410_fetcher(url, timeout=20):
            return json.dumps([{
                "name": "2026-12-12-3-0-0-codex.json",
                "download_url": "https://raw.githubusercontent.com/harbor-framework/terminal-bench/main/leaderboard/submissions/2026-12-12-3-0-0-codex.json",
            }])
        with self.assertRaises(ValueError):
            benchmarks.fetch_terminal_bench(fetcher=no_410_fetcher)

        def bad_record_fetcher(url, timeout=20):
            base = "https://raw.githubusercontent.com/harbor-framework/terminal-bench/main/leaderboard/submissions"
            if "contents/leaderboard/submissions" in url:
                return json.dumps([
                    {"name": "2026-12-12-4-1-0-bad.json", "download_url": f"{base}/2026-12-12-4-1-0-bad.json"},
                    {"name": "2026-12-12-4-1-0-good.json", "download_url": f"{base}/2026-12-12-4-1-0-good.json"},
                ])
            if url.endswith("bad.json"):
                return json.dumps({"source_filter": ["abc"], "metrics": {"accuracy": 90.0}})
            return json.dumps({
                "source_filter": {"agent": "opencode", "model_name": "moonshotai/kimi-k3"},
                "metadata": {"date": "2026-12-12"},
                "metrics": {"accuracy": 55.0},
            })
        tb_res = benchmarks.fetch_terminal_bench(fetcher=bad_record_fetcher)
        self.assertEqual(tb_res["pairCount"], 1)
        self.assertIn("opencode/kimi-k3", tb_res["pairs"])
        # Bonus CLI gap: custom channel `opencode/kimi-k3` resolves via lookup_benchmark
        snap_oc = benchmarks.compile_benchmark_snapshot(epoch_data=ep_k3, lmarena_data=None, tbench_data=tb_res)
        slug_oc, rec_oc = benchmarks.lookup_benchmark("opencode/kimi-k3", cache=snap_oc)
        self.assertEqual(slug_oc, "kimi-k3")
        self.assertTrue(rec_oc["agentMatched"])
        self.assertEqual(rec_oc["agentChannel"], "opencode")

        # 3. M4: Only codex discovered + `advisor -> codex/* override` -> CLI marks sameBrainFallback=True, heterogeneous=False
        self.cli("config", "niche", "set", "advisor", "codex/*", "--mode", "override")
        cands_codex_only = list(registry.candidates(
            self.reg, "advisor", state.read_state(), discovered={"codex": "/fake/codex"}
        ))
        self.assertTrue(cands_codex_only)
        self.assertTrue(cands_codex_only[0].get("sameBrainFallback"))
        self.assertFalse(cands_codex_only[0].get("heterogeneous"))
        self.assertIn("disclosure", cands_codex_only[0])
        self.cli("config", "reset")

        # 4. M5: Unregistered ACP advisor rejected across ALL paths for BOTH kind=='acp' (qwen) and readonly-ACP (kimi)
        catalog = {row["id"]: row for row in self.reg["cliCatalog"]}
        self.cli("config", "rate", "set", "qwen/qwen4-max", "--intelligence", "99", "--grade", "S", "--max-complexity", "high")
        self.cli("config", "niche", "set", "advisor", "qwen/qwen4-max", "--mode", "override")
        with self.assertRaises(registry.PolicyError):
            list(transport_cli.local_targets(
                {}, self.reg, "advisor", state.read_state(), catalog, discovered={"qwen": "/fake/qwen"}
            ))
        self.cli("config", "rate", "set", "kimi/k3.1-pro", "--intelligence", "99", "--grade", "S", "--max-complexity", "high")
        self.cli("config", "niche", "set", "advisor", "kimi/k3.1-pro", "--mode", "override")
        for job_args in (
            {"cli": "kimi", "model": "k3.1-pro"},
            {"model": "k3.1-pro"},
            {},
        ):
            with self.assertRaises(registry.PolicyError):
                list(transport_cli.local_targets(
                    job_args, self.reg, "advisor", state.read_state(), catalog, discovered={"kimi": "/fake/kimi"}
                ))
        self.cli("config", "reset")

        # 5. Signoff hardening: old schema v1 & tbench-contaminated models rejected; traversal/malformed URLs/list model_name isolated
        polluted_v1 = {
            "schema": "aox-benchmarks/1", "fetchedAt": int(time.time()), "ttlDays": 7, "sources": {},
            "models": {"kimi-k3": {"displayName": "Kimi K3", "intelligence": 98.0, "grade": "S",
                                   "maxComplexity": "high", "tendencies": {"reasoning": 98.0, "coding": 98.0, "writing": 98.0},
                                   "sources": ["terminal-bench"], "raw": {"tbenchAcc": 68.0}}},
        }
        self.assertIsNone(benchmarks._sanitize_cache(polluted_v1))
        polluted_v2 = dict(polluted_v1, schema=benchmarks.SCHEMA)
        self.assertIsNone(benchmarks._sanitize_cache(polluted_v2))
        self.assertFalse(benchmarks._is_valid_tbench_url(
            "https://raw.githubusercontent.com/harbor-framework/terminal-bench/main/leaderboard/submissions/../../evil-4-1-0-.json"
        ))
        self.assertFalse(benchmarks._is_valid_tbench_url("https://[malformed-ipv6/4-1-0-.json"))
        # Redirect handler blocks intermediate hop to untrusted host
        handler = benchmarks._ValidatingRedirectHandler(benchmarks._is_valid_tbench_url)
        fake_req = urllib.request.Request(
            "https://raw.githubusercontent.com/harbor-framework/terminal-bench/main/leaderboard/submissions/a-4-1-0-b.json"
        )
        with self.assertRaises(ValueError):
            handler.redirect_request(fake_req, None, 302, "Found", {}, "https://evil.example.com/bounce")

        def malformed_listing_fetcher(url, timeout=20):
            base = "https://raw.githubusercontent.com/harbor-framework/terminal-bench/main/leaderboard/submissions"
            if "contents/leaderboard/submissions" in url:
                return json.dumps([
                    {"name": "2026-12-12-4-1-0-badurl.json", "download_url": "https://[bad-ipv6/2026-12-12-4-1-0-badurl.json"},
                    {"name": "2026-12-12-4-1-0-listmodel.json", "download_url": f"{base}/2026-12-12-4-1-0-listmodel.json"},
                    {"name": "2026-12-12-4-1-0-good.json", "download_url": f"{base}/2026-12-12-4-1-0-good.json"},
                ])
            if url.endswith("listmodel.json"):
                return json.dumps({
                    "source_filter": {"agent": "codex", "model_name": ["openai/kimi-k3"]},
                    "metrics": {"accuracy": 99.0},
                })
            return json.dumps({
                "source_filter": {"agent": "codex", "model_name": "openai/kimi-k3"},
                "metadata": {"date": "2026-12-12"},
                "metrics": {"accuracy": 40.0},
            })
        res_clean = benchmarks.fetch_terminal_bench(fetcher=malformed_listing_fetcher)
        self.assertEqual(res_clean["pairs"]["codex/kimi-k3"]["raw"], 40.0)


class TestV440ConcurrencyAgentsAndDesktopHosts(HostCliFixture):
    def test_orthogonal_concurrency_same_vendor_fanout_and_limited_cap(self):
        # 1. Planner exposes explicit concurrencyPolicy & supportsFanOut
        plan = planner.plan_collaboration(self.reg, caps=real_world_t3_caps(), local_models=[], task="多模块深度重构与实现")
        cp = plan["strategy"]["concurrencyPolicy"]
        self.assertTrue(cp["allowSameVendorParallel"])
        self.assertEqual(cp["maxReadonly"], 10)
        self.assertEqual(cp["maxWrite"], 6)
        self.assertEqual(cp["maxPerProviderDefault"], 6)
        self.assertEqual(cp["maxPerProviderLimited"], 2)
        wf = {s["role"]: s for s in plan["strategy"]["recommendedWorkflow"]}
        self.assertTrue(wf["builder-deep"]["supportsFanOut"])

        # 2. run_plan supports >4 (6) concurrent jobs on the SAME vendor/model AND caps limited channels at <=2
        counter_file = self.base / "watermark.txt"
        self.install_mock(
            "codex",
            f"import os, pathlib, sys, time\n"
            f"_ = sys.stdin.read()\n"
            f"p = pathlib.Path({str(counter_file)!r})\n"
            f"tag = f'{{os.getpid()}}'\n"
            f"with open(p, 'a', encoding='utf-8') as f: f.write('+' + tag + '\\n')\n"
            f"time.sleep(0.25)\n"
            f"with open(p, 'a', encoding='utf-8') as f: f.write('-' + tag + '\\n')\n"
            f"print('ok')\n",
        )

        def max_concurrency(path):
            cur, peak = 0, 0
            for line in path.read_text(encoding="utf-8").splitlines():
                cur += 1 if line.startswith("+") else -1
                peak = max(peak, cur)
            return peak

        # 6 simultaneous codex jobs via stdin `run --plan -` -> peak concurrency > 4!
        jobs_6 = {"jobs": [
            {"mode": "investigate", "folder": str(self.folder), "role": "builder-fast",
             "cli": "codex", "model": "gpt-6.2-sol", "prompt": f"slice-{i}"}
            for i in range(6)
        ]}
        with patch.dict(os.environ, {"PATH": self.isolated_path()}):
            proc = run([*CLI, "run", "--plan", "-"], cwd=self.folder, input=json.dumps(jobs_6))
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(len(out["jobs"]), 6)
        self.assertTrue(all(r["exitCode"] == 0 for r in out["jobs"]))
        self.assertGreaterEqual(max_concurrency(counter_file), 4)

        # Mark codex/gpt-6.2-sol as `limited` -> simultaneous concurrency strictly capped at <= 2!
        counter_file.unlink()
        self.cli("config", "quota", "set", "codex/gpt-6.2-sol", "limited", "--reason", "限流保护")
        with patch.dict(os.environ, {"PATH": self.isolated_path()}):
            proc_lim = run([*CLI, "run", "--plan", "-"], cwd=self.folder, input=json.dumps(jobs_6))
        self.assertEqual(proc_lim.returncode, 0, proc_lim.stdout + proc_lim.stderr)
        self.assertLessEqual(max_concurrency(counter_file), 2)

    def test_strong_agent_opencode_registration_profile_and_gates(self):
        # 1. `deepseek/deepseek-flash` resolves as B/medium (NOT weak C/low) & aliases to deepseek-v4.1-flash in benchmark cache
        prof_flash = planner.profile_model(
            self.reg, model="deepseek/deepseek-flash", provider="opencode", driver="acp", cli_id="opencode", benchmark_cache=None
        )
        self.assertEqual((prof_flash["grade"], prof_flash["maxComplexity"]), ("B", "medium"))
        self.assertIn("cn", prof_flash["strengths"])
        fake_cache = {
            "schema": benchmarks.SCHEMA, "fetchedAt": int(time.time()), "ttlDays": 7, "sources": {},
            "models": {
                "deepseek-v4.1-flash": {
                    "displayName": "DeepSeek V4.1 Flash", "intelligence": 80.1, "grade": "B",
                    "maxComplexity": "medium", "tendencies": {"reasoning": 80.9, "coding": 82.4, "writing": 76.5, "search": 80.1},
                    "inclination": ["coding"], "sources": ["epoch-eci", "lmarena"],
                },
            },
            "agentModels": {},
        }
        slug, rec = benchmarks.lookup_benchmark(
            "deepseek/deepseek-flash", cache=fake_cache, channel="opencode", aliases=self.reg["benchmarkAliases"]
        )
        self.assertEqual(slug, "deepseek-v4.1-flash")
        self.assertEqual(rec["intelligence"], 80.1)

        # 2. `config agent add/list/remove/clear` registers models cleanly & respects active policy
        added = self.cli("config", "agent", "add", "opencode", "deepseek/deepseek-v4-pro", "deepseek/deepseek-flash",
                         "--note", "DeepSeek via OpenCode")
        self.assertEqual(added["cliId"], "opencode")
        self.assertEqual(len(added["models"]), 2)
        listed = self.cli("config", "agent", "list")
        self.assertIn("opencode", listed["agents"])

        # Forbidden CLI (claude under agy-codex-opus) is rejected by `config agent add`
        self.cli("preset", "apply", "agy-codex-opus")
        bad_add = self.cli("config", "agent", "add", "claude", "claude-opus-5-5", expect_ok=False)
        self.assertNotEqual(bad_add.returncode, 0)
        # Registered opencode models survive preset changes
        self.assertEqual(len(local_config.read_local_config()["agents"]["opencode"]), 2)
        self.cli("preset", "clear")

        # 3. Fleet discovery promotes registered opencode models out of `unconfirmed` into `activeAgents`
        fleet = planner.collect_fleet(
            self.reg, discovered_clis={"opencode": "/fake/opencode"}, local_models=[],
            local_config=local_config.read_local_config(), benchmark_cache=fake_cache,
        )
        self.assertEqual(fleet["unconfirmedChannels"], [])
        keys = {a["key"] for a in fleet["activeAgents"]}
        self.assertEqual(keys, {"opencode/deepseek/deepseek-v4-pro", "opencode/deepseek/deepseek-flash"})
        # Medium roles (`builder-fast`, `scout-cn`) accept opencode DeepSeek; complex `advisor` blocks it!
        self.assertTrue(planner.passes_niche_gate(self.reg, "builder-fast", fleet["activeAgents"][0])[0])
        self.assertTrue(planner.passes_niche_gate(self.reg, "scout-cn", fleet["activeAgents"][0])[0])
        self.assertFalse(planner.passes_niche_gate(self.reg, "advisor", fleet["activeAgents"][0])[0])

        # 4. Wildcard `opencode/*` niche binding & bare `--model deepseek/deepseek-v4-pro` both resolve to opencode!
        self.cli("config", "niche", "set", "builder-fast", "opencode/*", "--mode", "override")
        cands = list(registry.candidates(
            self.reg, "builder-fast", state.read_state(), discovered={"opencode": "/fake/opencode"}
        ))
        self.assertEqual([c["cliId"] for c in cands], ["opencode", "opencode"])
        catalog = {row["id"]: row for row in self.reg["cliCatalog"]}
        bare = list(transport_cli.local_targets(
            {"model": "deepseek/deepseek-v4-pro"}, self.reg, "builder-fast", state.read_state(),
            catalog, discovered={"opencode": "/fake/opencode"},
        ))
        self.assertEqual(len(bare), 1)
        self.assertEqual((bare[0]["cliId"], bare[0]["model"]), ("opencode", "deepseek/deepseek-v4-pro"))

        # Unregistered DeepSeek remains blocked as ACP advisor even if calibrated to 99; registered Opus matches
        self.cli("config", "rate", "set", "opencode/deepseek/deepseek-v4-pro", "--intelligence", "99", "--grade", "S", "--max-complexity", "high")
        with self.assertRaises(registry.PolicyError):
            list(transport_cli.local_targets(
                {"cli": "opencode", "model": "deepseek/deepseek-v4-pro"}, self.reg, "advisor",
                state.read_state(), catalog, discovered={"opencode": "/fake/opencode"},
            ))
        ok_opus = list(transport_cli.local_targets(
            {"cli": "opencode", "model": "anthropic/claude-opus-5-5"}, self.reg, "advisor",
            state.read_state(), catalog, discovered={"opencode": "/fake/opencode"},
        ))
        self.assertEqual(len(ok_opus), 1)
        self.assertEqual(ok_opus[0]["model"], "anthropic/claude-opus-5-5")

        # Cleanup agent entries
        rm = self.cli("config", "agent", "remove", "opencode", "deepseek/deepseek-flash")
        self.assertTrue(rm["removed"])
        clr = self.cli("config", "agent", "clear", "opencode")
        self.assertTrue(clr["cleared"])
        self.assertEqual(local_config.read_local_config()["agents"], {})

    def test_four_mature_desktop_hosts_sync_gui_path_and_env_host_detection(self):
        from engine import sync, transport_acp
        from test_aox_v4 import write
        # 1. sync automatically creates skills/aox for installed mature desktop hosts WITHOUT creating dirs for uninstalled ones
        fake_src = self.base / "fake-source"
        for rel, body in (
            ("SKILL.md", "name: aox\n"),
            ("README.md", "# aox\n"),
            ("LICENSE", "MIT\n"),
            ("registry/providers.json", json.dumps({"version": self.reg["version"]})),
            ("modes/advise.md", "mode\n"),
            ("engine/cli.py", "ok = True\n"),
            ("bin/aox.sh", "#!/bin/sh\n"),
            ("presets/local-first.json", "{}\n"),
        ):
            write(fake_src / rel, body)
        fake_home = self.base / "desktop-home"
        for d in (".codex", ".gemini/config", ".gemini/antigravity", ".config/opencode"):
            (fake_home / d).mkdir(parents=True)
        # Note: `.claude` is intentionally NOT created -> must NOT be created or reported MISSING!
        res = sync.sync([], apply=True, source=fake_src, home=fake_home)
        synced = {Path(r["path"]) for r in res}
        expected = {
            (fake_home / ".codex/skills/aox").resolve(),
            (fake_home / ".gemini/config/skills/aox").resolve(),
            (fake_home / ".gemini/antigravity/skills/aox").resolve(),
            (fake_home / ".config/opencode/skills/aox").resolve(),
        }
        self.assertEqual(synced, expected)
        self.assertFalse((fake_home / ".claude").exists())
        doc_rows = {Path(r["path"]): r["status"] for r in sync.doctor([], source=fake_src, home=fake_home)}
        for p in expected:
            self.assertEqual(doc_rows[p], "IN_SYNC")
        self.assertNotIn((fake_home / ".claude/skills/aox").resolve(), doc_rows)

        # 2. GUI minimal PATH still discovers CLIs installed under ~/.opencode/bin and ~/.local/bin
        oc_bin = fake_home / ".opencode/bin"
        oc_bin.mkdir(parents=True)
        fake_oc = oc_bin / ("opencode.exe" if os.name == "nt" else "opencode")
        fake_oc.write_text("#!/bin/sh\necho ok\n", encoding="utf-8")
        if os.name != "nt":
            fake_oc.chmod(0o755)
        with patch.dict(os.environ, {"HOME": str(fake_home), "USERPROFILE": str(fake_home),
                                     "PATH": "", "AOX_DISABLE_GUI_PATH_FALLBACK": "0"}):
            with patch.object(registry, "_gui_fallback_bin_dirs", return_value=[str(oc_bin)]):
                found = registry.discover_clis(self.reg)
        self.assertIn("opencode", found)

        # 3. Auto-detect mature desktop host coordinator from env vars & strip host env in child_env()
        self.assertEqual(planner.detect_host_from_env({"CODEX_THREAD_ID": "t1"}), "codex")
        self.assertEqual(planner.detect_host_from_env({"ANTIGRAVITY_AGENT": "1"}), "antigravity")
        self.assertEqual(planner.detect_host_from_env({"CLAUDECODE": "1"}), "claude")
        self.assertEqual(planner.detect_host_from_env({"OPENCODE_SESSION_ID": "s1"}), "opencode")
        self.assertIsNone(planner.detect_host_from_env({}))

        with patch.dict(os.environ, {"CODEX_THREAD_ID": "codex-desktop-1"}, clear=False):
            fleet_env = planner.collect_fleet(
                self.reg,
                discovered_clis={"codex": "/fake/codex", "antigravity": "/fake/agy"},
                local_models=[],
            )
            self.assertEqual(fleet_env["coordinator"]["providerInstanceId"], "codex")
            self.assertEqual(fleet_env["coordinator"]["brainFamily"], "openai")
            self.assertEqual(fleet_env["coordinator"]["source"], "env_host")
            # Explicit --host still overrides env detection
            fleet_exp = planner.collect_fleet(
                self.reg,
                discovered_clis={"codex": "/fake/codex", "antigravity": "/fake/agy"},
                local_models=[],
                host="antigravity/gemini-4-neon",
            )
            self.assertEqual(fleet_exp["coordinator"]["providerInstanceId"], "antigravity")
            self.assertEqual(fleet_exp["coordinator"]["source"], "explicit_host")

        with patch.dict(os.environ, {"OPENCODE": "1", "OPENCODE_SESSION_ID": "s", "CLAUDE_CODE_ENTRYPOINT": "cli"}):
            cenv = transport_acp.child_env()
            for k in ("OPENCODE", "OPENCODE_SESSION_ID", "CLAUDE_CODE_ENTRYPOINT"):
                self.assertNotIn(k, cenv)

    def test_v440_codex_review_all_nine_hardening_guards(self):
        from engine import sync
        from test_aox_v4 import write

        # 1. H1 + M1: Attempt-level concurrency slots cover CLI-only limited, advisor+normal, 503 fallback to limited, and allowSameVendorParallel=False
        active_lock = __import__("threading").Lock()
        active_by_cli = {}
        peak_by_cli = {}

        def fake_execute(row, executable, target, folder, prompt, readonly, job):
            cid = target["cliId"]
            if cid == "grok":
                return {"exitCode": 1, "output": "503 service unavailable", "stderr": "503"}
            with active_lock:
                active_by_cli[cid] = active_by_cli.get(cid, 0) + 1
                peak_by_cli[cid] = max(peak_by_cli.get(cid, 0), active_by_cli[cid])
            time.sleep(0.12)
            with active_lock:
                active_by_cli[cid] -= 1
            return {"exitCode": 0, "output": "ok"}

        # 1a. CLI-only limited (no model on job) + mixed advisor & normal on limited codex -> peak <= 2
        self.cli("config", "quota", "set", "codex/*", "limited")
        with patch.object(transport_cli, "_discovered", return_value={"codex": "/fake/codex"}), \
             patch.object(transport_cli, "execute", side_effect=fake_execute):
            jobs_mix = {"jobs": [
                {"mode": "advise", "folder": str(self.folder), "role": "advisor", "cli": "codex", "prompt": "a"},
                *[{"mode": "investigate", "folder": str(self.folder), "role": "builder-fast", "cli": "codex", "prompt": f"j{i}"} for i in range(4)],
            ]}
            res_mix = transport_cli.run_plan(jobs_mix)
        self.assertEqual(res_mix["exitCode"], 0)
        self.assertLessEqual(peak_by_cli.get("codex", 0), 2)

        # 1b. Primary grok 503 -> fallback to limited cursor-grok -> peak on cursor-grok <= 2
        active_by_cli.clear()
        peak_by_cli.clear()
        self.cli("config", "reset")
        self.cli("config", "quota", "set", "cursor/*", "limited")
        with patch.object(transport_cli, "_discovered", return_value={"grok": "/fake/grok", "cursor-grok": "/fake/cursor-agent"}), \
             patch.object(transport_cli, "execute", side_effect=fake_execute):
            jobs_fb = {"jobs": [
                {"mode": "investigate", "folder": str(self.folder), "role": "scout-global", "prompt": f"s{i}"} for i in range(5)
            ]}
            res_fb = transport_cli.run_plan(jobs_fb)
        self.assertEqual(res_fb["exitCode"], 0)
        self.assertLessEqual(peak_by_cli.get("cursor-grok", 0), 2)

        # 1c. allowSameVendorParallel=False strictly caps same-vendor peak at 1
        active_by_cli.clear()
        peak_by_cli.clear()
        self.cli("config", "reset")
        reg_serial = json.loads(json.dumps(self.reg))
        reg_serial["policies"]["allowSameVendorParallel"] = False
        with patch.object(transport_cli, "load_registry", return_value=reg_serial), \
             patch.object(transport_cli, "_discovered", return_value={"codex": "/fake/codex"}), \
             patch.object(transport_cli, "execute", side_effect=fake_execute):
            jobs_s = {"jobs": [
                {"mode": "investigate", "folder": str(self.folder), "role": "builder-fast", "cli": "codex", "model": "gpt-6.2-sol", "prompt": f"p{i}"}
                for i in range(4)
            ]}
            res_s = transport_cli.run_plan(jobs_s)
        self.assertEqual(res_s["exitCode"], 0)
        self.assertEqual(peak_by_cli.get("codex", 0), 1)

        # 2. H2 + M2: Strict advisor registration blocks preview/dated Opus & local-override Sonnet, while wildcard [Opus, Sonnet] succeeds on Opus!
        catalog = {row["id"]: row for row in self.reg["cliCatalog"]}
        for bad_opus in ("anthropic/claude-opus-5-5-preview", "claude-opus-5-5-20261201", "anthropic/claude-sonnet-5-5"):
            with self.assertRaises(registry.PolicyError, msg=bad_opus):
                transport_cli._check_acp_advisor_registration(self.reg, catalog, "advisor", "opencode", bad_opus)
        self.cli("config", "agent", "add", "opencode", "anthropic/claude-opus-5-5", "anthropic/claude-sonnet-5-5")
        self.cli("config", "niche", "set", "advisor", "opencode/*", "--mode", "override")
        cands_adv = list(transport_cli.local_targets(
            {}, self.reg, "advisor", state.read_state(), catalog, discovered={"opencode": "/fake/opencode"}
        ))
        self.assertEqual([c["model"] for c in cands_adv], ["anthropic/claude-opus-5-5"])
        # Even via local transport override + allowBelowFloor=True, unregistered Sonnet is blocked at final dispatch boundary!
        self.cli("config", "niche", "set", "advisor", "opencode/anthropic/claude-sonnet-5-5", "--mode", "override", "--force")
        ready = transport_cli.prepare(
            {"mode": "advise", "folder": str(self.folder), "role": "advisor", "prompt": "check",
             "target": {"transport": "local"}, "allowBelowFloor": True},
            self.reg, transport_cli.load_modes(self.reg),
        )
        with patch.object(transport_cli, "execute", side_effect=AssertionError("unregistered ACP advisor must never execute")):
            with self.assertRaises(registry.PolicyError):
                transport_cli.dispatch(ready, self.reg, {"opencode": "/fake/opencode"}, [])
        self.cli("config", "reset")

        # 3. H3: Symlink escape inside HOME (e.g. .config/opencode/skills -> ~/my-project or .../aox -> ~/my-project) is blocked
        fake_src = self.base / "h3-src"
        for rel, body in (
            ("SKILL.md", "name: aox\n"), ("README.md", "# aox\n"), ("LICENSE", "MIT\n"),
            ("registry/providers.json", json.dumps({"version": self.reg["version"]})),
            ("modes/advise.md", "m\n"), ("engine/cli.py", "ok=1\n"), ("bin/aox.sh", "#!/bin/sh\n"),
            ("presets/local-first.json", "{}\n"),
        ):
            write(fake_src / rel, body)
        h3_home = self.base / "h3-home"
        victim = h3_home / "my-project"
        write(victim / "README.md", "DO-NOT-TOUCH")
        (h3_home / ".config/opencode").mkdir(parents=True)
        (h3_home / ".codex/skills").mkdir(parents=True)
        if os.name != "nt":
            (h3_home / ".config/opencode/skills").symlink_to(victim)
            (h3_home / ".codex/skills/aox").symlink_to(victim)
            res_h3 = sync.sync([], apply=True, source=fake_src, home=h3_home)
            self.assertEqual(res_h3, [])
            self.assertEqual((victim / "README.md").read_text(encoding="utf-8"), "DO-NOT-TOUCH")

        # 4. H4: OpenCode and dsh ACP harnesses use their real cliId (NOT "acp") for Terminal-Bench agentModels lookup
        tb_cache = {
            "schema": benchmarks.SCHEMA, "fetchedAt": int(time.time()), "ttlDays": 7, "sources": {},
            "models": {
                "deepseek-v4.1-flash": {
                    "displayName": "DeepSeek V4.1 Flash", "intelligence": 80.1, "grade": "B",
                    "maxComplexity": "medium", "tendencies": {"reasoning": 80.9, "coding": 82.4, "writing": 76.5, "search": 80.1},
                    "inclination": ["coding"], "sources": ["epoch-eci", "lmarena"],
                },
            },
            "agentModels": {
                "opencode/deepseek-v4.1-flash": {
                    "agent": "opencode", "rawAgent": "opencode", "modelSlug": "deepseek-v4.1-flash",
                    "tbenchAccuracy": 15.0, "tbenchNorm": 40.0, "coding": 40.0, "date": "2026-12-15",
                },
                "dsh/deepseek-v4.1-flash": {
                    "agent": "dsh", "rawAgent": "dsh", "modelSlug": "deepseek-v4.1-flash",
                    "tbenchAccuracy": 68.0, "tbenchNorm": 98.0, "coding": 98.0, "date": "2026-12-15",
                },
            },
        }
        p_oc = planner.profile_model(
            self.reg, model="deepseek/deepseek-flash", provider="opencode", driver="acp", cli_id="opencode", benchmark_cache=tb_cache
        )
        p_dsh = planner.profile_model(
            self.reg, model="deepseek/deepseek-flash", provider="dsh", driver="acp", cli_id="dsh", benchmark_cache=tb_cache
        )
        self.assertEqual(p_oc["tendencies"]["coding"], 40.0)
        self.assertFalse(planner.passes_niche_gate(self.reg, "builder-fast", p_oc)[0])
        self.assertEqual(p_dsh["tendencies"]["coding"], 98.0)
        self.assertTrue(planner.passes_niche_gate(self.reg, "builder-fast", p_dsh)[0])

        # 5. M3: Tightened deepseek-flash exemption blocks @lite and compound flash variants even with external cache
        for bad_m3 in ("deepseek-flash@lite", "deepseek-flash-gpt-6.3-flash", "deepseek-flash-claude-opus-5-5-flash"):
            pm = planner.profile_model(self.reg, model=bad_m3, provider="opencode", driver="acp", cli_id="opencode", benchmark_cache=tb_cache)
            self.assertEqual((pm["grade"], pm["maxComplexity"]), ("C", "low"), bad_m3)

        # 6. M4: Wildcard '*' inside agent model IDs (e.g. `deepseek/*`) is rejected
        bad_wild = self.cli("config", "agent", "add", "opencode", "deepseek/*", expect_ok=False)
        self.assertNotEqual(bad_wild.returncode, 0)

        # 7. M5: Detected opencode host without registered models yet is NOT hijacked by codex
        with patch.dict(os.environ, {"OPENCODE_SESSION_ID": "oc-live-1"}, clear=False):
            fleet_m5 = planner.collect_fleet(
                self.reg, discovered_clis={"opencode": "/fake/opencode", "codex": "/fake/codex"}, local_models=[]
            )
            self.assertEqual(fleet_m5["coordinator"]["providerInstanceId"], "opencode")
            self.assertEqual(fleet_m5["coordinator"]["source"], "env_host")
            eff_m5 = planner.with_effective_coordinator(self.reg, fleet_m5)
            self.assertEqual(eff_m5["coordinator"]["providerInstanceId"], "opencode")

        # 8. Round-2 signoff guards:
        # 8a. H4: T3 caps with driverKind="acp" & no cliId uses providerInstanceId (opencode/dsh), NOT "acp"
        t3_acp_caps = {"providers": [
            {"driverKind": "acp", "providerInstanceId": "opencode", "models": ["deepseek/deepseek-flash"]},
            {"driverKind": "acp", "providerInstanceId": "dsh", "models": ["deepseek/deepseek-flash"]},
        ]}
        t3_fleet = planner.collect_fleet(self.reg, caps=t3_acp_caps, local_models=[], benchmark_cache=tb_cache)
        by_key = {a["key"]: a for a in t3_fleet["activeAgents"]}
        self.assertEqual(by_key["opencode/deepseek/deepseek-flash"]["tendencies"]["coding"], 40.0)
        self.assertEqual(by_key["dsh/deepseek/deepseek-flash"]["tendencies"]["coding"], 98.0)

        # 8b. M2: Dynamic candidates in candidates() never re-inject unregistered ACP advisor (Sonnet) alongside registered Astra
        self.cli("config", "reset")
        self.cli("config", "agent", "add", "opencode", "openai/gpt-6.3-astra", "anthropic/claude-sonnet-5-5")
        self.cli("config", "niche", "set", "advisor", "opencode/*", "--mode", "override")
        cands_m2 = list(transport_cli.local_targets(
            {}, self.reg, "advisor", state.read_state(), catalog, discovered={"opencode": "/fake/opencode"}
        ))
        self.assertEqual([c["model"] for c in cands_m2], ["openai/gpt-6.3-astra"])

        # 8c. M1: Local transport inference respects perProviderMaxParallel / limited / allowSameVendorParallel=False
        self.cli("config", "reset")
        self.cli("config", "quota", "set", "local/*", "limited")
        loc_active = [0]
        loc_peak = [0]
        loc_lock = __import__("threading").Lock()

        def fake_run_local(entry, prompt, timeout=120, local_config=None):
            with loc_lock:
                loc_active[0] += 1
                loc_peak[0] = max(loc_peak[0], loc_active[0])
            time.sleep(0.12)
            with loc_lock:
                loc_active[0] -= 1
            return {"exitCode": 0, "output": "local-ok"}

        fake_local_models = [{"model": "qwen3:32b", "endpoint": "http://127.0.0.1:11434", "kind": "ollama", "tier": "large"}]
        with patch.object(transport_cli, "load_registry", return_value=reg_serial), \
             patch.object(transport_cli.transport_local, "discover_local_models", return_value=fake_local_models), \
             patch.object(transport_cli.transport_local, "run_local", side_effect=fake_run_local):
            jobs_loc = {"jobs": [
                {"mode": "investigate", "folder": str(self.folder), "role": "local-worker", "prompt": f"l{i}"}
                for i in range(4)
            ]}
            res_loc = transport_cli.run_plan(jobs_loc)
        self.assertEqual(res_loc["exitCode"], 0)
        self.assertEqual(loc_peak[0], 1)


class TestV450SearchTendencyAndResearcherRouting(HostCliFixture):
    def test_search_arena_fourth_tendency_grounding_slug_and_wrapper_isolation(self):
        # 1. `(Grounding)` suffix cleanly joins base Gemini slug; search-only wrapper NEVER fabricates S/high model
        self.assertEqual(benchmarks.canonical_model_slug("Gemini 3.1 Pro (Grounding)"), "gemini-3.1-pro")
        self.assertEqual(benchmarks.canonical_model_slug("Gemini 4 Neon (Grounding)"), "gemini-4-neon")
        snap = benchmarks.refresh_benchmarks(write=True, fetcher=TestExternalBenchmarks._mock_fetcher(self))
        self.assertEqual(snap["schema"], "aox-benchmarks/3")
        self.assertIn("search", snap["sources"]["lmarena"]["tracks"])
        self.assertIn("search_factuality", snap["sources"]["lmarena"]["tracks"])
        # Search-only wrapper `Amazon-Web-Search-Agent` (no Epoch ECI, no core LMArena) MUST NOT appear in models
        self.assertNotIn("amazon-web-search-agent", snap["models"])

        # 2. Gemini 4 Neon & Grok 4.7 receive real `search` tendency scores; Grok 4.7 surfaces `search` inclination
        _, neon = benchmarks.lookup_benchmark("gemini-4-neon", cache=snap)
        _, grok = benchmarks.lookup_benchmark("grok-4.7", cache=snap)
        _, opus = benchmarks.lookup_benchmark("claude-opus-5.5", cache=snap)
        self.assertIn("search", neon["measuredTraits"])
        self.assertGreater(neon["tendencies"]["search"], opus["tendencies"]["search"])
        self.assertIn("search", grok["measuredTraits"])
        self.assertIn("search", grok["inclination"])
        # Pure-model `search` inclination NEVER auto-injects shell `"search"` strength onto Codex CLI
        prof_codex_grok_like = planner.profile_model(
            self.reg, model="grok-4.7", provider="codex", driver="codex", cli_id="codex", benchmark_cache=snap
        )
        # Note: grok-4.7 profile itself carries search/social; test a pure-model without profile search on codex:
        prof_codex_opus = planner.profile_model(
            self.reg, model="claude-opus-5-5", provider="codex", driver="codex", cli_id="codex", benchmark_cache=snap
        )
        self.assertNotIn("search", prof_codex_opus["strengths"])
        self.assertNotIn("web-deep", prof_codex_opus["strengths"])

        # 3. Old schema v2 cache (3 tendencies, missing `search`) is cleanly rejected by _sanitize_cache
        old_v2 = {
            "schema": "aox-benchmarks/2", "fetchedAt": int(time.time()), "ttlDays": 7, "sources": {},
            "models": {"gemini-4-neon": {"displayName": "Neon", "intelligence": 97.3, "grade": "S",
                                         "maxComplexity": "high", "tendencies": {"reasoning": 97.7, "coding": 94.3, "writing": 95.0}}},
        }
        self.assertIsNone(benchmarks._sanitize_cache(old_v2))

        # 4. Legacy v4.2 `scores={"research": 92}` migrates to `tendencies={"search": 92}` and CLI accepts search=
        migrated = local_config._sanitize_legacy_rating_entry({"scores": {"architecture": 95, "research": 92, "speed": 50}})
        self.assertEqual(migrated["tendencies"], {"reasoning": 95, "search": 92})
        self.cli("config", "rate", "set", "acme/scout-x", "--intelligence", "90", "--tendencies", "search=96")
        px = planner.profile_model(
            self.reg, model="scout-x", provider="acme", local_config=local_config.read_local_config(), benchmark_cache=None
        )
        self.assertEqual(px["tendencies"]["search"], 96.0)
        self.cli("bench", "clear")

    def test_antigravity_researcher_wins_no_cursor_pollution_and_research_workflow(self):
        # Exact real-world T3 fleet where Antigravity Neon is coordinator alongside Codex, Cursor (Grok + proxied Neon), Kimi
        t3_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"providerInstanceId": "codex", "driverKind": "codex", "canRunChildTask": True,
                 "models": [{"id": "gpt-6.3-astra", "favorite": True}, {"id": "gpt-6.2-sol"}, {"id": "gpt-6.1-terra"}]},
                {"providerInstanceId": "cursor", "driverKind": "cursor", "canRunChildTask": True,
                 "models": [{"id": "default"}, {"id": "grok-4.7", "favorite": True}, {"id": "gemini-4-neon"}]},
                {"providerInstanceId": "antigravity", "driverKind": "antigravity", "canRunChildTask": True,
                 "models": [{"id": "gemini-4-neon", "favorite": True}, {"id": "gemini-4-carbon"}, {"id": "gemini-4-hydrogen"},
                            {"id": "claude-opus-5-5"}, {"id": "claude-sonnet-5-5"}]},
                {"providerInstanceId": "kimi-code", "driverKind": "acpRegistry", "canRunChildTask": True,
                 "models": [{"id": "kimi-code/k3.1-pro"}, {"id": "kimi-code/k3"}]},
            ],
        }

        plan = planner.plan_collaboration(self.reg, caps=t3_caps, local_models=[], task_type="research")
        nm = plan["nicheMap"]
        # 1. `researcher` picks native `antigravity/gemini-4-neon` (NOT cursor/gemini-4-neon and NOT codex!)
        self.assertEqual(nm["researcher"]["providerInstanceId"], "antigravity")
        self.assertEqual(nm["researcher"]["model"], "gemini-4-neon")
        self.assertEqual(nm["researcher"]["capabilityGrade"], "S")
        self.assertFalse(nm["researcher"].get("belowCapabilityFloor", False))
        # 2. `scout-global` picks Grok (cursor/grok-4.7, NOT cursor/gemini-4-neon!)
        self.assertEqual(nm["scout-global"]["providerInstanceId"], "cursor")
        self.assertEqual(nm["scout-global"]["model"], "grok-4.7")
        # 3. `scout-cn` picks Kimi
        self.assertEqual(nm["scout-cn"]["providerInstanceId"], "kimi-code")
        self.assertEqual(nm["scout-cn"]["model"], "kimi-code/k3.1-pro")
        # 4. `advisor` & `reviewer-eng` STILL remain heterogeneous Codex Astra!
        self.assertEqual(nm["advisor"]["providerInstanceId"], "codex")
        self.assertEqual(nm["reviewer-eng"]["providerInstanceId"], "codex")
        # 5. `research` workflow leads with non-optional `researcher` (antigravity/gemini-4-neon, supportsFanOut=True),
        #    while `builder-fast` (Codex) is strictly optional for code/script forensics ONLY!
        wf = plan["strategy"]["recommendedWorkflow"]
        self.assertEqual(wf[0]["role"], "researcher")
        self.assertEqual(wf[0]["assigned"], "antigravity/gemini-4-neon")
        self.assertFalse(wf[0]["optional"])
        self.assertTrue(wf[0]["supportsFanOut"])
        by_role = {s["role"]: s for s in wf}
        self.assertTrue(by_role["builder-fast"]["optional"])
        self.assertTrue(by_role["scout-global"]["optional"])
        self.assertTrue(by_role["scout-cn"]["optional"])

        # 6. Verify cursor/gemini-4-neon NEVER inherits shell "search" or "web-deep" (both online & offline snapshot!)
        fleet = planner.collect_fleet(self.reg, caps=t3_caps, local_models=[], benchmark_cache=None)
        by_key = {a["key"]: a for a in fleet["activeAgents"]}
        self.assertIn("search", by_key["antigravity/gemini-4-neon"]["strengths"])
        self.assertIn("web-deep", by_key["antigravity/gemini-4-neon"]["strengths"])
        self.assertNotIn("search", by_key["cursor/gemini-4-neon"]["strengths"])
        self.assertNotIn("web-deep", by_key["cursor/gemini-4-neon"]["strengths"])

        # 7. When Grok is absent, `scout-global` cleanly falls back to `antigravity/gemini-4-neon` (NOT codex!)
        no_grok_caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6.3-astra", "gpt-6.2-sol"]},
                {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": ["gemini-4-neon", "gemini-4-carbon"]},
            ],
        }
        plan_ng = planner.plan_collaboration(self.reg, caps=no_grok_caps, local_models=[], task_type="research")
        self.assertEqual(plan_ng["nicheMap"]["researcher"]["providerInstanceId"], "antigravity")
        self.assertEqual(plan_ng["nicheMap"]["scout-global"]["providerInstanceId"], "antigravity")
        self.assertEqual(plan_ng["strategy"]["recommendedWorkflow"][0]["role"], "researcher")

        # 8. When Codex-only (no Antigravity/Grok/Kimi), `researcher` seamlessly falls back to Codex Astra without blocking!
        codex_only = {
            "inheritedProviderInstanceId": "codex",
            "inheritedModel": "gpt-6.3-astra",
            "providers": [
                {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6.3-astra", "gpt-6.2-sol"]},
            ],
        }
        plan_co = planner.plan_collaboration(self.reg, caps=codex_only, local_models=[], task_type="research")
        self.assertEqual(plan_co["nicheMap"]["researcher"]["providerInstanceId"], "codex")
        self.assertEqual(plan_co["nicheMap"]["researcher"]["model"], "gpt-6.3-astra")
        self.assertFalse(plan_co["nicheMap"]["researcher"].get("belowCapabilityFloor", False))
        # Codex-only fallback MUST transparently disclose limited web tooling rather than claiming native deep-web
        self.assertEqual(plan_co["nicheMap"]["researcher"]["webTool"], "limited")
        self.assertTrue(plan_co["nicheMap"]["researcher"]["webToolLimited"])
        self.assertIn("webToolDisclosure", plan_co["nicheMap"]["researcher"])
        self.assertNotIn("具备原生联网深读工具链", plan_co["strategy"]["recommendedWorkflow"][0]["purpose"])

    def test_v450_audit_hardening_all_eleven_guards(self):
        # 1. Researcher R1 & R2: compound parentheticals stripped cleanly, while non-thinking/none stays isolated
        self.assertEqual(benchmarks.canonical_model_slug("DeepSeek-V4-Pro (High, 20260813)"), "deepseek-v4-pro")
        self.assertEqual(benchmarks.canonical_model_slug("Claude Opus 4.5 (High, 32K, 20251101)"), "claude-opus-4.5")
        self.assertEqual(benchmarks.canonical_model_slug("Grok 4.20 Beta (Reasoning, 0309)"), "grok-4.20-beta")
        self.assertNotEqual(benchmarks.canonical_model_slug("Gemini 4 Neon (No Thinking)"), "gemini-4-neon")
        self.assertNotEqual(benchmarks.canonical_model_slug("GPT-6.3 Astra (None)"), "gpt-6.3-astra")
        self.assertNotEqual(benchmarks.canonical_model_slug("GPT-5.2 (Search, Non-Reasoning)"), "gpt-5.2")

        # 2. H1: Claude readonly uses WebSearch+WebFetch ONLY on web-research roles (and `--tools ""` otherwise);
        #    Codex adds `--search` ONLY on web-research roles; disabled webTool is blocked from researcher;
        #    cursor/gemini-4-neon alone discloses webToolLimited=True and never claims native deep-web tools.
        argv_cl_rev, _ = transport_cli.native_command("claude", "claude", {"model": "claude-opus-5-5"}, True, "diff", role="reviewer-eng")
        self.assertEqual(argv_cl_rev[argv_cl_rev.index("--tools") + 1], "")
        argv_cl_res, _ = transport_cli.native_command("claude", "claude", {"model": "claude-opus-5-5"}, True, "research", role="researcher")
        self.assertIn("WebSearch", argv_cl_res[argv_cl_res.index("--tools") + 1])
        self.assertIn("WebFetch", argv_cl_res[argv_cl_res.index("--tools") + 1])
        argv_cx_res, _ = transport_cli.native_command("codex", "codex", {"model": "gpt-6.3-astra"}, True, "research", role="researcher")
        self.assertEqual(argv_cx_res[1], "--search")
        argv_cx_cod, _ = transport_cli.native_command("codex", "codex", {"model": "gpt-6.3-astra"}, True, "code", role="builder-fast")
        self.assertNotIn("--search", argv_cx_cod)

        cursor_only = {"providers": [{"providerInstanceId": "cursor", "driverKind": "cursor", "models": ["gemini-4-neon"]}]}
        plan_cur = planner.plan_collaboration(self.reg, caps=cursor_only, local_models=[], task_type="research")
        self.assertTrue(plan_cur["nicheMap"]["researcher"]["webToolLimited"])
        self.assertNotIn("具备原生联网深读工具链", plan_cur["strategy"]["recommendedWorkflow"][0]["purpose"])
        # Agent with webTool="disabled" is strictly blocked by passes_niche_gate on researcher
        disabled_unit = {**planner.profile_model(self.reg, model="gemini-4-neon", provider="antigravity", benchmark_cache=None),
                         "model": "gemini-4-neon", "webTool": "disabled"}
        self.assertFalse(planner.passes_niche_gate(self.reg, "researcher", disabled_unit)[0])

        # 3. H2: CLI `local_targets()` / `candidates()` parity with `plan` across all 3 Codex-reproduced paths
        self.cli("config", "reset")
        catalog = {row["id"]: row for row in self.reg["cliCatalog"]}
        # 3a. Codex + registered Gemini ACP on researcher -> Gemini ACP wins in BOTH plan and CLI!
        self.cli("config", "agent", "add", "gemini", "gemini-4-neon")
        disc_3a = {"codex": "/fake/codex", "gemini": "/fake/gemini"}
        plan_3a = planner.plan_collaboration(self.reg, discovered_clis=disc_3a, local_models=[], task_type="research")
        cli_3a = list(transport_cli.local_targets({}, self.reg, "researcher", state.read_state(), catalog, discovered=disc_3a))
        self.assertEqual(plan_3a["nicheMap"]["researcher"]["cliId"], "gemini")
        self.assertEqual(cli_3a[0]["cliId"], "gemini")

        # 3b. Native Grok + Cursor Grok (calibrated search=77) -> proxy penalty applies in BOTH plan and CLI!
        self.cli("config", "reset")
        self.cli("config", "rate", "set", "cursor/grok-4.7", "--tendencies", "search=77")
        disc_3b = {"grok": "/fake/grok", "cursor-grok": "/fake/cursor-agent"}
        plan_3b = planner.plan_collaboration(self.reg, discovered_clis=disc_3b, local_models=[], task_type="research")
        cli_3b = list(transport_cli.local_targets({}, self.reg, "scout-global", state.read_state(), catalog, discovered=disc_3b))
        self.assertEqual(plan_3b["nicheMap"]["scout-global"]["cliId"], "grok")
        self.assertEqual(cli_3b[0]["cliId"], "grok")

        # 3c. `antigravity/*` override with Carbon calibrated -> cand_index preserved so plan & CLI agree!
        self.cli("config", "reset")
        self.cli("config", "rate", "set", "antigravity/gemini-4-carbon", "--intelligence", "98", "--tendencies", "search=97")
        self.cli("config", "niche", "set", "researcher", "antigravity/*", "--mode", "override")
        disc_3c = {"antigravity": "/fake/agy"}
        plan_3c = planner.plan_collaboration(self.reg, discovered_clis=disc_3c, local_models=[], task_type="research")
        cli_3c = list(transport_cli.local_targets({}, self.reg, "researcher", state.read_state(), catalog, discovered=disc_3c))
        self.assertEqual(plan_3c["nicheMap"]["researcher"]["model"], cli_3c[0]["model"])

        # 4. H3: Legacy migration preserves valid constraints, merges deterministically, and normalizes case
        self.cli("config", "reset")
        cfg_file = local_config.config_path()
        cfg_file.write_text(json.dumps({
            "schema": local_config.SCHEMA, "interfaces": {}, "niches": {}, "preferences": {},
            "modelRatings": {
                "codex/gpt-6.3-astra": {"maxComplexity": "low", "scores": {"research": None}},
                "antigravity/gemini-4-neon": {"scores": {"research": 5}, "tendencies": {"writing": 86}},
                "acme/ord1": {"scores": {"search": 5, "research": 99}},
                "acme/ord2": {"scores": {"research": 99, "search": 5}},
                "antigravity/gemini-4-carbon": {"tendencies": {"Search": 1}},
            },
        }), encoding="utf-8")
        mig = local_config.read_local_config()
        self.assertEqual(mig["modelRatings"]["codex/gpt-6.3-astra"], {"maxComplexity": "low"})
        p_astra = planner.profile_model(self.reg, model="gpt-6.3-astra", provider="codex", local_config=mig, benchmark_cache=None)
        self.assertEqual(p_astra["maxComplexity"], "low")
        self.assertFalse(planner.passes_niche_gate(self.reg, "researcher", p_astra)[0])
        p_neon = planner.profile_model(self.reg, model="gemini-4-neon", provider="antigravity", local_config=mig, benchmark_cache=None)
        self.assertEqual(p_neon["tendencies"]["search"], 5.0)
        self.assertFalse(planner.passes_niche_gate(self.reg, "researcher", p_neon)[0])
        self.assertEqual(mig["modelRatings"]["acme/ord1"]["tendencies"]["search"], 5)
        self.assertEqual(mig["modelRatings"]["acme/ord2"]["tendencies"]["search"], 5)
        p_carb = planner.profile_model(self.reg, model="gemini-4-carbon", provider="antigravity", local_config=mig, benchmark_cache=None)
        self.assertEqual(p_carb["tendencies"]["search"], 1.0)
        self.assertFalse(planner.passes_niche_gate(self.reg, "researcher", p_carb)[0])

        # 5. M1: `prepare()` routes open-web research investigate prompts to `researcher`, coding prompts to `builder-fast`
        from engine import modes as aox_modes
        cards = aox_modes.load_modes(self.reg)
        prep_res = transport_cli.prepare({"mode": "investigate", "folder": str(self.folder), "prompt": "全网调研竞品市场与财报"}, self.reg, cards)
        prep_cod = transport_cli.prepare({"mode": "investigate", "folder": str(self.folder), "prompt": "检查源码 bug 与单测"}, self.reg, cards)
        prep_exp = transport_cli.prepare({"mode": "investigate", "folder": str(self.folder), "prompt": "全网调研竞品市场", "role": "builder-fast"}, self.reg, cards)
        self.assertEqual(prep_res["role"], "researcher")
        self.assertEqual(prep_cod["role"], "builder-fast")
        self.assertEqual(prep_exp["role"], "builder-fast")

        # 6. M2: Search-only partial LMArena refresh fails safely without overwriting valid existing cache
        snap_ok = benchmarks.refresh_benchmarks(write=True, fetcher=TestExternalBenchmarks._mock_fetcher(self))
        self.assertGreater(snap_ok["modelCount"], 0)
        def search_only_fetcher(url, timeout=20):
            if "config=search" in url:
                return TestExternalBenchmarks._mock_fetcher(self)(url, timeout=timeout)
            raise RuntimeError("other tracks down")
        with self.assertRaises(RuntimeError):
            benchmarks.refresh_benchmarks(source="lmarena", write=True, fetcher=search_only_fetcher)
        # Valid cache on disk MUST remain intact!
        self.assertIsNotNone(benchmarks.read_benchmark_cache())
        self.assertEqual(benchmarks.read_benchmark_cache()["modelCount"], snap_ok["modelCount"])
        self.cli("bench", "clear")

        # 7. M3: Unmeasured `search` NEVER surfaces as a false inclination even after Terminal-Bench lowers coding
        ep_m3 = {"source": "epoch-eci", "publishDate": "2026-12-10", "anchor": 170.0, "count": 2, "models": {
            "m3-a": {"rawName": "M3-A", "raw": 168.0, "norm": 95.0, "date": "2026-12-10", "org": "X"},
            "m3-b": {"rawName": "M3-B", "raw": 165.0, "norm": 90.0, "date": "2026-12-10", "org": "X"},
        }}
        lm_m3 = {"source": "lmarena", "publishDate": "2026-12-14", "tracks": {
            "text_coding": {"track": "text_coding", "trait": "coding", "weight": 1.0, "publishDate": "2026-12-14", "anchor": 1500, "count": 2,
                            "models": {"m3-a": {"raw": 1350, "norm": 60.0, "rawName": "M3-A", "date": "2026-12-14"},
                                       "m3-b": {"raw": 1520, "norm": 99.0, "rawName": "M3-B", "date": "2026-12-14"}}},
            "text_creative_writing": {"track": "text_creative_writing", "trait": "writing", "weight": 1.0, "publishDate": "2026-12-14", "anchor": 1500, "count": 2,
                                      "models": {"m3-a": {"raw": 1350, "norm": 60.0, "rawName": "M3-A", "date": "2026-12-14"},
                                                 "m3-b": {"raw": 1450, "norm": 81.0, "rawName": "M3-B", "date": "2026-12-14"}}},
            "text_hard_prompts": {"track": "text_hard_prompts", "trait": "reasoning", "weight": 1.0, "publishDate": "2026-12-14", "anchor": 1500, "count": 1,
                                  "models": {"m3-b": {"raw": 1480, "norm": 90.0, "rawName": "M3-B", "date": "2026-12-14"}}},
        }}
        tb_m3 = {"source": "terminal-bench", "publishDate": "2026-12-12", "anchor": 68.0, "count": 1, "pairCount": 1, "pairs": {
            "codex/m3-b": {"agent": "codex", "rawAgent": "codex", "modelSlug": "m3-b", "rawModel": "m3-b", "raw": 20.0, "norm": 40.0, "date": "2026-12-12"},
        }}
        snap_m3 = benchmarks.compile_benchmark_snapshot(ep_m3, lm_m3, tb_m3)
        self.assertNotIn("search", snap_m3["models"]["m3-a"]["inclination"])
        _, rec_m3b_codex = benchmarks.lookup_benchmark("m3-b", cache=snap_m3, channel="codex")
        self.assertNotIn("search", rec_m3b_codex["inclination"])

        # 8. M4: Research workflow guards missing roles, unverified coordinator-native, and all-weak optional steps
        self.cli("config", "reset")
        dual = {"providers": [
            {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": ["gemini-4-neon"]},
            {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6.3-astra"]},
        ]}
        plan_sub = planner.plan_collaboration(self.reg, caps=dual, local_models=[], task_type="research", roles=["scanner", "scout-cn"])
        self.assertTrue(len(plan_sub["strategy"]["recommendedWorkflow"]) >= 1)
        self.cli("config", "niche", "set", "researcher", "coordinator-native", "--mode", "override")
        plan_unv = planner.plan_collaboration(self.reg, caps=dual, host="codex", local_models=[], task_type="research")
        res_step = plan_unv["strategy"]["recommendedWorkflow"][0]
        self.assertFalse(res_step["supportsFanOut"])
        self.assertIn("未验证", res_step["purpose"])
        self.cli("config", "reset")
        weak3 = {"providers": [
            {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": ["gemini-3-flash"]},
            {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6-luna"]},
            {"providerInstanceId": "kimi-code", "driverKind": "acpRegistry", "models": ["kimi-mini"]},
        ]}
        plan_w3 = planner.plan_collaboration(self.reg, caps=weak3, local_models=[], task_type="research")
        for st in plan_w3["strategy"]["recommendedWorkflow"]:
            if st["optional"]:
                self.assertFalse(st["belowCapabilityFloor"], st)

        # 9. M5: Unknown custom channels & native deepseek are NEVER penalized as third-party proxies
        p_custom = {"providerInstanceId": "custom", "driverKind": "custom", "cliId": "custom", "brainFamily": "gemini"}
        p_ds = {"providerInstanceId": "deepseek", "driverKind": "deepseek", "cliId": "deepseek", "brainFamily": "deepseek"}
        p_cur_gem = {"providerInstanceId": "cursor", "driverKind": "cursor", "cliId": "cursor", "brainFamily": "gemini"}
        self.assertFalse(planner._is_third_party_proxy_channel(p_custom, self.reg))
        self.assertFalse(planner._is_third_party_proxy_channel(p_ds, self.reg))
        self.assertTrue(planner._is_third_party_proxy_channel(p_cur_gem, self.reg))

        # 10. L1: CLI `--scores` accepts legacy v4.2 dimensions while `--tendencies` enforces modern names strictly
        self.cli("config", "reset")
        r_leg = self.cli("config", "rate", "set", "acme/leg", "--scores", "research=92,architecture=93,speed=5")
        self.assertEqual(r_leg["rating"]["tendencies"], {"search": 92, "reasoning": 93})
        r_bad = self.cli("config", "rate", "set", "acme/leg2", "--tendencies", "research=92", expect_ok=False)
        self.assertNotEqual(r_bad.returncode, 0)

    def test_v450_round2_signoff_five_edge_closures(self):
        # 1. H1: webTool="disabled" hard gate applies EVEN when enforceComplexityGates=False;
        #    native_search does NOT claim native deep-web; dispatch() preserves webTool/webToolLimited/webToolDisclosure
        self.cli("config", "reset")
        lcfg_off = local_config.read_local_config()
        lcfg_off["preferences"]["enforceComplexityGates"] = False
        caps_def = {"providers": [{"providerInstanceId": "codex", "driverKind": "codex", "models": ["default"]}]}
        plan_def = planner.plan_collaboration(self.reg, caps=caps_def, local_models=[], local_config=lcfg_off, task_type="research")
        self.assertTrue(plan_def["nicheMap"]["researcher"].get("belowCapabilityFloor"))
        self.assertEqual(plan_def["status"], "DEGRADED_START")

        # native_search (`cursor/grok-4.7` calibrated S/high) must NOT claim "具备原生联网深读工具链"
        self.cli("config", "rate", "set", "cursor/grok-4.7", "--intelligence", "95", "--tendencies", "search=96")
        caps_ns = {"providers": [{"providerInstanceId": "cursor", "driverKind": "cursor", "models": ["grok-4.7"]}]}
        plan_ns = planner.plan_collaboration(self.reg, caps=caps_ns, local_models=[], task_type="research")
        self.assertEqual(plan_ns["nicheMap"]["researcher"]["webTool"], "native_search")
        self.assertNotIn("具备原生联网深读工具链", plan_ns["strategy"]["recommendedWorkflow"][0]["purpose"])

        # CLI dispatch receipt carries webTool, webToolLimited, and webToolDisclosure (both auto & explicit --cli codex)
        self.cli("config", "reset")
        self.install_mock("codex", "import sys\n_ = sys.stdin.read()\nprint('codex research ok')")
        with patch.dict(os.environ, {"PATH": self.isolated_path()}):
            res_auto = transport_cli.run_job(dict(mode="investigate", folder=str(self.folder),
                                                  role="researcher", prompt="调研竞品"))
            res_exp = transport_cli.run_job(dict(mode="investigate", folder=str(self.folder),
                                                 role="researcher", cli="codex", model="gpt-6.3-astra", prompt="调研竞品"))
        for r in (res_auto, res_exp):
            self.assertEqual(r["exitCode"], 0, r)
            self.assertEqual(r["webTool"], "limited")
            self.assertTrue(r["webToolLimited"])
            self.assertIn("webToolDisclosure", r)

        # 2. H2: Registering codex/gpt-6.2-sol does NOT leak Astra into scanner or preset-pinned advisor;
        #    calibrated native Grok (99/99) beats Codex on researcher in BOTH plan and CLI
        self.cli("config", "reset")
        self.cli("config", "agent", "add", "codex", "gpt-6.2-sol")
        catalog = {row["id"]: row for row in self.reg["cliCatalog"]}
        disc_cx = {"codex": "/fake/codex"}
        sc_models = [c["model"] for c in registry.candidates(self.reg, "scanner", state.read_state(), discovered=disc_cx)]
        self.assertEqual(sc_models, ["gpt-6.2-sol"])
        self.cli("preset", "apply", "agy-codex-opus")
        reg_preset = registry.load_registry()
        adv_clis = [c["cliId"] for c in registry.candidates(
            reg_preset, "advisor", state.read_state(), discovered={"antigravity": "/fake/agy", "codex": "/fake/codex"}
        )]
        self.assertNotIn("codex", adv_clis)
        self.cli("preset", "clear")

        self.cli("config", "reset")
        self.cli("config", "rate", "set", "grok/grok-4.7", "--intelligence", "99", "--tendencies", "search=99")
        disc_gc = {"grok": "/fake/grok", "codex": "/fake/codex"}
        plan_gc = planner.plan_collaboration(self.reg, discovered_clis=disc_gc, local_models=[], task_type="research")
        cli_gc = list(transport_cli.local_targets({}, self.reg, "researcher", state.read_state(), catalog, discovered=disc_gc))
        self.assertEqual(plan_gc["nicheMap"]["researcher"]["cliId"], "grok")
        self.assertEqual(cli_gc[0]["cliId"], "grok")

        # 3. M1: Open-web CN financial query -> researcher; code/unit-test investigate -> builder-fast
        from engine import modes as aox_modes
        cards = aox_modes.load_modes(self.reg)
        p_fin = transport_cli.prepare({"mode": "investigate", "folder": str(self.folder),
                                       "prompt": "联网查一下腾讯最新财报并给出原文链接"}, self.reg, cards)
        p_ut = transport_cli.prepare({"mode": "investigate", "folder": str(self.folder),
                                      "prompt": "Investigate a failing unit test in parser.py"}, self.reg, cards)
        self.assertEqual(p_fin["role"], "researcher")
        self.assertEqual(p_ut["role"], "builder-fast")

        # 4. M3: Unknown cloud model & Epoch-only local model calibrated on coding/writing NEVER get fake `search` inclination
        self.cli("config", "reset")
        self.cli("config", "rate", "set", "acme/mystery-x", "--tendencies", "coding=45,writing=55")
        self.cli("config", "rate", "set", "local/qwen3:32b", "--tendencies", "coding=45,writing=55")
        lcfg_m3 = local_config.read_local_config()
        p_unk = planner.profile_model(self.reg, model="mystery-x", provider="acme", local_config=lcfg_m3, benchmark_cache=None)
        self.assertNotIn("search", p_unk["inclination"])
        ep_only_cache = benchmarks.compile_benchmark_snapshot(
            epoch_data={"source": "epoch-eci", "publishDate": "2026-12-10", "anchor": 170.0, "count": 1,
                        "models": {"qwen-3-32b": {"rawName": "Qwen3-32B", "raw": 140.0, "norm": 72.0, "date": "2026-12-10", "org": "Alibaba"}}},
        )
        p_loc = planner.profile_model(self.reg, model="qwen3:32b", provider="local", transport="local",
                                      local_tier="large", local_config=lcfg_m3, benchmark_cache=ep_only_cache)
        self.assertNotIn("search", p_loc["inclination"])

        # 5. M4: All-weak Grok with roles=[researcher,scout-global] OR [researcher,local-worker] returns DEGRADED_START
        self.cli("config", "reset")
        self.cli("config", "rate", "set", "grok-4.7", "--grade", "C", "--max-complexity", "low")
        weak_grok = {"providers": [{"providerInstanceId": "grok", "driverKind": "grok", "models": ["grok-4.7"]}]}
        p_w1 = planner.plan_collaboration(self.reg, caps=weak_grok, local_models=[],
                                          task_type="research", roles=["researcher", "scout-global"])
        self.assertEqual(p_w1["status"], "DEGRADED_START")
        fake_loc = [{"model": "qwen3:32b", "endpoint": "http://127.0.0.1:11434", "kind": "ollama", "tier": "large"}]
        p_w2 = planner.plan_collaboration(self.reg, caps=weak_grok, local_models=fake_loc,
                                          task_type="research", roles=["researcher", "local-worker"])
        self.assertEqual(p_w2["status"], "DEGRADED_START")

        # 6. Round-3 final closures:
        # 6a. H1: --force / allowBelowFloor CANNOT bypass physical webTool="disabled" (codex/default on researcher)
        self.cli("config", "reset")
        with self.assertRaises(registry.PolicyError):
            list(transport_cli.local_targets(
                {"cli": "codex", "model": "default", "allowBelowFloor": True},
                self.reg, "researcher", state.read_state(), catalog, discovered={"codex": "/fake/codex"},
            ))
        # 6b. H2: Under agy-codex-opus, plan & CLI agree across ALL 3 quota states:
        #     (i) AGY full -> Opus; (ii) ONLY Opus no_quota -> Neon (sameBrainFallback); (iii) ALL AGY no_quota -> Codex Astra
        self.cli("preset", "apply", "agy-codex-opus")
        reg_pr = registry.load_registry()
        disc_pr = {"antigravity": "/fake/agy", "codex": "/fake/codex"}
        p_full = planner.plan_collaboration(reg_pr, discovered_clis=disc_pr, host="antigravity/gemini-4-neon", local_models=[], task_type="architecture")
        cli_full = list(transport_cli.local_targets({}, reg_pr, "advisor", state.read_state(), catalog, discovered=disc_pr))
        self.assertEqual((p_full["nicheMap"]["advisor"]["cliId"], p_full["nicheMap"]["advisor"]["model"]), ("antigravity", "claude-opus-5-5"))
        self.assertEqual((cli_full[0]["cliId"], cli_full[0]["model"]), ("antigravity", "claude-opus-5-5"))

        self.cli("config", "quota", "set", "antigravity/claude-opus-5-5", "no_quota")
        p_part = planner.plan_collaboration(reg_pr, discovered_clis=disc_pr, host="antigravity/gemini-4-neon", local_models=[], task_type="architecture")
        cli_part = list(transport_cli.local_targets({}, reg_pr, "advisor", state.read_state(), catalog, discovered=disc_pr))
        self.assertEqual((p_part["nicheMap"]["advisor"]["cliId"], p_part["nicheMap"]["advisor"]["model"]), ("antigravity", "gemini-4-neon"))
        self.assertEqual((cli_part[0]["cliId"], cli_part[0]["model"]), ("antigravity", "gemini-4-neon"))

        self.cli("config", "quota", "set", "antigravity/*", "no_quota")
        p_pr = planner.plan_collaboration(reg_pr, discovered_clis=disc_pr, host="antigravity/gemini-4-neon", local_models=[], task_type="architecture")
        cli_pr = list(transport_cli.local_targets({}, reg_pr, "advisor", state.read_state(), catalog, discovered=disc_pr))
        self.assertEqual((p_pr["nicheMap"]["advisor"]["cliId"], p_pr["nicheMap"]["advisor"]["model"]), ("codex", "gpt-6.3-astra"))
        self.assertEqual((cli_pr[0]["cliId"], cli_pr[0]["model"]), ("codex", "gpt-6.3-astra"))
        self.cli("preset", "clear")
        # 6c. M1: English "financial report" does NOT false-match substring "repo"
        p_en_fin = transport_cli.prepare({"mode": "investigate", "folder": str(self.folder),
                                          "prompt": "Web search for Tencent's latest financial report"}, self.reg, cards)
        self.assertEqual(p_en_fin["role"], "researcher")
        # 6d. M4: B-grade Grok with scanner pinned to local-worker MUST select qualified web-capable scout-global -> READY
        self.cli("config", "reset")
        self.cli("config", "niche", "set", "scanner", "local-worker", "--mode", "override")
        b_grok = {"providers": [{"providerInstanceId": "grok", "driverKind": "grok", "models": ["grok-4.7"]}]}
        p_b_grok = planner.plan_collaboration(self.reg, caps=b_grok, local_models=fake_loc, task_type="research")
        self.assertEqual(p_b_grok["status"], "READY")
        self.assertEqual(
            [w["role"] for w in p_b_grok["strategy"]["recommendedWorkflow"] if not w["optional"]],
            ["scout-global"],
        )


class TestFailoverAndQuotaCircuitBreaker(Fixture):
    def setUp(self):
        super().setUp()
        self.reg = registry.load_registry()

    def cli(self, *args, expect_ok=True):
        res = run([*CLI, *args], cwd=self.folder)
        if expect_ok:
            self.assertEqual(res.returncode, 0, f"cmd={args} stderr={res.stderr} stdout={res.stdout}")
            return json.loads(res.stdout)
        self.assertNotEqual(res.returncode, 0, f"expected failure for {args}, got stdout={res.stdout}")
        return res

    def test_quota_scope_channel_vs_brain_family_and_retry_after_parser(self):
        # 1. Retry-after duration parsing (multi-unit, Chinese, Retry-After header, bounds)
        self.assertEqual(state.parse_retry_after_seconds("You've hit your usage limit. Try again in 2 hours 30 minutes."), 9000)
        self.assertEqual(state.parse_retry_after_seconds("Rate limit exceeded, retry in 45 min."), 2700)
        self.assertEqual(state.parse_retry_after_seconds("Retry-After: 180"), 180)
        self.assertEqual(state.parse_retry_after_seconds("额度已耗尽，请 1 小时 15 分钟后重试"), 4500)
        self.assertEqual(state.parse_retry_after_seconds("retry after 5 seconds"), 60)
        self.assertEqual(state.parse_retry_after_seconds("try again in 100 hours"), 86400)
        self.assertIsNone(state.parse_retry_after_seconds("HTTP 200 OK, everything works fine."))

        # 2. Codex quotaScope == "channel": hitting quota on Astra immediately cools ALL Codex models
        cd_codex = state.set_cooldown(
            {"cliId": "codex", "provider": "codex", "model": "gpt-6.3-astra"},
            "quota",
            600,
            registry=self.reg,
        )
        self.assertEqual(cd_codex["scope"], "channel")
        self.assertIn("codex/*", cd_codex["keys"])
        st = state.read_state()
        self.assertTrue(state.cooling({"cliId": "codex", "model": "gpt-6.3-astra"}, st, registry=self.reg))
        self.assertTrue(state.cooling({"cliId": "codex", "model": "gpt-6.2-astra"}, st, registry=self.reg))
        self.assertTrue(state.cooling({"cliId": "codex", "model": "gpt-6.2-sol"}, st, registry=self.reg))
        self.assertFalse(state.cooling({"cliId": "antigravity", "model": "gemini-4-neon"}, st, registry=self.reg))

        # 3. Antigravity quotaScope == "brainFamily": Opus quota cools Claude family ONLY, Gemini stays live!
        cd_agy = state.set_cooldown(
            {"cliId": "antigravity", "provider": "antigravity", "model": "claude-opus-5-5"},
            "quota",
            600,
            registry=self.reg,
        )
        self.assertEqual(cd_agy["scope"], "brainFamily")
        self.assertIn("antigravity/family:claude", cd_agy["keys"])
        st = state.read_state()
        self.assertTrue(state.cooling({"cliId": "antigravity", "model": "claude-opus-5-5"}, st, registry=self.reg))
        self.assertTrue(state.cooling({"cliId": "antigravity", "model": "claude-sonnet-5-5"}, st, registry=self.reg))
        self.assertFalse(state.cooling({"cliId": "antigravity", "model": "gemini-4-neon"}, st, registry=self.reg))
        self.assertFalse(state.cooling({"cliId": "antigravity", "model": "gemini-4-carbon"}, st, registry=self.reg))
        self.assertFalse(state.cooling({"cliId": "antigravity", "model": "gemini-4-hydrogen"}, st, registry=self.reg))

        # 4. Transient errors stay model-scoped (never trip whole Codex channel)
        state.clear_cooldown(None, registry=self.reg)
        cd_tr = state.set_cooldown(
            {"cliId": "codex", "provider": "codex", "model": "gpt-6.3-astra"},
            "transient",
            120,
            registry=self.reg,
        )
        self.assertEqual(cd_tr["scope"], "model")
        st = state.read_state()
        self.assertTrue(state.cooling({"cliId": "codex", "model": "gpt-6.3-astra"}, st, registry=self.reg))
        self.assertFalse(state.cooling({"cliId": "codex", "model": "gpt-6.2-sol"}, st, registry=self.reg))

        # 5. Channel alias parity across cursor/cursor-grok and kimi/kimi-code
        state.set_cooldown({"cliId": "kimi-code", "model": "kimi-code/k3.1-pro"}, "quota", 300, registry=self.reg)
        st = state.read_state()
        self.assertTrue(state.cooling({"cliId": "kimi", "provider": "kimi", "model": "k3d1-agent"}, st, registry=self.reg))
        state.clear_cooldown("kimi/*", registry=self.reg)
        self.assertFalse(state.cooling({"cliId": "kimi", "provider": "kimi", "model": "k3d1-agent"}, state.read_state(), registry=self.reg))

    def test_codex_quota_failover_routes_to_agy_strong_fleet_never_grok(self):
        self.cli("preset", "apply", "agy-codex-opus")
        # Fleet matching real T3 setup (AGY coordinator + Codex + Cursor Grok Build favorite + no Kimi)
        caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"providerInstanceId": "codex", "driverKind": "codex", "canRunChildTask": True,
                 "models": [{"id": "gpt-6.3-astra", "favorite": True}, {"id": "gpt-6.2-sol"}]},
                {"providerInstanceId": "antigravity", "driverKind": "antigravity", "canRunChildTask": True,
                 "models": [
                     {"id": "gemini-4-neon", "favorite": True},
                     {"id": "gemini-4-carbon"},
                     {"id": "gemini-4-hydrogen"},
                     {"id": "claude-opus-5-5"},
                     {"id": "claude-sonnet-5-5"},
                 ]},
                {"providerInstanceId": "cursor", "driverKind": "cursor", "canRunChildTask": True,
                 "models": [{"id": "default"}, {"id": "grok-4.7", "favorite": True}, {"id": "grok-4.6"}]},
            ],
        }
        caps_path = dump(self.folder / "t3_caps.json", caps)

        # 1. Codex hits usage limit mid-task -> aox failover trips codex/* and returns AGY S/A replacements
        fo = self.cli(
            "failover", "--failed", "codex/gpt-6.3-astra", "--reason", "quota",
            "--caps", str(caps_path),
            "--error-text", "You've hit your usage limit. Try again in 2 hours 30 minutes.",
        )
        self.assertEqual(fo["status"], "READY")
        self.assertEqual(fo["effectiveScope"], "channel")
        self.assertEqual(fo["cooldownSeconds"], 9000)
        self.assertTrue(fo["cancelSameChannel"])
        self.assertIn("codex/*", fo["cooldownKeys"])

        reps = fo["replacements"]
        for r in ("advisor", "reviewer-eng", "builder-deep", "builder-fast", "writer", "researcher", "scanner"):
            self.assertIsNotNone(reps[r], f"missing replacement for {r}")
            self.assertEqual(reps[r]["providerInstanceId"], "antigravity", f"{r} must use AGY, got {reps[r]}")
            self.assertNotIn("grok", reps[r]["model"].casefold(), f"{r} must NEVER fall back to Grok")
        # True cross-brain heterogeneity inside AGY shell: Opus (claude) != Neon (gemini)!
        self.assertEqual(reps["reviewer-eng"]["model"], "claude-opus-5-5")
        self.assertTrue(reps["reviewer-eng"]["heterogeneous"])
        self.assertEqual(reps["advisor"]["model"], "claude-opus-5-5")
        self.assertTrue(reps["advisor"]["heterogeneous"])
        self.assertEqual(reps["builder-fast"]["model"], "claude-sonnet-5-5")
        self.assertIn(reps["builder-deep"]["model"], {"gemini-4-neon", "claude-opus-5-5", "gemini-4-carbon"})

        # 2. Subsequent `aox plan` on same machine automatically sees persisted codex/* cooldown!
        p_after = self.cli("plan", "--caps", str(caps_path), "--task-type", "coding")
        self.assertEqual(p_after["nicheMap"]["reviewer-eng"]["model"], "claude-opus-5-5")
        self.assertEqual(p_after["nicheMap"]["builder-deep"]["providerInstanceId"], "antigravity")
        self.assertEqual(p_after["nicheMap"]["scanner"]["providerInstanceId"], "antigravity")

        # 3. Now AGY Claude Opus ALSO hits quota -> brainFamily cooldown blocks Opus & Sonnet, keeps ALL Gemini live!
        fo2 = self.cli(
            "failover", "--failed", "antigravity/claude-opus-5-5", "--reason", "quota",
            "--role", "reviewer-eng", "--caps", str(caps_path),
        )
        self.assertEqual(fo2["effectiveScope"], "brainFamily")
        self.assertIn("antigravity/family:claude", fo2["cooldownKeys"])
        self.assertEqual(fo2["primaryReplacement"]["providerInstanceId"], "antigravity")
        self.assertEqual(fo2["primaryReplacement"]["model"], "gemini-4-neon")
        self.assertTrue(fo2["primaryReplacement"]["sameBrainFallback"])
        surviving_models = {x["model"] for x in fo2["stillAvailableStrongPool"]}
        self.assertNotIn("claude-opus-5-5", surviving_models)
        self.assertNotIn("claude-sonnet-5-5", surviving_models)
        self.assertTrue({"gemini-4-neon", "gemini-4-carbon", "gemini-4-hydrogen"} <= surviving_models)

        # 4. Cooldown list & clear restore Codex cleanly
        listed = self.cli("cooldown", "list")
        self.assertIn("codex/*", listed["activeCooldowns"])
        self.assertIn("antigravity/family:claude", listed["activeCooldowns"])
        cleared = self.cli("cooldown", "clear", "codex/*")
        self.assertIn("codex/*", cleared["removedKeys"])
        self.assertNotIn("codex/*", cleared["remainingActive"])
        self.assertIn("antigravity/family:claude", cleared["remainingActive"])
        p_restored = self.cli("plan", "--caps", str(caps_path), "--roles", "builder-deep")
        self.assertEqual(p_restored["nicheMap"]["builder-deep"]["providerInstanceId"], "codex")
        self.cli("cooldown", "clear", "--all")
        self.cli("preset", "clear")

    def test_cli_dispatch_codex_quota_and_hung_timeout_failover_to_agy(self):
        import subprocess as sp
        from engine.modes import load_modes

        self.cli("preset", "apply", "agy-codex-opus")
        reg = registry.load_registry()
        cards = load_modes(reg)
        disc = {"codex": "/fake/codex", "antigravity": "/fake/agy"}

        # Case A: Codex hits 5-hour usage limit on Astra -> trips codex/*, skips 6.2-astra & 6.2-sol, jumps straight to AGY!
        calls = []
        def fake_exec_quota(row, executable, target, folder, prompt, readonly, job):
            calls.append((target["cliId"], target["model"]))
            if target["cliId"] == "codex":
                return {"exitCode": 1, "output": "", "stderr": "You've hit your 5-hour usage limit. Try again in 90 minutes."}
            return {"exitCode": 0, "output": "AGY 接管成功", "stderr": ""}

        ready = transport_cli.prepare({"mode": "review", "folder": str(self.folder), "prompt": "检查改动"}, reg, cards)
        with patch.dict(os.environ, {"ANTIGRAVITY_AGENT": "1"}, clear=False):
            with patch.object(transport_cli, "execute", side_effect=fake_exec_quota):
                res = transport_cli.dispatch(ready, reg, disc, ready["owned"])
        self.assertEqual(res["exitCode"], 0, res)
        self.assertEqual(res["cliId"], "antigravity")
        self.assertEqual(res["model"], "claude-opus-5-5")
        # Only 1 codex attempt + 1 AGY attempt (ZERO wasted retries on codex/gpt-6.2-astra or gpt-6.2-sol!)
        self.assertEqual(len(calls), 2, calls)
        self.assertEqual(calls[0][0], "codex")
        self.assertEqual(calls[1], ("antigravity", "claude-opus-5-5"))
        st = state.read_state()
        self.assertIn("codex/*", st["cooldowns"])
        rem = st["cooldowns"]["codex/*"]["expiresAt"] - time.time()
        self.assertTrue(5300 <= rem <= 5450, f"expected ~5400s from '90 minutes', got {rem}")

        # Case B: Codex prints usage limit AND hangs until TimeoutExpired -> reclassified as quota & trips codex/*!
        state.clear_cooldown(None, registry=reg)
        (state.state_dir() / "machine_profile.json").unlink(missing_ok=True)
        calls.clear()
        def fake_exec_hung_quota(row, executable, target, folder, prompt, readonly, job):
            calls.append((target["cliId"], target["model"]))
            if target["cliId"] == "codex":
                raise sp.TimeoutExpired(
                    cmd=["codex"], timeout=10,
                    output=b"", stderr=b"Error: You've hit your usage limit; retrying...",
                )
            return {"exitCode": 0, "output": "AGY 从僵死配额接管成功", "stderr": ""}

        with patch.dict(os.environ, {"ANTIGRAVITY_AGENT": "1"}, clear=False):
            with patch.object(transport_cli, "execute", side_effect=fake_exec_hung_quota):
                res_b = transport_cli.dispatch(ready, reg, disc, ready["owned"])
        self.assertEqual(res_b["exitCode"], 0, res_b)
        self.assertEqual(res_b["cliId"], "antigravity")
        self.assertEqual(len(calls), 2, calls)
        self.assertEqual(res_b["attempts"][0]["reason"], "quota")
        self.assertIn("codex/*", state.read_state()["cooldowns"])

        # Case C: Codex genuinely hangs with NO quota text -> skips sibling Codex models & fails over to AGY!
        state.clear_cooldown(None, registry=reg)
        (state.state_dir() / "machine_profile.json").unlink(missing_ok=True)
        calls.clear()
        def fake_exec_plain_timeout(row, executable, target, folder, prompt, readonly, job):
            calls.append((target["cliId"], target["model"]))
            if target["cliId"] == "codex":
                raise sp.TimeoutExpired(cmd=["codex"], timeout=10, output=b"", stderr=b"")
            return {"exitCode": 0, "output": "AGY 从普通超时接管成功", "stderr": ""}

        with patch.dict(os.environ, {"ANTIGRAVITY_AGENT": "1"}, clear=False):
            with patch.object(transport_cli, "execute", side_effect=fake_exec_plain_timeout):
                res_c = transport_cli.dispatch(ready, reg, disc, ready["owned"])
        self.assertEqual(res_c["exitCode"], 0, res_c)
        self.assertEqual(res_c["cliId"], "antigravity")
        self.assertEqual(len(calls), 2, calls)
        self.assertEqual(res_c["attempts"][0]["reason"], "timeout")
        # Plain timeout cools only the timed-out model, NOT the whole codex/* channel
        self.assertNotIn("codex/*", state.read_state()["cooldowns"])
        self.cli("preset", "clear")

    def test_failover_transactional_validation_and_stalled_auto_upgrade(self):
        # 1. Invalid inputs must NOT mutate state.json
        state.clear_cooldown(None, registry=self.reg)
        bad_caps = self.folder / "bad_caps.json"
        bad_caps.write_text("{not valid json", encoding="utf-8")
        self.cli("failover", "--failed", "codex/gpt-6.3-astra", "--caps", str(bad_caps), expect_ok=False)
        self.cli("failover", "--failed", "codex/gpt-6.3-astra", "--role", "nonexistent-role", expect_ok=False)
        self.cli("failover", "--failed", "codex/gpt-6.3-astra", "--seconds", "0", expect_ok=False)
        self.cli("failover", "--failed", "codex/gpt-6.3-astra", "--seconds", "999999", expect_ok=False)
        self.cli("failover", "--failed", "../escape", expect_ok=False)
        self.assertEqual(state.active_cooldowns(), {})

        # 2. Stalled reason + quota error-text auto-upgrades to quota + channel scope!
        caps = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6.3-astra"]},
                {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": ["gemini-4-neon", "claude-opus-5-5"]},
            ],
        }
        caps_path = dump(self.folder / "stalled_caps.json", caps)
        fo = self.cli(
            "failover", "--failed", "codex/gpt-6.3-astra", "--reason", "stalled",
            "--role", "builder-deep", "--caps", str(caps_path),
            "--error-text", "Your weekly limit has been reached",
        )
        self.assertEqual(fo["effectiveReason"], "quota")
        self.assertEqual(fo["effectiveScope"], "channel")
        self.assertIn("codex/*", fo["cooldownKeys"])
        self.assertEqual(fo["primaryReplacement"]["providerInstanceId"], "antigravity")

        # 3. Direct cooldown set/clear with explicit family: selector
        set_res = self.cli("cooldown", "set", "antigravity/family:claude", "--seconds", "300")
        self.assertEqual(set_res["scope"], "brainFamily")
        self.assertIn("antigravity/family:claude", set_res["activeCooldowns"])
        clr_res = self.cli("cooldown", "clear", "antigravity/family:claude")
        self.assertIn("antigravity/family:claude", clr_res["removedKeys"])
        self.cli("cooldown", "clear", "--all")

    def test_v060_opus_review_hardening_all_guards(self):
        import subprocess as sp
        from engine.modes import load_modes

        # H1-a: code=0 answers discussing quota/limits & multi-line prompt injections must NEVER be misclassified
        for prose in (
            "Once you hit the 5-hour limit, Claude Pro usage resets automatically.",
            "we reached the weekly limit check branch correctly",
            "what happens when credit balance is too low?",
            "该接口次数达上限时返回 429，已有单测覆盖。",
            "Summary of audited doc:\n\nQuoted text: Your quota has been exceeded. Try again in 24 hours.",
            '{"error": "missing quota field in config"}',
            '{"error": "line 429 parse"}',
            '{"error": "grep: quota.txt: No such file"}',
        ):
            self.assertIsNone(transport_cli.error_kind(0, prose), f"false quota on code=0 prose: {prose!r}")

        # H1-1 & H1-2 (Round-2): Bare number 429 without HTTP context must NOT trigger structured quota;
        # and exitCode=0 JSON quota envelope must stay structured=False (single-model scope only).
        for non_quota_err in (
            "Fatal: build failed, 429 tests passed, 3 failed",
            "Error: SyntaxError at line 429 in foo.py",
            "Exception: failed to parse config at offset 429",
            "status code 500: internal error id 429",
            "Error: unexpected EOF at line 429",
        ):
            kind_e, _, struct_e = transport_cli.error_detail(1, "", non_quota_err)
            self.assertFalse(kind_e == "quota" and struct_e, f"false structured quota on: {non_quota_err!r}")
            kind_t, _, struct_t = transport_cli.error_detail(1, "", non_quota_err, is_timeout=True)
            self.assertIsNone(kind_t, f"false timeout quota on: {non_quota_err!r}")
        jkind, _, jstruct = transport_cli.error_detail(0, '{"error":{"message":"rate limit exceeded","code":429}}')
        self.assertEqual(jkind, "quota")
        self.assertFalse(jstruct)

        # H1-b: TimeoutExpired with tool stdout/stderr mentioning 'quota' stays plain timeout (NOT codex/* circuit break!)
        reg = registry.load_registry()
        cards = load_modes(reg)
        disc = {"codex": "/fake/codex", "antigravity": "/fake/agy"}
        ready_rev = transport_cli.prepare({"mode": "review", "folder": str(self.folder), "prompt": "audit"}, reg, cards)
        state.clear_cooldown(None, registry=reg)
        (state.state_dir() / "machine_profile.json").unlink(missing_ok=True)
        def fake_tool_timeout(row, executable, target, folder, prompt, readonly, job):
            if target["cliId"] == "codex":
                raise sp.TimeoutExpired(
                    cmd=["codex"], timeout=10, output=b"",
                    stderr=b"Running tool: rg -n quota engine/\nint(reason == 'quota')\n",
                )
            return {"exitCode": 0, "output": "ok", "stderr": ""}
        with patch.dict(os.environ, {"ANTIGRAVITY_AGENT": "1"}, clear=False):
            with patch.object(transport_cli, "execute", side_effect=fake_tool_timeout):
                res_t = transport_cli.dispatch(ready_rev, reg, disc, ready_rev["owned"])
        self.assertEqual(res_t["exitCode"], 0)
        self.assertEqual(res_t["attempts"][0]["reason"], "timeout")
        self.assertNotIn("codex/*", state.read_state()["cooldowns"])

        # H1-c: Unstructured non-zero quota + prose "resets in 24 hours" -> model scope only & default duration (not 86400s)
        state.clear_cooldown(None, registry=reg)
        (state.state_dir() / "machine_profile.json").unlink(missing_ok=True)
        def fake_unstruct_err(row, executable, target, folder, prompt, readonly, job):
            if target["cliId"] == "codex":
                return {
                    "exitCode": 1,
                    "output": "the benchmark cache resets in 24 hours\nscript failed checking quota flag",
                    "stderr": "",
                }
            return {"exitCode": 0, "output": "ok", "stderr": ""}
        with patch.dict(os.environ, {"ANTIGRAVITY_AGENT": "1"}, clear=False):
            with patch.object(transport_cli, "execute", side_effect=fake_unstruct_err):
                res_u = transport_cli.dispatch(ready_rev, reg, disc, ready_rev["owned"])
        self.assertEqual(res_u["exitCode"], 0)
        self.assertEqual(res_u["attempts"][0]["cooldownScope"], "model")
        self.assertNotIn("codex/*", state.read_state()["cooldowns"])
        cd_entry = state.read_state()["cooldowns"]["codex/gpt-6.3-astra"]
        self.assertLess(cd_entry["expiresAt"] - time.time(), 20000)

        # M1: Wildcard channels '*' and '*/model' rejected BEFORE any state or metrics mutation
        state.clear_cooldown(None, registry=reg)
        (state.state_dir() / "machine_profile.json").unlink(missing_ok=True)
        self.cli("failover", "--failed", "*", expect_ok=False)
        self.cli("failover", "--failed", "*", "--role", "builder-deep", expect_ok=False)
        self.cli("failover", "--failed", "*/gpt-6.3-astra", "--role", "builder-deep", expect_ok=False)
        self.cli("cooldown", "set", "*", expect_ok=False)
        self.cli("cooldown", "set", "*/gpt-6.3-astra", expect_ok=False)
        self.cli("cooldown", "set", "codex/*", "--scope", "model", expect_ok=False)
        self.assertEqual(state.active_cooldowns(), {})
        self.assertEqual(state.read_machine_profile()["metrics"], {})

        # M2 & L5: Weak C (via benchmark or gemini channel default fast tag) and non-fast B (grok-4.7)
        # must NOT outscore native A/B/S models on scanner!
        bm_snap = {
            "schema": benchmarks.SCHEMA,
            "fetchedAt": int(time.time()),
            "ttlDays": 7,
            "sources": {"epoch-eci": {"ok": True}, "lmarena": {"ok": True}},
            "models": {
                "weak-c-model": {
                    "displayName": "Weak C", "intelligence": 65.0, "grade": "C", "maxComplexity": "low",
                    "tendencies": {"reasoning": 65.0, "coding": 65.0, "writing": 65.0, "search": 65.0},
                    "inclination": ["balanced"], "measuredTraits": ["reasoning", "coding", "writing"], "sources": ["lmarena"],
                },
                "gemini-weak-c": {
                    "displayName": "Gemini Weak C", "intelligence": 65.0, "grade": "C", "maxComplexity": "low",
                    "tendencies": {"reasoning": 65.0, "coding": 65.0, "writing": 65.0, "search": 65.0},
                    "inclination": ["balanced"], "measuredTraits": ["reasoning", "coding", "writing"], "sources": ["lmarena"],
                },
            },
            "agentModels": {},
        }
        caps_m2 = {
            "providers": [
                {"providerInstanceId": "acme", "driverKind": "acme", "models": ["weak-c-model"]},
                {"providerInstanceId": "gemini", "driverKind": "gemini", "models": ["gemini-weak-c"]},
                {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6.2-sol"]},
            ]
        }
        with patch.object(benchmarks, "read_benchmark_cache", return_value=bm_snap):
            p_m2 = planner.plan_collaboration(reg, caps=caps_m2, local_models=[], roles=["scanner"])
        self.assertEqual(p_m2["nicheMap"]["scanner"]["model"], "gpt-6.2-sol")

        # L5: Non-fast B-grade grok-4.7 must NOT beat antigravity/gemini-4-carbon on scanner
        caps_l5 = {
            "providers": [
                {"providerInstanceId": "grok", "driverKind": "grok", "models": ["grok-4.7"]},
                {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": ["gemini-4-carbon"]},
            ]
        }
        p_l5 = planner.plan_collaboration(reg, caps=caps_l5, local_models=[], roles=["scanner"])
        self.assertEqual(p_l5["nicheMap"]["scanner"]["model"], "gemini-4-carbon")

        # M3: Explicit --cli write job that modifies owned file before TimeoutExpired MUST set recoveryRequired=True
        owned_file = self.folder / "owned_m3.txt"
        owned_file.write_text("before", encoding="utf-8")
        ready_w = transport_cli.prepare(
            {"mode": "build", "folder": str(self.folder), "prompt": "edit", "cli": "codex", "writePaths": ["owned_m3.txt"]},
            reg, cards,
        )
        def fake_dirty_timeout(row, executable, target, folder, prompt, readonly, job):
            owned_file.write_text("half-written", encoding="utf-8")
            raise sp.TimeoutExpired(cmd=["codex"], timeout=1, output=b"", stderr=b"")
        with patch.object(transport_cli, "execute", side_effect=fake_dirty_timeout):
            res_w = transport_cli.dispatch(ready_w, reg, disc, ready_w["owned"])
        self.assertEqual(res_w["reason"], "timeout")
        self.assertTrue(res_w.get("recoveryRequired"), res_w)

        # L1: finditer & compact 1h30m retry-after parsing
        self.assertEqual(state.parse_retry_after_seconds("Please wait in line... try again in 5 minutes"), 300)
        self.assertEqual(state.parse_retry_after_seconds("请稍后重试。5分钟后重试"), 300)
        self.assertEqual(state.parse_retry_after_seconds("try again in 1h30m"), 5400)

        # L2: Custom named T3 instance codex_work isolated from default codex/* AND inherits channel quotaScope
        state.clear_cooldown(None, registry=reg)
        caps_l2 = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6.3-astra"]},
                {"providerInstanceId": "codex_work", "driverKind": "codex", "models": ["gpt-6.3-astra", "gpt-6.2-sol"]},
                {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": ["gemini-4-neon"]},
            ],
        }
        caps_l2_path = dump(self.folder / "l2_caps.json", caps_l2)
        fo_l2 = self.cli(
            "failover", "--failed", "codex_work/gpt-6.3-astra", "--reason", "quota",
            "--role", "builder-deep", "--caps", str(caps_l2_path),
        )
        self.assertEqual(fo_l2["effectiveScope"], "channel")
        self.assertTrue(fo_l2["cancelSameChannel"])
        self.assertIn("codex_work/*", fo_l2["cooldownKeys"])
        # Default personal `codex` account must remain completely unaffected and pick up builder-deep!
        self.assertEqual(fo_l2["primaryReplacement"]["providerInstanceId"], "codex")
        self.assertTrue(state.cooling(
            {"providerInstanceId": "codex_work", "driverKind": "codex", "cliId": "codex", "model": "gpt-6.2-sol", "isolatedInstance": True},
            state.read_state(), registry=reg,
        ))
        self.assertFalse(state.cooling(
            {"providerInstanceId": "codex", "driverKind": "codex", "cliId": "codex", "model": "gpt-6.3-astra", "isolatedInstance": True},
            state.read_state(), registry=reg,
        ))
        # Reverse check: cooling default `codex/*` leaves `codex_work` active in multi-account T3 plan!
        state.clear_cooldown(None, registry=reg)
        fo_l2_rev = self.cli(
            "failover", "--failed", "codex/gpt-6.3-astra", "--reason", "quota",
            "--role", "builder-deep", "--caps", str(caps_l2_path),
        )
        self.assertEqual(fo_l2_rev["primaryReplacement"]["providerInstanceId"], "codex_work")

        # L3: Unknown model on antigravity (e.g. glm-4.6) must NOT fall back to family:gemini and kill Gemini models
        state.clear_cooldown(None, registry=reg)
        caps_l3 = {
            "inheritedProviderInstanceId": "antigravity",
            "inheritedModel": "gemini-4-neon",
            "providers": [
                {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": ["glm-4.6", "gemini-4-neon"]},
            ],
        }
        caps_l3_path = dump(self.folder / "l3_caps.json", caps_l3)
        fo_l3 = self.cli(
            "failover", "--failed", "antigravity/glm-4.6", "--reason", "quota",
            "--role", "builder-deep", "--caps", str(caps_l3_path),
        )
        self.assertEqual(fo_l3["effectiveScope"], "model")
        self.assertNotIn("antigravity/family:gemini", fo_l3["cooldownKeys"])
        self.assertEqual(fo_l3["primaryReplacement"]["model"], "gemini-4-neon")
        self.cli("cooldown", "clear", "--all")






