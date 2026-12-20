"""Tests for 3-state half-open circuit breaker, exact reset-time parser, symmetric events, live sensors, and observe."""
import datetime
import json
import subprocess
import time
import unittest
from unittest.mock import patch

from test_kernel_and_guardrails import BaseFixture, write
from engine import local_config, observe, registry, state, telemetry


class TestCircuitBreakerTelemetryAndObserve(BaseFixture):
    def test_reset_time_parser_relative_and_absolute_clock(self):
        # Fixed reference: 2026-12-20 14:00:00 UTC
        ref_utc = datetime.datetime(2026, 12, 20, 14, 0, 0, tzinfo=datetime.timezone.utc).timestamp()

        # Relative durations
        self.assertEqual(state.parse_retry_after("Rate limit reached. Try again in 15 minutes.", now=ref_utc), (900, "relative"))
        self.assertEqual(state.parse_retry_after("2小时30分钟后恢复", now=ref_utc), (9000, "relative"))
        self.assertEqual(state.parse_retry_after("Retry-After: 45m", now=ref_utc), (2700, "relative"))

        # Absolute UTC clock times (same day, next day rollover, and 2-minute clock-skew guard!)
        self.assertEqual(state.parse_retry_after("You've hit your usage limit. Try again at 2:15 PM UTC.", now=ref_utc), (900, "clock"))
        self.assertEqual(state.parse_retry_after("Usage limit resets at 14:30 UTC", now=ref_utc), (1800, "clock"))
        self.assertEqual(state.parse_retry_after("Resets Dec 20, 12:00 PM UTC", now=ref_utc), (79200, "clock"))
        # 1 minute in the past -> clock skew guard returns 60s instead of locking for 24h!
        self.assertEqual(state.parse_retry_after("Try again at 13:59 UTC", now=ref_utc), (60, "clock"))
        # Midnight wrap clock skew: 00:00:30 UTC seeing "23:59 UTC" (-90s) -> 60s, NOT 86310s!
        ref_midnight = datetime.datetime(2026, 12, 21, 0, 0, 30, tzinfo=datetime.timezone.utc).timestamp()
        self.assertEqual(state.parse_retry_after("Try again at 23:59 UTC", now=ref_midnight), (60, "clock"))
        # Bare integer must NEVER match as clock time
        self.assertEqual(state.parse_retry_after("Error at 429 in parser", now=ref_utc), (None, None))

    def test_three_state_breaker_progressive_backoff_canary_and_symmetric_recovery(self):
        reg = registry.load_registry(policy=False)
        t0 = 1_800_000_000.0
        codex_a = {"cliId": "codex", "provider": "codex", "model": "gpt-6.3-astra"}
        codex_b = {"cliId": "codex", "provider": "codex", "model": "gpt-6.2-sol"}

        # 1. Timeout / stalled MUST only trip short 3-minute MODEL-scoped backoff, NEVER freeze the whole account!
        state.record_event("codex/gpt-6.3-astra", "timeout", registry=reg, now=t0)
        b_a = state.breaker_status(codex_a, registry=reg, now=t0 + 10)
        b_b = state.breaker_status(codex_b, registry=reg, now=t0 + 10)
        self.assertEqual(b_a["state"], "open")
        self.assertEqual(b_a["scope"], "model")
        self.assertLessEqual(b_a["retryAfterSec"], 180)
        self.assertEqual(b_b["state"], "closed")

        # 2. Prior timeout MUST NOT inflate subsequent first quota strike (stays 900s, NOT 1800s!)
        ev1 = state.record_event("codex/gpt-6.3-astra", "quota", registry=reg, now=t0 + 20)
        self.assertEqual(ev1["breaker"]["scope"], "channel")
        self.assertEqual(ev1["breaker"]["strikes"], 1)
        self.assertEqual(ev1["breaker"]["softSeconds"], 900)
        self.assertEqual(state.breaker_status(codex_b, registry=reg, now=t0 + 100)["state"], "open")

        # 3. After 15m (900s) -> automatically transitions to HALF_OPEN (single-flight canary trial!)
        t_half = t0 + 20 + 905
        half = state.breaker_status(codex_b, registry=reg, now=t_half)
        self.assertEqual(half["state"], "half_open")
        self.assertFalse(half["canaryBusy"])

        # H5: Non-positive / non-finite canary lease TTL must be rejected!
        for bad_ttl in (0, -10, float("nan"), True):
            with self.assertRaises(ValueError):
                state.acquire_canary_lease(codex_b, owner="bad", registry=reg, ttl=bad_ttl, now=t_half)

        # First canary acquires lease whose TTL extends BEYOND original expiresAt (H5);
        # second concurrent caller MUST remain blocked past original expiresAt!
        short_exp = t_half + 10
        state.update_state(
            lambda s: [e.update(expiresAt=short_exp) for e in s["breakers"].values()],
            now=t_half,
        )
        l1 = state.acquire_canary_lease(codex_b, owner="worker-1", registry=reg, ttl=300.0, now=t_half)
        self.assertTrue(l1["granted"])
        # Even at short_exp + 50 (past original expiresAt!), active lease keeps canaryBusy=True!
        l2 = state.acquire_canary_lease(codex_a, owner="worker-2", registry=reg, now=short_exp + 50)
        self.assertFalse(l2["granted"])
        self.assertTrue(state.breaker_status(codex_a, registry=reg, now=short_exp + 50)["canaryBusy"])
        self.assertTrue(state.active_breakers(now=short_exp + 50))
        state.release_canary_lease(l1["matchedKeys"], owner="worker-1", now=t_half + 2)

        # 4. If canary fails again with quota -> ladder advances to 30m (1800s)!
        ev2 = state.record_event("codex/gpt-6.3-astra", "quota", registry=reg, now=t_half + 5)
        self.assertEqual(ev2["breaker"]["strikes"], 2)
        self.assertEqual(ev2["breaker"]["softSeconds"], 1800)

        # 5. Fresher explicit shorter reset time SHORTENS BOTH codex/* AND stale codex/gpt-6.3-astra!
        ev_short = state.record_event(
            "codex/gpt-6.2-sol", "quota", error_text="Rate limit reached. Try again in 5 minutes.", registry=reg, now=t_half + 10
        )
        self.assertEqual(ev_short["breaker"]["softSeconds"], 300)
        self.assertTrue(ev_short["breaker"]["explicitReset"])
        self.assertLessEqual(state.breaker_status(codex_a, registry=reg, now=t_half + 15)["retryAfterSec"], 300)
        self.assertLessEqual(state.breaker_status(codex_b, registry=reg, now=t_half + 15)["retryAfterSec"], 300)

        # M6: Invalid seconds MUST raise BEFORE consuming event_id, and dedup MUST work past 205 events!
        with self.assertRaises(ValueError):
            state.record_event("codex/gpt-6.2-sol", "quota", seconds=-5, event_id="ev-reuse-ok", registry=reg, now=t_half + 18)
        ok_after_err = state.record_event("codex/gpt-6.2-sol", "quota", seconds=300, event_id="ev-reuse-ok", registry=reg, now=t_half + 19)
        self.assertFalse(ok_after_err["deduplicated"])

        dup1 = state.record_event("codex/gpt-6.2-sol", "quota", event_id="ev-dup-1", registry=reg, now=t_half + 20)
        # Insert 210 filler events to verify dedup scans beyond the old 200-line slice!
        for idx in range(210):
            state.record_event("antigravity/gemini-4-neon", "success", event_only=True, registry=reg, now=t_half + 20.001 + idx * 0.001)
        dup2 = state.record_event("codex/gpt-6.2-sol", "quota", event_id="ev-dup-1", registry=reg, now=t_half + 25)
        self.assertFalse(dup1["deduplicated"])
        self.assertTrue(dup2["deduplicated"])
        self.assertEqual(state.breaker_status(codex_b, registry=reg, now=t_half + 26)["strikes"], dup1["breaker"]["strikes"])

        # Native host CLI health lease / release
        leased = self.cli_json("health", "lease", "codex/gpt-6.2-sol", "--owner", "t3-1", expect_ok=False)  # still open
        self.assertEqual(leased.returncode, 1)

        # 6. ANY verified success immediately heals BOTH model and channel/* breakers!
        rec_ok = state.record_event("codex/gpt-6.2-sol", "success", task_tag="review", quality=5, registry=reg, now=t_half + 320)
        self.assertEqual(rec_ok["breaker"]["action"], "recovered")
        self.assertEqual(state.breaker_status(codex_a, registry=reg, now=t_half + 325)["state"], "closed")
        self.assertEqual(state.breaker_status(codex_b, registry=reg, now=t_half + 325)["state"], "closed")

    def test_brain_family_scope_isolation_and_time_decayed_track_record(self):
        reg = registry.load_registry(policy=False)
        t0 = 1_800_000_000.0
        agy_opus = {"cliId": "antigravity", "provider": "antigravity", "model": "claude-opus-5-5"}
        agy_neon = {"cliId": "antigravity", "provider": "antigravity", "model": "gemini-4-neon"}

        # Antigravity Claude quota trips ONLY family:claude, leaving Gemini 100% healthy!
        state.record_event("antigravity/claude-opus-5-5", "quota", registry=reg, now=t0)
        self.assertEqual(state.breaker_status(agy_opus, registry=reg, now=t0 + 5)["state"], "open")
        self.assertEqual(state.breaker_status(agy_neon, registry=reg, now=t0 + 5)["state"], "closed")

        # 7-day half-life time decay: 2 old failures 14 days ago + 2 fresh successes -> high reliability!
        old_ts = t0 - 14 * 86400
        state.record_event("codex/gpt-6.3-astra", "error", task_tag="coding", registry=reg, now=old_ts)
        state.record_event("codex/gpt-6.3-astra", "error", task_tag="coding", registry=reg, now=old_ts + 60)
        # Quota hits are capacity events and must NOT reduce reliability score!
        state.record_event("codex/gpt-6.3-astra", "quota", task_tag="coding", registry=reg, now=t0 - 1000)
        state.record_event("codex/gpt-6.3-astra", "success", task_tag="coding", quality=5, registry=reg, now=t0)
        state.record_event("codex/gpt-6.3-astra", "success", task_tag="coding", quality=4, registry=reg, now=t0 + 10)

        # Corrupt UTF-8 + non-numeric ts + unhashable outcome:[] (M7) MUST NEVER crash summarize_track_record!
        with state.events_path().open("ab") as fh:
            fh.write(
                b'{"ts":"unknown","target":"codex/x","outcome":"success"}\n'
                b'{"ts":1800000000,"target":"codex/y","outcome":[]}\n'
                b'\xff\xfeinvalid\n'
            )
        summary = state.summarize_track_record(half_life_days=7.0, now=t0 + 20)
        rec = summary["codex/gpt-6.3-astra"]
        self.assertEqual(rec["calls"], 5)
        self.assertGreater(rec["decayedReliability"], 0.70)
        self.assertAlmostEqual(rec["avgQuality"], 4.5, places=1)
        self.assertIn("coding", rec["byTag"])

    def test_pluggable_live_quota_sensor_auto_heals_and_syncs_idempotently(self):
        reg = registry.load_registry(policy=False)
        t0 = 1_800_000_000.0
        sensor_path = self.base / "live_quota.json"
        local_config.set_quota_sensor("keeper", str(sensor_path), ttl_seconds=600)

        # 1. Codex quota at t0, THEN model B timeout at t0+35; sensor observed at t0+30 (68% remaining)
        #    MUST move quota to half_open (canary ready) WITHOUT clearing model B's newer timeout!
        state.record_event("codex/gpt-6.3-astra", "quota", registry=reg, now=t0)
        state.record_event("codex/gpt-6.2-sol", "timeout", registry=reg, now=t0 + 35)

        write(
            sensor_path,
            json.dumps({
                "observedAt": t0 + 30,
                "channels": {
                    "codex": {"remainingPct": 68, "resetsAt": t0 + 18000},
                    "grok": {"remainingPct": 0},  # 0% without resetsAt -> short 15m backoff!
                    "antigravity": {
                        "families": {
                            "gemini": {"remainingPct": 90, "resetsAt": t0 + 14000},
                            "claude": {"remainingPct": 0, "resetsAt": t0 + 65},  # short 25s edge check
                        }
                    },
                },
            }),
        )
        res = telemetry.probe_channels(active=False, registry=reg, now=t0 + 40)
        self.assertIn("codex/*", res["reconciled"]["healedToHalfOpen"])
        # Quota moved to half_open (canary ready), while newer model B timeout stays open!
        self.assertEqual(state.breaker_status({"cliId": "codex", "model": "gpt-6.3-astra"}, registry=reg, now=t0 + 45)["state"], "half_open")
        self.assertEqual(state.breaker_status({"cliId": "codex", "model": "gpt-6.2-sol"}, registry=reg, now=t0 + 45)["reason"], "timeout")
        # Grok 0% with no resetsAt gets short 15m backoff
        self.assertEqual(state.breaker_status({"cliId": "grok", "model": "grok-4.7"}, registry=reg, now=t0 + 45)["state"], "open")

        # Antigravity Claude family synced with 25s remaining (clamped to 60s), repeated reads stay strictly idempotent!
        agy_c = state.breaker_status({"cliId": "antigravity", "model": "claude-opus-5-5"}, registry=reg, now=t0 + 45)
        self.assertEqual(agy_c["state"], "open")
        self.assertEqual(agy_c["strikes"], 1)
        res2 = telemetry.probe_channels(active=False, registry=reg, now=t0 + 50)
        res3 = telemetry.probe_channels(active=False, registry=reg, now=t0 + 55)
        self.assertEqual(res2["reconciled"]["synced"], [])
        self.assertEqual(res3["reconciled"]["synced"], [])
        self.assertEqual(state.breaker_status({"cliId": "antigravity", "model": "claude-opus-5-5"}, registry=reg, now=t0 + 55)["strikes"], 1)

        # M5: Stale 0% sensor reading OLDER than a fresher explicit reset (4500s) MUST NOT overwrite it!
        state.record_event("codex/gpt-6.3-astra", "quota", seconds=4500, registry=reg, now=t0 + 700)
        stale_zero_res = state.reconcile_quota_reading(
            "codex", remaining_pct=0, resets_at=t0 + 1901, observed_at=t0 + 650, source="old-sensor", registry=reg, now=t0 + 710
        )
        self.assertEqual(stale_zero_res["synced"], [])
        self.assertGreater(state.breaker_status({"cliId": "codex", "model": "gpt-6.3-astra"}, registry=reg, now=t0 + 710)["retryAfterSec"], 4000)

        # Stale sensor (>600s old) must NOT falsely heal a fresh trip!
        res_stale = telemetry.probe_channels(active=False, registry=reg, now=t0 + 710)
        self.assertEqual(res_stale["reconciled"]["healedToHalfOpen"], [])
        self.assertEqual(state.breaker_status({"cliId": "codex", "model": "gpt-6.3-astra"}, registry=reg, now=t0 + 710)["state"], "open")

        # H6 & H7: Real subprocess-boundary simulation (mocking subprocess.Popen, NOT _active_cli_probe!):
        # - Policy-forbidden claude skipped
        # - Codex driverModelAllowlist enforces explicit allowlisted model `-m gpt-allowed` (and empty allowlist skips!)
        # - AGY `usage --json` with TWO Claude groups (0% + 20%) MUST conservatively stay 0% & NOT heal antigravity/family:claude!
        # - AGY `usage --json` with NO valid remainingPct MUST return ok=False!
        state.record_event("antigravity/claude-opus-5-5", "quota", seconds=3600, registry=reg, now=t0 + 715)
        pol_reg = registry.load_registry(policy=False)
        pol_reg["policies"]["forbiddenCliIds"] = ["claude"]
        pol_reg["policies"]["driverModelAllowlist"] = {"codex": ["gpt-allowed"], "grok": []}

        seen_argvs = []

        class _FakeProc:
            def __init__(self, argv):
                self.argv = argv
                seen_argvs.append(list(argv))
                self.returncode = 0
                self.pid = 99999

            def communicate(self, timeout=None):
                if self.argv[0] == "/bin/agy":
                    # Two Claude groups: 0% and 20% -> conservative min MUST stay 0%!
                    payload = {
                        "observedAt": t0 + 720,
                        "groups": [
                            {"name": "Claude Opus", "remainingPct": 0, "resetsAt": t0 + 4000},
                            {"name": "Claude Sonnet", "remainingPct": 20, "resetsAt": t0 + 4000},
                            {"name": "Gemini Pro", "remainingPct": 85, "resetsAt": t0 + 4000},
                        ],
                    }
                    return json.dumps(payload).encode("utf-8"), b""
                if self.argv[0] == "/bin/codex":
                    raise subprocess.TimeoutExpired(self.argv, timeout)
                return b"OK", b""

        with patch.object(
            telemetry,
            "discover_clis",
            return_value={"claude": "/bin/claude", "antigravity": "/bin/agy", "codex": "/bin/codex", "grok": "/bin/grok"},
        ), patch.object(telemetry.subprocess, "Popen", side_effect=lambda argv, **kw: _FakeProc(argv)), patch.object(
            telemetry, "kill_tree", lambda proc: None
        ):
            p_out = telemetry.probe_channels(["claude", "grok", "antigravity", "codex"], active=True, registry=pol_reg, now=t0 + 720)
        by_ch = {r["channel"]: r for r in p_out["activeProbes"]}
        self.assertTrue(by_ch["claude"]["skipped"])
        self.assertIn("policy", by_ch["claude"]["reason"])
        self.assertTrue(by_ch["grok"]["skipped"])  # empty allowlist skipped!
        self.assertIn("empty", by_ch["grok"]["reason"])
        self.assertEqual(by_ch["codex"]["outcome"], "timeout")
        # Verify Codex probe actually received explicit `-m gpt-allowed`!
        codex_argvs = [a for a in seen_argvs if a and a[0] == "/bin/codex"]
        self.assertEqual(len(codex_argvs), 1)
        self.assertIn("-m", codex_argvs[0])
        self.assertIn("gpt-allowed", codex_argvs[0])
        # Verify AGY Claude stayed OPEN (NOT healed by 20% second group!)
        self.assertEqual(by_ch["antigravity"]["parsed"]["antigravity"]["families"]["claude"]["remainingPct"], 0.0)
        self.assertEqual(
            state.breaker_status({"cliId": "antigravity", "model": "claude-opus-5-5"}, registry=pol_reg, now=t0 + 725)["state"],
            "open",
        )

        # H5: Sensor 0% -> 20% refresh AND runtime trip_breaker MUST NOT wipe active lease,
        # AND active inference probe MUST be skipped even while entry is 'open' if lease A is still active!
        state.reconcile_quota_reading("grok", remaining_pct=0, observed_at=t0 + 1000, source="s", registry=reg, now=t0 + 1000)
        state.reconcile_quota_reading("grok", remaining_pct=20, observed_at=t0 + 1010, source="s", registry=reg, now=t0 + 1010)
        la = state.acquire_canary_lease({"cliId": "grok", "model": "grok-4.7"}, owner="A", registry=reg, ttl=300.0, now=t0 + 1011)
        self.assertTrue(la["granted"])
        state.reconcile_quota_reading("grok", remaining_pct=0, observed_at=t0 + 1020, source="s", registry=reg, now=t0 + 1020)
        # While entry is re-closed to 'open' at t=1021, inference probe MUST STILL see canaryBusy and skip!
        self.assertTrue(state.breaker_status({"cliId": "grok", "model": "grok-4.7"}, registry=reg, now=t0 + 1021)["canaryBusy"])
        with patch.object(telemetry, "discover_clis", return_value={"grok": "/bin/grok"}), patch.object(
            telemetry.subprocess, "Popen", side_effect=AssertionError("open-with-active-lease probe MUST NOT spawn!")
        ):
            p_open_busy = telemetry.probe_channels(["grok"], active=True, registry=reg, now=t0 + 1021)
        self.assertTrue(p_open_busy["activeProbes"][0]["skipped"])
        self.assertIn("canary_busy", p_open_busy["activeProbes"][0]["reason"])
        # Another runtime trip_breaker MUST ALSO preserve A's active canary lease!
        state.trip_breaker({"cliId": "grok", "model": "grok-4.7"}, "quota", registry=reg, now=t0 + 1025)
        self.assertTrue(state.breaker_status({"cliId": "grok", "model": "grok-4.7"}, registry=reg, now=t0 + 1026)["canaryBusy"])
        state.reconcile_quota_reading("grok", remaining_pct=20, observed_at=t0 + 1030, source="s", registry=reg, now=t0 + 1030)
        lb = state.acquire_canary_lease({"cliId": "grok", "model": "grok-4.7"}, owner="B", registry=reg, ttl=300.0, now=t0 + 1031)
        self.assertFalse(lb["granted"], "Active canary lease A must survive sensor 0%/20% AND trip_breaker refresh!")

        # M3 direct entry: reconcile_live_quota / reconcile_quota_reading MUST reject remainingPct=200 / -1 / NaN!
        state.record_event("grok/grok-4.7", "quota", seconds=3600, registry=reg, now=t0 + 1035)
        for bad_pct in (200, -5, float("nan"), True):
            r_bad = telemetry.reconcile_live_quota(
                {"channels": {"grok": {"remainingPct": bad_pct, "observedAt": t0 + 1040, "stale": False, "source": "bad"}}},
                registry=reg,
                now=t0 + 1041,
            )
            self.assertEqual(r_bad["healedToHalfOpen"], [])
            self.assertEqual(r_bad["synced"], [])
        self.assertEqual(state.breaker_status({"cliId": "grok", "model": "grok-4.7"}, registry=reg, now=t0 + 1042)["state"], "open")

        # M5: After positive healing at t=1050, an older 0% reading (observed_at=1035 < 1050) MUST NOT re-lock!
        state.reconcile_quota_reading("kimi", remaining_pct=0, observed_at=t0 + 1020, source="s", registry=reg, now=t0 + 1020)
        state.reconcile_quota_reading("kimi", remaining_pct=20, observed_at=t0 + 1050, source="s", registry=reg, now=t0 + 1050)
        self.assertEqual(state.breaker_status({"cliId": "kimi", "model": "kimi-k3-pro"}, registry=reg, now=t0 + 1051)["state"], "half_open")
        old_zero = state.reconcile_quota_reading("kimi", remaining_pct=0, observed_at=t0 + 1035, source="s", registry=reg, now=t0 + 1055)
        self.assertEqual(old_zero["synced"], [])
        self.assertEqual(state.breaker_status({"cliId": "kimi", "model": "kimi-k3-pro"}, registry=reg, now=t0 + 1056)["state"], "half_open")

        # Opus H1 & M4: Real AITFBOYS Keeper usage-limits.json format!
        # - Antigravity flat windows[] grouped by label ("Claude · 5 小时" = 0%, "Gemini · 5 小时" = 90%):
        #   MUST lock ONLY antigravity/family:claude and NEVER create antigravity/* or freeze Gemini!
        # - Per-provider stale_fallback on Codex MUST NOT falsely heal an open Codex breaker!
        # - Unlabeled AGY windows ("额度组 1") MUST NOT create antigravity/*!
        state.recover_breaker("*", registry=reg, now=t0 + 1100)
        state.record_event("codex/gpt-6.3-astra", "quota", seconds=3600, registry=reg, now=t0 + 1100)
        keeper_path = write(
            self.base / "keeper_usage_limits.json",
            json.dumps({
                "schemaVersion": 1,
                "checkedAt": t0 + 1120,
                "providers": [
                    {
                        "provider": "antigravity",
                        "status": "ok",
                        "source": "live_probe",
                        "checkedAt": t0 + 1120,
                        "windows": [
                            {"id": "agy-1-1", "kind": "session", "label": "Claude and GPT models · 5 小时", "usedPercent": 100, "resetsAt": t0 + 5000},
                            {"id": "agy-2-2", "kind": "session", "label": "Gemini Models · 5 小时", "usedPercent": 10, "resetsAt": t0 + 5000},
                            {"id": "agy-3-3", "kind": "session", "label": "AI Credits · 5 小时", "usedPercent": 100, "resetsAt": t0 + 5000},
                        ],
                    },
                    {
                        "provider": "codex",
                        "status": "stale_fallback",
                        "stale": True,
                        "checkedAt": t0 + 1000,
                        "windows": [{"id": "primary", "kind": "session", "label": "5 小时", "usedPercent": 5}],
                    },
                    {
                        "provider": "grok",
                        "status": "probe_failed",
                        "checkedAt": t0 + 1120,
                        "windows": [],
                    },
                ],
            }),
        )
        local_config.remove_quota_sensor("keeper")
        local_config.set_quota_sensor("real-keeper", str(keeper_path), ttl_seconds=600)
        k_res = telemetry.probe_channels(active=False, registry=reg, now=t0 + 1125)
        self.assertNotIn("antigravity/*", state.active_breakers(now=t0 + 1125))
        self.assertEqual(state.breaker_status({"cliId": "antigravity", "model": "claude-opus-5-5"}, registry=reg, now=t0 + 1125)["state"], "open")
        self.assertEqual(state.breaker_status({"cliId": "antigravity", "model": "gemini-4-neon"}, registry=reg, now=t0 + 1125)["state"], "closed")
        self.assertEqual(k_res["liveQuota"]["channels"]["antigravity"]["families"]["gemini"]["remainingPct"], 90.0)
        self.assertEqual(state.breaker_status({"cliId": "codex", "model": "gpt-6.3-astra"}, registry=reg, now=t0 + 1125)["state"], "open")
        local_config.remove_quota_sensor("real-keeper")

        # Codex H6 & H5 & M3: Model-level permanent disabled skips inference probe; active half-open lease skips probe;
        # out-of-range remainingPct=200 / NaN rejected (ok=False) and does NOT wake Claude breaker!
        local_config.set_interface_status("codex/gpt-allowed", "disabled", reason="model-off", registry=pol_reg)
        with patch.object(telemetry, "discover_clis", return_value={"codex": "/bin/codex", "grok": "/bin/grok"}), patch.object(
            telemetry.subprocess, "Popen", side_effect=AssertionError("disabled model probe must NEVER spawn!")
        ):
            p_dis = telemetry.probe_channels(["codex"], active=True, registry=pol_reg, now=t0 + 1130)
        self.assertTrue(p_dis["activeProbes"][0]["skipped"])
        self.assertIn("disabled", p_dis["activeProbes"][0]["reason"])
        local_config.clear_interface_status("codex/gpt-allowed", registry=pol_reg)

        # Inference probe respects active half-open canary lease (H5)
        state.reconcile_quota_reading("codex", remaining_pct=50, observed_at=t0 + 1140, source="s", registry=pol_reg, now=t0 + 1140)
        c_lease = state.acquire_canary_lease({"cliId": "codex", "model": "gpt-allowed"}, owner="worker-x", registry=pol_reg, ttl=300.0, now=t0 + 1141)
        self.assertTrue(c_lease["granted"])
        with patch.object(telemetry, "discover_clis", return_value={"codex": "/bin/codex"}), patch.object(
            telemetry.subprocess, "Popen", side_effect=AssertionError("canary-busy probe must NEVER spawn!")
        ):
            p_busy = telemetry.probe_channels(["codex"], active=True, registry=pol_reg, now=t0 + 1142)
        self.assertTrue(p_busy["activeProbes"][0]["skipped"])
        self.assertIn("canary_busy", p_busy["activeProbes"][0]["reason"])
        state.release_canary_lease(c_lease["matchedKeys"], owner="worker-x", now=t0 + 1143)

        # H7 + M3: AGY usage JSON with out-of-range (200) or missing remainingPct MUST fail (ok=False) and NOT wake Claude!
        class _BadPctAgyProc:
            def __init__(self, payload):
                self.payload = payload
                self.returncode = 0
                self.pid = 99998
            def communicate(self, timeout=None):
                return self.payload.encode("utf-8"), b""

        for bad_json in (
            json.dumps({"groups": [{"name": "Claude", "status": "ok"}]}),
            json.dumps({"groups": [{"name": "Claude", "remainingPct": 200}]}),
            '{"groups":[{"name":"Claude","remainingPct":NaN}]}',
        ):
            with patch.object(telemetry.subprocess, "Popen", return_value=_BadPctAgyProc(bad_json)):
                bad_agy = telemetry._active_cli_probe("antigravity", "/bin/agy", registry=pol_reg, now=t0 + 1150)
            self.assertFalse(bad_agy["ok"], bad_json)
        self.assertEqual(state.breaker_status({"cliId": "antigravity", "model": "claude-opus-5-5"}, registry=pol_reg, now=t0 + 1151)["state"], "open")

    def test_observe_honest_facts_isolated_instances_and_host_hints(self):
        reg = registry.load_registry(policy=False)
        t0 = 1_800_000_000.0
        # Personal codex/* marked no_quota in local_config MUST NOT block custom codex_work instance!
        local_config.set_interface_status("codex/*", "no_quota", registry=reg)
        # Custom codex_work quota with driver='codex' isolates to codex_work/* (channel scope!)
        ev_cw = state.record_event("codex_work/gpt-6.3-astra", "quota", driver="codex", registry=reg, now=t0)
        self.assertEqual(ev_cw["breaker"]["scope"], "channel")
        self.assertIn("codex_work/*", ev_cw["breaker"]["keys"])
        state.recover_breaker("codex_work/*", registry=reg, now=t0 + 1)

        # Unwrap T3 structuredContent, respect online=false, and test proxy-hosted Grok/Kimi + unrated model grouping!
        caps = {
            "structuredContent": {
                "providers": [
                    {"providerInstanceId": "codex", "driverKind": "codex", "models": ["gpt-6.3-astra"]},
                    {"providerInstanceId": "codex_work", "driverKind": "codex", "models": ["gpt-6.3-astra", "brand-new-unrated-x"]},
                    {"providerInstanceId": "antigravity", "driverKind": "antigravity", "models": [
                        {"id": "gemini-4-neon", "canRunChildTask": True},
                        {"id": "claude-opus-5-5", "canRunChildTask": True},
                        {"id": "disabled-child-mod", "canRunChildTask": False},
                    ]},
                    {"providerInstanceId": "cursor", "driverKind": "cursor", "models": ["grok-4.7"]},
                    {"providerInstanceId": "opencode", "driverKind": "opencode", "models": ["kimi-k3-pro", "nova-2-pro"]},
                    {"providerInstanceId": "grok", "driverKind": "grok", "online": False, "models": ["grok-4.7"]},
                ]
            }
        }
        # M2: Custom family with avoidFor=['deep-refactoring'] (not 'heavy-coding') still stays in specialists!
        reg.setdefault("brainFamilies", {})["nova"] = ["nova-"]
        reg.setdefault("familyTraits", {})["nova"] = {"specialties": ["video"], "avoidFor": ["deep-refactoring"]}
        fake_bench_cache = {
            "schema": "aox-benchmarks/3",
            "fetchedAt": t0,
            "models": {
                "gpt-6.3-astra": {"displayName": "Astra", "intelligence": 96, "grade": "S", "maxComplexity": "high", "tendencies": {"reasoning": 95, "coding": 97, "writing": 88, "search": 82}},
                "claude-opus-5.5": {"displayName": "Opus", "intelligence": 95, "grade": "S", "maxComplexity": "high", "tendencies": {"reasoning": 96, "coding": 94, "writing": 95, "search": 85}},
                "gemini-4-neon": {"displayName": "Neon", "intelligence": 95, "grade": "S", "maxComplexity": "high", "tendencies": {"reasoning": 94, "coding": 92, "writing": 93, "search": 94}},
                "grok-4.7": {"displayName": "Grok", "intelligence": 86, "grade": "A", "maxComplexity": "high", "tendencies": {"reasoning": 86, "coding": 78, "writing": 82, "search": 95}},
                "kimi-k3-pro": {"displayName": "Kimi", "intelligence": 82, "grade": "B", "maxComplexity": "medium", "tendencies": {"reasoning": 82, "coding": 76, "writing": 84, "search": 88}},
                "nova-2-pro": {"displayName": "Nova", "intelligence": 92, "grade": "S", "maxComplexity": "high", "tendencies": {"reasoning": 90, "coding": 85, "writing": 90, "search": 88}},
            },
            "agentModels": {},
        }
        with patch.object(observe, "_read_optional_bench_cache", return_value=(fake_bench_cache, {"stale": False})):
            snap = observe.observe_fleet(
                reg,
                caps=caps,
                host="antigravity/gemini-4-neon",
                discovered_clis={},
                local_models=[{"model": "qwen3-32b", "endpoint": "http://127.0.0.1:11434", "tier": "medium", "paramsB": 32}],
                include_benchmarks=True,
                now=t0 + 10,
            )
        # Opus M1: When caps are present (T3 host), nativeHost is t3-code (delegate_task), NOT Swarm!
        self.assertEqual(snap["host"]["nativeHost"], "t3-code")
        self.assertIn("delegate_task", snap["host"]["nativeOrchestrationHint"])
        # T3 + AGY env coexistence MUST prefer t3-code and emit hostHint when brainFamily is unknown
        t3_agy = observe.detect_host_context(env={"ANTIGRAVITY_AGENT": "1", "T3_ACP_MCP_PORT": "9999"}, registry=reg)
        self.assertEqual(t3_agy["host"], "t3-code")
        self.assertEqual(t3_agy["nativeHost"], "t3-code")
        self.assertIn("hostHint", t3_agy)
        by_inst = {(c["instance"], c["model"]): c for c in snap["fleet"]}
        self.assertEqual(by_inst[("codex", "gpt-6.3-astra")]["health"]["state"], "blocked")
        self.assertEqual(by_inst[("codex_work", "gpt-6.3-astra")]["health"]["state"], "healthy")
        self.assertEqual(by_inst[("grok", "grok-4.7")]["health"]["state"], "blocked")  # online=False!
        self.assertEqual(by_inst[("antigravity", "disabled-child-mod")]["health"]["state"], "blocked")  # M2 model-level!

        mv = snap["missionView"]
        core_ids = {(x["instance"], x["id"]) for x in mv["coreBrains"]}
        spec_ids = {x["id"]: x for x in mv["specialists"]}
        unrated_ids = {x["id"]: x for x in mv["unratedOrMedium"]}
        local_ids = {x["id"] for x in mv["lightAndLocal"]}
        # Verified S/A cores ONLY!
        self.assertIn(("codex_work", "codex_work/gpt-6.3-astra"), core_ids)
        self.assertIn(("antigravity", "antigravity/claude-opus-5-5"), core_ids)
        # Proxy-hosted cursor/grok-4.7, opencode/kimi-k3-pro, and avoidFor=['deep-refactoring'] nova-2-pro -> specialists!
        self.assertIn("cursor/grok-4.7", spec_ids)
        self.assertIn("heavy-coding", spec_ids["cursor/grok-4.7"]["avoidFor"])
        self.assertIn("opencode/kimi-k3-pro", spec_ids)
        self.assertIn("heavy-coding", spec_ids["opencode/kimi-k3-pro"]["avoidFor"])
        self.assertIn("opencode/nova-2-pro", spec_ids)
        self.assertNotIn(("opencode", "opencode/nova-2-pro"), core_ids)
        # Unrated new model goes to unratedOrMedium (NOT falsely promoted to coreBrains!)
        self.assertIn("codex_work/brand-new-unrated-x", unrated_ids)
        self.assertEqual(unrated_ids["codex_work/brand-new-unrated-x"]["ratingStatus"], "unrated")
        self.assertIn("local/qwen3-32b", local_ids)

        # M8: Repeated observe_fleet(..., state=stale_state) with idempotent sensor MUST STILL return authoritative state!
        state.record_event("antigravity/claude-opus-5-5", "quota", seconds=3600, registry=reg, now=t0 + 100)
        stale_pre_state = {"discoveredClis": {}, "breakers": {}, "rounds": {}}
        s_path = write(
            self.base / "open_obs.json",
            json.dumps({
                "observedAt": t0 + 120,
                "channels": {"antigravity": {"families": {"claude": {"remainingPct": 0, "resetsAt": t0 + 4000}}}},
            }),
        )
        local_config.set_quota_sensor("obs-open", str(s_path), ttl_seconds=600)
        snap1 = observe.observe_fleet(
            reg, caps=caps, host="antigravity/gemini-4-neon", discovered_clis={}, local_models=[],
            state=stale_pre_state, include_benchmarks=False, now=t0 + 130,
        )
        snap2 = observe.observe_fleet(
            reg, caps=caps, host="antigravity/gemini-4-neon", discovered_clis={}, local_models=[],
            state=stale_pre_state, include_benchmarks=False, now=t0 + 135,
        )
        self.assertEqual({(c["instance"], c["model"]): c for c in snap1["fleet"]}[("antigravity", "claude-opus-5-5")]["health"]["state"], "open")
        self.assertEqual({(c["instance"], c["model"]): c for c in snap2["fleet"]}[("antigravity", "claude-opus-5-5")]["health"]["state"], "open")

        # Opus M2 & L3: Missing benchmark cache emits missionView.ratingHint; half_open local appears in BOTH groups!
        state.record_event("local/qwen3-32b", "timeout", seconds=60, registry=reg, now=t0 + 100)
        with patch.object(observe, "_read_optional_bench_cache", return_value=(None, {"available": False, "stale": True})):
            snap_nobench = observe.observe_fleet(
                reg, caps=caps, host="antigravity/gemini-4-neon", discovered_clis={},
                local_models=[{"model": "qwen3-32b", "endpoint": "http://127.0.0.1:11434", "tier": "medium", "paramsB": 32}],
                include_benchmarks=True, now=t0 + 170,
            )
        self.assertIn("ratingHint", snap_nobench["missionView"])
        self.assertTrue(any(x["id"] == "local/qwen3-32b" for x in snap_nobench["missionView"]["lightAndLocal"]))
        self.assertTrue(any(x["id"] == "local/qwen3-32b" for x in snap_nobench["missionView"]["recoveringOrUnavailable"]))


if __name__ == "__main__":
    unittest.main()
