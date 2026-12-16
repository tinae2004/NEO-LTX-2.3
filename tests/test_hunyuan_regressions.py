"""Regression guards for previously observed NEO Hunyuan workflow failures.

These tests intentionally protect old fixes when newer errors are patched.
They are cheap static contract tests and run before any GPU is rented.
"""
from pathlib import Path
import json
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "scripts/run_hunyuan_vast.py").read_text()
DOWNLOADER = (ROOT / "scripts/hf_download_with_progress.py").read_text()
REMOTE_SCRIPT = (ROOT / "scripts/run_hunyuan_t2v_16gb.sh").read_text()
WORKFLOW = (ROOT / ".github/workflows/hunyuan-t2v-16gb.yml").read_text()
LEDGER = json.loads((ROOT / "hunyuan-failure-ledger.json").read_text())


class HunyuanRegressionTests(unittest.TestCase):
    def test_slow_host_threshold_is_not_relaxed(self):
        self.assertIn("threshold_MBps=65", RUNNER)
        self.assertIn("below the strict 65 MB/s minimum", RUNNER)
        self.assertNotIn('min_mbps', DOWNLOADER)

    def test_slow_host_is_blacklisted_before_retry(self):
        self.assertIn("persist_blacklist(selected,measured)", RUNNER)
        self.assertIn("SLOW_HOST_RETRY_REQUIRED", RUNNER)
        self.assertIn("persist_blacklist(selected,measured)", RUNNER)
        self.assertIn("NEO_DIRECTOR_TAKING_CONTROL", RUNNER)
        self.assertNotIn("DESTROYING_INSTANCE_BEFORE_DIAGNOSIS", RUNNER)

    def test_inconclusive_probe_is_not_permanently_blacklisted(self):
        self.assertIn("NETWORK_PROBE_UNAVAILABLE_RETRY_REQUIRED", RUNNER)
        self.assertIn("PRE_DOWNLOAD_SPEED_TEST_TIMEOUT", RUNNER)
        self.assertIn("without permanently blacklisting this host", RUNNER)

    def test_retry_uses_shared_deadline(self):
        self.assertIn("NEO_GPU_DEADLINE_MONOTONIC", RUNNER)
        self.assertIn("left=deadline-time.monotonic()", RUNNER)
        self.assertIn("NEO_DIRECTOR_TAKING_CONTROL", RUNNER)
        self.assertIn("remaining_runtime_seconds", RUNNER)

    def test_host_blacklist_is_loaded_before_offer_selection(self):
        self.assertIn('blacklist_path=Path("gpu-host-blacklist.json")', RUNNER)
        self.assertIn("if is_blacklisted(o):", RUNNER)
        self.assertIn("blacklist_path.write_text", RUNNER)

    def test_ssh_boot_retries_until_approved_rental_deadline_with_extended_backoff(self):
        self.assertIn("ready_deadline=deadline", RUNNER)
        self.assertIn("ssh_retry_delays=(60,120,300,600)", RUNNER)
        self.assertIn("SSH_ENDPOINT_DISCOVERY_REFRESH", RUNNER)
        self.assertIn("same worker retained", RUNNER)
        self.assertIn("no replacement GPU was rented", RUNNER)

    def test_ssh_reconnect_uses_extended_backoff_and_refreshes_provider_state(self):
        self.assertIn("reconnect_delays=(60,120,300,600)", RUNNER)
        self.assertIn("current=get_instance()", RUNNER)
        self.assertIn("SSH_RECONNECT_PENDING; same worker retained", RUNNER)
        self.assertIn("no new download or generation launch", RUNNER)
        self.assertIn("Same worker entered terminal provider state during SSH reconnect", RUNNER)

    def test_ssh_endpoint_fallback_remains_enabled(self):
        self.assertIn('source="instance_api" if index==0', RUNNER)
        self.assertIn('else "vastai_ssh_url"', RUNNER)
        self.assertIn('"nvidia-smi"', RUNNER)
        self.assertIn("SSH_ENDPOINTS_NOT_READY_YET", RUNNER)

    def test_workflow_passes_github_context(self):
        self.assertIn("GITHUB_TOKEN: ${{ github.token }}", WORKFLOW)
        self.assertIn("GITHUB_REPOSITORY: ${{ github.repository }}", WORKFLOW)

    def test_glyph_assets_use_official_modelscope_cli(self):
        self.assertIn('AI-ModelScope/Glyph-SDXL-v2', REMOTE_SCRIPT)
        self.assertIn('modelscope download', REMOTE_SCRIPT)
        self.assertIn('checkpoints/byt5_model.pt', REMOTE_SCRIPT)
        self.assertIn('assets/color_idx.json', REMOTE_SCRIPT)
        self.assertIn('assets/multilingual_10-lang_idx.json', REMOTE_SCRIPT)

    def test_all_model_sources_and_cuda_are_checked_before_large_downloads(self):
        preflight = REMOTE_SCRIPT.index('PREFLIGHTING ALL MODEL REPOSITORIES')
        glyph_preflight = REMOTE_SCRIPT.index('MODEL_PREFLIGHT_OK source=ModelScope')
        cuda_ready = REMOTE_SCRIPT.index('CUDA_STACK_READY')
        main_download = REMOTE_SCRIPT.index('DOWNLOADING HUNYUAN 1.5 480P T2V')
        clone_source = REMOTE_SCRIPT.index('Cloning official Tencent HunyuanVideo-1.5 source')
        install_requirements = REMOTE_SCRIPT.index('pip install --progress-bar on -r')
        self.assertLess(preflight, glyph_preflight)
        self.assertLess(glyph_preflight, clone_source)
        self.assertLess(clone_source, install_requirements)
        self.assertLess(install_requirements, cuda_ready)
        self.assertLess(cuda_ready, main_download)
        self.assertIn('--max-workers 4', REMOTE_SCRIPT)
        self.assertNotIn('HF_XET_HIGH_PERFORMANCE', REMOTE_SCRIPT)
        self.assertNotIn('pip install --upgrade', REMOTE_SCRIPT)

    def test_download_stall_fails_fast_for_gpu_destroy_and_retry(self):
        self.assertIn('timeout=(20, 30)', DOWNLOADER)
        self.assertIn('DOWNLOAD_START', DOWNLOADER)
        self.assertIn('FILE_TRANSFER_PROGRESS', DOWNLOADER)

    def test_hf_download_uses_authenticated_browser_style_resolve_stream(self):
        self.assertIn("/resolve/{revision}/", DOWNLOADER)
        self.assertIn("Range", DOWNLOADER)
        self.assertIn("HF_TOKEN", DOWNLOADER)
        self.assertIn("iter_content", DOWNLOADER)
        self.assertNotIn("snapshot_download(", DOWNLOADER)

    def test_remote_download_survives_ssh_disconnect(self):
        self.assertIn("nohup bash -lc", (ROOT / "scripts/deepseek_agent.py").read_text())
        self.assertIn("NEO_RUNNER_MONITOR_ONLY=true", RUNNER)
        self.assertIn("HUNYUAN_PROCESS_STATE=alive", RUNNER)
        self.assertIn("SSH_POLL_DISCONNECTED", RUNNER)
        self.assertIn("SSH_RECONNECT_PENDING", RUNNER)
        self.assertIn("remote GPU job remains detached", RUNNER)
        self.assertIn("NEO_RUNNER_MONITOR_ONLY=true", RUNNER)
        self.assertIn("reconnect_retry_index", RUNNER)
        self.assertNotIn("snapshot_download(", DOWNLOADER)

    def test_remote_monitor_checks_real_process_and_detects_missing_pid(self):
        self.assertIn("HUNYUAN_PROCESS_STATE=alive", RUNNER)
        self.assertIn("HUNYUAN_PROCESS_STATE=dead", RUNNER)
        self.assertIn("kill -0", RUNNER)
        self.assertIn("HUNYUAN_PROCESS_EXITED_WITHOUT_STATUS", RUNNER)

    def test_failed_stalled_worker_is_not_retained_for_idle_billing(self):
        self.assertIn("NEO_DIRECTOR_RECOVERY_NOT_COMPLETED; archiving run evidence and destroying the failed worker", RUNNER)
        self.assertIn("preserve_instance = False", RUNNER)

    def test_remote_monitor_fails_on_sustained_no_progress(self):
        self.assertIn("no_progress_limit_seconds = 300", RUNNER)
        self.assertIn("HUNYUAN_LOG_META", RUNNER)
        self.assertIn("HUNYUAN_NO_PROGRESS", RUNNER)
        self.assertIn("gpu_active=(gpu_util>1.0 or memory_used>256.0)", RUNNER)

    def test_huggingface_download_reuses_partial_files(self):
        self.assertIn("Range", DOWNLOADER)
        self.assertIn(".incomplete", DOWNLOADER)
        self.assertIn("partial.stat().st_size", DOWNLOADER)
        self.assertIn("partial.replace(target)", DOWNLOADER)
        self.assertIn("DOWNLOAD_START", DOWNLOADER)

    def test_every_ledger_guard_has_a_test(self):
        test_names = {name for name in dir(self) if name.startswith("test_")}
        for item in LEDGER["known_failures"]:
            for guard in item["regression_guards"]:
                self.assertIn(guard, test_names, f"Missing regression guard {guard} for run {item['run']}")

    def test_searches_broad_market_before_local_filtering(self):
        search_block = RUNNER.split("    def find_candidates():", 1)[1].split("    worker_state_record", 1)[0]
        self.assertIn('"limit":1000', search_block)
        self.assertIn('"rentable":{"eq":True}', search_block)
        self.assertIn('"verified":{"eq":True}', search_block)
        self.assertNotIn('"gpu_name":', search_block)
        self.assertIn("gpu_class=verified_RTX_Ti_16GB_only", search_block)

    def test_gpu_market_filter_accepts_only_verified_rtx_ti_cards_with_16gb_vram(self):
        search_block = RUNNER.split("    def find_candidates():", 1)[1].split("    worker_state_record", 1)[0]
        self.assertIn('"limit":1000', search_block)
        self.assertIn('"vram":15*1024 <= gpu_ram <= 17*1024', search_block)
        self.assertIn('"gpu_family":("RTX" in gpu_name and "TI" in gpu_name)', search_block)
        self.assertIn("verified_RTX_Ti_16GB_only", search_block)
        self.assertIn("dlperf", search_block)
        self.assertIn("inet_down", search_block)

    def test_compatibility_filters_use_gb_to_mb_units(self):
        self.assertIn("15*1024 <= gpu_ram <= 17*1024", RUNNER)
        self.assertIn('"vram":15*1024 <= gpu_ram <= 17*1024', RUNNER)
        self.assertIn("cpu_ram >= 32*1024", RUNNER)
        self.assertIn("disk_gb >= max(a.disk_gb,300)", RUNNER)
        self.assertIn("reliability >= 0.99", RUNNER)
        self.assertIn('"price":0 < rate <= a.max_hourly_usd', RUNNER)
        self.assertIn('"budget":rate*a.max_hours*1.25 <= a.budget_usd', RUNNER)
        self.assertIn("inet_down", RUNNER)
        self.assertIn("dlperf", RUNNER)

    def test_deepseek_owns_market_search_and_no_runner_rental_fallback(self):
        self.assertIn('"--phase","acquire"', RUNNER)
        self.assertIn("NEO_DEEPSEEK_GPU_ACQUISITION_STARTING", RUNNER)
        self.assertIn("GPU_RENTAL_DECISION_OWNER=DeepSeek Director", RUNNER)
        self.assertIn("No orchestrator fallback rental will occur", RUNNER)
        self.assertNotIn('api("PUT",f"/asks/', RUNNER)
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("vast_search_offers", agent)
        self.assertIn("vast_rent_selected_offer", agent)

    def test_empty_gpu_market_does_not_crash_failure_reporting(self):
        self.assertIn("selected = None", RUNNER)
        self.assertLess(RUNNER.index("selected = None"), RUNNER.index("try:\n        env=os.environ.copy()"))
        self.assertIn('"offer_id": (selected or {}).get("id")', RUNNER)

    def test_deepseek_must_finish_its_own_rental_decision_after_finding_eligible_offers(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("rental_tool_required = True", agent)
        self.assertIn('"tool_choice": tool_choice', agent)
        self.assertIn('"name": "vast_rent_selected_offer"', agent)
        self.assertIn("MAX_RESPONSE_TOKENS = 4096", agent)
        self.assertIn("DeepSeek returned prose instead of completing its required", agent)
        self.assertIn("no GPU was rented", agent)

    def test_deepseek_is_the_only_ai_decision_maker_and_runner_is_a_relay(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        mission = (ROOT / "docs/NEO_MISSION.md").read_text()
        director = (ROOT / "docs/DEEPSEEK_GPU_DIRECTOR.md").read_text()
        self.assertIn("ONLY AI decision-maker", agent)
        self.assertIn("non-AI execution", agent)
        self.assertIn("ONLY AI Director", mission)
        self.assertIn("non-AI SSH/API execution", mission)
        self.assertIn("ONLY AI decision-maker", director)
        self.assertIn("no other AI agent in the worker-control path", director)

    def test_deepseek_rental_handoff_path_is_explicit_and_validated(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn('target = os.environ.get("NEO_DIRECTOR_GPU_DECISION_PATH", "").strip()', agent)
        self.assertIn("decision_file.parent.mkdir(parents=True, exist_ok=True)", agent)
        self.assertIn("NEO_DIRECTOR_GPU_DECISION_PATH is missing", agent)

    def test_retry_requeries_broad_market_after_blacklist(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("vast_search_offers", agent)
        self.assertIn('blacklist_path = Path("gpu-host-blacklist.json")', agent)
        self.assertIn("is_blacklisted_offer", agent)
        self.assertIn('rejected["blacklisted"] += 1', agent)

    def test_deepseek_owns_english_voice_generation_before_rental(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("generate_english_voice", agent)
        self.assertIn("AUDIO_READY", agent)
        self.assertIn("Generate and verify the English voice track before GPU rental", agent)
        self.assertIn("NEO_AUDIO_OUTPUT_PATH", RUNNER)
        self.assertIn("DeepSeek did not generate and verify the required free English voice track", RUNNER)
        self.assertNotIn("Generate free English voice before GPU rental", WORKFLOW)

    def test_ledger_preserves_the_current_failure_and_policy(self):
        self.assertEqual(LEDGER["last_reviewed_run"], 92)
        self.assertTrue(any(item["run"] == 91 for item in LEDGER["known_failures"]))
        self.assertTrue(any("65 MB/s" in rule for rule in LEDGER["invariants"]))


    def test_director_receives_mission_and_full_run_dossier(self):
        self.assertIn('"--mission", "docs/NEO_MISSION.md"', RUNNER)
        self.assertIn('"github_run_id"', RUNNER)
        self.assertIn('"instance_id"', RUNNER)
        self.assertIn('"model_asset_path"', RUNNER)
        self.assertIn('"remaining_runtime_seconds"', RUNNER)

    def test_director_has_research_and_worker_action_tools(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("research_web", agent)
        self.assertIn("research_github", agent)
        self.assertIn("research_run_history", agent)
        self.assertIn("fetch_source", agent)
        self.assertIn("gpu_health", agent)
        self.assertIn("gpu_run_regression_tests", agent)
        self.assertIn("gpu_resume_generation", agent)
        self.assertIn("vast_search_offers", agent)
        self.assertIn("vast_rent_selected_offer", agent)
        self.assertIn("generate_english_voice", agent)

    def test_director_actions_are_audited_and_no_arbitrary_shell_tool_exists(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("neo-director-audit.jsonl", agent)
        self.assertIn("execute_gpu_action", agent)
        self.assertNotIn('"gpu_shell"', agent)
        self.assertNotIn('"run_shell"', agent)

    def test_director_recovery_is_attempted_before_final_gpu_cleanup(self):
        self.assertLess(RUNNER.index("NEO_DIRECTOR_TAKING_CONTROL"), RUNNER.index("DESTROYING_INSTANCE="))
        self.assertIn("NEO_DIRECTOR_RECOVERY_SUCCESS", RUNNER)
        self.assertIn("never download weights again", (ROOT / "docs/NEO_MISSION.md").read_text().lower())

    def test_director_can_retrieve_previous_workflow_history(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("/actions/workflows/hunyuan-t2v-16gb.yml/runs", agent)
        self.assertIn("actions: read", WORKFLOW)

    def test_director_recovery_attempts_are_bounded(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("recovery_attempts >= 2", agent)
        self.assertIn("two same-worker generation attempts", agent)


    def test_persistent_worker_requires_stable_secret_and_reuses_saved_instance(self):
        self.assertIn("NEO_GPU_SSH_PRIVATE_KEY", RUNNER)
        self.assertIn("read_worker_state()", RUNNER)
        self.assertIn("PERSISTED_WORKER_RECONNECT", RUNNER)
        self.assertIn("PERSISTENT_WORKER_KEY_MISSING", RUNNER)
        self.assertIn("PERSISTENT_WORKER_STATE_SAVED", RUNNER)
        self.assertIn("PERSISTENT_WORKER_RETAINED", RUNNER)
        self.assertIn("clear_worker_state()", RUNNER)

    def test_reconnect_does_not_restart_an_existing_generation(self):
        self.assertIn("if not existing_state:", RUNNER)
        self.assertIn('vastai","create","ssh-key', RUNNER)
        self.assertIn("PERSISTED_WORKER_RECONNECT", RUNNER)
        self.assertIn("HUNYUAN_DIRECTOR_STAGE_ALIVE", RUNNER)
        self.assertIn("NEO_RUNNER_MONITOR_ONLY=true", RUNNER)
        self.assertNotIn("nohup bash -lc", RUNNER)
        self.assertIn("gpu_start_generation", (ROOT / "scripts/deepseek_agent.py").read_text())
        self.assertNotIn('pgrep -af "[r]un_hunyuan_t2v_16gb.sh"', RUNNER)

    def test_generation_launcher_uses_a_real_process_lock_not_self_matching_pgrep(self):
        agent = (ROOT / "scripts/deepseek_agent.py").read_text()
        self.assertIn("neo-hunyuan-generation-{instance}.lock", RUNNER)
        self.assertIn("gpu_start_generation", agent)
        self.assertIn("flock -n", agent)
        self.assertIn("HUNYUAN_DIRECTOR_GENERATION_STARTED", agent)
        self.assertNotIn("nohup bash -lc", RUNNER)
        self.assertNotIn("pgrep -af", RUNNER)
        self.assertNotIn("pgrep -af", agent)
        self.assertIn("HUNYUAN_LOCK_ACQUIRE_FAILED", agent)

    def test_persistent_worker_has_fixed_expiry_cleanup(self):
        cleanup = (ROOT / "scripts/cleanup_expired_vast_worker.py").read_text()
        expiry_workflow = (ROOT / ".github/workflows/neo-vast-worker-expiry.yml").read_text()
        self.assertIn("expires_at_epoch", RUNNER)
        self.assertIn("expires_at_epoch", cleanup)
        self.assertIn("WORKER_EXPIRY_REACHED", cleanup)
        self.assertIn("WORKER_TERMINATION_VERIFY", cleanup)
        self.assertIn('cron: "*/5 * * * *"', expiry_workflow)
        self.assertIn("EXPIRED_WORKER_TERMINATED_AND_STATE_CLEARED", cleanup)


if __name__ == "__main__":
    unittest.main(verbosity=2)
