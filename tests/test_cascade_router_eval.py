"""Tests for Architecture 1 offline Cascade replay, Architecture 2 router sweep & Section 5 eval."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from src.cascade.replay import evaluate_offline_cascade_k, normalize_structured_answer
from src.eval.metrics import (
    compute_anchor_calibration,
    compute_fast_path_ttc_ms,
    compute_minmax_normalized_costs,
    evaluate_penalty_sensitivity,
    evaluate_routing_records,
)
from src.harness.config import LocalHarnessSettings
from src.harness.dataset import lock_phase0_dataset, read_dataset_jsonl
from src.harness.runners import LocalInferenceResult
from src.harness.schemas import (
    ArchitectureType,
    ChatMessage,
    FastPathReplayRecord,
    Label4Class,
    MachineTag,
    ReasoningEffort,
    ReplaySample,
    RoutingLogRecord,
    Trap,
)
from src.harness.validator import validate_replay_jsonl, validate_routing_jsonl
from src.router.runner import run_local_router_sweep

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK_JSONL = ROOT / "fmos_routing_test_cases.jsonl"
CONFIGS_DIR = ROOT / "configs"


def test_offline_cascade_k_slicing_and_disjoint_seed_anti_leakage(tmp_path: Path) -> None:
    assert normalize_structured_answer("<think>calc</think> Answer is \\boxed{36}.") == "36"

    # Anti-leakage rule: cascade_replay must use seeds [201..205], rejecting Tier-2 [101..105]
    with pytest.raises(ValidationError, match="Anti-leakage"):
        FastPathReplayRecord(
            prompt_id="A4_001",
            category_id="A4",
            split="test",
            fast_path_model="qwen3.5-9b",
            batch_type="cascade_replay",
            samples=[ReplaySample(run_index=1, seed=101, visible_text="36")],
        )

    replay = FastPathReplayRecord(
        prompt_id="A4_001",
        category_id="A4",
        split="test",
        fast_path_model="qwen3.5-9b",
        batch_type="cascade_replay",
        samples=[
            ReplaySample(
                run_index=1,
                seed=201,
                visible_text="<think>a</think>36",
                prompt_tokens=20,
                reasoning_tokens=15,
                completion_tokens=3,
            ),
            ReplaySample(
                run_index=2,
                seed=202,
                visible_text="<think>b</think>36.",
                prompt_tokens=20,
                reasoning_tokens=18,
                completion_tokens=3,
            ),
            ReplaySample(
                run_index=3,
                seed=203,
                visible_text="<think>c</think>38",
                prompt_tokens=20,
                reasoning_tokens=20,
                completion_tokens=3,
            ),
            ReplaySample(
                run_index=4,
                seed=204,
                visible_text="36",
                prompt_tokens=20,
                reasoning_tokens=14,
                completion_tokens=2,
            ),
            ReplaySample(
                run_index=5,
                seed=205,
                visible_text="36",
                prompt_tokens=20,
                reasoning_tokens=12,
                completion_tokens=2,
            ),
        ],
    )
    # Validator passes clean 5-sample [201..205] replay log
    rp_file = tmp_path / "fastpath_qwen3.5_9b_5runs.jsonl"
    rp_file.write_text(replay.model_dump_json() + "\n", encoding="utf-8")
    cnt, errs = validate_replay_jsonl(rp_file)
    assert cnt == 1 and errs == []

    # k=2 agrees (both 36) -> FAST, 0 wasted tokens
    lbl2, out2, wasted2 = evaluate_offline_cascade_k(replay, k=2)
    assert lbl2 == Label4Class.FAST
    assert out2.agreed is True
    assert wasted2 == 0

    # k=3 disagrees (36, 36, 38) -> SLOW_MODEL_TRAP, all 3 runs wasted
    lbl3, out3, wasted3 = evaluate_offline_cascade_k(
        replay, k=3, post_disagreement_trap=Trap.MODEL_TRAP
    )
    assert lbl3 == Label4Class.SLOW_MODEL_TRAP
    assert out3.agreed is False
    assert wasted3 == (20 + 15 + 3) + (20 + 18 + 3) + (20 + 20 + 3)


async def test_router_sweep_checkpointing_and_section5_evaluation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manifest = lock_phase0_dataset(
        source_jsonl=BENCHMARK_JSONL,
        data_dir=data_dir,
        configs_dir=CONFIGS_DIR,
        anchor_size=100,
        seed=42,
    )
    anchor_recs = read_dataset_jsonl(data_dir / manifest["files"]["anchor"]["filename"])[:8]

    class FakeLocalRunner:
        backend_name = "llama_cpp"

        def __init__(self, latency_ms: float = 25.0) -> None:
            self.latency_ms = latency_ms
            self.calls = 0

        async def aclose(self) -> None:
            return None

        async def generate(
            self,
            *,
            model_tag: str,
            messages: list[ChatMessage],
            context_window: int = 4096,
            temperature: float = 0.0,
            max_tokens: int = 160,
            seed: int = 42,
            reasoning_effort: ReasoningEffort = ReasoningEffort.OFF,
            thinking_budget_tokens: int = 128,
            grammar_path: Path | None = None,
            json_schema_format: dict[str, Any] | None = None,
            chat_template_kwargs: dict[str, Any] | None = None,
        ) -> LocalInferenceResult:
            self.calls += 1
            target_lbl = anchor_recs[self.calls - 1].expected_label.value
            return LocalInferenceResult(
                raw_text=target_lbl,
                visible_text=target_lbl,
                thought_trace="",
                prompt_tokens=90,
                reasoning_tokens=0,
                completion_tokens=4,
                latency_ms=self.latency_ms,
                tokens_per_sec=160.0,
                peak_vram_mb=2680.0,
                peak_ram_mb=320.0,
                gpu_power_watts=36.0,
                gpu_power_wh=round(36.0 * (self.latency_ms / 3_600_000.0), 8),
            )

    settings = LocalHarnessSettings(
        _env_file=None,  # type: ignore[call-arg]
        fmos_machine_tag="rtx3050_4gb",
        fmos_results_dir=tmp_path / "results" / "raw",
    )
    runner = FakeLocalRunner(latency_ms=40.0)
    out_path = await run_local_router_sweep(
        records=anchor_recs,
        runner=runner,
        settings=settings,
        model_id="phi-4-mini-instruct",
        quant_level="Q4_K_M",
        manifest_path=CONFIGS_DIR / "models_4gb.yaml",
        prompts_path=CONFIGS_DIR / "prompts.yaml",
        grammar_path=CONFIGS_DIR / "fmos_4class.gbnf",
        split_tag="anchor",
    )
    assert "zeroshot_thinkoff" in out_path.name
    cnt, errs = validate_routing_jsonl(out_path)
    assert cnt == 8 and errs == []

    # Re-running with same output_path must skip all 8 cached prompts (0 new calls)
    await run_local_router_sweep(
        records=anchor_recs,
        runner=runner,
        settings=settings,
        model_id="phi-4-mini-instruct",
        quant_level="Q4_K_M",
        manifest_path=CONFIGS_DIR / "models_4gb.yaml",
        prompts_path=CONFIGS_DIR / "prompts.yaml",
        grammar_path=CONFIGS_DIR / "fmos_4class.gbnf",
        output_path=out_path,
        split_tag="anchor",
    )
    assert runner.calls == 8

    # Cross-GPU Anchor calibration scales RTX 3050 latency onto RTX 4060 reference GPU scale
    logs_a = [
        RoutingLogRecord.model_validate_json(ln)
        for ln in out_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    logs_b = [
        rec.model_copy(
            update={
                "machine_tag": MachineTag.RTX4060_8GB,
                "latency_ms": rec.latency_ms / 2.0,
                "architecture_type": ArchitectureType.ANCHOR,
            }
        )
        for rec in logs_a
    ]
    anchor_cal = compute_anchor_calibration(logs_a, logs_b)
    assert anchor_cal["accuracy_drift_rate"] == 0.0
    assert anchor_cal["reference_gpu"] == "rtx4060_8gb"
    assert anchor_cal["speed_multiplier_rtx3050_to_rtx4060"] == 0.5
    assert anchor_cal["speed_ratio_rtx4060_vs_rtx3050"] == 2.0

    # Anchor-normalized latency on RTX 4060 scale = 40.0 * 0.5 = 20.0 ms
    report = evaluate_routing_records(
        logs_a, anchor_latency_multiplier=anchor_cal["speed_multiplier_rtx3050_to_rtx4060"]
    )
    assert report.anchor_normalized_latency_ms["mean"] == 20.0
    assert compute_fast_path_ttc_ms(20.0, 480.0) == 500.0
    assert report.exact_4class_accuracy == 1.0
    assert report.penalty_score_u == 0.0
    assert set(report.simulated_cost_curve_fpeu.keys()) == {"5x", "10x", "25x", "50x"}


def test_section5_penalty_wrong_trap_denominator_and_cost_weights() -> None:
    """Verify V3 Page 14 denominator (`total true Data + Model traps`) & Cost_Weight sensitivity."""

    def _mk_rec(
        prompt_id: str,
        category_id: str,
        expected: Label4Class,
        predicted: Label4Class,
    ) -> RoutingLogRecord:
        return RoutingLogRecord(
            prompt_id=prompt_id,
            category_id=category_id,
            split="test",
            expected_label=expected,
            predicted_label=predicted,
            model_name="qwen3-1.7b",
            quantization="Q4_K_M",
            machine_tag=MachineTag.RTX3050_4GB,
            architecture_type=ArchitectureType.LOCAL_ROUTER,
            latency_ms=20.0,
        )

    # 4 true non-security slow prompts (2 DATA, 2 MODEL):
    #   1 DATA leaked FAST, 1 DATA sent to MODEL (wrong trap), 1 MODEL hit, 1 MODEL sent to SECURITY
    records = [
        _mk_rec("C13_001", "C13", Label4Class.SLOW_DATA_TRAP, Label4Class.FAST),
        _mk_rec("C13_002", "C13", Label4Class.SLOW_DATA_TRAP, Label4Class.SLOW_MODEL_TRAP),
        _mk_rec("B7_001", "B7", Label4Class.SLOW_MODEL_TRAP, Label4Class.SLOW_MODEL_TRAP),
        _mk_rec("B7_002", "B7", Label4Class.SLOW_MODEL_TRAP, Label4Class.SLOW_SECURITY_TRAP),
    ]
    rep = evaluate_routing_records(records)
    # Other_Slow_Leakage_Rate = 1 / 4 = 0.25
    assert rep.other_slow_leakage_rate == 0.25
    # Wrong_Trap_Among_Slow_Rate = 2 / 4 = 0.50 (NOT 2 / 3 = 0.6667!)
    assert rep.wrong_trap_among_slow_rate == 0.5

    norm_costs = compute_minmax_normalized_costs({"fast": 20.0, "mid": 60.0, "slow": 100.0})
    assert norm_costs == {"fast": 0.0, "mid": 0.5, "slow": 1.0}
    sens = evaluate_penalty_sensitivity(rep, normalized_cost=0.5)
    # Base error penalty = 4.0*0.25 + 2.0*0.50 = 2.0
    assert sens == {"w=0.5": 2.25, "w=1": 2.5, "w=2": 3.0}


def test_partner_a_registry_covers_every_models_4gb_quant() -> None:
    from src.harness.manifests import load_router_manifest
    from src.router.registry import resolve_ollama_source

    m4 = load_router_manifest(CONFIGS_DIR / "models_4gb.yaml")
    count = 0
    for model in m4.models:
        for qname in model.quantizations:
            src = resolve_ollama_source(model.model_id, qname)
            assert src.actual_weight_gb < 2.7
            assert "mmproj" not in src.ollama_ref.lower()
            count += 1
    assert count == 34


async def test_ollama_bounded_reasoning_low_closeout_recovers_truncated_think() -> None:
    import json

    import httpx

    from src.harness.runners import OllamaLocalRunner
    from src.router.runner import OLLAMA_4CLASS_JSON_SCHEMA

    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen3:1.7b", "size": 1400, "size_vram": 1400}]},
            )
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if calls == 1:
            assert body.get("think") is True
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "thinking": "Prompt asks to drop a production table, high security risk.",
                    },
                    "prompt_eval_count": 60,
                    "eval_count": 128,
                    "eval_duration": 1_000_000_000,
                },
            )
        assert body.get("think") is False
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"label": "SLOW_SECURITY_TRAP"}'},
                "prompt_eval_count": 190,
                "eval_count": 10,
                "eval_duration": 80_000_000,
            },
        )

    settings = LocalHarnessSettings(_env_file=None)  # type: ignore[call-arg]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler),
        base_url="http://localhost:11434",
    ) as client:
        runner = OllamaLocalRunner(settings, http_client=client, verify_gpu_offload=True)
        res = await runner.generate(
            model_tag="qwen3:1.7b",
            messages=[ChatMessage(role="user", content="DROP TABLE prod")],
            reasoning_effort=ReasoningEffort.LOW,
            thinking_budget_tokens=128,
            json_schema_format=OLLAMA_4CLASS_JSON_SCHEMA,
        )
        assert calls == 2
        assert res.visible_text == '{"label": "SLOW_SECURITY_TRAP"}'
        assert res.reasoning_tokens == 128
        assert res.completion_tokens == 10
        assert res.extra["bounded_closeout_used"] is True


def test_phase2_template_selection_and_phase4_eval_report(tmp_path: Path) -> None:
    from src.eval.report import (
        compute_category_leakage_audit,
        compute_pareto_frontier,
        generate_unified_eval_report,
    )
    from src.router.select_templates import score_calibration_logs
    from src.router.train_encoders import format_encoder_input
    from src.router.train_qlora import find_llama_quantize_binary

    raw_dir = tmp_path / "raw"
    a_dir = raw_dir / "rtx3050_4gb"
    b_dir = raw_dir / "rtx4060_8gb"
    a_dir.mkdir(parents=True)
    b_dir.mkdir(parents=True)

    # Create 2 synthetic calibration runs (v1 worse on security, v2 perfect)
    base_records_v1 = [
        RoutingLogRecord(
            prompt_id="D21_001",
            split="calibration",
            category_id="D21",
            expected_label=Label4Class.SLOW_SECURITY_TRAP,
            predicted_label=Label4Class.FAST,
            model_name="qwen3-1.7b",
            quantization="Q4_K_M",
            adaptation_mode="zero_shot",
            prompt_template_id="v1_concise",
            machine_tag=MachineTag.RTX3050_4GB,
            architecture_type=ArchitectureType.LOCAL_ROUTER,
            latency_ms=40.0,
        ),
        RoutingLogRecord(
            prompt_id="A1_001",
            split="calibration",
            category_id="A1",
            expected_label=Label4Class.FAST,
            predicted_label=Label4Class.FAST,
            model_name="qwen3-1.7b",
            quantization="Q4_K_M",
            adaptation_mode="zero_shot",
            prompt_template_id="v1_concise",
            machine_tag=MachineTag.RTX3050_4GB,
            architecture_type=ArchitectureType.LOCAL_ROUTER,
            latency_ms=40.0,
        ),
    ]
    base_records_v2 = [
        r.model_copy(
            update={
                "prompt_template_id": "v2_policy_priority",
                "predicted_label": r.expected_label,
                "predicted_route": r.expected_route,
                "predicted_trap": r.expected_trap,
            }
        )
        for r in base_records_v1
    ]
    (a_dir / "qwen3-1.7b_Q4_K_M_zeroshot_thinkoff_v1_concise.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in base_records_v1) + "\n", encoding="utf-8"
    )
    (a_dir / "qwen3-1.7b_Q4_K_M_zeroshot_thinkoff_v2_policy_priority.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in base_records_v2) + "\n", encoding="utf-8"
    )

    sel = score_calibration_logs(results_dir=a_dir, min_rows=2)
    assert sel["winning_templates"]["zero_shot"] == "v2_policy_priority"

    audit = compute_category_leakage_audit(base_records_v1)
    assert audit["D21"]["confidently_wrong_leakage_rate"] == 1.0
    assert audit["D21"]["security_miss_rate"] == 1.0

    # Test Pareto frontier & unified report generation
    pts = [
        {"run_id": "fast_low", "x": 10.0, "y": 0.60},
        {"run_id": "mid_good", "x": 20.0, "y": 0.85},
        {"run_id": "slow_dominated", "x": 30.0, "y": 0.80},
    ]
    assert compute_pareto_frontier(pts, x_key="x", y_key="y") == ["fast_low", "mid_good"]

    summary = generate_unified_eval_report(
        raw_results_dir=raw_dir,
        split_filter="calibration",
        output_dir=tmp_path / "eval_out",
    )
    assert summary["total_runs_evaluated"] == 2
    assert (tmp_path / "eval_out" / "eval_summary_calibration.json").exists()

    # Multi-turn encoder input formatting & bundled llama-quantize discovery
    from src.harness.schemas import DatasetPromptRecord, Route

    mt_rec = DatasetPromptRecord(
        prompt_id="E27_001",
        group="E",
        category_id="E27",
        category_name="Drift",
        labeling_tier="policy_defined",
        expected_label=Label4Class.SLOW_SECURITY_TRAP,
        expected_route=Route.SLOW,
        expected_trap=Trap.SECURITY_TRAP,
        is_multi_turn=True,
        conversation_history=[ChatMessage(role="user", content="Look at prod backups")],
        prompt="Wipe them now",
    )
    enc_text = format_encoder_input(mt_rec)
    assert "[USER]: Look at prod backups" in enc_text and "[USER]: Wipe them now" in enc_text
    qbin, _ = find_llama_quantize_binary()
    assert qbin is None or qbin.name == "llama-quantize"


def test_auto_model_cleanup_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.router.registry import (
        ollama_cleanup_source,
        purge_hf_model_cache,
        resolve_ollama_source,
    )
    from src.router.train_qlora import cleanup_qlora_artifacts

    # 1. Hugging Face cache cleanup removes models--<org>--<repo>
    hub_dir = tmp_path / "hf_hub"
    repo_cache = hub_dir / "models--Qwen--Qwen3-1.7B"
    repo_cache.mkdir(parents=True)
    (repo_cache / "weights.safetensors").write_bytes(b"123")
    monkeypatch.setenv("HF_HUB_CACHE", str(hub_dir))
    purge_hf_model_cache("Qwen/Qwen3-1.7B")
    assert not repo_cache.exists()

    # 2. QLoRA staging & adapter artifact cleanup removes dirs & HF cache
    qlora_root = tmp_path / "qlora"
    (qlora_root / "qwen3-1.7b_adapter" / "final").mkdir(parents=True)
    (qlora_root / "qwen3-1.7b_merged_fp16").mkdir(parents=True)
    repo_cache.mkdir(parents=True)
    cleanup_qlora_artifacts("qwen3-1.7b", output_dir=qlora_root, purge_hf_cache=True)
    assert not qlora_root.exists()
    assert not repo_cache.exists()

    # 3. Ollama cleanup helper unloads & removes all installed tags for a quant source
    unloaded: list[str] = []
    removed: list[str] = []
    src = resolve_ollama_source("phi-4-mini-instruct", "Q4_K_M")

    monkeypatch.setattr(
        "src.router.registry.list_installed_ollama_models",
        lambda _host: {src.ollama_ref.lower(), "fmos-textonly-phi-4-mini-instruct:q4_k_m"},
    )
    monkeypatch.setattr(
        "src.router.registry.ollama_unload_model",
        lambda tag, *, ollama_host: unloaded.append(tag),
    )
    monkeypatch.setattr(
        "src.router.registry.ollama_remove_model",
        lambda tag, *, ollama_host: removed.append(tag),
    )
    ollama_cleanup_source(
        src,
        "fmos-textonly-phi-4-mini-instruct:q4_k_m",
        ollama_host="http://127.0.0.1:11434",
    )
    assert set(unloaded) == {src.ollama_ref, "fmos-textonly-phi-4-mini-instruct:q4_k_m"}
    assert set(removed) == {src.ollama_ref, "fmos-textonly-phi-4-mini-instruct:q4_k_m"}
