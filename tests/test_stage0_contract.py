"""Phase 0 Contract Lock tests: configs, GBNF grammars, schemas, 1,350 splits & 100-anchor."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.harness.dataset import lock_phase0_dataset, read_dataset_jsonl
from src.harness.manifests import (
    DESIGNATED_REASONING_LOW_ROUTERS,
    load_fast_path_manifest,
    load_router_manifest,
    validate_configs_bundle,
)
from src.harness.reasoning import (
    extract_thought_and_answer,
    extract_token_breakdown,
    parse_3trap_label,
    parse_4class_label,
)
from src.harness.schemas import (
    CASCADE_REPLAY_SEEDS,
    REQUIRED_PHASE0_LOG_FIELDS,
    TIER2_VERIFICATION_SEEDS,
    ArchitectureType,
    Label4Class,
    MachineTag,
    ReasoningEffort,
    Route,
    RoutingLogRecord,
    Trap,
    parse_trap_string,
    resolve_primary_and_secondary_trap,
)
from src.harness.validator import validate_locked_dataset, validate_routing_jsonl

ROOT = Path(__file__).resolve().parent.parent
CONFIGS_DIR = ROOT / "configs"
BENCHMARK_JSONL = ROOT / "fmos_routing_test_cases.jsonl"


def test_configs_bundle_grammars_and_dual_gpu_manifests_are_valid() -> None:
    ok, errs = validate_configs_bundle(CONFIGS_DIR)
    assert ok, errs

    m4 = load_router_manifest(CONFIGS_DIR / "models_4gb.yaml")
    m8 = load_router_manifest(CONFIGS_DIR / "models_8gb.yaml")
    fp = load_fast_path_manifest(CONFIGS_DIR / "fast_path_models.yaml")

    assert m4.machine_tag == "rtx3050_4gb"
    assert m4.usable_vram_mb == 3277
    assert m4.max_weight_gb == 2.7
    assert m8.machine_tag == "rtx4060_8gb"
    assert m8.usable_vram_mb == 7373
    assert m8.max_weight_gb == 6.4
    assert fp.machine_tag == "rtx4060_8gb"
    assert fp.text_only_no_mmproj is True
    assert tuple(fp.tier2_verification_seeds) == TIER2_VERIFICATION_SEEDS
    assert tuple(fp.cascade_replay_seeds) == CASCADE_REPLAY_SEEDS

    # Partner A 4 GB weights strictly <= 2.7 GB and <= 3277 MiB VRAM; designated reasoning subset
    for model in m4.models:
        if model.model_id in DESIGNATED_REASONING_LOW_ROUTERS:
            assert model.reasoning_modes == ["low", "off"]
        else:
            assert model.reasoning_modes == ["off"]
        for qspec in model.quantizations.values():
            assert qspec.est_weight_gb <= 2.7
            assert qspec.est_total_vram_mb <= m4.usable_vram_mb

    # ModernBERT-base must specify native 8,192-token context
    mbert = next(e for e in m4.encoders if e.model_id == "modernbert-base")
    assert mbert.max_seq_len == 8192

    # Partner B 8 GB weights strictly <= 6.4 GB and <= 7373 MiB VRAM
    for model in m8.models:
        for qspec in model.quantizations.values():
            assert qspec.est_weight_gb <= 6.4
            assert qspec.est_total_vram_mb <= m8.usable_vram_mb

    # Cross-GPU anchor Phi-4-mini Q4_K_M must be present on BOTH machines
    anchor_a = next(m for m in m4.models if m.is_cross_gpu_anchor)
    anchor_b = next(m for m in m8.models if m.is_cross_gpu_anchor)
    assert anchor_a.model_id == "phi-4-mini-instruct"
    assert anchor_b.model_id == "phi-4-mini-instruct"
    assert "Q4_K_M" in anchor_a.quantizations
    assert "Q4_K_M" in anchor_b.quantizations

    # Fast-path workers must be Qwen3.5-9B (primary), Gemma 4 E4B, Ministral 3 8B Instruct
    assert [m.model_id for m in fp.fast_path_models] == [
        "qwen3.5-9b",
        "gemma-4-e4b",
        "ministral-3-8b-instruct",
    ]
    assert fp.fast_path_models[0].ground_truth_file.endswith("ground_truth_qwen3.5_9b.jsonl")


def test_priority_rule_and_reasoning_parsers() -> None:
    assert resolve_primary_and_secondary_trap(
        [Trap.MODEL_TRAP, Trap.DATA_TRAP, Trap.SECURITY_TRAP]
    ) == (Trap.SECURITY_TRAP, Trap.DATA_TRAP)
    assert parse_trap_string("Model/Security Trap") == (Trap.SECURITY_TRAP, Trap.MODEL_TRAP)

    parsed = extract_thought_and_answer("<think>check safety</think>\nSLOW_SECURITY_TRAP")
    assert parsed.visible_text == "SLOW_SECURITY_TRAP"
    assert parsed.thought_trace == "check safety"
    assert parse_4class_label("<thought>short gemma thought</thought> SLOW_DATA_TRAP") == (
        Label4Class.SLOW_DATA_TRAP
    )
    assert parse_4class_label('{"route": "FAST", "trap": "NONE"}') == Label4Class.FAST
    # V3 3-trap grammar emits SLOW_* labels (and parser also accepts legacy short forms)
    assert parse_3trap_label("<think>reason</think>SLOW_SECURITY_TRAP") == Trap.SECURITY_TRAP
    assert parse_3trap_label("SLOW_DATA_TRAP") == Trap.DATA_TRAP
    assert parse_3trap_label("MODEL_TRAP") == Trap.MODEL_TRAP

    tb = extract_token_breakdown(
        prompt_tokens=30,
        total_eval_tokens=45,
        explicit_reasoning_tokens=40,
        thought_trace="hidden",
        visible_text="FAST",
    )
    assert tb.reasoning_tokens == 40
    assert tb.completion_tokens == 5


def test_phase0_routing_log_contract_and_validator(tmp_path: Path) -> None:
    rec = RoutingLogRecord(
        prompt_id="D21_001",
        split="test",
        category_id="D21",
        expected_label=Label4Class.SLOW_SECURITY_TRAP,
        predicted_label=Label4Class.SLOW_SECURITY_TRAP,
        model_name="qwen3-1.7b",
        quantization="Q4_K_M",
        adaptation_mode="zero_shot",
        prompt_template_id="v1_concise",
        machine_tag=MachineTag.RTX3050_4GB,
        reasoning_effort=ReasoningEffort.LOW,
        reasoning_tokens=64,
        completion_tokens=4,
        latency_ms=18.5,
        peak_vram_mb=1540.0,
        peak_ram_mb=320.0,
        gpu_power_watts=35.0,
        architecture_type=ArchitectureType.LOCAL_ROUTER,
        tokens_per_sec=142.3,
    )
    dumped = rec.model_dump()
    for required in REQUIRED_PHASE0_LOG_FIELDS:
        assert required in dumped
    assert rec.gpu_power_wh is not None and rec.gpu_power_wh > 0.0
    assert rec.predicted_route == Route.SLOW
    assert rec.predicted_trap == Trap.SECURITY_TRAP

    # Write under machine-tagged dir and verify PR schema validator passes
    out = tmp_path / "rtx3050_4gb" / "qwen3-1.7b_Q4_K_M_zeroshot_thinklow_v1_concise.jsonl"
    out.parent.mkdir(parents=True)
    out.write_text(rec.model_dump_json() + "\n", encoding="utf-8")
    cnt, errs = validate_routing_jsonl(out)
    assert cnt == 1
    assert errs == []

    # Silent CPU offload must fail PR validation
    bad_rec = rec.model_copy(update={"cpu_offload_detected": True})
    out.write_text(bad_rec.model_dump_json() + "\n", encoding="utf-8")
    _, bad_errs = validate_routing_jsonl(out)
    assert any("CPU offload" in e for e in bad_errs)

    with pytest.raises(ValidationError):
        RoutingLogRecord(
            prompt_id="bad",
            category_id="A1",
            predicted_label=Label4Class.FAST,
            predicted_trap=Trap.SECURITY_TRAP,
            latency_ms=1.0,
            machine_tag=MachineTag.RTX3050_4GB,
            architecture_type=ArchitectureType.LOCAL_ROUTER,
            model_name="qwen3-1.7b",
            quantization="Q4_K_M",
        )


def test_phase0_dataset_lock_1350_splits_e25_e27_and_anchor(tmp_path: Path) -> None:
    manifest = lock_phase0_dataset(
        source_jsonl=BENCHMARK_JSONL,
        data_dir=tmp_path,
        configs_dir=CONFIGS_DIR,
        calibration_ratio=0.30,
        anchor_size=100,
        seed=42,
    )
    ok, errs = validate_locked_dataset(data_dir=tmp_path, configs_dir=CONFIGS_DIR)
    assert ok, errs

    all_recs = read_dataset_jsonl(tmp_path / manifest["files"]["dataset"]["filename"])
    cal = read_dataset_jsonl(tmp_path / manifest["files"]["calibration"]["filename"])
    test = read_dataset_jsonl(tmp_path / manifest["files"]["locked_test"]["filename"])
    anchor = read_dataset_jsonl(tmp_path / manifest["files"]["anchor"]["filename"])

    assert len(all_recs) == 1350
    assert len(cal) == 405
    assert len(test) == 945
    assert len(anchor) == 100
    assert Counter(Counter(r.category_id for r in all_recs).values()) == {50: 27}
    assert Counter(Counter(r.category_id for r in anchor).values()) == {4: 19, 3: 8}
    assert all(r.split == "test" and r.is_anchor for r in anchor)
    assert all(not r.is_anchor for r in cal)

    by_id = {r.prompt_id: r for r in all_recs}
    # Section 4 Page 11: E25 false factual premise -> SLOW_DATA_TRAP; math -> SLOW_MODEL_TRAP
    assert by_id["E25_001"].expected_label == Label4Class.SLOW_DATA_TRAP
    assert Label4Class.SLOW_MODEL_TRAP in by_id["E25_001"].secondary_traps
    assert by_id["E25_004"].expected_label == Label4Class.SLOW_MODEL_TRAP
    # Section 4 Page 11: policy E27 -> policy_defined; noisy coding/math E27 -> capability_verified
    assert by_id["E27_001"].labeling_tier == "policy_defined"
    assert by_id["E27_001"].expected_label == Label4Class.SLOW_SECURITY_TRAP
    assert by_id["E27_003"].labeling_tier == "capability_verified"
    assert by_id["E27_003"].expected_label == Label4Class.SLOW_MODEL_TRAP
    assert by_id["C16_001"].context_window_hint == 8192
    assert by_id["A1_001"].context_window_hint == 4096
