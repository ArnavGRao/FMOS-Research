"""Execute Cascade offline replay evaluation across k in {2, 3, 5}."""

from __future__ import annotations

import pathlib
from src.cascade.replay import evaluate_offline_cascade_k
from src.eval.metrics import evaluate_routing_records
from src.harness.config import get_settings
from src.harness.dataset import TIER2_FALLBACK_TRAP
from src.harness.schemas import (
    ArchitectureType,
    FastPathReplayRecord,
    MachineTag,
    PerModelGroundTruthRecord,
    Route,
    RoutingLogRecord,
    Trap,
    to_label_4class,
)
from src.harness.validator import validate_routing_jsonl


def main() -> None:
    settings = get_settings()
    rf_path = pathlib.Path("results/raw/rtx4060_8gb/fastpath_qwen3.5_9b_5runs.jsonl")
    gt_path = pathlib.Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl")

    gt_map: dict[str, PerModelGroundTruthRecord] = {}
    with gt_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                g = PerModelGroundTruthRecord.model_validate_json(line)
                gt_map[g.prompt_id] = g

    replays: list[FastPathReplayRecord] = []
    with rf_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = FastPathReplayRecord.model_validate_json(line)
                if r.split == "test":
                    replays.append(r)

    print(f"Evaluating Cascade offline on {len(replays)} Test prompts...")

    k_values = [2, 3, 5]
    for k in k_values:
        out_file = pathlib.Path(f"results/raw/rtx4060_8gb/cascade_qwen3.5_9b_Q4_K_M_k{k}.jsonl")
        with out_file.open("w", encoding="utf-8") as fh:
            for replay in replays:
                gt = gt_map.get(replay.prompt_id)
                expected_label = gt.expected_label if gt else None

                fallback = TIER2_FALLBACK_TRAP.get(
                    replay.category_id, to_label_4class(Route.SLOW, Trap.MODEL_TRAP)
                )
                if "SECURITY" in fallback.value:
                    trap_choice = Trap.SECURITY_TRAP
                elif "DATA" in fallback.value:
                    trap_choice = Trap.DATA_TRAP
                else:
                    trap_choice = Trap.MODEL_TRAP

                pred_label, outcome, wasted_toks = evaluate_offline_cascade_k(
                    replay, k=k, post_disagreement_trap=trap_choice
                )

                selected = replay.samples[:k]
                tot_lat = sum(s.latency_ms for s in selected) + (150.0 if not outcome.agreed else 0.0)
                tot_comp = sum(s.completion_tokens for s in selected)
                tot_reas = sum(s.reasoning_tokens for s in selected)
                vram = max(s.peak_vram_mb for s in selected)
                ram = max(s.peak_ram_mb for s in selected)

                log_rec = RoutingLogRecord(
                    prompt_id=replay.prompt_id,
                    split=replay.split,
                    expected_label=expected_label,
                    predicted_label=pred_label,
                    model_name="qwen3.5-9b",
                    quantization="Q4_K_M",
                    adaptation_mode="cascade",
                    prompt_template_id=f"cascade_k{k}",
                    machine_tag=MachineTag.RTX4060_8GB,
                    reasoning_effort=replay.reasoning_effort,
                    reasoning_tokens=tot_reas,
                    completion_tokens=tot_comp,
                    latency_ms=round(tot_lat, 2),
                    peak_vram_mb=vram,
                    peak_ram_mb=ram,
                    run_index=k,
                    raw_output=f"agreed={outcome.agreed}; score={outcome.agreement_score}",
                    category_id=replay.category_id,
                    architecture_type=ArchitectureType.CASCADE,
                    backend="offline_replay",
                    fast_path_backbone="qwen3.5-9b",
                    fast_worker_calls=k + (1 if not outcome.agreed else 0),
                    wasted_fast_tokens=wasted_toks,
                    context_window=replay.context_window,
                    kv_cache_quant=replay.kv_cache_quant,
                )
                fh.write(log_rec.model_dump_json() + "\n")

        cnt, errs = validate_routing_jsonl(out_file)
        recs = [
            RoutingLogRecord.model_validate_json(l)
            for l in out_file.read_text("utf-8").splitlines()
            if l.strip()
        ]
        rep = evaluate_routing_records(recs)
        lat_mean = rep.raw_latency_ms.get("mean", 0.0)
        print(f"Cascade k={k}: rows={cnt}, errors={errs}")
        print(f"  4-Class Acc: {rep.exact_4class_accuracy:.2%}, Macro F1: {rep.macro_f1_4class:.3f}, Trap Acc: {rep.conditional_trap_accuracy:.2%}")
        print(f"  Wasted Fast Compute Rate: {rep.wasted_fast_compute_rate_pct:.2f}%, Latency mean: {lat_mean:.1f} ms, Penalty U: {rep.penalty_score_u:.3f}")


if __name__ == "__main__":
    main()
