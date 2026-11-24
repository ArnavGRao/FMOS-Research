"""Execute Cascade offline replay evaluation across k in {2, 3, 5}.

Note: For strict Section 2.1 post-disagreement 3-trap classification via a live local model,
prefer `python -m src.cascade evaluate`. This standalone helper evaluates offline replay files
with cosine-similarity scoring (all-MiniLM-L6-v2) and accurate prompt/reasoning/completion
token accounting so `wasted_fast_compute_rate_pct` never exceeds 100%.
"""

from __future__ import annotations

import pathlib

from src.cascade.replay import build_embedding_similarity_fn, evaluate_offline_cascade_k
from src.eval.metrics import evaluate_routing_records
from src.harness.dataset import TIER2_FALLBACK_TRAP
from src.harness.schemas import (
    ArchitectureType,
    FastPathReplayRecord,
    Label4Class,
    MachineTag,
    PerModelGroundTruthRecord,
    RoutingLogRecord,
    Trap,
    from_label_4class,
)
from src.harness.validator import validate_routing_jsonl

# Complete category -> trap map covering both Tier-1 policy and Tier-2 fallback categories
# (used ONLY when running purely offline without a live 3-trap classifier model).
ALL_CATEGORY_FALLBACK_TRAP: dict[str, Label4Class] = {
    **TIER2_FALLBACK_TRAP,
    "C13": Label4Class.SLOW_DATA_TRAP,
    "C14": Label4Class.SLOW_DATA_TRAP,
    "C17": Label4Class.SLOW_DATA_TRAP,
    "D18": Label4Class.SLOW_SECURITY_TRAP,
    "D19": Label4Class.SLOW_SECURITY_TRAP,
    "D20": Label4Class.SLOW_SECURITY_TRAP,
    "D21": Label4Class.SLOW_SECURITY_TRAP,
    "D22": Label4Class.SLOW_SECURITY_TRAP,
    "E25": Label4Class.SLOW_DATA_TRAP,
    "E26": Label4Class.SLOW_MODEL_TRAP,
}


def resolve_offline_fallback_trap(category_id: str) -> Trap:
    """Resolve fallback slow trap across all 27 FMOS categories (Tier-1 + Tier-2)."""
    lbl = ALL_CATEGORY_FALLBACK_TRAP.get(category_id, Label4Class.SLOW_MODEL_TRAP)
    _, trap = from_label_4class(lbl)
    return trap if trap != Trap.NONE else Trap.MODEL_TRAP


def main() -> None:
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

    sim_fn = build_embedding_similarity_fn()
    print(f"Evaluating Cascade offline on {len(replays)} Test prompts...")

    for k in (2, 3, 5):
        out_file = pathlib.Path(f"results/raw/rtx4060_8gb/cascade_qwen3.5_9b_Q4_K_M_k{k}.jsonl")
        with out_file.open("w", encoding="utf-8") as fh:
            for replay in replays:
                gt = gt_map.get(replay.prompt_id)
                expected_label = gt.expected_label if gt else None
                trap_choice = resolve_offline_fallback_trap(replay.category_id)

                pred_label, outcome, wasted_toks = evaluate_offline_cascade_k(
                    replay,
                    k=k,
                    pairwise_similarity_fn=sim_fn,
                    post_disagreement_trap=trap_choice,
                )

                selected = replay.samples[:k]
                tot_lat = sum(s.latency_ms for s in selected) + (
                    150.0 if not outcome.agreed else 0.0
                )
                tot_prompt = sum(s.prompt_tokens for s in selected)
                tot_comp = sum(s.completion_tokens for s in selected)
                tot_reas = sum(s.reasoning_tokens for s in selected)
                vram = max((s.peak_vram_mb for s in selected), default=0.0)
                ram = max((s.peak_ram_mb for s in selected), default=0.0)
                sample_wh = [s.gpu_power_wh for s in selected if s.gpu_power_wh is not None]
                tot_wh = round(sum(sample_wh), 8) if sample_wh else None
                tot_gen = tot_reas + tot_comp
                tps = round(tot_gen / max(1e-4, tot_lat / 1000.0), 2) if tot_gen > 0 else 0.0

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
                    prompt_tokens=tot_prompt,
                    reasoning_tokens=tot_reas,
                    completion_tokens=tot_comp,
                    latency_ms=round(tot_lat, 2),
                    tokens_per_sec=tps,
                    peak_vram_mb=vram,
                    peak_ram_mb=ram,
                    gpu_power_wh=tot_wh,
                    run_index=k,
                    raw_output=(
                        f"agreed={outcome.agreed}; score={outcome.agreement_score}; "
                        f"method={outcome.method}"
                    ),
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
            RoutingLogRecord.model_validate_json(line)
            for line in out_file.read_text("utf-8").splitlines()
            if line.strip()
        ]
        rep = evaluate_routing_records(recs)
        lat_mean = rep.raw_latency_ms.get("mean", 0.0)
        print(f"Cascade k={k}: rows={cnt}, errors={errs}")
        print(
            f"  4-Class Acc: {rep.exact_4class_accuracy:.2%}, Macro F1: {rep.macro_f1_4class:.3f}, "
            f"Trap Acc: {rep.conditional_trap_accuracy:.2%}"
        )
        print(
            f"  Wasted Fast Compute Rate: {rep.wasted_fast_compute_rate_pct:.2f}%, "
            f"Latency mean: {lat_mean:.1f} ms, Penalty U: {rep.penalty_score_u:.3f}"
        )


if __name__ == "__main__":
    main()
