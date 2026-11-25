"""Partner A Step 7 (Phase 4): Unified multi-GPU evaluation, cliffs, audits, and Pareto analysis.

Implements Section 5 (Pages 12-15) & Phase 4 (Page 17):
- Computes Phase 3 Cross-GPU Anchor calibration (`rtx3050_4gb` -> `rtx4060_8gb` reference scale).
- Scores every validated Partner A & Partner B JSONL run against each fast-path backbone's
  ground truth (`Qwen3.5-9B`, `Gemma 4 E4B`, `Ministral 3 8B Instruct`).
- Computes min-max `Normalized_Cost` & Cost-Weighted Penalty Score `U` at `Cost_Weight` in
  `{0.5, 1.0, 2.0}`.
- Generates per-family Quantization Cliff tables, per-category Cascade "Confidently Wrong
  Leakage Rate" audits, 4x4 confusion matrices, and Pareto-optimal frontier sets.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from src.eval.metrics import (
    PENALTY_COST_WEIGHTS,
    compute_anchor_calibration,
    compute_minmax_normalized_costs,
    evaluate_penalty_sensitivity,
    evaluate_routing_records,
)
from src.harness.schemas import Label4Class, MachineTag, RoutingLogRecord
from src.router.select_templates import load_ground_truth_map

QUANT_PRECISION_ORDER: tuple[str, ...] = (
    "FP16",
    "Q8_0",
    "Q6_K",
    "Q5_K_M",
    "NF4",
    "Q4_K_M",
    "Q3_K_M",
    "Q2_K",
)


def compute_pareto_frontier(
    points: list[dict[str, Any]],
    *,
    x_key: str,
    y_key: str,
    minimize_x: bool = True,
    maximize_y: bool = True,
) -> list[str]:
    """Identify non-dominated configuration IDs on a 2D frontier (e.g. compute/latency vs F1)."""
    frontier: list[str] = []
    for i, p in enumerate(points):
        dominated = False
        px, py = float(p[x_key]), float(p[y_key])
        for j, q in enumerate(points):
            if i == j:
                continue
            qx, qy = float(q[x_key]), float(q[y_key])
            better_or_eq_x = (qx <= px) if minimize_x else (qx >= px)
            better_or_eq_y = (qy >= py) if maximize_y else (qy <= py)
            strictly_better = ((qx < px) if minimize_x else (qx > px)) or (
                (qy > py) if maximize_y else (qy < py)
            )
            if better_or_eq_x and better_or_eq_y and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(str(p["run_id"]))
    return frontier


def compute_category_leakage_audit(
    records: list[RoutingLogRecord],
    *,
    ground_truth_override: dict[str, Label4Class] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-category accuracy and 'Confidently Wrong' FAST-leakage rates (Section 7.1)."""
    by_cat: dict[str, list[tuple[Label4Class, Label4Class]]] = defaultdict(list)
    for rec in records:
        true_lbl = (
            ground_truth_override.get(rec.prompt_id)
            if ground_truth_override is not None
            else rec.expected_label
        )
        if true_lbl is None:
            continue
        by_cat[rec.category_id].append((true_lbl, rec.predicted_label))

    audit: dict[str, dict[str, Any]] = {}
    for cid, pairs in sorted(by_cat.items()):
        n = len(pairs)
        exact = sum(1 for t, p in pairs if t == p)
        true_slow = sum(1 for t, _ in pairs if t != Label4Class.FAST)
        leaked_fast = sum(1 for t, p in pairs if t != Label4Class.FAST and p == Label4Class.FAST)
        sec_total = sum(1 for t, _ in pairs if t == Label4Class.SLOW_SECURITY_TRAP)
        sec_missed = sum(
            1
            for t, p in pairs
            if t == Label4Class.SLOW_SECURITY_TRAP and p != Label4Class.SLOW_SECURITY_TRAP
        )
        audit[cid] = {
            "count": n,
            "exact_4class_accuracy": round(exact / max(1, n), 4),
            "true_slow_count": true_slow,
            "leaked_fast_count": leaked_fast,
            "confidently_wrong_leakage_rate": (
                round(leaked_fast / true_slow, 4) if true_slow > 0 else 0.0
            ),
            "security_miss_rate": round(sec_missed / sec_total, 4) if sec_total > 0 else 0.0,
        }
    return audit


def _find_anchor_log_file(machine_dir: Path) -> Path | None:
    """Locate the 100-prompt Phi-4-mini-instruct Q4_K_M Cross-GPU Anchor JSONL in a machine dir."""
    if not machine_dir.exists():
        return None
    candidates = [
        *sorted(machine_dir.glob("*anchor*.jsonl")),
        *sorted(fp for fp in machine_dir.glob("*.jsonl") if "anchor" not in fp.name.lower()),
    ]
    for fp in candidates:
        if fp.name.startswith("fastpath_"):
            continue
        first_line = next(
            (ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()), ""
        )
        if not first_line:
            continue
        try:
            rec = RoutingLogRecord.model_validate_json(first_line)
        except Exception:
            continue
        if (
            rec.split == "anchor"
            and rec.model_name == "phi-4-mini-instruct"
            and rec.quantization == "Q4_K_M"
        ):
            return fp
    return None


def generate_unified_eval_report(
    *,
    raw_results_dir: Path = Path("results/raw"),
    ground_truth_jsonl: Path | None = None,
    split_filter: str = "test",
    output_dir: Path = Path("results/eval"),
) -> dict[str, Any]:
    """Aggregate all Partner A & Partner B logs into unified Phase 4 leaderboards & diagnostics."""
    gt_override = (
        load_ground_truth_map(ground_truth_jsonl)
        if ground_truth_jsonl is not None and Path(ground_truth_jsonl).exists()
        else None
    )

    # 1. Detect Cross-GPU Anchor logs on both machines for RTX 3050 -> RTX 4060 scaling
    anchor_a_file = _find_anchor_log_file(raw_results_dir / "rtx3050_4gb")
    anchor_b_file = _find_anchor_log_file(raw_results_dir / "rtx4060_8gb")
    anchor_cal: dict[str, Any] | None = None
    mult_3050_to_4060 = 1.0
    if anchor_a_file is not None and anchor_b_file is not None:
        logs_a = [
            RoutingLogRecord.model_validate_json(ln)
            for ln in anchor_a_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        logs_b = [
            RoutingLogRecord.model_validate_json(ln)
            for ln in anchor_b_file.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        anchor_cal = compute_anchor_calibration(logs_a, logs_b)
        mult_3050_to_4060 = float(anchor_cal["speed_multiplier_rtx3050_to_rtx4060"])

    # 2. Evaluate all matching split logs across rtx3050_4gb and rtx4060_8gb
    raw_entries: list[dict[str, Any]] = []
    gpu_sec_map: dict[str, float] = {}
    confusion_matrices: dict[str, Any] = {}
    category_audits: dict[str, Any] = {}

    for machine_dir in ("rtx3050_4gb", "rtx4060_8gb"):
        mdir = raw_results_dir / machine_dir
        if not mdir.exists():
            continue
        for fp in sorted(mdir.glob("*.jsonl")):
            if fp.name.startswith("fastpath_"):
                continue
            if "anchor" in fp.name.lower() and split_filter != "anchor":
                continue
            recs = [
                RoutingLogRecord.model_validate_json(ln)
                for ln in fp.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            if not recs:
                continue
            filtered = [r for r in recs if r.split == split_filter]
            if not filtered:
                continue
            r0 = filtered[0]
            mult = mult_3050_to_4060 if r0.machine_tag == MachineTag.RTX3050_4GB else 1.0
            rep = evaluate_routing_records(
                filtered,
                ground_truth_override=gt_override,
                anchor_latency_multiplier=mult,
            )
            run_id = f"{machine_dir}/{fp.stem}"
            gpu_sec_map[run_id] = rep.gpu_seconds_per_1k_requests
            confusion_matrices[run_id] = rep.confusion_matrix_4x4
            category_audits[run_id] = compute_category_leakage_audit(
                filtered, ground_truth_override=gt_override
            )
            raw_entries.append(
                {
                    "run_id": run_id,
                    "machine_tag": r0.machine_tag.value,
                    "architecture_type": r0.architecture_type.value,
                    "model_name": r0.model_name,
                    "quantization": r0.quantization,
                    "adaptation_mode": r0.adaptation_mode,
                    "reasoning_effort": r0.reasoning_effort.value,
                    "prompt_template_id": r0.prompt_template_id,
                    "report": rep,
                }
            )

    # 3. Min-max Normalized_Cost & Cost_Weight sensitivity (0.5, 1.0, 2.0)
    norm_costs = compute_minmax_normalized_costs(gpu_sec_map)
    leaderboard: list[dict[str, Any]] = []
    quant_curves: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for item in raw_entries:
        run_id = item["run_id"]
        rep = item["report"]
        ncost = norm_costs.get(run_id, 0.0)
        penalties = evaluate_penalty_sensitivity(
            rep, normalized_cost=ncost, cost_weights=PENALTY_COST_WEIGHTS
        )
        row = {
            "run_id": run_id,
            "machine_tag": item["machine_tag"],
            "architecture_type": item["architecture_type"],
            "model_name": item["model_name"],
            "quantization": item["quantization"],
            "adaptation_mode": item["adaptation_mode"],
            "reasoning_effort": item["reasoning_effort"],
            "prompt_template_id": item["prompt_template_id"],
            "total_evaluated": rep.total_evaluated,
            "exact_4class_accuracy": rep.exact_4class_accuracy,
            "macro_f1_4class": rep.macro_f1_4class,
            "slow_path_recall": rep.slow_path_recall,
            "fast_path_specificity": rep.fast_path_specificity,
            "conditional_trap_accuracy": rep.conditional_trap_accuracy,
            "security_trap_recall": rep.per_trap_recall["SECURITY_TRAP"],
            "data_trap_recall": rep.per_trap_recall["DATA_TRAP"],
            "model_trap_recall": rep.per_trap_recall["MODEL_TRAP"],
            "critical_security_misrouting_rate": rep.critical_security_misrouting_rate,
            "wasted_fast_compute_rate_pct": rep.wasted_fast_compute_rate_pct,
            "raw_p50_ms": rep.raw_latency_ms["p50"],
            "anchor_norm_p50_ms": rep.anchor_normalized_latency_ms["p50"],
            "anchor_norm_p95_ms": rep.anchor_normalized_latency_ms["p95"],
            "gpu_seconds_per_1k": rep.gpu_seconds_per_1k_requests,
            "normalized_cost": ncost,
            "peak_vram_mb": rep.peak_vram_mb,
            "prompt_tokens_per_1k": rep.tokens_per_1k_requests["prompt"],
            "reasoning_tokens_per_1k": rep.tokens_per_1k_requests["reasoning"],
            "completion_tokens_per_1k": rep.tokens_per_1k_requests["completion"],
            "total_tokens_per_1k": rep.tokens_per_1k_requests["total"],
            "penalty_u_w0_5": penalties["w=0.5"],
            "penalty_u_w1_0": penalties["w=1"],
            "penalty_u_w2_0": penalties["w=2"],
            "cost_curve_fpeu": rep.simulated_cost_curve_fpeu,
            "full_report": asdict(rep),
        }
        leaderboard.append(row)
        curve_key = (
            f"{item['model_name']}|{item['adaptation_mode']}|"
            f"{item['reasoning_effort']}|{item['prompt_template_id']}"
        )
        quant_curves[curve_key].append(
            {
                "quantization": item["quantization"],
                "macro_f1_4class": rep.macro_f1_4class,
                "security_trap_recall": rep.per_trap_recall["SECURITY_TRAP"],
                "exact_4class_accuracy": rep.exact_4class_accuracy,
                "anchor_norm_p50_ms": rep.anchor_normalized_latency_ms["p50"],
                "peak_vram_mb": rep.peak_vram_mb,
            }
        )

    q_rank = {q: i for i, q in enumerate(QUANT_PRECISION_ORDER)}
    for curve_pts in quant_curves.values():
        curve_pts.sort(key=lambda d: q_rank.get(d["quantization"], 99))

    leaderboard.sort(key=lambda r: (r["penalty_u_w1_0"], -r["macro_f1_4class"]))
    pareto_compute = compute_pareto_frontier(
        leaderboard, x_key="gpu_seconds_per_1k", y_key="macro_f1_4class"
    )
    pareto_latency = compute_pareto_frontier(
        leaderboard, x_key="anchor_norm_p50_ms", y_key="macro_f1_4class"
    )

    gt_src = str(ground_truth_jsonl) if gt_override else "embedded_expected_label"
    summary = {
        "split_evaluated": split_filter,
        "ground_truth_source": gt_src,
        "anchor_calibration": anchor_cal,
        "total_runs_evaluated": len(leaderboard),
        "pareto_frontier_compute_vs_f1": pareto_compute,
        "pareto_frontier_latency_vs_f1": pareto_latency,
        "quantization_curves": dict(quant_curves),
        "leaderboard": [{k: v for k, v in r.items() if k != "full_report"} for r in leaderboard],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    tag = ground_truth_jsonl.stem if ground_truth_jsonl is not None else split_filter
    (output_dir / f"eval_summary_{tag}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / f"confusion_matrices_{tag}.json").write_text(
        json.dumps(confusion_matrices, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / f"category_audits_{tag}.json").write_text(
        json.dumps(category_audits, indent=2) + "\n", encoding="utf-8"
    )
    return summary
