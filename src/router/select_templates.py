"""Partner A Step 4 (Mid-Fork Sync): Calibration scoring and winning Mode A template selection.

Evaluates Phase 1 Calibration logs (`results/raw/rtx3050_4gb/*.jsonl`, strictly `split=calibration`)
against Partner B's merged Tier-2 per-model ground-truth files (primary:
`data/ground_truth/ground_truth_qwen3.5_9b.jsonl`) to select and lock the winning Zero-Shot
and Few-Shot prompt templates (`configs/locked_templates.json`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.eval.metrics import evaluate_routing_records
from src.harness.schemas import Label4Class, PerModelGroundTruthRecord, RoutingLogRecord


def load_ground_truth_map(gt_path: Path) -> dict[str, Label4Class]:
    """Load `prompt_id -> expected_label` from a Partner B per-model ground-truth JSONL."""
    gt: dict[str, Label4Class] = {}
    with Path(gt_path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            rec = PerModelGroundTruthRecord.model_validate_json(line)
            gt[rec.prompt_id] = rec.expected_label
    return gt


def score_calibration_logs(
    *,
    results_dir: Path = Path("results/raw/rtx3050_4gb"),
    ground_truth_jsonl: Path | None = None,
    min_rows: int = 405,
) -> dict[str, Any]:
    """Score all complete Phase 1 calibration runs and pick winning Zero-Shot & Few-Shot templates.

    Selection criterion (Section 5.5): lowest mean Cost-Weighted Penalty Score `U` (w=0 error
    penalty: 8*SecMiss + 4*OtherSlowLeak + 2*WrongTrap + 1*FastOverEsc), breaking ties by
    highest mean 4-Class Macro F1.
    """
    gt_override = (
        load_ground_truth_map(ground_truth_jsonl)
        if ground_truth_jsonl is not None and Path(ground_truth_jsonl).exists()
        else None
    )

    per_file_rows: list[dict[str, Any]] = []
    by_mode_template: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for fp in sorted(Path(results_dir).glob("*.jsonl")):
        if fp.name.startswith("fastpath_"):
            continue
        recs = [
            RoutingLogRecord.model_validate_json(ln)
            for ln in fp.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if len(recs) < min_rows:
            continue
        if any(r.split != "calibration" for r in recs):
            continue
        r0 = recs[0]
        if r0.adaptation_mode not in {"zero_shot", "few_shot"}:
            continue

        rep = evaluate_routing_records(recs, ground_truth_override=gt_override)
        entry = {
            "file": fp.name,
            "model_name": r0.model_name,
            "quantization": r0.quantization,
            "adaptation_mode": r0.adaptation_mode,
            "reasoning_effort": r0.reasoning_effort.value,
            "prompt_template_id": r0.prompt_template_id,
            "evaluated_rows": rep.total_evaluated,
            "exact_4class_accuracy": rep.exact_4class_accuracy,
            "macro_f1_4class": rep.macro_f1_4class,
            "security_trap_recall": rep.per_trap_recall["SECURITY_TRAP"],
            "slow_path_recall": rep.slow_path_recall,
            "fast_path_specificity": rep.fast_path_specificity,
            "penalty_score_u_err": rep.penalty_score_u,
            "p50_latency_ms": rep.raw_latency_ms["p50"],
            "peak_vram_mb": rep.peak_vram_mb,
        }
        per_file_rows.append(entry)
        by_mode_template[(r0.adaptation_mode, r0.prompt_template_id)].append(entry)

    template_summary: dict[str, dict[str, dict[str, Any]]] = {"zero_shot": {}, "few_shot": {}}
    winners: dict[str, str] = {}

    for mode in ("zero_shot", "few_shot"):
        candidates: list[tuple[float, float, str]] = []
        for (m, tmpl), entries in sorted(by_mode_template.items()):
            if m != mode:
                continue
            n = len(entries)
            mean_u = round(sum(e["penalty_score_u_err"] for e in entries) / n, 4)
            mean_f1 = round(sum(e["macro_f1_4class"] for e in entries) / n, 4)
            mean_acc = round(sum(e["exact_4class_accuracy"] for e in entries) / n, 4)
            mean_sec = round(sum(e["security_trap_recall"] for e in entries) / n, 4)
            template_summary[mode][tmpl] = {
                "runs_averaged": n,
                "mean_penalty_u_err": mean_u,
                "mean_macro_f1": mean_f1,
                "mean_exact_accuracy": mean_acc,
                "mean_security_recall": mean_sec,
            }
            # Lower U is better; tie-break by higher Macro F1
            candidates.append((mean_u, -mean_f1, tmpl))
        if candidates:
            candidates.sort()
            winners[mode] = candidates[0][2]

    return {
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "ground_truth_source": str(ground_truth_jsonl) if gt_override else "nominal_phase0_labels",
        "is_final_midfork_locked": gt_override is not None,
        "selection_criterion": "lowest_mean_penalty_u_err_then_highest_macro_f1",
        "winning_templates": winners,
        "template_summary": template_summary,
        "scored_calibration_files": len(per_file_rows),
        "per_file_metrics": per_file_rows,
    }


def write_locked_templates(
    *,
    results_dir: Path = Path("results/raw/rtx3050_4gb"),
    ground_truth_jsonl: Path | None = None,
    output_path: Path = Path("configs/locked_templates.json"),
    min_rows: int = 405,
) -> dict[str, Any]:
    """Score calibration sweeps and write `configs/locked_templates.json`."""
    report = score_calibration_logs(
        results_dir=results_dir,
        ground_truth_jsonl=ground_truth_jsonl,
        min_rows=min_rows,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
