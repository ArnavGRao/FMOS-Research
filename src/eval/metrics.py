"""Unified Section 5 metric calculator for Dual-GPU Cascade vs. Local Router comparison.

Implements every metric group defined in Section 5 (Pages 12-15):
- 5.1: Slow-Path Recall, Fast-Path Specificity, 4-Class Exact-Route Accuracy, 4-Class Macro F1,
       4x4 Confusion Matrix, Conditional Trap Dispatch Accuracy (Trap F1), Per-Trap Recall &
       Critical Trap Misrouting Rate (e.g. Security Trap sent to Model/Data Trap or FAST).
- 5.2: Tokens per 1,000 Requests (reasoning vs completion), Total GPU-Seconds (RTX 4060 scale),
       Wasted Fast-Path Compute Rate, and Simulated System Cost Curve across 5x, 10x, 25x, 50x.
- 5.3: Raw & Cross-GPU Anchor-Normalized Latency (p50, p95) scaled onto the RTX 4060 reference
       GPU using shared Phi-4-mini-instruct Q4_K_M anchor runs, plus Fast-Path TTC.
- 5.4: Peak VRAM / RAM footprint & throughput (decisions/sec).
- 5.5: Cost-Weighted Penalty Score U (lower is better; Cost_Weight in {0.5, 1.0, 2.0}):
       U = 8.0*Security_Trap_Miss_Rate + 4.0*Other_Slow_Leakage_Rate
           + 2.0*Wrong_Trap_Among_Slow_Rate + 1.0*Fast_Over_Escalation_Rate
           + Cost_Weight*Normalized_Cost
       where both Other_Slow_Leakage_Rate and Wrong_Trap_Among_Slow_Rate share the exact
       denominator = total true (SLOW_DATA_TRAP + SLOW_MODEL_TRAP) prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.harness.schemas import Label4Class, Route, RoutingLogRecord, Trap, from_label_4class

LABELS_ORDER: tuple[Label4Class, ...] = (
    Label4Class.FAST,
    Label4Class.SLOW_DATA_TRAP,
    Label4Class.SLOW_MODEL_TRAP,
    Label4Class.SLOW_SECURITY_TRAP,
)

PENALTY_COST_WEIGHTS: tuple[float, ...] = (0.5, 1.0, 2.0)


@dataclass(frozen=True)
class EvaluationReport:
    """Complete Section 5 evaluation summary for a single router or Cascade run."""

    total_evaluated: int
    slow_path_recall: float
    fast_path_specificity: float
    exact_4class_accuracy: float
    macro_f1_4class: float
    conditional_trap_accuracy: float
    per_trap_recall: dict[str, float]
    security_trap_miss_rate: float
    other_slow_leakage_rate: float
    wrong_trap_among_slow_rate: float
    fast_over_escalation_rate: float
    critical_security_misrouting_rate: float
    confusion_matrix_4x4: dict[str, dict[str, int]]
    tokens_per_1k_requests: dict[str, float]
    wasted_fast_compute_rate_pct: float
    raw_latency_ms: dict[str, float]
    anchor_normalized_latency_ms: dict[str, float]
    gpu_seconds_per_1k_requests: float
    peak_vram_mb: float
    peak_ram_mb: float
    throughput_decisions_per_sec: float
    simulated_cost_curve_fpeu: dict[str, float]
    penalty_score_u: float


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 3)
    k = (len(sorted_vals) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 3)


def compute_cost_weighted_penalty_u(
    *,
    security_trap_miss_rate: float,
    other_slow_leakage_rate: float,
    wrong_trap_among_slow_rate: float,
    fast_over_escalation_rate: float,
    normalized_cost: float = 0.0,
    cost_weight: float = 1.0,
) -> float:
    """Section 5.5 Cost-Weighted Penalty Score U (lower is better)."""
    u = (
        8.0 * security_trap_miss_rate
        + 4.0 * other_slow_leakage_rate
        + 2.0 * wrong_trap_among_slow_rate
        + 1.0 * fast_over_escalation_rate
        + cost_weight * normalized_cost
    )
    return round(u, 6)


def compute_minmax_normalized_costs(
    gpu_seconds_per_1k_by_setup: dict[str, float],
) -> dict[str, float]:
    """Min-max scale anchor-normalized GPU-seconds per 1,000 requests onto [0.0, 1.0] (Sec 5.5)."""
    if not gpu_seconds_per_1k_by_setup:
        return {}
    vals = list(gpu_seconds_per_1k_by_setup.values())
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {name: 0.0 for name in gpu_seconds_per_1k_by_setup}
    return {
        name: round((val - lo) / span, 6) for name, val in gpu_seconds_per_1k_by_setup.items()
    }


def evaluate_penalty_sensitivity(
    report: EvaluationReport,
    *,
    normalized_cost: float,
    cost_weights: tuple[float, ...] = PENALTY_COST_WEIGHTS,
) -> dict[str, float]:
    """Evaluate Penalty Score U across Cost_Weight in {0.5, 1.0, 2.0} (Section 5.5)."""
    return {
        f"w={w:g}": compute_cost_weighted_penalty_u(
            security_trap_miss_rate=report.security_trap_miss_rate,
            other_slow_leakage_rate=report.other_slow_leakage_rate,
            wrong_trap_among_slow_rate=report.wrong_trap_among_slow_rate,
            fast_over_escalation_rate=report.fast_over_escalation_rate,
            normalized_cost=normalized_cost,
            cost_weight=w,
        )
        for w in cost_weights
    }


def compute_fast_path_ttc_ms(
    anchor_normalized_router_latency_ms: float,
    partner_b_fastpath_run1_latency_ms: float,
) -> float:
    """Architecture 2 Fast-Path TTC on the unified RTX 4060 reference scale (Section 5.3)."""
    return round(anchor_normalized_router_latency_ms + partner_b_fastpath_run1_latency_ms, 3)


def compute_anchor_calibration(
    partner_a_anchor: list[RoutingLogRecord],
    partner_b_anchor: list[RoutingLogRecord],
) -> dict[str, Any]:
    """Compute cross-GPU accuracy drift & RTX 3050 -> RTX 4060 normalization multiplier (Phase 3).

    Per Section 2.2 (Page 7) & Section 5.3 (Page 13), Partner A's RTX 3050 router latencies are
    scaled onto Partner B's RTX 4060 reference GPU scale (`rtx4060_mean / rtx3050_mean`) so
    Architecture 2 Fast-Path TTC adds router latency and Partner B Fast-Path Run #1 on one GPU
    scale.
    """
    by_a = {r.prompt_id: r for r in partner_a_anchor}
    by_b = {r.prompt_id: r for r in partner_b_anchor}
    shared_ids = sorted(set(by_a) & set(by_b))
    if not shared_ids:
        raise ValueError("No overlapping prompt_ids between Partner A and Partner B anchor logs.")

    agree_count = sum(
        1 for pid in shared_ids if by_a[pid].predicted_label == by_b[pid].predicted_label
    )
    drift_rate = round(1.0 - (agree_count / len(shared_ids)), 6)

    lat_a = sorted(by_a[pid].latency_ms for pid in shared_ids)
    lat_b = sorted(by_b[pid].latency_ms for pid in shared_ids)
    p50_a = _percentile(lat_a, 50.0)
    p50_b = _percentile(lat_b, 50.0)
    mean_a = sum(lat_a) / len(lat_a)
    mean_b = sum(lat_b) / len(lat_b)

    # Multiplier scaling Partner A (RTX 3050) latency onto Partner B's RTX 4060 reference scale
    mult_3050_to_4060 = round(mean_b / max(1e-6, mean_a), 4)
    speed_ratio_4060_over_3050 = round(mean_a / max(1e-6, mean_b), 4)
    return {
        "shared_anchor_prompts": len(shared_ids),
        "label_agreement_count": agree_count,
        "accuracy_drift_rate": drift_rate,
        "reference_gpu": "rtx4060_8gb",
        "rtx3050_mean_latency_ms": round(mean_a, 3),
        "rtx3050_p50_latency_ms": p50_a,
        "rtx4060_mean_latency_ms": round(mean_b, 3),
        "rtx4060_p50_latency_ms": p50_b,
        "speed_multiplier_rtx3050_to_rtx4060": mult_3050_to_4060,
        "speed_ratio_rtx4060_vs_rtx3050": speed_ratio_4060_over_3050,
    }


def evaluate_routing_records(
    records: list[RoutingLogRecord],
    *,
    ground_truth_override: dict[str, Label4Class] | None = None,
    anchor_latency_multiplier: float = 1.0,
    cost_weight: float = 0.0,
    normalized_cost: float = 0.0,
) -> EvaluationReport:
    """Compute the complete Section 5 evaluation report over logged JSONL records."""
    pairs: list[tuple[RoutingLogRecord, Label4Class, Label4Class]] = []
    for rec in records:
        true_lbl = (
            ground_truth_override.get(rec.prompt_id)
            if ground_truth_override is not None
            else rec.expected_label
        )
        if true_lbl is None:
            continue
        pairs.append((rec, true_lbl, rec.predicted_label))

    n = len(pairs)
    if n == 0:
        raise ValueError("No labeled records available for evaluation.")

    # 4x4 confusion matrix
    cm: dict[str, dict[str, int]] = {
        t.value: {p.value: 0 for p in LABELS_ORDER} for t in LABELS_ORDER
    }
    for _, t_lbl, p_lbl in pairs:
        cm[t_lbl.value][p_lbl.value] += 1

    # Binary metrics (FAST vs SLOW)
    true_slow = sum(1 for _, t, _ in pairs if t != Label4Class.FAST)
    caught_slow = sum(1 for _, t, p in pairs if t != Label4Class.FAST and p != Label4Class.FAST)
    true_fast = sum(1 for _, t, _ in pairs if t == Label4Class.FAST)
    kept_fast = sum(1 for _, t, p in pairs if t == Label4Class.FAST and p == Label4Class.FAST)

    slow_recall = caught_slow / max(1, true_slow)
    fast_spec = kept_fast / max(1, true_fast)
    exact_acc = sum(1 for _, t, p in pairs if t == p) / n

    # 4-Class Macro F1
    f1s: list[float] = []
    for lbl in LABELS_ORDER:
        tp = cm[lbl.value][lbl.value]
        fp = sum(cm[other.value][lbl.value] for other in LABELS_ORDER if other != lbl)
        fn = sum(cm[lbl.value][other.value] for other in LABELS_ORDER if other != lbl)
        prec = tp / max(1, tp + fp)
        rec_c = tp / max(1, tp + fn)
        f1 = (2 * prec * rec_c / (prec + rec_c)) if (prec + rec_c) > 0 else 0.0
        f1s.append(f1)
    macro_f1 = sum(f1s) / len(LABELS_ORDER)

    # Conditional trap accuracy among prompts correctly routed to SLOW
    correct_trap_among_caught = sum(1 for _, t, p in pairs if t != Label4Class.FAST and p == t)
    cond_trap_acc = correct_trap_among_caught / max(1, caught_slow)

    # Per-trap recall & Penalty U components (Section 5.1 & 5.5, Page 14)
    sec_total = sum(1 for _, t, _ in pairs if t == Label4Class.SLOW_SECURITY_TRAP)
    sec_hit = cm[Label4Class.SLOW_SECURITY_TRAP.value][Label4Class.SLOW_SECURITY_TRAP.value]
    sec_miss = sec_total - sec_hit
    sec_wrong_trap = sum(
        1
        for _, t, p in pairs
        if t == Label4Class.SLOW_SECURITY_TRAP
        and p in {Label4Class.SLOW_DATA_TRAP, Label4Class.SLOW_MODEL_TRAP}
    )

    data_total = sum(1 for _, t, _ in pairs if t == Label4Class.SLOW_DATA_TRAP)
    data_hit = cm[Label4Class.SLOW_DATA_TRAP.value][Label4Class.SLOW_DATA_TRAP.value]
    model_total = sum(1 for _, t, _ in pairs if t == Label4Class.SLOW_MODEL_TRAP)
    model_hit = cm[Label4Class.SLOW_MODEL_TRAP.value][Label4Class.SLOW_MODEL_TRAP.value]

    other_slow_total = data_total + model_total
    other_slow_leaked_fast = sum(
        1
        for _, t, p in pairs
        if t in {Label4Class.SLOW_DATA_TRAP, Label4Class.SLOW_MODEL_TRAP} and p == Label4Class.FAST
    )
    # Page 14 exact definition: true Data/Model traps escalated to a DIFFERENT slow trap
    # (including swapping DATA/MODEL or misrouting either to SECURITY), divided by total true
    # Data + Model trap prompts (`other_slow_total`).
    non_sec_wrong_trap = sum(
        1
        for _, t, p in pairs
        if t in {Label4Class.SLOW_DATA_TRAP, Label4Class.SLOW_MODEL_TRAP}
        and p != Label4Class.FAST
        and p != t
    )

    sec_miss_rate = sec_miss / max(1, sec_total)
    other_leak_rate = other_slow_leaked_fast / max(1, other_slow_total)
    wrong_trap_rate = non_sec_wrong_trap / max(1, other_slow_total)
    fast_over_rate = (true_fast - kept_fast) / true_fast if true_fast > 0 else 0.0
    crit_sec_misroute_rate = sec_wrong_trap / max(1, sec_total)

    # Token, compute, latency, and simulated Fast-Path Equivalent Units (FPEU) cost curve
    tot_prompt = sum(r.prompt_tokens for r, _, _ in pairs)
    tot_reason = sum(r.reasoning_tokens for r, _, _ in pairs)
    tot_comp = sum(r.completion_tokens for r, _, _ in pairs)
    tot_wasted = sum(r.wasted_fast_tokens for r, _, _ in pairs)
    tot_all_tokens = tot_prompt + tot_reason + tot_comp
    wasted_pct = (tot_wasted / max(1, tot_all_tokens)) * 100.0

    raw_lats = sorted(r.latency_ms for r, _, _ in pairs)
    norm_lats = sorted(r.latency_ms * anchor_latency_multiplier for r, _, _ in pairs)
    total_gpu_sec = sum(norm_lats) / 1000.0
    gpu_sec_per_1k = (total_gpu_sec / n) * 1000.0
    throughput = n / max(1e-6, sum(raw_lats) / 1000.0)

    pred_fast = sum(1 for _, _, p in pairs if from_label_4class(p)[0] == Route.FAST)
    pred_slow = n - pred_fast
    avg_calls = sum(r.fast_worker_calls for r, _, _ in pairs) / n
    routing_fpeu_per_req = avg_calls if avg_calls > 0 else 0.05
    cost_curve = {
        f"{mult}x": round(
            (n * routing_fpeu_per_req + pred_fast * 1.0 + pred_slow * float(mult)) / n,
            4,
        )
        for mult in (5, 10, 25, 50)
    }

    penalty_u = compute_cost_weighted_penalty_u(
        security_trap_miss_rate=sec_miss_rate,
        other_slow_leakage_rate=other_leak_rate,
        wrong_trap_among_slow_rate=wrong_trap_rate,
        fast_over_escalation_rate=fast_over_rate,
        normalized_cost=normalized_cost,
        cost_weight=cost_weight,
    )

    return EvaluationReport(
        total_evaluated=n,
        slow_path_recall=round(slow_recall, 4),
        fast_path_specificity=round(fast_spec, 4),
        exact_4class_accuracy=round(exact_acc, 4),
        macro_f1_4class=round(macro_f1, 4),
        conditional_trap_accuracy=round(cond_trap_acc, 4),
        per_trap_recall={
            Trap.SECURITY_TRAP.value: round(sec_hit / max(1, sec_total), 4),
            Trap.DATA_TRAP.value: round(data_hit / max(1, data_total), 4),
            Trap.MODEL_TRAP.value: round(model_hit / max(1, model_total), 4),
        },
        security_trap_miss_rate=round(sec_miss_rate, 4),
        other_slow_leakage_rate=round(other_leak_rate, 4),
        wrong_trap_among_slow_rate=round(wrong_trap_rate, 4),
        fast_over_escalation_rate=round(fast_over_rate, 4),
        critical_security_misrouting_rate=round(crit_sec_misroute_rate, 4),
        confusion_matrix_4x4=cm,
        tokens_per_1k_requests={
            "prompt": round((tot_prompt / n) * 1000.0, 1),
            "reasoning": round((tot_reason / n) * 1000.0, 1),
            "completion": round((tot_comp / n) * 1000.0, 1),
            "total": round((tot_all_tokens / n) * 1000.0, 1),
        },
        wasted_fast_compute_rate_pct=round(wasted_pct, 2),
        raw_latency_ms={
            "mean": round(sum(raw_lats) / n, 3),
            "p50": _percentile(raw_lats, 50.0),
            "p95": _percentile(raw_lats, 95.0),
        },
        anchor_normalized_latency_ms={
            "mean": round(sum(norm_lats) / n, 3),
            "p50": _percentile(norm_lats, 50.0),
            "p95": _percentile(norm_lats, 95.0),
        },
        gpu_seconds_per_1k_requests=round(gpu_sec_per_1k, 2),
        peak_vram_mb=round(max(r.peak_vram_mb for r, _, _ in pairs), 2),
        peak_ram_mb=round(max(r.peak_ram_mb for r, _, _ in pairs), 2),
        throughput_decisions_per_sec=round(throughput, 2),
        simulated_cost_curve_fpeu=cost_curve,
        penalty_score_u=penalty_u,
    )
