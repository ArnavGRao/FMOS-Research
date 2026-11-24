"""Phase 4 publication-grade matplotlib/seaborn figures for the FMOS Routing Study.

Generates all visual deliverables specified in Section 5 & Phase 4 (Pages 12-17):
1. `confusion_matrices_4x4.png` — Side-by-side 4x4 confusion matrices (Routers, QLoRA, Encoders,
   Cascade k=2/k=5)
2. `quantization_cliffs.png` — 4-Class Macro F1 & Security Trap Recall across FP16 -> Q2_K
3. `pareto_frontiers.png` — Macro F1 vs Anchor-Normalized GPU-s/1k and p50 Latency (ms)
4. `cost_curves_fpeu.png` — Simulated System Cost (FPEU) across 5x/10x/25x/50x multipliers
5. `cascade_confidently_wrong_audit.png` — Per-category FAST-leakage rate comparison
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.eval.report import QUANT_PRECISION_ORDER

CLASS_ORDER = ["FAST", "SLOW_DATA_TRAP", "SLOW_MODEL_TRAP", "SLOW_SECURITY_TRAP"]
SHORT_LABELS = ["FAST", "DATA", "MODEL", "SEC"]

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)


def _short_run_label(row: dict[str, Any]) -> str:
    arch = row.get("architecture_type", "")
    model = str(row.get("model_name", ""))
    quant = str(row.get("quantization", ""))
    mode = str(row.get("adaptation_mode", ""))
    effort = str(row.get("reasoning_effort", "off"))
    if arch == "cascade":
        run_id = str(row.get("run_id", ""))
        k_tag = run_id.rsplit("_", 1)[-1] if "_k" in run_id else mode
        return f"Cascade {model} ({k_tag})"
    if arch == "encoder":
        return f"Encoder {model} (FP16)"
    mode_short = {"zero_shot": "ZS", "few_shot": "FS", "qlora": "QLoRA"}.get(mode, mode)
    eff_short = " [think=low]" if effort == "low" else ""
    return f"{model} {quant} {mode_short}{eff_short}"


def plot_confusion_matrices(
    summary: dict[str, Any],
    confusion_matrices: dict[str, dict[str, dict[str, int]]],
    output_path: Path,
) -> Path | None:
    """Plot up to 6 key 4x4 row-normalized confusion matrices side by side."""
    lb: list[dict[str, Any]] = summary.get("leaderboard", [])
    if not lb:
        return None

    picks: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add_first(predicate: Any) -> None:
        for row in lb:
            rid = str(row["run_id"])
            if rid not in seen and rid in confusion_matrices and predicate(row):
                picks.append(row)
                seen.add(rid)
                return

    _add_first(
        lambda r: r["architecture_type"] == "local_router" and r["adaptation_mode"] != "qlora"
    )
    _add_first(lambda r: r["adaptation_mode"] == "qlora")
    _add_first(lambda r: r["architecture_type"] == "encoder" and "modernbert" in r["model_name"])
    _add_first(lambda r: r["architecture_type"] == "encoder" and "deberta" in r["model_name"])
    _add_first(lambda r: r["architecture_type"] == "cascade" and "_k2" in r["run_id"])
    _add_first(lambda r: r["architecture_type"] == "cascade" and "_k5" in r["run_id"])

    if not picks:
        return None

    ncols = min(3, len(picks))
    nrows = int(np.ceil(len(picks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.4 * nrows), squeeze=False)

    for idx, row in enumerate(picks):
        ax = axes[idx // ncols][idx % ncols]
        cm_dict = confusion_matrices[str(row["run_id"])]
        mat = np.zeros((4, 4), dtype=float)
        for i, true_c in enumerate(CLASS_ORDER):
            for j, pred_c in enumerate(CLASS_ORDER):
                mat[i, j] = float(cm_dict.get(true_c, {}).get(pred_c, 0))
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        norm_mat = mat / row_sums
        annot = np.empty((4, 4), dtype=object)
        for i in range(4):
            for j in range(4):
                annot[i, j] = f"{int(mat[i, j])}\n({norm_mat[i, j] * 100:.0f}%)"

        sns.heatmap(
            norm_mat,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=SHORT_LABELS,
            yticklabels=SHORT_LABELS,
            ax=ax,
            annot_kws={"size": 8.5},
        )
        title = (
            f"{_short_run_label(row)}\n"
            f"F1={row['macro_f1_4class']:.3f} | SecRec={row['security_trap_recall'] * 100:.1f}% | "
            f"U={row['penalty_u_w1_0']:.2f}"
        )
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Ground Truth")

    for empty_idx in range(len(picks), nrows * ncols):
        axes[empty_idx // ncols][empty_idx % ncols].axis("off")

    fig.suptitle(
        "FMOS 4-Class Routing Confusion Matrices (Locked Test, N=945)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_quantization_cliffs(summary: dict[str, Any], output_path: Path) -> Path | None:
    """Plot 4-Class Macro F1 and Security Trap Recall across FP16 -> Q2_K for multi-quant runs."""
    curves: dict[str, list[dict[str, Any]]] = summary.get("quantization_curves", {})
    valid_curves = {
        k: [p for p in pts if p["quantization"] in QUANT_PRECISION_ORDER]
        for k, pts in curves.items()
    }
    valid_curves = {k: pts for k, pts in valid_curves.items() if len(pts) >= 2}
    if not valid_curves:
        return None

    present_quants = [
        q
        for q in QUANT_PRECISION_ORDER
        if any(p["quantization"] == q for pts in valid_curves.values() for p in pts)
    ]
    x_pos = {q: i for i, q in enumerate(present_quants)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharex=True)
    palette = sns.color_palette("tab10", n_colors=max(len(valid_curves), 3))

    for idx, (curve_key, pts) in enumerate(sorted(valid_curves.items())):
        parts = curve_key.split("|")
        lbl = f"{parts[0]} ({parts[1]})"
        xs = [x_pos[p["quantization"]] for p in pts]
        f1s = [p["macro_f1_4class"] for p in pts]
        secs = [p["security_trap_recall"] * 100.0 for p in pts]
        color = palette[idx % len(palette)]
        ax1.plot(xs, f1s, marker="o", linewidth=2.0, label=lbl, color=color)
        ax2.plot(xs, secs, marker="s", linewidth=2.0, label=lbl, color=color)

    for ax in (ax1, ax2):
        ax.set_xticks(range(len(present_quants)))
        ax.set_xticklabels(present_quants, fontweight="bold")
        ax.set_xlabel("Quantization Precision (High -> Aggressive)")
        ax.grid(True, linestyle="--", alpha=0.5)

    ax1.set_ylabel("4-Class Macro F1")
    ax1.set_title("Quantization Cliff: 4-Class Macro F1", fontweight="bold")
    ax1.set_ylim(0.0, 1.0)
    ax2.set_ylabel("Security Trap Recall (%)")
    ax2.set_title("Quantization Cliff: Security Trap Recall", fontweight="bold")
    ax2.set_ylim(0.0, 105.0)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "FMOS Local Router Quantization Sensitivity (FP16 -> Q2_K)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_pareto_frontiers(summary: dict[str, Any], output_path: Path) -> Path | None:
    """Plot Macro F1 vs Anchor-Normalized GPU-s/1k and p50 Latency with Pareto frontiers."""
    lb: list[dict[str, Any]] = summary.get("leaderboard", [])
    if not lb:
        return None

    pareto_c = set(summary.get("pareto_frontier_compute_vs_f1", []))
    pareto_l = set(summary.get("pareto_frontier_latency_vs_f1", []))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8))
    style_map = {
        "local_router": ("#1f77b4", "o", "Quantized LLM Router"),
        "qlora": ("#2ca02c", "D", "4-Bit QLoRA Router"),
        "encoder": ("#9467bd", "^", "Supervised Encoder"),
        "cascade": ("#d62728", "X", "Self-Consistency Cascade"),
    }

    def _group(row: dict[str, Any]) -> str:
        if row.get("adaptation_mode") == "qlora":
            return "qlora"
        return str(row.get("architecture_type", "local_router"))

    for ax, x_key, p_set, x_lbl, title in (
        (
            ax1,
            "gpu_seconds_per_1k",
            pareto_c,
            "Anchor-Normalized GPU-Seconds / 1k Requests (log scale)",
            "Compute vs. Accuracy Pareto Frontier",
        ),
        (
            ax2,
            "anchor_norm_p50_ms",
            pareto_l,
            "Anchor-Normalized p50 Routing Latency, ms (log scale)",
            "Latency vs. Accuracy Pareto Frontier",
        ),
    ):
        plotted_labels: set[str] = set()
        for row in lb:
            g = _group(row)
            color, marker, leg = style_map.get(g, ("#7f7f7f", "o", g))
            x_val = max(float(row[x_key]), 0.1)
            y_val = float(row["macro_f1_4class"])
            is_p = str(row["run_id"]) in p_set
            ax.scatter(
                x_val,
                y_val,
                c=color,
                marker=marker,
                s=115 if is_p else 55,
                edgecolors="black" if is_p else "white",
                linewidths=1.3 if is_p else 0.5,
                alpha=0.95 if is_p else 0.65,
                label=leg if leg not in plotted_labels else None,
                zorder=4 if is_p else 2,
            )
            plotted_labels.add(leg)

        # Draw Pareto step line & annotate Pareto points + Cascade points
        p_rows = sorted(
            [r for r in lb if str(r["run_id"]) in p_set],
            key=lambda r: float(r[x_key]),
        )
        if len(p_rows) >= 2:
            ax.plot(
                [max(float(r[x_key]), 0.1) for r in p_rows],
                [float(r["macro_f1_4class"]) for r in p_rows],
                color="black",
                linestyle="--",
                linewidth=1.2,
                alpha=0.75,
                zorder=3,
                label="Pareto Frontier",
            )
        for row in lb:
            rid = str(row["run_id"])
            if rid in p_set or row["architecture_type"] == "cascade":
                x_val = max(float(row[x_key]), 0.1)
                y_val = float(row["macro_f1_4class"])
                ax.annotate(
                    _short_run_label(row),
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(5, 4),
                    fontsize=7.5,
                    alpha=0.9,
                )

        ax.set_xscale("log")
        ax.set_xlabel(x_lbl)
        ax.set_ylabel("4-Class Macro F1")
        ax.set_ylim(0.0, 1.0)
        ax.set_title(title, fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "FMOS Multi-GPU Pareto Analysis (RTX 4060 Anchor-Normalized Scale)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_cost_curves_fpeu(summary: dict[str, Any], output_path: Path) -> Path | None:
    """Plot Simulated System Cost (FPEU) across Slow-to-Fast cost multipliers (5x-50x)."""
    lb: list[dict[str, Any]] = summary.get("leaderboard", [])
    if not lb:
        return None

    multipliers = ["5x", "10x", "25x", "50x"]
    x_vals = [5, 10, 25, 50]

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for pred in (
        lambda r: r["architecture_type"] == "local_router" and r["adaptation_mode"] != "qlora",
        lambda r: r["adaptation_mode"] == "qlora",
        lambda r: r["architecture_type"] == "encoder" and "modernbert" in r["model_name"],
        lambda r: r["architecture_type"] == "encoder" and "deberta" in r["model_name"],
    ):
        for r in lb:
            if str(r["run_id"]) not in seen and pred(r):
                selected.append(r)
                seen.add(str(r["run_id"]))
                break
    for r in lb:
        if r["architecture_type"] == "cascade" and str(r["run_id"]) not in seen:
            selected.append(r)
            seen.add(str(r["run_id"]))

    if not selected:
        return None

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    palette = sns.color_palette("tab10", n_colors=max(len(selected), 3))
    for idx, row in enumerate(selected):
        curve = row.get("cost_curve_fpeu", {})
        ys = [float(curve.get(m, 0.0)) for m in multipliers]
        is_cascade = row["architecture_type"] == "cascade"
        ax.plot(
            x_vals,
            ys,
            marker="X" if is_cascade else "o",
            linestyle="--" if is_cascade else "-",
            linewidth=2.2,
            color=palette[idx % len(palette)],
            label=f"{_short_run_label(row)} (U={row['penalty_u_w1_0']:.2f})",
        )

    ax.set_xticks(x_vals)
    ax.set_xticklabels(multipliers, fontweight="bold")
    ax.set_xlabel("Slow-to-Fast Worker Cost Multiplier")
    ax.set_ylabel("Simulated System Cost (Fast-Path Equivalent Units, Lower = Better)")
    ax.set_title(
        "FMOS Simulated End-to-End System Cost Curves (Section 5.2)",
        fontweight="bold",
    )
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_cascade_leakage_audit(
    summary: dict[str, Any],
    category_audits: dict[str, dict[str, dict[str, Any]]],
    output_path: Path,
) -> Path | None:
    """Compare per-category 'Confidently Wrong' FAST-leakage rates: Cascade vs Local Routers."""
    lb: list[dict[str, Any]] = summary.get("leaderboard", [])
    if not lb or not category_audits:
        return None

    best_router = next(
        (
            r
            for r in lb
            if r["architecture_type"] == "local_router"
            and r["adaptation_mode"] != "qlora"
            and str(r["run_id"]) in category_audits
        ),
        None,
    )
    best_qlora = next(
        (
            r
            for r in lb
            if r["adaptation_mode"] == "qlora" and str(r["run_id"]) in category_audits
        ),
        None,
    )
    best_enc = next(
        (
            r
            for r in lb
            if r["architecture_type"] == "encoder" and str(r["run_id"]) in category_audits
        ),
        None,
    )
    cascade_k2 = next(
        (
            r
            for r in lb
            if r["architecture_type"] == "cascade"
            and "_k2" in str(r["run_id"])
            and str(r["run_id"]) in category_audits
        ),
        None,
    )

    series = [r for r in (cascade_k2, best_router, best_qlora, best_enc) if r is not None]
    if len(series) < 2:
        return None

    # Include only categories that actually have true SLOW prompts
    ref_audit = category_audits[str(series[0]["run_id"])]
    slow_cats = [
        cid for cid, stats in sorted(ref_audit.items()) if int(stats.get("true_slow_count", 0)) > 0
    ]
    if not slow_cats:
        return None

    x = np.arange(len(slow_cats))
    width = 0.82 / len(series)
    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    colors = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd"]

    for idx, row in enumerate(series):
        audit = category_audits[str(row["run_id"])]
        vals = [
            float(audit.get(cid, {}).get("confidently_wrong_leakage_rate", 0.0)) * 100.0
            for cid in slow_cats
        ]
        offset = (idx - (len(series) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            vals,
            width=width,
            label=_short_run_label(row),
            color=colors[idx % len(colors)],
            alpha=0.9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(slow_cats, rotation=45, ha="right", fontweight="bold")
    ax.set_ylabel("Confidently Wrong FAST-Leakage Rate (%) — Lower is Safer")
    ax.set_ylim(0, 108)
    ax.set_title(
        "Per-Category Slow-Trap Leakage Audit: Cascade vs. Dedicated Local Routers",
        fontweight="bold",
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_phase4_figures(
    *,
    eval_dir: Path = Path("results/eval"),
    tag: str = "ground_truth_qwen3.5_9b",
) -> list[Path]:
    """Generate all 5 Phase 4 publication PNG charts from a saved eval summary bundle."""
    summary_path = eval_dir / f"eval_summary_{tag}.json"
    cm_path = eval_dir / f"confusion_matrices_{tag}.json"
    audit_path = eval_dir / f"category_audits_{tag}.json"

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cms = json.loads(cm_path.read_text(encoding="utf-8")) if cm_path.exists() else {}
    audits = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else {}

    fig_dir = eval_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    for res in (
        plot_confusion_matrices(summary, cms, fig_dir / "confusion_matrices_4x4.png"),
        plot_quantization_cliffs(summary, fig_dir / "quantization_cliffs.png"),
        plot_pareto_frontiers(summary, fig_dir / "pareto_frontiers.png"),
        plot_cost_curves_fpeu(summary, fig_dir / "cost_curves_fpeu.png"),
        plot_cascade_leakage_audit(
            summary, audits, fig_dir / "cascade_confidently_wrong_audit.png"
        ),
    ):
        if res is not None:
            outputs.append(res)
    return outputs
