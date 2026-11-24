"""Phase 4 Unified Evaluation CLI (`python -m src.eval`)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from src.eval.plots import generate_all_phase4_figures
from src.eval.report import generate_unified_eval_report

cli = typer.Typer(
    name="fmos-eval",
    help="FMOS Phase 4 Unified Evaluation CLI (Leaderboards, Cliffs, Audits & Pareto Frontiers).",
    no_args_is_help=True,
)
console = Console()


@cli.callback()
def _root() -> None:
    """FMOS Phase 4 Unified Evaluation CLI."""


@cli.command("summarize")
def summarize(
    raw_dir: Annotated[Path, typer.Option()] = Path("results/raw"),
    ground_truth: Annotated[
        Path | None, typer.Option(help="Optional Partner B ground_truth_<model>.jsonl.")
    ] = None,
    split: Annotated[str, typer.Option(help="Split to summarize: calibration, test, anchor.")] = (
        "calibration"
    ),
    output_dir: Annotated[Path, typer.Option()] = Path("results/eval"),
    top_n: Annotated[int, typer.Option()] = 20,
) -> None:
    """Generate Phase 4 leaderboards, quantization cliffs, category audits, and Pareto sets."""
    summary = generate_unified_eval_report(
        raw_results_dir=raw_dir,
        ground_truth_jsonl=ground_truth,
        split_filter=split,
        output_dir=output_dir,
    )
    rows = summary["leaderboard"][:top_n]
    table = Table(
        title=f"FMOS Unified Leaderboard ({split} split, top {len(rows)} of "
        f"{summary['total_runs_evaluated']} runs)"
    )
    table.add_column("Run ID", style="cyan")
    table.add_column("4-Cls Acc", justify="right")
    table.add_column("Macro F1", justify="right")
    table.add_column("Sec Rec", justify="right")
    table.add_column("p50 ms", justify="right")
    table.add_column("U (w=0.5)", justify="right")
    table.add_column("U (w=1.0)", justify="right", style="green")
    table.add_column("U (w=2.0)", justify="right")
    for r in rows:
        table.add_row(
            str(r["run_id"]),
            f"{r['exact_4class_accuracy']:.4f}",
            f"{r['macro_f1_4class']:.4f}",
            f"{r['security_trap_recall']:.4f}",
            f"{r['anchor_norm_p50_ms']:.1f}",
            f"{r['penalty_u_w0_5']:.3f}",
            f"{r['penalty_u_w1_0']:.3f}",
            f"{r['penalty_u_w2_0']:.3f}",
        )
    console.print(table)
    console.print(
        f"[bold]Pareto (Compute vs F1):[/bold] {summary['pareto_frontier_compute_vs_f1'][:8]}"
    )
    console.print(
        f"[bold]Pareto (Latency vs F1):[/bold] {summary['pareto_frontier_latency_vs_f1'][:8]}"
    )


@cli.command("plot")
def plot_cmd(
    eval_dir: Annotated[Path, typer.Option()] = Path("results/eval"),
    tag: Annotated[str, typer.Option()] = "ground_truth_qwen3.5_9b",
) -> None:
    """Generate all 5 Phase 4 publication PNG charts from a summarized eval bundle."""
    outputs = generate_all_phase4_figures(eval_dir=eval_dir, tag=tag)
    console.print(f"[bold green]Generated {len(outputs)} figure(s):[/bold green]")
    for p in outputs:
        console.print(f"  - {p}")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
