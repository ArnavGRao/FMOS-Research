"""CLI entry point for Partner B (Architecture 1 Cascade & Tier-2 Ground Truth)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from src.cascade.batch_runner import (
    run_cascade_5sample_replay_batch,
    run_offline_cascade_eval,
    run_tier2_verification_batch,
)
from src.eval.metrics import evaluate_routing_records
from src.harness.config import get_settings
from src.harness.dataset import read_dataset_jsonl
from src.harness.runners import OllamaLocalRunner
from src.harness.schemas import ReasoningEffort, RoutingLogRecord
from src.harness.validator import (
    validate_ground_truth_jsonl,
    validate_replay_jsonl,
    validate_routing_jsonl,
)

cli = typer.Typer(
    name="fmos-cascade",
    help="FMOS Partner B Cascade Engine & Tier-2 Verification CLI.",
    no_args_is_help=True,
)
console = Console()


@cli.command("tier2-verification")
def tier2_verification(
    model_id: Annotated[str, typer.Option(help="Model ID or Ollama tag.")] = "qwen3.5:9b",
    model_quant: Annotated[str, typer.Option()] = "Q4_K_M",
    dataset_file: Annotated[Path, typer.Option()] = Path("data/dataset_1350.jsonl"),
    output_file: Annotated[Path | None, typer.Option()] = None,
    temperature: Annotated[float, typer.Option()] = 0.7,
    reasoning_effort: Annotated[str, typer.Option()] = "low",
) -> None:
    """Run Tier-2 5-trial verification batch and build per-model ground truth."""
    settings = get_settings()
    records = read_dataset_jsonl(dataset_file)
    runner = OllamaLocalRunner(settings, verify_gpu_offload=False)
    effort = ReasoningEffort.LOW if reasoning_effort.lower() == "low" else ReasoningEffort.OFF

    async def _run() -> Path:
        try:
            return await run_tier2_verification_batch(
                records=records,
                runner=runner,
                settings=settings,
                model_id=model_id,
                model_quant=model_quant,
                output_path=output_file,
                temperature=temperature,
                reasoning_effort=effort,
            )
        finally:
            await runner.aclose()

    out_path = asyncio.run(_run())
    cnt, errs = validate_ground_truth_jsonl(out_path)
    if errs:
        console.print(f"[bold red]Ground truth validation errors:[/bold red] {errs[:5]}")
        raise typer.Exit(code=1)
    console.print(f"[bold green]Tier-2 ground truth locked ({cnt} records):[/bold green] {out_path}")


@cli.command("replay-batch")
def replay_batch(
    model_id: Annotated[str, typer.Option(help="Model ID or Ollama tag.")] = "qwen3.5:9b",
    model_quant: Annotated[str, typer.Option()] = "Q4_K_M",
    dataset_file: Annotated[Path, typer.Option()] = Path("data/dataset_1350.jsonl"),
    output_file: Annotated[Path | None, typer.Option()] = None,
    temperature: Annotated[float, typer.Option()] = 0.7,
    reasoning_effort: Annotated[str, typer.Option()] = "low",
) -> None:
    """Run 5-sample offline replay batch across the dataset (seeds [201-205])."""
    settings = get_settings()
    records = read_dataset_jsonl(dataset_file)
    runner = OllamaLocalRunner(settings, verify_gpu_offload=False)
    effort = ReasoningEffort.LOW if reasoning_effort.lower() == "low" else ReasoningEffort.OFF

    async def _run() -> Path:
        try:
            return await run_cascade_5sample_replay_batch(
                records=records,
                runner=runner,
                settings=settings,
                model_id=model_id,
                model_quant=model_quant,
                output_path=output_file,
                temperature=temperature,
                reasoning_effort=effort,
            )
        finally:
            await runner.aclose()

    out_path = asyncio.run(_run())
    cnt, errs = validate_replay_jsonl(out_path)
    if errs:
        console.print(f"[bold red]Replay batch validation errors:[/bold red] {errs[:5]}")
        raise typer.Exit(code=1)
    console.print(f"[bold green]Cascade 5-run replay batch locked ({cnt} records):[/bold green] {out_path}")


@cli.command("evaluate")
def evaluate(
    model_id: Annotated[str, typer.Option(help="Model ID.")] = "qwen3.5-9b",
    model_quant: Annotated[str, typer.Option()] = "Q4_K_M",
    replay_file: Annotated[Path | None, typer.Option()] = None,
    ground_truth_file: Annotated[Path | None, typer.Option()] = None,
) -> None:
    """Run offline Cascade evaluation for k in {2, 3, 5} with 3-trap follow-up."""
    settings = get_settings()
    rf = replay_file or (
        settings.fmos_results_dir / settings.fmos_machine_tag / f"fastpath_{model_id}_5runs.jsonl"
    )
    gt = ground_truth_file or (
        settings.fmos_data_dir / "ground_truth" / f"ground_truth_{model_id}.jsonl"
    )
    runner = OllamaLocalRunner(settings, verify_gpu_offload=False)

    async def _run() -> dict[int, Path]:
        try:
            return await run_offline_cascade_eval(
                replay_path=rf,
                ground_truth_path=gt,
                runner=runner,
                settings=settings,
                model_id=model_id,
                model_quant=model_quant,
            )
        finally:
            await runner.aclose()

    out_paths = asyncio.run(_run())
    for k, p in out_paths.items():
        cnt, errs = validate_routing_jsonl(p)
        if errs:
            console.print(f"[bold red]Evaluation validation errors for k={k}:[/bold red] {errs[:5]}")
        else:
            recs = [RoutingLogRecord.model_validate_json(l) for l in p.read_text("utf-8").splitlines() if l.strip()]
            rep = evaluate_routing_records(recs)
            console.print(
                f"[bold green]Cascade k={k}:[/bold green] 4-class acc={rep.exact_4class_accuracy:.2%}, "
                f"F1={rep.exact_4class_macro_f1:.3f}, wasted_fast_tokens={rep.total_wasted_fast_tokens}, "
                f"penalty U={rep.penalty_score_u:.3f}"
            )


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
