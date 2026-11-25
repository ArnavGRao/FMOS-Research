"""Partner A Phase 1 CLI: smoke tests, 405-prompt calibration sweeps & live status."""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from src.harness.config import LocalHarnessSettings
from src.harness.dataset import read_dataset_jsonl
from src.harness.manifests import load_prompts_config, load_router_manifest
from src.harness.runners import LlamaCppServerRunner, LocalInferenceRunner, OllamaLocalRunner
from src.harness.schemas import ReasoningEffort
from src.harness.validator import validate_routing_jsonl
from src.harness.vram import HardwareMonitor
from src.router.registry import (
    ensure_text_only_ollama_model,
    ollama_cleanup_source,
    ollama_pull_model,
    ollama_remove_model,
    ollama_unload_model,
    resolve_ollama_source,
    resolve_ollama_source_for_entry,
)
from src.router.runner import (
    format_mode_suffix,
    run_local_router_sweep,
    run_model_smoke_test,
)
from src.router.select_templates import write_locked_templates

cli = typer.Typer(
    name="fmos-router",
    help="Partner A Architecture 2 Local Quantized Router CLI (Phase 1 Calibration & Smoke Tests).",
    no_args_is_help=True,
)
console = Console()


def _parse_csv(raw: str | None) -> list[str] | None:
    if not raw or raw.strip().lower() == "all":
        return None
    return [tok.strip() for tok in raw.split(",") if tok.strip()]


def _build_runner(settings: LocalHarnessSettings, monitor: HardwareMonitor) -> LocalInferenceRunner:
    if settings.fmos_local_backend == "ollama":
        return OllamaLocalRunner(settings, monitor=monitor, verify_gpu_offload=True)
    return LlamaCppServerRunner(settings, monitor=monitor)


@cli.command("plan")
def show_plan(
    manifest_path: Annotated[Path, typer.Option()] = Path("configs/models_4gb.yaml"),
    prompts_path: Annotated[Path, typer.Option()] = Path("configs/prompts.yaml"),
) -> None:
    """Display Partner A's exact Phase 1 calibration sweep matrix."""
    manifest = load_router_manifest(manifest_path)
    prompts_cfg = load_prompts_config(prompts_path)
    n_templates = len(prompts_cfg["router_4class_templates"])

    table = Table(title=f"Partner A Phase 1 Calibration Plan ({manifest.machine_tag}, 405 prompts)")
    table.add_column("Model ID", style="green")
    table.add_column("Quant")
    table.add_column("Weight (GB)", justify="right")
    table.add_column("Reasoning")
    table.add_column("Ollama HF Source")
    table.add_column("Sweeps", justify="right")

    total_sweeps = 0
    for model in manifest.models:
        for qname in model.quantizations:
            src = resolve_ollama_source_for_entry(model, qname)
            sweeps = n_templates * 2 * len(model.reasoning_modes)
            total_sweeps += sweeps
            table.add_row(
                model.model_id,
                qname,
                f"{src.actual_weight_gb:.2f}",
                "/".join(model.reasoning_modes),
                src.ollama_ref,
                str(sweeps),
            )
    console.print(table)
    console.print(
        f"[bold cyan]Total:[/bold cyan] {len(manifest.models)} models, "
        f"{sum(len(m.quantizations) for m in manifest.models)} quant files, "
        f"{total_sweeps} calibration sweeps x 405 prompts = {total_sweeps * 405:,} decisions."
    )


@cli.command("smoke-test")
def smoke_test(
    models: Annotated[str, typer.Option(help="Comma-separated model IDs or 'all'.")] = "all",
    quants: Annotated[str, typer.Option(help="Comma-separated quants or 'all'.")] = "all",
    pull: Annotated[bool, typer.Option(help="Pull missing Ollama HF GGUFs automatically.")] = True,
    cleanup: Annotated[
        bool, typer.Option(help="Remove pulled model after test to save disk.")
    ] = True,
    manifest_path: Annotated[Path, typer.Option()] = Path("configs/models_4gb.yaml"),
    calibration_path: Annotated[Path, typer.Option()] = Path("data/calibration_405.jsonl"),
) -> None:
    """Run Partner A Step 2: 5-prompt GPU smoke test per (model, quant) verifying 100% GPU load."""
    settings = LocalHarnessSettings()
    manifest = load_router_manifest(manifest_path)
    cal_records = read_dataset_jsonl(calibration_path)
    model_filter = _parse_csv(models)
    quant_filter = _parse_csv(quants)

    report_path = settings.machine_results_dir / "smoke_test_report.json"
    existing: dict[str, dict[str, object]] = {}
    if report_path.exists():
        for entry in json.loads(report_path.read_text(encoding="utf-8")):
            existing[f"{entry['model_id']}:{entry['quant_level']}:{entry['reasoning_effort']}"] = (
                entry
            )

    async def _run() -> None:
        mon = HardwareMonitor(
            gpu_index=settings.fmos_gpu_index,
            poll_interval_ms=settings.fmos_vram_poll_interval_ms,
        )
        runner = _build_runner(settings, mon)
        try:
            for model in manifest.models:
                if model_filter and model.model_id not in model_filter:
                    continue
                for qname in model.quantizations:
                    if quant_filter and qname not in quant_filter:
                        continue
                    src = resolve_ollama_source_for_entry(model, qname)
                    active_tag: str | None = None
                    try:
                        if settings.fmos_local_backend == "ollama":
                            if pull:
                                console.print(
                                    f"[cyan]Pulling[/cyan] {src.ollama_ref} "
                                    f"({src.actual_weight_gb:.2f} GB)"
                                )
                                active_tag = ollama_pull_model(
                                    src.ollama_ref, ollama_host=settings.ollama_host, source=src
                                )
                            else:
                                active_tag = ensure_text_only_ollama_model(
                                    src, ollama_host=settings.ollama_host
                                )

                        efforts = [
                            ReasoningEffort(e) for e in model.reasoning_modes if e in {"off", "low"}
                        ]
                        for effort in efforts:
                            res = await run_model_smoke_test(
                                calibration_records=cal_records,
                                runner=runner,
                                settings=settings,
                                model_id=model.model_id,
                                quant_level=qname,
                                manifest_path=manifest_path,
                                reasoning_effort=effort,
                                model_tag_override=active_tag,
                                monitor=mon,
                            )
                            key = f"{res.model_id}:{res.quant_level}:{res.reasoning_effort}"
                            existing[key] = asdict(res)
                            status_tag = "[green]PASS[/green]" if res.passed else "[red]FAIL[/red]"
                            console.print(
                                f"  {status_tag} {res.model_id} {res.quant_level} "
                                f"\\[{effort.value}] | "
                                f"parsed={res.valid_parses}/{res.prompts_tested} | "
                                f"vram={res.peak_vram_mb:.0f}MiB | "
                                f"lat={res.mean_latency_ms:.1f}ms | "
                                f"{res.mean_tokens_per_sec:.1f} tok/s"
                            )
                            report_path.parent.mkdir(parents=True, exist_ok=True)
                            report_path.write_text(
                                json.dumps(list(existing.values()), indent=2) + "\n",
                                encoding="utf-8",
                            )
                    finally:
                        if settings.fmos_local_backend == "ollama":
                            if cleanup:
                                ollama_cleanup_source(
                                    src, active_tag, ollama_host=settings.ollama_host
                                )
                            elif active_tag:
                                ollama_unload_model(active_tag, ollama_host=settings.ollama_host)
        finally:
            await runner.aclose()
            mon.shutdown()

    asyncio.run(_run())


@cli.command("calibrate")
def calibrate(
    models: Annotated[str, typer.Option(help="Comma-separated model IDs or 'all'.")] = "all",
    quants: Annotated[str, typer.Option(help="Comma-separated quants or 'all'.")] = "all",
    templates: Annotated[
        str, typer.Option(help="Comma-separated template IDs or 'all'.")
    ] = "all",
    modes: Annotated[
        str, typer.Option(help="Comma-separated adaptation modes (zero_shot,few_shot).")
    ] = "zero_shot,few_shot",
    reasoning: Annotated[
        str, typer.Option(help="Reasoning modes to run: 'all', 'off', or 'low'.")
    ] = "all",
    pull: Annotated[bool, typer.Option(help="Pull missing Ollama HF GGUFs automatically.")] = True,
    cleanup: Annotated[
        bool, typer.Option(help="Remove pulled model after finishing its sweeps to save disk.")
    ] = True,
    cooldown_ms: Annotated[
        int, typer.Option(help="Duty-cycle breather (ms) between prompts (outside timed eval).")
    ] = 150,
    batch_rest_every: Annotated[
        int, typer.Option(help="Pause for batch_rest_s every N prompts to keep laptop GPU cool.")
    ] = 40,
    batch_rest_s: Annotated[
        float, typer.Option(help="Cooldown pause (seconds) every batch_rest_every prompts.")
    ] = 6.0,
    sweep_cooldown_s: Annotated[
        float, typer.Option(help="Cooldown pause (seconds) between completed 405-prompt sweeps.")
    ] = 15.0,
    max_gpu_temp_c: Annotated[
        float, typer.Option(help="Pause automatically if GPU core temp reaches this Celsius cap.")
    ] = 75.0,
    resume_gpu_temp_c: Annotated[
        float, typer.Option(help="Resume once GPU core temp cools below this Celsius threshold.")
    ] = 68.0,
    manifest_path: Annotated[Path, typer.Option()] = Path("configs/models_4gb.yaml"),
    prompts_path: Annotated[Path, typer.Option()] = Path("configs/prompts.yaml"),
    calibration_path: Annotated[Path, typer.Option()] = Path("data/calibration_405.jsonl"),
) -> None:
    """Run Partner A Phase 1 calibration sweeps strictly on the 405-prompt Calibration split."""
    if "locked_test" in calibration_path.name.lower():
        console.print("[bold red]Blocked:[/bold red] Phase 1 must NEVER touch locked_test!")
        raise typer.Exit(code=1)

    settings = LocalHarnessSettings()
    manifest = load_router_manifest(manifest_path)
    prompts_cfg = load_prompts_config(prompts_path)
    cal_records = read_dataset_jsonl(calibration_path)
    if any(r.split != "calibration" for r in cal_records):
        console.print("[bold red]Blocked:[/bold red] Non-calibration records detected in input!")
        raise typer.Exit(code=1)

    model_filter = _parse_csv(models)
    quant_filter = _parse_csv(quants)
    all_template_ids = list(prompts_cfg["router_4class_templates"].keys())
    tmpl_filter = _parse_csv(templates) or all_template_ids
    mode_list: list[Literal["zero_shot", "few_shot"]] = [
        m  # type: ignore[misc]
        for m in (_parse_csv(modes) or ["zero_shot", "few_shot"])
        if m in {"zero_shot", "few_shot"}
    ]

    async def _run() -> None:
        mon = HardwareMonitor(
            gpu_index=settings.fmos_gpu_index,
            poll_interval_ms=settings.fmos_vram_poll_interval_ms,
        )
        runner = _build_runner(settings, mon)
        try:
            for model in manifest.models:
                if model_filter and model.model_id not in model_filter:
                    continue
                allowed_efforts = [ReasoningEffort(e) for e in model.reasoning_modes]
                if reasoning in {"off", "low"}:
                    efforts = [e for e in allowed_efforts if e.value == reasoning]
                else:
                    efforts = allowed_efforts
                if not efforts:
                    continue

                for qname, qspec in model.quantizations.items():
                    if quant_filter and qname not in quant_filter:
                        continue
                    if quant_filter is None and qspec.anchor_only:
                        continue
                    src = resolve_ollama_source_for_entry(model, qname)

                    # Skip pulling if EVERY requested sweep file already has all 405 validated rows
                    pending_jobs: list[
                        tuple[ReasoningEffort, Literal["zero_shot", "few_shot"], str, Path]
                    ] = []
                    for effort in efforts:
                        for mode in mode_list:
                            suffix = format_mode_suffix(mode, effort)
                            for tmpl in tmpl_filter:
                                out_file = (
                                    settings.machine_results_dir
                                    / f"{model.model_id}_{qname}_{suffix}_{tmpl}.jsonl"
                                )
                                if out_file.exists():
                                    cnt, errs = validate_routing_jsonl(out_file)
                                    if cnt == len(cal_records) and not errs:
                                        continue
                                pending_jobs.append((effort, mode, tmpl, out_file))

                    if not pending_jobs:
                        console.print(
                            f"[dim]Skipping {model.model_id} {qname} — all requested sweeps "
                            "already complete & validated.[/dim]"
                        )
                        continue

                    active_tag: str | None = None
                    try:
                        if settings.fmos_local_backend == "ollama":
                            if pull:
                                console.print(
                                    f"[bold cyan]Pulling[/bold cyan] {src.ollama_ref} "
                                    f"({src.actual_weight_gb:.2f} GB)..."
                                )
                                active_tag = ollama_pull_model(
                                    src.ollama_ref, ollama_host=settings.ollama_host, source=src
                                )
                            else:
                                active_tag = ensure_text_only_ollama_model(
                                    src, ollama_host=settings.ollama_host
                                )

                        # Mandatory 5-prompt GPU smoke check before sweeping this quant
                        smoke = await run_model_smoke_test(
                            calibration_records=cal_records,
                            runner=runner,
                            settings=settings,
                            model_id=model.model_id,
                            quant_level=qname,
                            manifest_path=manifest_path,
                            reasoning_effort=pending_jobs[0][0],
                            model_tag_override=active_tag,
                            monitor=mon,
                        )
                        if not smoke.passed:
                            console.print(
                                f"[bold red]Smoke test FAILED for {model.model_id} {qname}:"
                                f"[/bold red] {smoke}"
                            )
                            raise typer.Exit(code=1)
                        console.print(
                            f"[green]Smoke PASS[/green] {model.model_id} {qname} ({active_tag}) | "
                            f"vram={smoke.peak_vram_mb:.0f}MiB | {smoke.mean_latency_ms:.1f}ms | "
                            f"{smoke.mean_tokens_per_sec:.1f} tok/s"
                        )

                        for idx, (effort, mode, tmpl, out_file) in enumerate(pending_jobs, start=1):
                            console.print(
                                f"  [{idx}/{len(pending_jobs)}] Sweeping {model.model_id} {qname} "
                                f"{mode}/{effort.value}/{tmpl} -> {out_file.name}"
                            )

                            def _cb(done: int, total: int, _pid: str) -> None:
                                if done % 100 == 0 or done == total:
                                    temp_c = mon.sample_temp_c()
                                    t_tag = f" | GPU {temp_c:.0f}C" if temp_c is not None else ""
                                    console.print(f"    progress: {done}/{total}{t_tag}")

                            def _status(msg: str) -> None:
                                console.print(f"    [yellow]{msg}[/yellow]")

                            await run_local_router_sweep(
                                records=cal_records,
                                runner=runner,
                                settings=settings,
                                model_id=model.model_id,
                                quant_level=qname,
                                manifest_path=manifest_path,
                                prompts_path=prompts_path,
                                template_id=tmpl,
                                adaptation_mode=mode,
                                reasoning_effort=effort,
                                output_path=out_file,
                                monitor=mon,
                                split_tag="calibration",
                                model_tag_override=active_tag,
                                warmup=(idx == 1),
                                cooldown_ms=cooldown_ms,
                                batch_rest_every=batch_rest_every,
                                batch_rest_s=batch_rest_s,
                                max_gpu_temp_c=max_gpu_temp_c,
                                resume_gpu_temp_c=resume_gpu_temp_c,
                                progress_callback=_cb,
                                status_callback=_status,
                            )
                            cnt, errs = validate_routing_jsonl(out_file)
                            if errs or cnt != len(cal_records):
                                console.print(
                                    f"[bold red]Validation error[/bold red] on {out_file.name}: "
                                    f"rows={cnt}, errs={errs[:5]}"
                                )
                                raise typer.Exit(code=1)
                            console.print(
                                f"    [green]Validated[/green] {out_file.name} "
                                f"({cnt} rows, 0 errors)"
                            )
                            if sweep_cooldown_s > 0:
                                console.print(
                                    f"    [dim]Inter-sweep GPU cooldown "
                                    f"({sweep_cooldown_s:.0f}s)...[/dim]"
                                )
                                await asyncio.sleep(sweep_cooldown_s)
                    finally:
                        if settings.fmos_local_backend == "ollama":
                            if cleanup:
                                ollama_cleanup_source(
                                    src, active_tag, ollama_host=settings.ollama_host
                                )
                            elif active_tag:
                                ollama_unload_model(active_tag, ollama_host=settings.ollama_host)
                            if sweep_cooldown_s > 0:
                                await asyncio.sleep(sweep_cooldown_s)
        finally:
            await runner.aclose()
            mon.shutdown()

    asyncio.run(_run())


@cli.command("status")
def status(
    manifest_path: Annotated[Path, typer.Option()] = Path("configs/models_4gb.yaml"),
    results_dir: Annotated[Path, typer.Option()] = Path("results/raw/rtx3050_4gb"),
) -> None:
    """Report routing sweep completion & schema health across calibration, test, and anchor."""
    manifest = load_router_manifest(manifest_path)
    files = (
        sorted(fp for fp in results_dir.glob("*.jsonl") if not fp.name.startswith("fastpath_"))
        if results_dir.exists()
        else []
    )
    table = Table(title=f"Router Logs ({results_dir})")
    table.add_column("File", style="cyan")
    table.add_column("Split")
    table.add_column("Rows", justify="right")
    table.add_column("Valid")

    expected_by_split = {"calibration": 405, "test": 945, "anchor": 100}
    completed_by_split: dict[str, int] = {"calibration": 0, "test": 0, "anchor": 0}
    for fp in files:
        cnt, errs = validate_routing_jsonl(fp)
        first_ln = next(
            (ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()), ""
        )
        split_name = "unknown"
        if first_ln:
            with contextlib.suppress(Exception):
                split_name = str(json.loads(first_ln).get("split", "unknown"))
        exp_rows = expected_by_split.get(split_name)
        is_complete = not errs and (exp_rows is None or cnt == exp_rows)
        if is_complete and split_name in completed_by_split:
            completed_by_split[split_name] += 1
        if is_complete:
            badge = "[green]OK[/green]"
        elif errs:
            badge = f"[red]{len(errs)} err[/red]"
        else:
            badge = f"[yellow]{cnt}/{exp_rows}[/yellow]"
        table.add_row(fp.name, split_name, str(cnt), badge)
    console.print(table)
    total_expected = sum(
        sum(1 for q in m.quantizations.values() if not q.anchor_only) * len(m.reasoning_modes) * 6
        for m in manifest.models
    )
    console.print(
        f"[bold]Completed calibration:[/bold] {completed_by_split['calibration']} / "
        f"{total_expected} | [bold]test:[/bold] {completed_by_split['test']} | "
        f"[bold]anchor:[/bold] {completed_by_split['anchor']}"
    )


@cli.command("select-templates")
def select_templates_cmd(
    results_dir: Annotated[Path, typer.Option()] = Path("results/raw/rtx3050_4gb"),
    ground_truth: Annotated[
        Path | None,
        typer.Option(help="Partner B primary ground_truth_qwen3.5_9b.jsonl (Mid-Fork Sync)."),
    ] = None,
    output_path: Annotated[Path, typer.Option()] = Path("configs/locked_templates.json"),
) -> None:
    """Partner A Step 4: Score Phase 1 Calibration runs and lock winning Zero-Shot & Few-Shot."""
    report = write_locked_templates(
        results_dir=results_dir,
        ground_truth_jsonl=ground_truth,
        output_path=output_path,
    )
    console.print(f"[bold green]Wrote template selection report:[/bold green] {output_path}")
    console.print(f"  Ground truth: {report['ground_truth_source']}")
    console.print(f"  Scored calibration files: {report['scored_calibration_files']}")
    console.print(f"  Winning templates: {report['winning_templates']}")


@cli.command("test-eval")
def test_eval(
    locked_templates_path: Annotated[Path, typer.Option()] = Path("configs/locked_templates.json"),
    models: Annotated[str, typer.Option(help="Comma-separated model IDs or 'all'.")] = "all",
    quants: Annotated[str, typer.Option(help="Comma-separated quants or 'all'.")] = "all",
    modes: Annotated[str, typer.Option()] = "zero_shot,few_shot",
    reasoning: Annotated[str, typer.Option()] = "all",
    pull: Annotated[bool, typer.Option()] = True,
    cleanup: Annotated[bool, typer.Option()] = True,
    cooldown_ms: Annotated[int, typer.Option()] = 150,
    batch_rest_every: Annotated[int, typer.Option()] = 40,
    batch_rest_s: Annotated[float, typer.Option()] = 6.0,
    sweep_cooldown_s: Annotated[float, typer.Option()] = 15.0,
    max_gpu_temp_c: Annotated[float, typer.Option()] = 75.0,
    resume_gpu_temp_c: Annotated[float, typer.Option()] = 68.0,
    manifest_path: Annotated[Path, typer.Option()] = Path("configs/models_4gb.yaml"),
    prompts_path: Annotated[Path, typer.Option()] = Path("configs/prompts.yaml"),
    locked_test_path: Annotated[Path, typer.Option()] = Path("data/locked_test_945.jsonl"),
) -> None:
    """Partner A Step 4 (Phase 2): Evaluate locked winning templates on 945-prompt Locked Test."""
    if not locked_templates_path.exists():
        console.print(
            f"[bold red]Missing {locked_templates_path}:[/bold red] Wait for Partner B's Mid-Fork "
            "Sync PR and run `python -m src.router select-templates --ground-truth ...` first."
        )
        raise typer.Exit(code=1)
    lock_info = json.loads(locked_templates_path.read_text(encoding="utf-8"))
    if not lock_info.get("is_final_midfork_locked"):
        console.print(
            "[bold red]Refusing Phase 2 Test eval:[/bold red] locked_templates.json was scored "
            "without Partner B's Tier-2 ground-truth file."
        )
        raise typer.Exit(code=1)

    winners: dict[str, str] = lock_info["winning_templates"]
    settings = LocalHarnessSettings()
    manifest = load_router_manifest(manifest_path)
    test_records = read_dataset_jsonl(locked_test_path)
    model_filter = _parse_csv(models)
    quant_filter = _parse_csv(quants)
    mode_list: list[Literal["zero_shot", "few_shot"]] = [
        m  # type: ignore[misc]
        for m in (_parse_csv(modes) or ["zero_shot", "few_shot"])
        if m in winners
    ]

    async def _run() -> None:
        mon = HardwareMonitor(
            gpu_index=settings.fmos_gpu_index,
            poll_interval_ms=settings.fmos_vram_poll_interval_ms,
        )
        runner = _build_runner(settings, mon)
        try:
            for model in manifest.models:
                if model_filter and model.model_id not in model_filter:
                    continue
                allowed_efforts = [ReasoningEffort(e) for e in model.reasoning_modes]
                efforts = (
                    [e for e in allowed_efforts if e.value == reasoning]
                    if reasoning in {"off", "low"}
                    else allowed_efforts
                )
                for qname, qspec in model.quantizations.items():
                    if quant_filter and qname not in quant_filter:
                        continue
                    if quant_filter is None and qspec.anchor_only:
                        continue
                    src = resolve_ollama_source_for_entry(model, qname)
                    pending_jobs: list[
                        tuple[ReasoningEffort, Literal["zero_shot", "few_shot"], str, Path]
                    ] = []
                    for effort in efforts:
                        for mode in mode_list:
                            tmpl = winners[mode]
                            suffix = format_mode_suffix(mode, effort)
                            out_file = (
                                settings.machine_results_dir
                                / f"test_{model.model_id}_{qname}_{suffix}_{tmpl}.jsonl"
                            )
                            if out_file.exists():
                                cnt, errs = validate_routing_jsonl(out_file)
                                if cnt == len(test_records) and not errs:
                                    continue
                            pending_jobs.append((effort, mode, tmpl, out_file))
                    if not pending_jobs:
                        continue

                    active_tag: str | None = None
                    try:
                        if settings.fmos_local_backend == "ollama":
                            active_tag = (
                                ollama_pull_model(
                                    src.ollama_ref, ollama_host=settings.ollama_host, source=src
                                )
                                if pull
                                else ensure_text_only_ollama_model(
                                    src, ollama_host=settings.ollama_host
                                )
                            )
                        for idx, (effort, mode, tmpl, out_file) in enumerate(pending_jobs, start=1):
                            console.print(
                                f"  [Test {idx}/{len(pending_jobs)}] {model.model_id} {qname} "
                                f"{mode}/{effort.value}/{tmpl} -> {out_file.name}"
                            )

                            def _test_cb(done: int, total: int, _pid: str) -> None:
                                if done % 100 == 0 or done == total:
                                    temp_c = mon.sample_temp_c()
                                    t_tag = f" | GPU {temp_c:.0f}C" if temp_c is not None else ""
                                    console.print(f"    progress: {done}/{total}{t_tag}")

                            def _test_status(msg: str) -> None:
                                console.print(f"    [yellow]{msg}[/yellow]")

                            await run_local_router_sweep(
                                records=test_records,
                                runner=runner,
                                settings=settings,
                                model_id=model.model_id,
                                quant_level=qname,
                                manifest_path=manifest_path,
                                prompts_path=prompts_path,
                                template_id=tmpl,
                                adaptation_mode=mode,
                                reasoning_effort=effort,
                                output_path=out_file,
                                monitor=mon,
                                split_tag="test",
                                model_tag_override=active_tag,
                                warmup=(idx == 1),
                                cooldown_ms=cooldown_ms,
                                batch_rest_every=batch_rest_every,
                                batch_rest_s=batch_rest_s,
                                max_gpu_temp_c=max_gpu_temp_c,
                                resume_gpu_temp_c=resume_gpu_temp_c,
                                progress_callback=_test_cb,
                                status_callback=_test_status,
                            )
                            cnt, errs = validate_routing_jsonl(out_file)
                            if errs or cnt != len(test_records):
                                console.print(
                                    f"[red]Validation failed on {out_file.name}: {errs[:5]}[/red]"
                                )
                                raise typer.Exit(code=1)
                            console.print(
                                f"    [green]Validated[/green] {out_file.name} "
                                f"({cnt} rows, 0 errors)"
                            )
                            if sweep_cooldown_s > 0:
                                await asyncio.sleep(sweep_cooldown_s)
                    finally:
                        if settings.fmos_local_backend == "ollama":
                            if cleanup:
                                ollama_cleanup_source(
                                    src, active_tag, ollama_host=settings.ollama_host
                                )
                            elif active_tag:
                                ollama_unload_model(active_tag, ollama_host=settings.ollama_host)
        finally:
            await runner.aclose()
            mon.shutdown()

    asyncio.run(_run())


@cli.command("anchor")
def run_anchor(
    template_id: Annotated[
        str, typer.Option(help="Locked winning prompt template ID (e.g. v1_concise).")
    ] = "v1_concise",
    adaptation_mode: Annotated[Literal["zero_shot", "few_shot"], typer.Option()] = "zero_shot",
    pull: Annotated[bool, typer.Option()] = True,
    cleanup: Annotated[
        bool, typer.Option(help="Remove anchor model from Ollama after run completes.")
    ] = True,
    anchor_path: Annotated[Path, typer.Option()] = Path("data/anchor_100.jsonl"),
    manifest_path: Annotated[Path, typer.Option()] = Path("configs/models_4gb.yaml"),
    prompts_path: Annotated[Path, typer.Option()] = Path("configs/prompts.yaml"),
) -> None:
    """Partner A Step 6 (Phase 3): Run 100-prompt Phi-4-mini-instruct Q4_K_M Cross-GPU Anchor."""
    settings = LocalHarnessSettings()
    anchor_recs = read_dataset_jsonl(anchor_path)
    src = resolve_ollama_source("phi-4-mini-instruct", "Q4_K_M")

    async def _run() -> None:
        mon = HardwareMonitor(
            gpu_index=settings.fmos_gpu_index,
            poll_interval_ms=settings.fmos_vram_poll_interval_ms,
        )
        runner = _build_runner(settings, mon)
        active_tag: str | None = None
        try:
            if settings.fmos_local_backend == "ollama":
                active_tag = (
                    ollama_pull_model(src.ollama_ref, ollama_host=settings.ollama_host, source=src)
                    if pull
                    else ensure_text_only_ollama_model(src, ollama_host=settings.ollama_host)
                )
            out_file = (
                settings.machine_results_dir
                / f"anchor_phi-4-mini-instruct_Q4_K_M_{adaptation_mode}_{template_id}.jsonl"
            )
            await run_local_router_sweep(
                records=anchor_recs,
                runner=runner,
                settings=settings,
                model_id="phi-4-mini-instruct",
                quant_level="Q4_K_M",
                manifest_path=manifest_path,
                prompts_path=prompts_path,
                template_id=template_id,
                adaptation_mode=adaptation_mode,
                reasoning_effort=ReasoningEffort.OFF,
                output_path=out_file,
                monitor=mon,
                split_tag="anchor",
                model_tag_override=active_tag,
                warmup=True,
                cooldown_ms=100,
                max_gpu_temp_c=75.0,
                resume_gpu_temp_c=68.0,
            )
            cnt, errs = validate_routing_jsonl(out_file)
            if errs or cnt != len(anchor_recs):
                console.print(f"[red]Anchor validation failed:[/red] rows={cnt}, errs={errs}")
                raise typer.Exit(code=1)
            console.print(
                f"[bold green]Phase 3 Cross-GPU Anchor COMPLETE:[/bold green] {out_file} "
                f"({cnt} rows, 0 errors)"
            )
        finally:
            if settings.fmos_local_backend == "ollama":
                if cleanup:
                    ollama_cleanup_source(src, active_tag, ollama_host=settings.ollama_host)
                elif active_tag:
                    ollama_unload_model(active_tag, ollama_host=settings.ollama_host)
            await runner.aclose()
            mon.shutdown()

    asyncio.run(_run())


@cli.command("train-encoder")
def train_encoder_cmd(
    encoders: Annotated[
        str,
        typer.Option(help="Comma-separated encoder IDs (deberta-v3-small,modernbert-base) or all."),
    ] = "all",
    ground_truth: Annotated[
        Path, typer.Option()
    ] = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    cleanup: Annotated[
        bool, typer.Option(help="Remove encoder checkpoints & HF cache after Test evaluation.")
    ] = True,
    max_gpu_temp_c: Annotated[float, typer.Option()] = 75.0,
) -> None:
    """Partner A Step 5a (Phase 2): Fine-tune DeBERTa-v3-small / ModernBERT-base & eval on Test."""
    from src.router.train_encoders import ENCODER_SPECS, train_and_evaluate_encoder

    selected = _parse_csv(encoders) or list(ENCODER_SPECS.keys())
    for enc_id in selected:
        console.print(f"[bold cyan]Training & evaluating encoder:[/bold cyan] {enc_id}")
        out_path = train_and_evaluate_encoder(
            encoder_id=enc_id,
            primary_ground_truth_jsonl=ground_truth,
            max_gpu_temp_c=max_gpu_temp_c,
            cleanup_checkpoints=cleanup,
            cleanup_models=cleanup,
        )
        cnt, errs = validate_routing_jsonl(out_path)
        if errs or cnt != 945:
            console.print(f"[red]Encoder validation error on {out_path}:[/red] {errs[:5]}")
            raise typer.Exit(code=1)
        console.print(f"[bold green]Validated[/bold green] {out_path} ({cnt} rows, 0 errors)")


@cli.command("train-qlora")
def train_qlora_cmd(
    models: Annotated[
        str, typer.Option(help="Comma-separated QLoRA IDs (qwen3-1.7b,qwen3.5-2b) or all.")
    ] = "all",
    template_id: Annotated[str, typer.Option()] = "v1_concise",
    ground_truth: Annotated[
        Path, typer.Option()
    ] = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    export_ollama_quants: Annotated[
        bool, typer.Option(help="Also CPU-merge & quantize Q4_K_M/Q3_K_M/Q2_K into Ollama.")
    ] = True,
    cleanup: Annotated[
        bool,
        typer.Option(help="Remove QLoRA adapters, HF weights, & Ollama GGUF tags after use."),
    ] = True,
    max_gpu_temp_c: Annotated[float, typer.Option()] = 75.0,
) -> None:
    """Partner A Step 5b (Phase 2): 4-bit QLoRA training, Test eval & optional GGUF quant sweeps."""
    from src.router.train_qlora import (
        QLORA_CANDIDATES,
        cleanup_qlora_artifacts,
        evaluate_qlora_peft_on_test,
        export_qlora_to_ollama_quants,
        train_4class_qlora,
    )

    settings = LocalHarnessSettings()
    selected = _parse_csv(models) or list(QLORA_CANDIDATES.keys())
    for mid in selected:
        created_tags: dict[str, str] = {}
        try:
            existing_adapter = Path("models/qlora") / f"{mid}_adapter" / "final"
            if (existing_adapter / "adapter_model.safetensors").exists():
                console.print(
                    f"[green]Reusing existing QLoRA adapter:[/green] {existing_adapter}"
                )
                adapter_dir = existing_adapter
            else:
                console.print(
                    f"[bold cyan]Training 4-bit QLoRA adapter:[/bold cyan] {mid} ({template_id})"
                )
                adapter_dir = train_4class_qlora(
                    model_id=mid,
                    primary_ground_truth_jsonl=ground_truth,
                    template_id=template_id,
                    max_gpu_temp_c=max_gpu_temp_c,
                )
            console.print(
                f"[green]Adapter saved:[/green] {adapter_dir}. Running 945-prompt NF4 Test..."
            )
            out_path = evaluate_qlora_peft_on_test(
                model_id=mid,
                adapter_dir=adapter_dir,
                primary_ground_truth_jsonl=ground_truth,
                template_id=template_id,
                max_gpu_temp_c=max_gpu_temp_c,
            )
            cnt, errs = validate_routing_jsonl(out_path)
            if errs or cnt != 945:
                console.print(f"[red]QLoRA NF4 Test validation error:[/red] {errs[:5]}")
                raise typer.Exit(code=1)
            console.print(f"[bold green]Validated NF4 QLoRA[/bold green] {out_path} ({cnt} rows)")

            if export_ollama_quants:
                console.print(f"[cyan]CPU FP16 merge & Ollama quantize ({mid})...[/cyan]")
                created_tags = export_qlora_to_ollama_quants(
                    model_id=mid,
                    adapter_dir=adapter_dir,
                    merged_fp16_dir=Path("models/qlora") / f"{mid}_merged_fp16",
                    ollama_host=settings.ollama_host,
                )
                console.print(f"  Created Ollama QLoRA tags: {created_tags}")
                if created_tags:
                    test_recs = read_dataset_jsonl(Path("data/locked_test_945.jsonl"))

                    async def _eval_gguf_quants(
                        tags: dict[str, str],
                        model_name: str,
                        recs: list[object],
                    ) -> None:
                        mon = HardwareMonitor(
                            gpu_index=settings.fmos_gpu_index,
                            poll_interval_ms=settings.fmos_vram_poll_interval_ms,
                        )
                        runner = _build_runner(settings, mon)
                        try:
                            for qname, tag in tags.items():
                                fname = (
                                    f"test_{model_name}_{qname}_qlora_"
                                    f"thinkoff_{template_id}.jsonl"
                                )
                                q_out = settings.machine_results_dir / fname
                                console.print(
                                    f"  Sweeping QLoRA GGUF {model_name} {qname} ({tag})..."
                                )

                                def _q_cb(done: int, total: int, _pid: str) -> None:
                                    if done % 200 == 0 or done == total:
                                        tc = mon.sample_temp_c()
                                        ts = f" | GPU {tc:.0f}C" if tc is not None else ""
                                        console.print(f"    progress: {done}/{total}{ts}")

                                await run_local_router_sweep(
                                    records=recs,  # type: ignore[arg-type]
                                    runner=runner,
                                    settings=settings,
                                    model_id=model_name,
                                    quant_level=qname,
                                    manifest_path=Path("configs/models_4gb.yaml"),
                                    prompts_path=Path("configs/prompts.yaml"),
                                    template_id=template_id,
                                    adaptation_mode="qlora",
                                    reasoning_effort=ReasoningEffort.OFF,
                                    output_path=q_out,
                                    monitor=mon,
                                    split_tag="test",
                                    model_tag_override=tag,
                                    warmup=True,
                                    cooldown_ms=150,
                                    batch_rest_every=40,
                                    batch_rest_s=6.0,
                                    max_gpu_temp_c=max_gpu_temp_c,
                                    resume_gpu_temp_c=68.0,
                                    progress_callback=_q_cb,
                                )
                                q_cnt, q_errs = validate_routing_jsonl(q_out)
                                if q_errs or q_cnt != len(recs):
                                    raise RuntimeError(
                                        f"QLoRA GGUF validation failed: {q_errs[:5]}"
                                    )
                                console.print(
                                    f"    [green]Validated[/green] {q_out.name} ({q_cnt})"
                                )
                                ollama_unload_model(tag, ollama_host=settings.ollama_host)
                                if cleanup:
                                    ollama_remove_model(tag, ollama_host=settings.ollama_host)
                        finally:
                            await runner.aclose()
                            mon.shutdown()

                    asyncio.run(_eval_gguf_quants(created_tags, mid, list(test_recs)))
        finally:
            if cleanup:
                for tag in created_tags.values():
                    ollama_unload_model(tag, ollama_host=settings.ollama_host)
                    ollama_remove_model(tag, ollama_host=settings.ollama_host)
                cleanup_qlora_artifacts(mid, purge_hf_cache=True)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
