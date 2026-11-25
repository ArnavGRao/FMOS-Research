"""CLI for Phase 0 Shared Setup, Contract Lock, VRAM Pre-Flight & PR Schema Validation."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from src.harness.config import LocalHarnessSettings
from src.harness.dataset import lock_phase0_dataset
from src.harness.manifests import (
    load_fast_path_manifest,
    load_router_manifest,
    validate_configs_bundle,
)
from src.harness.validator import (
    validate_ground_truth_jsonl,
    validate_locked_dataset,
    validate_replay_jsonl,
    validate_routing_jsonl,
)
from src.harness.vram import HardwareMonitor, preflight_vram_check, write_hardware_profile

cli = typer.Typer(
    name="fmos-harness",
    help="FMOS Dual-GPU Local Research Harness CLI (Phase 0 Contract Lock & Validation).",
    no_args_is_help=True,
)
console = Console()


def _run_phase0_lock(
    *,
    source: Path,
    data_dir: Path,
    configs_dir: Path,
    seed: int,
    anchor_size: int,
) -> None:
    cfg_ok, cfg_errs = validate_configs_bundle(configs_dir)
    if not cfg_ok:
        console.print(f"[bold red]Config validation failed:[/bold red] {cfg_errs}")
        raise typer.Exit(code=1)

    manifest = lock_phase0_dataset(
        source_jsonl=source,
        data_dir=data_dir,
        configs_dir=configs_dir,
        calibration_ratio=0.30,
        anchor_size=anchor_size,
        seed=seed,
    )
    ok, errs = validate_locked_dataset(data_dir=data_dir, configs_dir=configs_dir)
    if not ok:
        console.print(f"[bold red]Locked dataset verification failed:[/bold red] {errs}")
        raise typer.Exit(code=1)

    settings = LocalHarnessSettings()
    for tag in ("rtx3050_4gb", "rtx4060_8gb"):
        d = settings.fmos_results_dir / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / ".gitkeep").touch(exist_ok=True)
    profile, profile_path = write_hardware_profile(settings)

    table = Table(title="Phase 0 Shared Setup & Contract Lock — Summary")
    table.add_column("Artifact / Check", style="cyan")
    table.add_column("Details", style="white")
    files = manifest["files"]
    table.add_row(
        "Full Locked Dataset",
        f"data/{files['dataset']['filename']} ({files['dataset']['count']} prompts, 27 categories)",
    )
    table.add_row(
        "Calibration Split (30%)",
        f"data/{files['calibration']['filename']} ({files['calibration']['count']} prompts, "
        f"sha256={files['calibration']['sha256'][:12]}...)",
    )
    table.add_row(
        "Locked Test Split (70%)",
        f"data/{files['locked_test']['filename']} ({files['locked_test']['count']} prompts, "
        f"sha256={files['locked_test']['sha256'][:12]}...)",
    )
    table.add_row(
        "Cross-GPU Anchor Subset",
        f"data/{files['anchor']['filename']} ({files['anchor']['count']} prompts inside Test, "
        "Phi-4-mini Q4_K_M)",
    )
    table.add_row(
        "Calibration 4-Class",
        str(manifest["splits"]["calibration"]["label_4class_counts"]),
    )
    table.add_row(
        "Locked Test 4-Class",
        str(manifest["splits"]["locked_test"]["label_4class_counts"]),
    )
    table.add_row(
        "Anchor 4-Class",
        str(manifest["splits"]["anchor"]["label_4class_counts"]),
    )
    table.add_row(
        "Locked Config Files",
        f"{len(manifest['config_sha256'])} files hashed (grammars, YAMLs, prompts)",
    )
    table.add_row(
        "Hardware Profile",
        f"{profile_path} ({profile.gpu_name or 'CPU'}, {profile.gpu_total_vram_mb:.0f} MiB VRAM, "
        f"usable={profile.gpu_usable_budget_mb} MiB, machine_tag={profile.machine_tag.value})",
    )
    table.add_row(
        "Contract Verification", "[bold green]PASSED (SHA-256 locked, 0 leakage)[/bold green]"
    )
    console.print(table)


@cli.command("lock-phase0")
def lock_phase0(
    source: Annotated[
        Path,
        typer.Option(help="Source 1,350-prompt benchmark JSONL."),
    ] = Path("fmos_routing_test_cases.jsonl"),
    data_dir: Annotated[Path, typer.Option(help="Locked data directory.")] = Path("data"),
    configs_dir: Annotated[Path, typer.Option(help="Locked configs directory.")] = Path("configs"),
    seed: Annotated[int, typer.Option(help="Fixed stratification seed.")] = 42,
    anchor_size: Annotated[int, typer.Option(help="Cross-GPU anchor prompt count.")] = 100,
) -> None:
    """Phase 0 lock: 1,350 dataset, 405/945 splits, 100-anchor, grammars & hardware profile."""
    _run_phase0_lock(
        source=source,
        data_dir=data_dir,
        configs_dir=configs_dir,
        seed=seed,
        anchor_size=anchor_size,
    )


@cli.command("lock-stage0")
def lock_stage0(
    source: Annotated[
        Path,
        typer.Option(help="Source 1,350-prompt benchmark JSONL."),
    ] = Path("fmos_routing_test_cases.jsonl"),
    data_dir: Annotated[Path, typer.Option(help="Locked data directory.")] = Path("data"),
    configs_dir: Annotated[Path, typer.Option(help="Locked configs directory.")] = Path("configs"),
    seed: Annotated[int, typer.Option(help="Fixed stratification seed.")] = 42,
    anchor_size: Annotated[int, typer.Option(help="Cross-GPU anchor prompt count.")] = 100,
) -> None:
    """Alias for `lock-phase0`."""
    _run_phase0_lock(
        source=source,
        data_dir=data_dir,
        configs_dir=configs_dir,
        seed=seed,
        anchor_size=anchor_size,
    )


@cli.command("validate")
def validate(
    data_dir: Annotated[Path, typer.Option()] = Path("data"),
    configs_dir: Annotated[Path, typer.Option()] = Path("configs"),
    results_dir: Annotated[Path, typer.Option()] = Path("results/raw"),
) -> None:
    """Run automated Phase 0 PR validation across configs, locked splits, and raw JSONL runs."""
    ok, errs = validate_locked_dataset(data_dir=data_dir, configs_dir=configs_dir)
    if not ok:
        console.print("[bold red]Phase 0 dataset/config validation FAILED:[/bold red]")
        for e in errs:
            console.print(f"  - {e}")
        raise typer.Exit(code=1)

    run_files = sorted(results_dir.glob("*/*.jsonl")) if results_dir.exists() else []
    total_rows = 0
    run_errors: list[str] = []
    for rf in run_files:
        if rf.name.startswith("fastpath_"):
            cnt, r_errs = validate_replay_jsonl(rf)
        else:
            cnt, r_errs = validate_routing_jsonl(rf)
        total_rows += cnt
        run_errors.extend(r_errs)

    gt_dir = data_dir / "ground_truth"
    gt_files = sorted(gt_dir.glob("*.jsonl")) if gt_dir.exists() else []
    ds_file = data_dir / "dataset_1350.jsonl"
    for gtf in gt_files:
        _, gt_errs = validate_ground_truth_jsonl(
            gtf, dataset_path=ds_file if ds_file.exists() else None
        )
        run_errors.extend(gt_errs)

    if run_errors:
        console.print("[bold red]Raw JSONL / ground-truth schema validation FAILED:[/bold red]")
        for e in run_errors[:20]:
            console.print(f"  - {e}")
        raise typer.Exit(code=1)

    console.print(
        "[bold green]PR Contract Validation PASSED:[/bold green] locked data + configs valid, "
        f"{len(gt_files)} ground-truth file(s), "
        f"{len(run_files)} raw JSONL file(s) ({total_rows} rows) valid."
    )


@cli.command("models")
def show_models(
    manifest_name: Annotated[
        str,
        typer.Option(help="Manifest to inspect: 4gb, 8gb, or fast_path."),
    ] = "4gb",
) -> None:
    """Display hardware-assigned models from `configs/*.yaml` manifests."""
    cdir = Path("configs")
    if manifest_name == "fast_path":
        fp = load_fast_path_manifest(cdir / "fast_path_models.yaml")
        table = Table(title=f"Fast-Path Worker Models ({fp.partner} — {fp.machine_tag})")
        table.add_column("Model", style="green")
        table.add_column("Role", style="cyan")
        table.add_column("Quant")
        table.add_column("Weight (GB)", justify="right")
        table.add_column("Est. VRAM (MiB)", justify="right")
        table.add_column("Reasoning")
        table.add_column("Ground Truth File")
        for fp_m in fp.fast_path_models:
            table.add_row(
                fp_m.display_name,
                fp_m.role,
                fp_m.quant,
                f"{fp_m.est_weight_gb:.2f}",
                str(fp_m.est_total_vram_mb),
                fp_m.reasoning_effort,
                fp_m.ground_truth_file,
            )
        console.print(table)
        return

    fname = "models_4gb.yaml" if manifest_name == "4gb" else "models_8gb.yaml"
    rm = load_router_manifest(cdir / fname)
    table = Table(
        title=f"{rm.partner} Router Matrix — {rm.gpu_name} (max weight <= {rm.max_weight_gb} GB)"
    )
    table.add_column("Model ID", style="green")
    table.add_column("Params", justify="right")
    table.add_column("Reasoning")
    table.add_column("Quants (Est. VRAM MiB)")
    for rm_m in rm.models:
        q_desc = ", ".join(
            f"{q} ({spec.est_total_vram_mb}M)" for q, spec in rm_m.quantizations.items()
        )
        tag = f"{rm_m.model_id} [ANCHOR]" if rm_m.is_cross_gpu_anchor else rm_m.model_id
        table.add_row(tag, f"{rm_m.params_b:.2f}B", "/".join(rm_m.reasoning_modes), q_desc)
    for enc in rm.encoders:
        table.add_row(
            f"{enc.model_id} [ENCODER]",
            f"{enc.params_b:.2f}B",
            "n/a",
            f"{enc.precision} ({enc.est_total_vram_mb}M, ctx={enc.max_seq_len})",
        )
    console.print(table)


@cli.command("preflight")
def preflight(
    model_id: Annotated[str, typer.Option(help="Model ID from manifest.")],
    quant: Annotated[str, typer.Option(help="Quantization level (e.g. Q4_K_M).")],
    manifest: Annotated[Path, typer.Option()] = Path("configs/models_4gb.yaml"),
) -> None:
    """Run strict pre-flight VRAM check for a model/quantization on this GPU."""
    rm = load_router_manifest(manifest)
    match = next((m for m in rm.models if m.model_id == model_id), None)
    if match is None or quant not in match.quantizations:
        console.print(f"[red]Model/quant not found in {manifest}: {model_id} {quant}[/red]")
        raise typer.Exit(code=1)
    qspec = match.quantizations[quant]
    mon = HardwareMonitor()
    try:
        info = preflight_vram_check(
            model_id=model_id,
            quant_level=quant,
            est_total_vram_mb=qspec.est_total_vram_mb,
            usable_vram_budget_mb=rm.usable_vram_mb,
            monitor=mon,
        )
        console.print(f"[bold green]Pre-flight VRAM check PASSED:[/bold green] {info}")
    finally:
        mon.shutdown()


@cli.command("hardware-profile")
def hardware_profile() -> None:
    """Capture and write `results/raw/<machine_tag>/hardware_profile.json`."""
    settings = LocalHarnessSettings()
    profile, path = write_hardware_profile(settings)
    console.print(f"[bold green]Wrote hardware profile:[/bold green] {path}")
    console.print(profile.model_dump_json(indent=2))


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
