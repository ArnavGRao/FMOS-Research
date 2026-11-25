"""Automated JSONL schema, dataset lock, and PR contract validator (Section 6.1 & 6.3)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from src.harness.dataset import TIER2_FALLBACK_TRAP, read_dataset_jsonl, sha256_file
from src.harness.manifests import validate_configs_bundle
from src.harness.schemas import (
    CASCADE_REPLAY_SEEDS,
    REQUIRED_CASCADE_LOG_EXTRA_FIELDS,
    REQUIRED_PHASE0_LOG_FIELDS,
    TIER2_VERIFICATION_SEEDS,
    ArchitectureType,
    FastPathReplayRecord,
    Label4Class,
    PerModelGroundTruthRecord,
    RoutingLogRecord,
)


def validate_routing_jsonl(
    log_path: Path,
    *,
    strict_no_cpu_offload: bool = True,
) -> tuple[int, list[str]]:
    """Validate a `results/raw/<machine_tag>/<model>_<quant>_<mode>.jsonl` routing run file."""
    path = Path(log_path)
    if not path.exists():
        return 0, [f"Routing log file not found: {path}"]

    errors: list[str] = []
    count = 0
    seen_ids: set[str] = set()
    parent_tag = path.parent.name if path.parent.name in {"rtx3050_4gb", "rtx4060_8gb"} else None

    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            count += 1
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path.name}:{line_no}: invalid JSON ({exc})")
                continue

            missing = [f for f in REQUIRED_PHASE0_LOG_FIELDS if f not in payload]
            if missing:
                errors.append(f"{path.name}:{line_no}: missing Phase 0 fields {missing}")
                continue

            try:
                rec = RoutingLogRecord.model_validate(payload)
            except Exception as exc:
                errors.append(f"{path.name}:{line_no}: schema error ({exc})")
                continue

            if rec.architecture_type == ArchitectureType.CASCADE:
                missing_c = [f for f in REQUIRED_CASCADE_LOG_EXTRA_FIELDS if f not in payload]
                if missing_c:
                    errors.append(
                        f"{path.name}:{line_no}: cascade log missing required fields {missing_c}"
                    )

            if parent_tag is not None and rec.machine_tag.value != parent_tag:
                errors.append(
                    f"{path.name}:{line_no}: machine_tag={rec.machine_tag.value} does not match "
                    f"directory {parent_tag}"
                )
            if strict_no_cpu_offload and rec.cpu_offload_detected:
                errors.append(
                    f"{path.name}:{line_no}: silent CPU offload flagged on {rec.prompt_id}"
                )

            run_tag = str(rec.run_index) if rec.run_index is not None else "0"
            dedup_key = (
                f"{rec.prompt_id}:{rec.prompt_template_id}:{rec.adaptation_mode}:"
                f"{rec.reasoning_effort.value}:{run_tag}"
            )
            if dedup_key in seen_ids:
                errors.append(f"{path.name}:{line_no}: duplicate entry for {dedup_key}")
            seen_ids.add(dedup_key)

    return count, errors


def validate_replay_jsonl(
    replay_path: Path,
    *,
    reject_simulated: bool = False,
) -> tuple[int, list[str]]:
    """Validate Partner B's 5-sample offline replay or Tier-2 verification JSONL file."""
    path = Path(replay_path)
    if not path.exists():
        return 0, [f"Replay file not found: {path}"]

    errors: list[str] = []
    count = 0
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            count += 1
            try:
                rec = FastPathReplayRecord.model_validate_json(line)
            except Exception as exc:
                errors.append(f"{path.name}:{line_no}: invalid replay record ({exc})")
                continue
            if rec.prompt_id in seen_ids:
                errors.append(f"{path.name}:{line_no}: duplicate prompt_id {rec.prompt_id}")
            seen_ids.add(rec.prompt_id)
            if len(rec.samples) != 5:
                errors.append(
                    f"{path.name}:{line_no}: expected 5 samples for {rec.prompt_id}, "
                    f"got {len(rec.samples)}"
                )
            else:
                expected_seeds = (
                    list(TIER2_VERIFICATION_SEEDS)
                    if rec.batch_type == "tier2_ground_truth"
                    else list(CASCADE_REPLAY_SEEDS)
                )
                actual_seeds = [s.seed for s in rec.samples]
                if actual_seeds != expected_seeds:
                    errors.append(
                        f"{path.name}:{line_no}: expected seeds {expected_seeds}, "
                        f"got {actual_seeds}"
                    )
            if reject_simulated:
                for sample in rec.samples:
                    if sample.thought_trace.strip().lower().startswith("simulated "):
                        errors.append(
                            f"{path.name}:{line_no}: simulated placeholder trace detected "
                            f"on {rec.prompt_id} (seed={sample.seed})"
                        )
                        break
            if not rec.text_only_no_mmproj:
                errors.append(
                    f"{path.name}:{line_no}: text_only_no_mmproj must be true on {rec.prompt_id}"
                )
            if rec.cpu_offload_detected:
                errors.append(f"{path.name}:{line_no}: CPU offload detected on {rec.prompt_id}")
    return count, errors


def validate_ground_truth_jsonl(
    gt_path: Path,
    *,
    dataset_path: Path | None = None,
) -> tuple[int, list[str]]:
    """Validate a per-fast-path-model ground-truth JSONL file under `data/ground_truth/`."""
    path = Path(gt_path)
    if not path.exists():
        return 0, [f"Ground-truth file not found: {path}"]

    ds_map = (
        {r.prompt_id: r for r in read_dataset_jsonl(dataset_path)}
        if dataset_path is not None and Path(dataset_path).exists()
        else None
    )

    errors: list[str] = []
    count = 0
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            count += 1
            try:
                rec = PerModelGroundTruthRecord.model_validate_json(line)
            except Exception as exc:
                errors.append(f"{path.name}:{line_no}: invalid ground-truth record ({exc})")
                continue
            if rec.prompt_id in seen_ids:
                errors.append(f"{path.name}:{line_no}: duplicate prompt_id {rec.prompt_id}")
            seen_ids.add(rec.prompt_id)

            if rec.labeling_tier == "capability_verified" and rec.pass_count is not None:
                expected_by_rule = (
                    Label4Class.FAST
                    if rec.pass_count >= 4
                    else TIER2_FALLBACK_TRAP.get(rec.category_id, Label4Class.SLOW_MODEL_TRAP)
                )
                if rec.expected_label != expected_by_rule:
                    errors.append(
                        f"{path.name}:{line_no}: Tier-2 rule mismatch on {rec.prompt_id}: "
                        f"pass_count={rec.pass_count} expects {expected_by_rule.value}, "
                        f"got {rec.expected_label.value}"
                    )

            if ds_map is not None:
                ds_rec = ds_map.get(rec.prompt_id)
                if ds_rec is None:
                    errors.append(f"{path.name}:{line_no}: unknown prompt_id {rec.prompt_id}")
                elif (
                    ds_rec.labeling_tier == "policy_defined"
                    and rec.expected_label != ds_rec.expected_label
                ):
                    errors.append(
                        f"{path.name}:{line_no}: Tier-1 policy label drift on {rec.prompt_id}: "
                        f"expected {ds_rec.expected_label.value}, got {rec.expected_label.value}"
                    )

    if ds_map is not None and len(seen_ids) != len(ds_map):
        errors.append(
            f"{path.name}: expected {len(ds_map)} unique prompt_ids, found {len(seen_ids)}"
        )
    return count, errors


def validate_locked_dataset(
    data_dir: Path = Path("data"),
    configs_dir: Path = Path("configs"),
) -> tuple[bool, list[str]]:
    """Verify Phase 0 locked splits, anchor subset, SHA-256 checksums, and config bundle."""
    errors: list[str] = []
    ddir = Path(data_dir)
    manifest_path = ddir / "manifest.json"
    if not manifest_path.exists():
        return False, [f"Missing locked manifest: {manifest_path}"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. Verify data file SHA-256 digests
    for key, info in (manifest.get("files") or {}).items():
        fp = ddir / info["filename"]
        if not fp.exists():
            errors.append(f"Missing locked data file ({key}): {fp}")
            continue
        actual = sha256_file(fp)
        if actual != info["sha256"]:
            errors.append(f"SHA-256 mismatch on {fp.name}: expected {info['sha256']}, got {actual}")

    # 2. Verify locked config SHA-256 digests & structural validity
    cdir = Path(configs_dir)
    for fname, expected_hash in (manifest.get("config_sha256") or {}).items():
        fp = cdir / fname
        if not fp.exists():
            errors.append(f"Missing locked config file: {fp}")
            continue
        actual = sha256_file(fp)
        if actual != expected_hash:
            errors.append(
                f"Config SHA-256 drift on {fname}: expected {expected_hash}, got {actual}"
            )

    cfg_ok, cfg_errs = validate_configs_bundle(cdir)
    if not cfg_ok:
        errors.extend(cfg_errs)

    if errors:
        return False, errors

    # 3. Verify zero leakage across Calibration & Locked Test, and Anchor subset containment
    cal = read_dataset_jsonl(ddir / manifest["files"]["calibration"]["filename"])
    test = read_dataset_jsonl(ddir / manifest["files"]["locked_test"]["filename"])
    anchor = read_dataset_jsonl(ddir / manifest["files"]["anchor"]["filename"])

    cal_ids = {r.prompt_id for r in cal}
    test_ids = {r.prompt_id for r in test}
    anchor_ids = {r.prompt_id for r in anchor}

    if cal_ids & test_ids:
        errors.append(f"ID leakage between calibration and locked test: {len(cal_ids & test_ids)}")
    cal_texts = {r.prompt.strip().lower() for r in cal}
    test_texts = {r.prompt.strip().lower() for r in test}
    if cal_texts & test_texts:
        errors.append(f"Prompt text leakage across splits: {len(cal_texts & test_texts)}")
    if any(r.is_anchor for r in cal):
        errors.append("Calibration split must not contain any is_anchor=true records")
    if not anchor_ids.issubset(test_ids):
        errors.append("Anchor subset contains prompt_ids outside locked_test split")
    if len({r.category_id for r in cal}) != 27 or len({r.category_id for r in test}) != 27:
        errors.append("Splits must cover all 27 FMOS categories")
    if len({r.category_id for r in anchor}) != 27:
        errors.append("Cross-GPU Anchor must cover all 27 FMOS categories")

    # Enforce exact 1,350-prompt Phase 0 contract geometry when locking the full benchmark
    if len(cal) + len(test) == 1350:
        if len(cal) != 405 or len(test) != 945:
            errors.append(f"Expected 405 calibration / 945 test, got {len(cal)} / {len(test)}")
        if len(anchor) != 100:
            errors.append(f"Expected 100 Cross-GPU Anchor prompts, got {len(anchor)}")
        anchor_cat_dist = Counter(Counter(r.category_id for r in anchor).values())
        if anchor_cat_dist != {4: 19, 3: 8}:
            errors.append(
                f"Expected anchor cat distribution {{4: 19, 3: 8}}, got {dict(anchor_cat_dist)}"
            )

    return len(errors) == 0, errors
