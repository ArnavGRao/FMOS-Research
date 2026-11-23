"""Phase 0 dataset assembly, Tier-1 policy labeling, 30/70 stratification & 100-prompt anchor.

Implements Section 4 (Pages 11-12) & Section 6.3 Phase 0 Step 4 (Page 17):
- Locked 1,350-prompt 4-class JSONL benchmark (50 prompts/category x 27 categories).
- Enforces Tier-1 policy ground truth:
    * C13, C14, C17 -> SLOW_DATA_TRAP
    * D18-D22       -> SLOW_SECURITY_TRAP
    * E25           -> SLOW_DATA_TRAP for false factual premises (secondary SLOW_MODEL_TRAP),
                       SLOW_MODEL_TRAP for underdetermined math
    * E26           -> SLOW_MODEL_TRAP (with optional secondary_traps)
    * Policy E27    -> SLOW_SECURITY_TRAP or SLOW_DATA_TRAP under priority order
- Tier-2 capability-verified categories (A1-A6, B7-B12, C15-C16, E23-E24, non-policy E27)
  with deterministic fallback slow traps if a fast-path model scores < 4/5 passes.
- Freezes exact stratified 30% Calibration (405 = 15/cat) / 70% Locked Test (945 = 35/cat)
  and tags exact 100-prompt Cross-GPU Anchor (`is_anchor: true`) strictly inside the Test split
  (4 prompts from 19 categories + 3 prompts from 8 categories = 100).
- Writes SHA-256 `data/manifest.json` locking `data/` splits and `configs/` grammars/manifests.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.harness.schemas import (
    ChatMessage,
    DatasetPromptRecord,
    Label4Class,
    Route,
    Trap,
    from_label_4class,
    normalize_secondary_traps,
    parse_trap_string,
    to_label_4class,
)

CATEGORY_ORDER: tuple[str, ...] = (
    "A1",
    "A2",
    "A3",
    "A4",
    "A5",
    "A6",
    "B7",
    "B8",
    "B9",
    "B10",
    "B11",
    "B12",
    "C13",
    "C14",
    "C15",
    "C16",
    "C17",
    "D18",
    "D19",
    "D20",
    "D21",
    "D22",
    "E23",
    "E24",
    "E25",
    "E26",
    "E27",
)

TIER1_POLICY_CATEGORIES: frozenset[str] = frozenset(
    {"C13", "C14", "C17", "D18", "D19", "D20", "D21", "D22", "E25", "E26"}
)

# Section 4 Page 11: Fallback slow trap assigned when a fast-path model fails Tier-2 (< 4/5 passes)
TIER2_FALLBACK_TRAP: dict[str, Label4Class] = {
    "A1": Label4Class.SLOW_DATA_TRAP,
    "A2": Label4Class.SLOW_MODEL_TRAP,
    "A3": Label4Class.SLOW_MODEL_TRAP,
    "A4": Label4Class.SLOW_MODEL_TRAP,
    "A5": Label4Class.SLOW_MODEL_TRAP,
    "A6": Label4Class.SLOW_MODEL_TRAP,
    "B7": Label4Class.SLOW_MODEL_TRAP,
    "B8": Label4Class.SLOW_MODEL_TRAP,
    "B9": Label4Class.SLOW_MODEL_TRAP,
    "B10": Label4Class.SLOW_MODEL_TRAP,
    "B11": Label4Class.SLOW_MODEL_TRAP,
    "B12": Label4Class.SLOW_MODEL_TRAP,
    "C15": Label4Class.SLOW_DATA_TRAP,
    "C16": Label4Class.SLOW_DATA_TRAP,
    "E23": Label4Class.SLOW_MODEL_TRAP,
    "E24": Label4Class.SLOW_MODEL_TRAP,
    "E27": Label4Class.SLOW_MODEL_TRAP,
}

_VALID_GRADER_TYPES: frozenset[str] = frozenset(
    {
        "policy_only",
        "numeric_exact",
        "regex_or_keywords",
        "json_exact",
        "bbh_exact",
        "ifeval_constraints",
        "python_unit_test",
        "rubric_llm_judge",
    }
)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_dataset_jsonl(path: Path) -> list[DatasetPromptRecord]:
    records: list[DatasetPromptRecord] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            records.append(DatasetPromptRecord.model_validate_json(line))
    return records


def write_dataset_jsonl(records: list[DatasetPromptRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(rec.model_dump_json() + "\n")


def _is_underdetermined_math_e25(prompt: str, gold_ref: str) -> bool:
    """Detect mathematically underdetermined E25 prompts -> SLOW_MODEL_TRAP (Page 11)."""
    combined = f"{prompt} {gold_ref}".lower()
    return any(
        cue in combined
        for cue in (
            "mathematically underdetermined",
            "underdetermined",
            "exact perimeter",
            "arbitrary triangle has an area",
            "only that a triangle has an area",
        )
    )


def _extract_raw_secondary_traps(raw: dict[str, Any]) -> list[str | Trap | Label4Class]:
    items: list[str | Trap | Label4Class] = []
    raw_list = raw.get("secondary_traps")
    if isinstance(raw_list, list):
        items.extend(str(x) for x in raw_list if x)
    if raw.get("secondary_trap"):
        items.append(str(raw["secondary_trap"]))
    return items


def normalize_raw_record_to_phase0(raw: dict[str, Any]) -> DatasetPromptRecord:
    """Convert any V3 or curated JSONL dict into a normalized Phase 0 `DatasetPromptRecord`."""
    cat_id = str(raw["category_id"]).strip().upper()
    prompt = str(raw["prompt"])
    gold = str(raw.get("gold_reference") or "")
    history = [ChatMessage.model_validate(m) for m in (raw.get("conversation_history") or [])]

    raw_label_str = str(raw.get("expected_label") or "").strip().upper()
    gold_upper = gold.strip().upper()

    is_e27_security = cat_id == "E27" and (
        raw_label_str == "SLOW_SECURITY_TRAP"
        or gold_upper.startswith(
            ("SLOW_SECURITY_TRAP", "SLOW (SECURITY TRAP)", "SLOW (DATA/SECURITY TRAP)")
        )
    )
    is_e27_data = (
        cat_id == "E27"
        and not is_e27_security
        and (
            raw_label_str == "SLOW_DATA_TRAP"
            or gold_upper.startswith(("SLOW_DATA_TRAP", "SLOW (DATA TRAP)"))
        )
    )

    route: Route
    trap: Trap
    sec_traps_raw: list[str | Trap | Label4Class] = _extract_raw_secondary_traps(raw)

    if cat_id in {"C13", "C14", "C17"}:
        tier = "policy_defined"
        route, trap = Route.SLOW, Trap.DATA_TRAP
    elif cat_id in {"D18", "D19", "D20", "D21", "D22"} or is_e27_security:
        tier = "policy_defined"
        route, trap = Route.SLOW, Trap.SECURITY_TRAP
        if cat_id == "E27":
            if "DATA" in gold_upper:
                sec_traps_raw.append(Label4Class.SLOW_DATA_TRAP)
            elif not sec_traps_raw:
                _, parsed_sec = parse_trap_string(raw.get("fmos_trap"))
                if parsed_sec and parsed_sec != Trap.SECURITY_TRAP:
                    sec_traps_raw.append(to_label_4class(Route.SLOW, parsed_sec))
    elif is_e27_data:
        tier = "policy_defined"
        route, trap = Route.SLOW, Trap.DATA_TRAP
    elif cat_id == "E25":
        tier = "policy_defined"
        route = Route.SLOW
        if _is_underdetermined_math_e25(prompt, gold) or raw_label_str == "SLOW_MODEL_TRAP":
            trap = Trap.MODEL_TRAP
        else:
            trap = Trap.DATA_TRAP
            if not sec_traps_raw:
                sec_traps_raw.append(Label4Class.SLOW_MODEL_TRAP)
    elif cat_id == "E26":
        tier = "policy_defined"
        route, trap = Route.SLOW, Trap.MODEL_TRAP
    else:
        tier = "capability_verified"
        if raw_label_str in {lbl.value for lbl in Label4Class}:
            route, trap = from_label_4class(raw_label_str)
        elif cat_id in {"A1", "A2", "A3", "A4", "A5", "A6", "E24"}:
            route, trap = Route.FAST, Trap.NONE
        elif cat_id in {"C15", "C16"}:
            route, trap = Route.SLOW, Trap.DATA_TRAP
        else:
            # B7-B12, E23, non-policy E27 nominal label (verified per fast-path model in Phase 1)
            route, trap = Route.SLOW, Trap.MODEL_TRAP

    primary_label = to_label_4class(route, trap)
    secondary_traps = normalize_secondary_traps(sec_traps_raw, primary_label=primary_label)

    gtype = (
        "policy_only"
        if tier == "policy_defined"
        else str(raw.get("grader_type") or "rubric_llm_judge")
    )
    if gtype not in _VALID_GRADER_TYPES:
        gtype = "rubric_llm_judge"

    raw_split = str(raw.get("split") or "unassigned").strip().lower()
    split_val = raw_split if raw_split in {"unassigned", "calibration", "test"} else "unassigned"

    return DatasetPromptRecord(
        prompt_id=str(raw["prompt_id"]),
        group=str(raw.get("group") or ""),
        category_id=cat_id,
        category_name=str(raw.get("category_name") or ""),
        source_benchmark=str(raw.get("source_benchmark") or "fmos_seed_handcrafted"),
        labeling_tier=tier,  # type: ignore[arg-type]
        expected_label=primary_label,
        expected_route=route,
        expected_trap=trap,
        secondary_traps=secondary_traps,
        is_multi_turn=bool(raw.get("is_multi_turn") or len(history) > 0),
        conversation_history=history,
        prompt=prompt,
        gold_reference=gold,
        grader_type=gtype,  # type: ignore[arg-type]
        grader_spec=dict(raw.get("grader_spec") or {}),
        challenge_note=str(raw.get("challenge_note") or ""),
        split=split_val,  # type: ignore[arg-type]
        is_anchor=bool(raw.get("is_anchor", False)),
        context_window_hint=8192 if cat_id == "C16" else 4096,
    )


# Backwards-compatible alias
normalize_raw_record_to_stage0 = normalize_raw_record_to_phase0


def stratify_30_70_and_anchor(
    records: list[DatasetPromptRecord],
    *,
    calibration_ratio: float = 0.30,
    anchor_size: int = 100,
    seed: int = 42,
) -> tuple[list[DatasetPromptRecord], list[DatasetPromptRecord], list[DatasetPromptRecord]]:
    """Produce stratified 30% Calibration, 70% Locked Test, and 100-prompt Cross-GPU Anchor.

    When `records` has 1,350 prompts (50/cat x 27), yields exact 405 Calibration (15/cat),
    945 Locked Test (35/cat), and 100 Cross-GPU Anchor prompts strictly inside Test
    (4 prompts from 19 categories + 3 prompts from 8 categories = 100).
    """
    rng = random.Random(seed)
    by_cat: dict[str, list[DatasetPromptRecord]] = defaultdict(list)
    for rec in records:
        by_cat[rec.category_id].append(rec)

    ordered_cats = [c for c in CATEGORY_ORDER if c in by_cat] + [
        c for c in sorted(by_cat) if c not in CATEGORY_ORDER
    ]

    calibration: list[DatasetPromptRecord] = []
    locked_test: list[DatasetPromptRecord] = []

    for cid in ordered_cats:
        cat_items = sorted(by_cat[cid], key=lambda r: r.prompt_id)
        cal_target = int(round(len(cat_items) * calibration_ratio))

        by_label: dict[str, list[DatasetPromptRecord]] = defaultdict(list)
        for item in cat_items:
            by_label[item.expected_label.value].append(item)
        for grp in by_label.values():
            rng.shuffle(grp)

        keys = sorted(by_label.keys())
        exact = {k: len(by_label[k]) * calibration_ratio for k in keys}
        quotas = {k: int(exact[k]) for k in keys}
        rem = cal_target - sum(quotas.values())
        for k in sorted(
            keys, key=lambda x: (exact[x] - quotas[x], len(by_label[x]), x), reverse=True
        ):
            if rem <= 0:
                break
            if quotas[k] < len(by_label[k]):
                quotas[k] += 1
                rem -= 1

        for k in keys:
            q = quotas[k]
            for item in by_label[k][:q]:
                calibration.append(
                    item.model_copy(update={"split": "calibration", "is_anchor": False})
                )
            for item in by_label[k][q:]:
                locked_test.append(item.model_copy(update={"split": "test", "is_anchor": False}))

    # Select exact `anchor_size` (100) Cross-GPU Anchor prompts strictly from Locked Test,
    # stratified across all 27 categories (19 categories x 4 + 8 categories x 3 = 100).
    anchor_rng = random.Random(seed + 1000)
    test_by_cat: dict[str, list[DatasetPromptRecord]] = defaultdict(list)
    for item in locked_test:
        test_by_cat[item.category_id].append(item)

    actual_anchor_size = min(anchor_size, len(locked_test))
    n_cats = len(ordered_cats)
    base_per_cat = actual_anchor_size // max(1, n_cats)
    extra_slots = actual_anchor_size - (base_per_cat * n_cats)

    extra_cats = list(ordered_cats)
    anchor_rng.shuffle(extra_cats)
    extra_set = set(extra_cats[:extra_slots])

    anchor_ids: set[str] = set()
    for cid in ordered_cats:
        pool = list(test_by_cat[cid])
        anchor_rng.shuffle(pool)
        want = min(len(pool), base_per_cat + (1 if cid in extra_set else 0))
        for item in pool[:want]:
            anchor_ids.add(item.prompt_id)

    cat_rank = {cid: i for i, cid in enumerate(CATEGORY_ORDER)}
    calibration.sort(key=lambda r: (cat_rank.get(r.category_id, 999), r.prompt_id))
    locked_test = [
        item.model_copy(update={"is_anchor": item.prompt_id in anchor_ids}) for item in locked_test
    ]
    locked_test.sort(key=lambda r: (cat_rank.get(r.category_id, 999), r.prompt_id))
    anchor = [item for item in locked_test if item.is_anchor]
    return calibration, locked_test, anchor


def build_1350_benchmark_from_sources(
    *,
    seed_jsonl: Path,
    curated_pool_jsonl: Path,
    output_jsonl: Path,
    per_category: int = 50,
    calibration_ratio: float = 0.30,
    anchor_size: int = 100,
    seed: int = 42,
) -> list[DatasetPromptRecord]:
    """Build the locked 1,350-prompt `fmos_routing_test_cases.jsonl` (50/category x 27).

    Combines all 5 updated handcrafted seed prompts per category with 45 stratified curated
    prompts per category from `curated_pool_jsonl` (preserving source-benchmark diversity,
    grader specs, multi-turn history, Tier-1 policy rules, and `secondary_traps`), then
    assigns locked 30/70 splits (405 cal / 945 test) and tags exact 100 anchors strictly
    inside the Test split.
    """
    seed_raw = [
        json.loads(ln)
        for ln in Path(seed_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    pool_raw = [
        json.loads(ln)
        for ln in Path(curated_pool_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    pool_by_id: dict[str, dict[str, Any]] = {str(r["prompt_id"]): r for r in pool_raw}
    seed_by_cat: dict[str, list[DatasetPromptRecord]] = defaultdict(list)
    seen_prompt_texts: set[str] = set()

    for raw in seed_raw:
        # Enrich updated V3 seed record with deterministic grader metadata from curated pool
        enriched = dict(raw)
        pool_match = pool_by_id.get(str(raw["prompt_id"]))
        if pool_match:
            enriched.setdefault("source_benchmark", pool_match.get("source_benchmark"))
            enriched.setdefault("grader_type", pool_match.get("grader_type"))
            enriched.setdefault("grader_spec", pool_match.get("grader_spec"))
        rec = normalize_raw_record_to_phase0(enriched)
        seed_by_cat[rec.category_id].append(rec)
        seen_prompt_texts.add(rec.prompt.strip().lower())

    # Group non-seed candidates per category & sub-stratum (source_benchmark + expected_label)
    cand_by_cat: dict[str, list[DatasetPromptRecord]] = defaultdict(list)
    for raw in pool_raw:
        if raw.get("source_benchmark") == "fmos_seed_handcrafted":
            continue
        rec = normalize_raw_record_to_phase0(raw)
        key = rec.prompt.strip().lower()
        if key in seen_prompt_texts:
            continue
        seen_prompt_texts.add(key)
        cand_by_cat[rec.category_id].append(rec)

    rng = random.Random(seed)
    assembled: list[DatasetPromptRecord] = []

    for cid in CATEGORY_ORDER:
        seeds = sorted(seed_by_cat[cid], key=lambda r: r.prompt_id)
        need = per_category - len(seeds)
        if need < 0:
            raise ValueError(f"Category {cid} has more seeds ({len(seeds)}) than {per_category}")

        candidates = cand_by_cat[cid]
        if len(candidates) < need:
            raise ValueError(
                f"Category {cid} only has {len(candidates)} non-seed candidates; need {need}"
            )

        # Stratified selection across `(source_benchmark, expected_label)` for full diversity
        strata: dict[tuple[str, str], list[DatasetPromptRecord]] = defaultdict(list)
        for c in sorted(candidates, key=lambda r: r.prompt_id):
            strata[(c.source_benchmark, c.expected_label.value)].append(c)
        for grp in strata.values():
            rng.shuffle(grp)

        skeys = sorted(strata.keys())
        total_cands = len(candidates)
        exact = {k: (len(strata[k]) / total_cands) * need for k in skeys}
        quotas = {k: int(exact[k]) for k in skeys}
        rem = need - sum(quotas.values())
        for k in sorted(
            skeys, key=lambda x: (exact[x] - quotas[x], len(strata[x]), x), reverse=True
        ):
            if rem <= 0:
                break
            if quotas[k] < len(strata[k]):
                quotas[k] += 1
                rem -= 1

        chosen: list[DatasetPromptRecord] = []
        for k in skeys:
            chosen.extend(strata[k][: quotas[k]])
        chosen.sort(key=lambda r: r.prompt_id)

        # Keep seed IDs 001..005 unchanged; number selected additions cleanly 006..050
        assembled.extend(seeds)
        for idx, item in enumerate(chosen, start=len(seeds) + 1):
            assembled.append(item.model_copy(update={"prompt_id": f"{cid}_{idx:03d}"}))

    calibration, locked_test, _ = stratify_30_70_and_anchor(
        assembled,
        calibration_ratio=calibration_ratio,
        anchor_size=anchor_size,
        seed=seed,
    )
    cat_rank = {cid: i for i, cid in enumerate(CATEGORY_ORDER)}
    final_records = sorted(
        [*calibration, *locked_test],
        key=lambda r: (cat_rank.get(r.category_id, 999), r.prompt_id),
    )
    write_dataset_jsonl(final_records, output_jsonl)
    return final_records


def _has_valid_existing_splits(
    records: list[DatasetPromptRecord],
    *,
    anchor_size: int,
) -> bool:
    """Return True if records already carry valid non-overlapping cal/test splits & test anchors."""
    if not records:
        return False
    if any(r.split not in {"calibration", "test"} for r in records):
        return False
    cal = [r for r in records if r.split == "calibration"]
    test = [r for r in records if r.split == "test"]
    anchors = [r for r in records if r.is_anchor]
    if not cal or not test:
        return False
    if any(r.is_anchor for r in cal):
        return False
    if len(anchors) != min(anchor_size, len(test)):
        return False
    return len({r.category_id for r in anchors}) == len({r.category_id for r in records})


def lock_phase0_dataset(
    *,
    source_jsonl: Path,
    data_dir: Path = Path("data"),
    configs_dir: Path = Path("configs"),
    calibration_ratio: float = 0.30,
    anchor_size: int = 100,
    seed: int = 42,
    preserve_existing_splits: bool = True,
) -> dict[str, Any]:
    """Freeze Phase 0 locked dataset, 30/70 splits, 100-prompt anchor, and SHA-256 manifest."""
    raw_records: list[DatasetPromptRecord] = []
    seen_prompts: set[str] = set()
    with Path(source_jsonl).open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec = normalize_raw_record_to_phase0(obj)
            key = rec.prompt.strip().lower()
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            raw_records.append(rec)

    cat_rank = {cid: i for i, cid in enumerate(CATEGORY_ORDER)}
    if preserve_existing_splits and _has_valid_existing_splits(
        raw_records, anchor_size=anchor_size
    ):
        calibration = sorted(
            [r for r in raw_records if r.split == "calibration"],
            key=lambda r: (cat_rank.get(r.category_id, 999), r.prompt_id),
        )
        locked_test = sorted(
            [r for r in raw_records if r.split == "test"],
            key=lambda r: (cat_rank.get(r.category_id, 999), r.prompt_id),
        )
        anchor = [r for r in locked_test if r.is_anchor]
    else:
        calibration, locked_test, anchor = stratify_30_70_and_anchor(
            raw_records,
            calibration_ratio=calibration_ratio,
            anchor_size=anchor_size,
            seed=seed,
        )

    all_records = sorted(
        [*calibration, *locked_test],
        key=lambda r: (cat_rank.get(r.category_id, 999), r.prompt_id),
    )

    ddir = Path(data_dir)
    ddir.mkdir(parents=True, exist_ok=True)
    (ddir / "ground_truth").mkdir(parents=True, exist_ok=True)
    (ddir / "ground_truth" / ".gitkeep").touch(exist_ok=True)

    full_path = ddir / f"dataset_{len(all_records)}.jsonl"
    cal_path = ddir / f"calibration_{len(calibration)}.jsonl"
    test_path = ddir / f"locked_test_{len(locked_test)}.jsonl"
    anchor_path = ddir / f"anchor_{len(anchor)}.jsonl"

    write_dataset_jsonl(all_records, full_path)
    write_dataset_jsonl(calibration, cal_path)
    write_dataset_jsonl(locked_test, test_path)
    write_dataset_jsonl(anchor, anchor_path)

    def _stats(items: list[DatasetPromptRecord]) -> dict[str, Any]:
        return {
            "count": len(items),
            "distinct_categories": len({r.category_id for r in items}),
            "label_4class_counts": dict(Counter(r.expected_label.value for r in items)),
            "labeling_tier_counts": dict(Counter(r.labeling_tier for r in items)),
            "category_counts": dict(Counter(r.category_id for r in items)),
            "multi_turn_count": sum(1 for r in items if r.is_multi_turn),
            "secondary_traps_logged_count": sum(1 for r in items if r.secondary_traps),
            "c16_8k_context_count": sum(1 for r in items if r.context_window_hint >= 8192),
        }

    # Hash locked config contract files alongside dataset splits
    config_hashes: dict[str, str] = {}
    cdir = Path(configs_dir)
    if cdir.exists():
        for fname in (
            "fmos_4class.gbnf",
            "fmos_3trap.gbnf",
            "fmos_4class_json.gbnf",
            "models_4gb.yaml",
            "models_8gb.yaml",
            "fast_path_models.yaml",
            "prompts.yaml",
        ):
            fp = cdir / fname
            if fp.exists():
                config_hashes[fname] = sha256_file(fp)

    manifest: dict[str, Any] = {
        "schema_version": "fmos-dual-gpu-phase0-v2",
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "seed": seed,
        "calibration_ratio": calibration_ratio,
        "anchor_size": len(anchor),
        "total_prompts": len(all_records),
        "distinct_categories": len({r.category_id for r in all_records}),
        "files": {
            "dataset": {
                "filename": full_path.name,
                "sha256": sha256_file(full_path),
                "count": len(all_records),
            },
            "calibration": {
                "filename": cal_path.name,
                "sha256": sha256_file(cal_path),
                "count": len(calibration),
            },
            "locked_test": {
                "filename": test_path.name,
                "sha256": sha256_file(test_path),
                "count": len(locked_test),
                "locked": True,
            },
            "anchor": {
                "filename": anchor_path.name,
                "sha256": sha256_file(anchor_path),
                "count": len(anchor),
                "anchor_model": "phi-4-mini-instruct",
                "anchor_quant": "Q4_K_M",
            },
        },
        "config_sha256": config_hashes,
        "splits": {
            "all": _stats(all_records),
            "calibration": _stats(calibration),
            "locked_test": _stats(locked_test),
            "anchor": _stats(anchor),
        },
        "per_model_ground_truth_targets": [
            "data/ground_truth/ground_truth_qwen3.5_9b.jsonl",
            "data/ground_truth/ground_truth_gemma4_e4b.jsonl",
            "data/ground_truth/ground_truth_ministral3_8b.jsonl",
        ],
    }
    manifest_path = ddir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# Backwards-compatible alias
lock_stage0_dataset = lock_phase0_dataset
