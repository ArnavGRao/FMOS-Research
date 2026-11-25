"""Batch runner for Partner B's Tier-2 ground truth verification and Cascade replay.

Directly implements Section 2.1 (Pages 3-5), Section 4 (Page 11), Section 6.5 (Pages 18-19):
1. Tier-2 5-trial verification batch (seeds [101-105], T=0.7) on capability-verified prompts.
   Prompts passing >= 4/5 (80%+) are labeled FAST; otherwise assigned category fallback slow trap.
   Produces data/ground_truth/ground_truth_<model_id>.jsonl.
2. 5-sample Cascade replay batch (seeds [201-205], T=0.7) across 1,350 dataset.
   Produces results/raw/rtx4060_8gb/fastpath_<model_id>_5runs.jsonl.
3. Offline Cascade evaluator slicing k in {2, 3, 5} with GBNF / JSON-schema 3-trap follow-up
   on disagreement using the original prompt + conversation history.
   Produces results/raw/rtx4060_8gb/cascade_<model_id>_k<k>.jsonl.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.cascade.graders import grade_local_trial
from src.cascade.replay import build_embedding_similarity_fn, evaluate_offline_cascade_k
from src.harness.config import LocalHarnessSettings
from src.harness.dataset import TIER1_POLICY_CATEGORIES, TIER2_FALLBACK_TRAP, read_dataset_jsonl
from src.harness.manifests import load_prompts_config
from src.harness.reasoning import parse_3trap_label
from src.harness.runners import LocalInferenceRunner
from src.harness.schemas import (
    CASCADE_REPLAY_SEEDS,
    TIER2_VERIFICATION_SEEDS,
    ArchitectureType,
    ChatMessage,
    DatasetPromptRecord,
    FastPathReplayRecord,
    Label4Class,
    MachineTag,
    PerModelGroundTruthRecord,
    ReasoningEffort,
    ReplaySample,
    Route,
    RoutingLogRecord,
    Trap,
    from_label_4class,
    to_label_4class,
)

OLLAMA_3TRAP_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {
            "type": "string",
            "enum": ["SLOW_DATA_TRAP", "SLOW_MODEL_TRAP", "SLOW_SECURITY_TRAP"],
        }
    },
    "required": ["label"],
}


def _load_existing_ground_truth_ids(path: Path) -> dict[str, PerModelGroundTruthRecord]:
    if not path.exists():
        return {}
    recs: dict[str, PerModelGroundTruthRecord] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = PerModelGroundTruthRecord.model_validate_json(line)
                recs[rec.prompt_id] = rec
    return recs


def _load_existing_replay_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = FastPathReplayRecord.model_validate_json(line)
                ids.add(rec.prompt_id)
    return ids


def _format_original_prompt_for_3trap(
    prompt_record: DatasetPromptRecord | None,
    replay: FastPathReplayRecord,
) -> str:
    """Format the original user request (including E27 chat history) for 3-trap classification."""
    if prompt_record is None:
        return (
            "Original user prompt unavailable; inspect fast-path outputs below:\n"
            + "\n---\n".join(s.visible_text[:600] for s in replay.samples[:2])
        )
    if prompt_record.conversation_history:
        turns = [
            f"[{turn.role.upper()}]: {turn.content}"
            for turn in prompt_record.conversation_history
        ]
        turns.append(f"[USER]: {prompt_record.prompt}")
        return (
            "Classify this escalated multi-turn request into one slow-path trap:\n\n"
            + "\n".join(turns)
        )
    return prompt_record.prompt


def _slug_model_id(model_id: str) -> str:
    """Normalize model IDs / Ollama tags into consistent filename slugs (e.g. qwen3.5_9b)."""
    return model_id.strip().replace(":", "_").replace("-", "_").replace("/", "_")


async def run_tier2_verification_batch(
    *,
    records: list[DatasetPromptRecord],
    runner: LocalInferenceRunner,
    settings: LocalHarnessSettings,
    model_id: str = "qwen3.5-9b",
    runner_model_tag: str | None = None,
    model_quant: str = "Q4_K_M",
    output_path: Path | None = None,
    temperature: float = 0.7,
    reasoning_effort: ReasoningEffort = ReasoningEffort.LOW,
    thinking_budget_tokens: int = 128,
    judge_model_tag: str | None = None,
) -> Path:
    """Run Tier-2 5-trial verification batch (seeds [101-105]) and build per-model ground truth."""
    clean_model_id = _slug_model_id(model_id)
    out = output_path or (
        settings.fmos_data_dir / "ground_truth" / f"ground_truth_{clean_model_id}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    existing = _load_existing_ground_truth_ids(out)
    serving_tag = runner_model_tag or model_id
    active_judge_tag = judge_model_tag or serving_tag

    with out.open("a", encoding="utf-8") as fh:
        for rec in records:
            if rec.prompt_id in existing:
                continue

            # Tier-1 policy prompt: label is fixed by FMOS policy, skip 5-trial GPU batch
            if rec.category_id in TIER1_POLICY_CATEGORIES or rec.labeling_tier == "policy_defined":
                gt_rec = PerModelGroundTruthRecord(
                    prompt_id=rec.prompt_id,
                    category_id=rec.category_id,
                    fast_path_model=model_id,
                    fast_path_quant=model_quant,
                    reasoning_effort=reasoning_effort,
                    labeling_tier="policy_defined",
                    expected_label=rec.expected_label,
                    expected_route=rec.expected_route,
                    expected_trap=rec.expected_trap,
                    secondary_traps=list(rec.secondary_traps),
                    pass_count=None,
                    num_trials=None,
                    pass_rate=None,
                    split=rec.split if rec.split in ("calibration", "test") else "test",
                )
                fh.write(gt_rec.model_dump_json() + "\n")
                fh.flush()
                existing[rec.prompt_id] = gt_rec
                continue

            # Tier-2 capability verification: execute 5 independent trials with seeds [101..105]
            passes = 0
            trials = len(TIER2_VERIFICATION_SEEDS)
            ctx_win = (
                settings.fmos_ctx_c16 if rec.category_id == "C16" else settings.fmos_ctx_standard
            )
            chat_kwargs = (
                {"enable_thinking": True} if reasoning_effort == ReasoningEffort.LOW else None
            )

            messages: list[ChatMessage] = []
            if rec.conversation_history:
                messages.extend(rec.conversation_history)
            messages.append(ChatMessage(role="user", content=rec.prompt))

            for seed in TIER2_VERIFICATION_SEEDS:
                res = await runner.generate(
                    model_tag=serving_tag,
                    messages=messages,
                    context_window=ctx_win,
                    temperature=temperature,
                    max_tokens=512,
                    seed=seed,
                    reasoning_effort=reasoning_effort,
                    thinking_budget_tokens=thinking_budget_tokens,
                    chat_template_kwargs=chat_kwargs,
                )
                grade = await grade_local_trial(
                    rec,
                    res.visible_text,
                    local_judge_runner=runner,
                    judge_model_tag=active_judge_tag,
                )
                if grade.passed:
                    passes += 1

            pass_rate = round(passes / float(trials), 4)
            # Section 4 Page 11: 4/5 pass (80%+) -> FAST; else fallback trap
            if passes >= 4:
                final_label = Label4Class.FAST
                final_route = Route.FAST
                final_trap = Trap.NONE
            else:
                fallback = TIER2_FALLBACK_TRAP.get(rec.category_id, Label4Class.SLOW_MODEL_TRAP)
                final_route, final_trap = from_label_4class(fallback)
                final_label = fallback

            gt_rec = PerModelGroundTruthRecord(
                prompt_id=rec.prompt_id,
                category_id=rec.category_id,
                fast_path_model=model_id,
                fast_path_quant=model_quant,
                reasoning_effort=reasoning_effort,
                labeling_tier="capability_verified",
                expected_label=final_label,
                expected_route=final_route,
                expected_trap=final_trap,
                secondary_traps=list(rec.secondary_traps),
                pass_count=passes,
                num_trials=trials,
                pass_rate=pass_rate,
                split=rec.split if rec.split in ("calibration", "test") else "test",
            )
            fh.write(gt_rec.model_dump_json() + "\n")
            fh.flush()
            existing[rec.prompt_id] = gt_rec

    return out


async def run_cascade_5sample_replay_batch(
    *,
    records: list[DatasetPromptRecord],
    runner: LocalInferenceRunner,
    settings: LocalHarnessSettings,
    model_id: str = "qwen3.5-9b",
    runner_model_tag: str | None = None,
    model_quant: str = "Q4_K_M",
    output_path: Path | None = None,
    temperature: float = 0.7,
    reasoning_effort: ReasoningEffort = ReasoningEffort.LOW,
    thinking_budget_tokens: int = 128,
) -> Path:
    """Run 5-sample Cascade replay batch (seeds [201-205]) across benchmark prompts."""
    machine_tag = MachineTag(settings.fmos_machine_tag)
    clean_model_id = _slug_model_id(model_id)
    out = output_path or (
        settings.fmos_results_dir / machine_tag.value / f"fastpath_{clean_model_id}_5runs.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    existing_ids = _load_existing_replay_ids(out)
    serving_tag = runner_model_tag or model_id

    with out.open("a", encoding="utf-8") as fh:
        for rec in records:
            if rec.prompt_id in existing_ids:
                continue

            ctx_win = (
                settings.fmos_ctx_c16 if rec.category_id == "C16" else settings.fmos_ctx_standard
            )
            chat_kwargs = (
                {"enable_thinking": True} if reasoning_effort == ReasoningEffort.LOW else None
            )

            messages: list[ChatMessage] = []
            if rec.conversation_history:
                messages.extend(rec.conversation_history)
            messages.append(ChatMessage(role="user", content=rec.prompt))

            samples: list[ReplaySample] = []
            cpu_offload_any = False
            for run_idx, seed in enumerate(CASCADE_REPLAY_SEEDS, start=1):
                res = await runner.generate(
                    model_tag=serving_tag,
                    messages=messages,
                    context_window=ctx_win,
                    temperature=temperature,
                    max_tokens=512,
                    seed=seed,
                    reasoning_effort=reasoning_effort,
                    thinking_budget_tokens=thinking_budget_tokens,
                    chat_template_kwargs=chat_kwargs,
                )
                cpu_offload_any = cpu_offload_any or res.cpu_offload_detected
                samples.append(
                    ReplaySample(
                        run_index=run_idx,
                        seed=seed,
                        raw_output=res.visible_text[:1000],
                        visible_text=res.visible_text,
                        thought_trace=res.thought_trace[:1000],
                        prompt_tokens=res.prompt_tokens,
                        reasoning_tokens=res.reasoning_tokens,
                        completion_tokens=res.completion_tokens,
                        latency_ms=res.latency_ms,
                        tokens_per_sec=res.tokens_per_sec,
                        peak_vram_mb=res.peak_vram_mb,
                        peak_ram_mb=res.peak_ram_mb,
                        gpu_power_watts=res.gpu_power_watts,
                        gpu_power_wh=res.gpu_power_wh,
                    )
                )

            replay_rec = FastPathReplayRecord(
                prompt_id=rec.prompt_id,
                category_id=rec.category_id,
                split=rec.split if rec.split in ("calibration", "test") else "test",
                fast_path_model=model_id,
                quantization=model_quant,
                machine_tag=machine_tag,
                batch_type="cascade_replay",
                reasoning_effort=reasoning_effort,
                thinking_budget_tokens=thinking_budget_tokens,
                temperature=temperature,
                context_window=ctx_win,
                kv_cache_quant=settings.fmos_kv_cache_quant,
                text_only_no_mmproj=settings.fmos_text_only_no_mmproj,
                cpu_offload_detected=cpu_offload_any,
                samples=samples,
            )
            fh.write(replay_rec.model_dump_json() + "\n")
            fh.flush()
            existing_ids.add(rec.prompt_id)
            if len(existing_ids) % 10 == 0 or len(existing_ids) == len(records):
                print(f"[{len(existing_ids)}/{len(records)}] {rec.prompt_id} ({rec.category_id}) done", flush=True)

    return out


async def run_offline_cascade_eval(
    *,
    replay_path: Path,
    ground_truth_path: Path,
    runner: LocalInferenceRunner,
    settings: LocalHarnessSettings,
    model_id: str = "qwen3.5-9b",
    runner_model_tag: str | None = None,
    model_quant: str = "Q4_K_M",
    k_values: tuple[int, ...] = (2, 3, 5),
    split_filter: str = "test",
    dataset_path: Path = Path("data/dataset_1350.jsonl"),
    prompts_path: Path = Path("configs/prompts.yaml"),
    grammar_path: Path = Path("configs/fmos_3trap.gbnf"),
    similarity_threshold: float = 0.85,
    pairwise_similarity_fn: Callable[[list[str]], float] | None = None,
) -> dict[int, Path]:
    """Offline Cascade evaluation for k in {2, 3, 5} with 3-trap follow-up on disagreement."""
    machine_tag = MachineTag(settings.fmos_machine_tag)
    prompts_cfg = load_prompts_config(prompts_path)
    trap_section = prompts_cfg.get("cascade_3trap_classifier") or {}
    trap_system = str(trap_section.get("system", "")).strip()
    if not trap_system:
        raise KeyError(
            f"Missing `cascade_3trap_classifier.system` rubric in {prompts_path}; "
            "cannot classify escalated Cascade prompts."
        )

    prompt_map: dict[str, DatasetPromptRecord] = {}
    if dataset_path.exists():
        prompt_map = {r.prompt_id: r for r in read_dataset_jsonl(dataset_path)}

    gt_map: dict[str, PerModelGroundTruthRecord] = {}
    with ground_truth_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                gt_rec = PerModelGroundTruthRecord.model_validate_json(line)
                gt_map[gt_rec.prompt_id] = gt_rec

    replays: list[FastPathReplayRecord] = []
    with replay_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = FastPathReplayRecord.model_validate_json(line)
                if r.split == split_filter:
                    replays.append(r)

    sim_fn = pairwise_similarity_fn or build_embedding_similarity_fn()
    use_ollama_schema = OLLAMA_3TRAP_JSON_SCHEMA if runner.backend_name == "ollama" else None
    use_grammar = grammar_path if runner.backend_name == "llama_cpp" else None

    out_paths: dict[int, Path] = {}
    clean_model_id = _slug_model_id(model_id)
    for k in k_values:
        out_file = (
            settings.fmos_results_dir
            / machine_tag.value
            / f"cascade_{clean_model_id}_{model_quant}_k{k}.jsonl"
        )
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_paths[k] = out_file

        with out_file.open("w", encoding="utf-8") as fh:
            for replay in replays:
                gt = gt_map.get(replay.prompt_id)
                expected_label = gt.expected_label if gt else None

                # Offline self-consistency agreement check (exact on structured, cosine on open)
                pred_label, outcome, wasted_tokens = evaluate_offline_cascade_k(
                    replay,
                    k=k,
                    similarity_threshold=similarity_threshold,
                    pairwise_similarity_fn=sim_fn,
                )

                # If answers disagreed, execute 1 follow-up 3-trap classification call on the
                # ORIGINAL user prompt (including E27 multi-turn history)
                trap_call_latency = 0.0
                trap_call_prompt_tokens = 0
                trap_call_reas_tokens = 0
                trap_call_comp_tokens = 0
                trap_call_vram = 0.0
                trap_call_ram = 0.0
                trap_call_power_wh = 0.0
                cpu_offload_flag = replay.cpu_offload_detected

                if not outcome.agreed:
                    orig_rec = prompt_map.get(replay.prompt_id)
                    user_payload = _format_original_prompt_for_3trap(orig_rec, replay)
                    followup_messages = [
                        ChatMessage(role="system", content=trap_system),
                        ChatMessage(role="user", content=user_payload),
                    ]
                    res = await runner.generate(
                        model_tag=runner_model_tag or model_id,
                        messages=followup_messages,
                        context_window=replay.context_window,
                        temperature=0.0,
                        max_tokens=24,
                        seed=settings.fmos_seed,
                        reasoning_effort=ReasoningEffort.OFF,
                        grammar_path=use_grammar,
                        json_schema_format=use_ollama_schema,
                    )
                    trap_call_latency = res.latency_ms
                    trap_call_prompt_tokens = res.prompt_tokens
                    trap_call_reas_tokens = res.reasoning_tokens
                    trap_call_comp_tokens = res.completion_tokens
                    trap_call_vram = res.peak_vram_mb
                    trap_call_ram = res.peak_ram_mb
                    trap_call_power_wh = res.gpu_power_wh or 0.0
                    cpu_offload_flag = cpu_offload_flag or res.cpu_offload_detected
                    try:
                        resolved_trap = parse_3trap_label(res.visible_text)
                    except Exception:
                        resolved_trap = Trap.MODEL_TRAP
                    pred_label = to_label_4class(Route.SLOW, resolved_trap)

                # Aggregate latencies, tokens (including prompt_tokens!), VRAM, and energy
                selected_samples = replay.samples[:k]
                total_latency = sum(s.latency_ms for s in selected_samples) + trap_call_latency
                total_prompt_toks = (
                    sum(s.prompt_tokens for s in selected_samples) + trap_call_prompt_tokens
                )
                total_comp_toks = (
                    sum(s.completion_tokens for s in selected_samples) + trap_call_comp_tokens
                )
                total_reas_toks = (
                    sum(s.reasoning_tokens for s in selected_samples) + trap_call_reas_tokens
                )
                peak_vram = max(
                    [*(s.peak_vram_mb for s in selected_samples), trap_call_vram], default=0.0
                )
                peak_ram = max(
                    [*(s.peak_ram_mb for s in selected_samples), trap_call_ram], default=0.0
                )
                sample_wh = [s.gpu_power_wh for s in selected_samples if s.gpu_power_wh is not None]
                total_power_wh = (
                    round(sum(sample_wh) + trap_call_power_wh, 8) if sample_wh else None
                )
                tot_gen_toks = total_reas_toks + total_comp_toks
                tps = (
                    round(tot_gen_toks / max(1e-4, total_latency / 1000.0), 2)
                    if tot_gen_toks > 0
                    else 0.0
                )

                log_rec = RoutingLogRecord(
                    prompt_id=replay.prompt_id,
                    split=replay.split,
                    expected_label=expected_label,
                    predicted_label=pred_label,
                    model_name=model_id,
                    quantization=model_quant,
                    adaptation_mode="cascade",
                    prompt_template_id=f"cascade_k{k}",
                    machine_tag=machine_tag,
                    reasoning_effort=replay.reasoning_effort,
                    prompt_tokens=total_prompt_toks,
                    reasoning_tokens=total_reas_toks,
                    completion_tokens=total_comp_toks,
                    latency_ms=round(total_latency, 2),
                    tokens_per_sec=tps,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_wh=total_power_wh,
                    run_index=k,
                    raw_output=(
                        f"agreed={outcome.agreed}; score={outcome.agreement_score}; "
                        f"method={outcome.method}"
                    ),
                    category_id=replay.category_id,
                    architecture_type=ArchitectureType.CASCADE,
                    backend=runner.backend_name,  # type: ignore[arg-type]
                    fast_path_backbone=model_id,
                    cpu_offload_detected=cpu_offload_flag,
                    fast_worker_calls=k + (1 if not outcome.agreed else 0),
                    wasted_fast_tokens=wasted_tokens,
                    context_window=replay.context_window,
                    kv_cache_quant=replay.kv_cache_quant,
                    seed=settings.fmos_seed,
                )
                fh.write(log_rec.model_dump_json() + "\n")
                fh.flush()

    return out_paths
