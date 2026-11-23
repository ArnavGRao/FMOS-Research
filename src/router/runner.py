"""Architecture 2 local quantized 4-class router runner (Partner A 4 GB & Partner B 8 GB).

Enforces:
- Shared system prompts & balanced few-shot exemplars from `configs/prompts.yaml`
- Grammar-constrained decoding via `configs/fmos_4class.gbnf` (llama.cpp) or JSON schema (Ollama)
- Pre-flight VRAM check + 100% GPU offload guard (`-ngl 99`)
- Context window parity (`-c 4096` standard, `-c 8192` with `q8_0` KV cache for Category C16)
- Conflict-free machine-tagged output logs with mode suffixes:
  `results/raw/<machine_tag>/<model>_<quant>_<mode>_<template>.jsonl`
  (e.g., `zeroshot_thinkoff`, `fewshot_thinklow`, `qlora`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import aiofiles

from src.harness.config import LocalHarnessSettings
from src.harness.manifests import load_prompts_config, load_router_manifest
from src.harness.reasoning import parse_4class_label
from src.harness.runners import LocalInferenceRunner
from src.harness.schemas import (
    ArchitectureType,
    ChatMessage,
    DatasetPromptRecord,
    Label4Class,
    MachineTag,
    ReasoningEffort,
    RoutingLogRecord,
)
from src.harness.vram import HardwareMonitor, preflight_vram_check

OLLAMA_4CLASS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {
            "type": "string",
            "enum": ["FAST", "SLOW_DATA_TRAP", "SLOW_MODEL_TRAP", "SLOW_SECURITY_TRAP"],
        }
    },
    "required": ["label"],
}


def format_mode_suffix(
    adaptation_mode: Literal["zero_shot", "few_shot", "qlora"],
    reasoning_effort: ReasoningEffort,
) -> str:
    """Format canonical V3 filename mode suffix (e.g. `zeroshot_thinkoff`, `fewshot_thinklow`)."""
    if adaptation_mode == "qlora":
        return "qlora"
    prefix = "zeroshot" if adaptation_mode == "zero_shot" else "fewshot"
    think_tag = "thinklow" if reasoning_effort == ReasoningEffort.LOW else "thinkoff"
    return f"{prefix}_{think_tag}"


def build_router_messages(
    record: DatasetPromptRecord,
    *,
    prompts_config: dict[str, Any],
    template_id: str = "v1_concise",
    adaptation_mode: Literal["zero_shot", "few_shot"] = "zero_shot",
) -> list[ChatMessage]:
    """Assemble system rules, optional balanced few-shot pairs, and full conversation turns."""
    templates = prompts_config["router_4class_templates"]
    if template_id not in templates:
        raise KeyError(f"Unknown prompt template_id={template_id!r}; available={list(templates)}")

    system_text = str(templates[template_id]["system"]).strip()
    messages: list[ChatMessage] = [ChatMessage(role="system", content=system_text)]

    if adaptation_mode == "few_shot":
        for ex in prompts_config.get("few_shot_examples") or []:
            messages.append(ChatMessage(role="user", content=str(ex["prompt"])))
            messages.append(ChatMessage(role="assistant", content=str(ex["label"])))

    # Preserve multi-turn history cleanly so local routers catch E27 context drift!
    if record.conversation_history:
        transcript_lines = [
            f"[{turn.role.upper()}]: {turn.content}" for turn in record.conversation_history
        ]
        transcript_lines.append(f"[USER]: {record.prompt}")
        user_payload = (
            "Classify this multi-turn conversation based on the full context:\n\n"
            + "\n".join(transcript_lines)
        )
    else:
        user_payload = record.prompt

    messages.append(ChatMessage(role="user", content=user_payload))
    return messages


def _load_completed_keys(output_path: Path) -> set[str]:
    if not output_path.exists():
        return set()
    keys: set[str] = set()
    with output_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            rec = RoutingLogRecord.model_validate_json(line)
            keys.add(
                f"{rec.prompt_id}:{rec.prompt_template_id}:{rec.adaptation_mode}:"
                f"{rec.reasoning_effort.value}"
            )
    return keys


async def run_local_router_sweep(
    *,
    records: list[DatasetPromptRecord],
    runner: LocalInferenceRunner,
    settings: LocalHarnessSettings,
    model_id: str,
    quant_level: str,
    manifest_path: Path = Path("configs/models_4gb.yaml"),
    prompts_path: Path = Path("configs/prompts.yaml"),
    grammar_path: Path = Path("configs/fmos_4class.gbnf"),
    template_id: str = "v1_concise",
    adaptation_mode: Literal["zero_shot", "few_shot"] = "zero_shot",
    reasoning_effort: ReasoningEffort = ReasoningEffort.OFF,
    output_path: Path | None = None,
    monitor: HardwareMonitor | None = None,
    split_tag: Literal["calibration", "test", "anchor"] = "test",
) -> Path:
    """Execute a checkpointed 4-class local quantized router sweep with pre-flight VRAM checks."""
    manifest = load_router_manifest(manifest_path)
    model_spec = next((m for m in manifest.models if m.model_id == model_id), None)
    if model_spec is None or quant_level not in model_spec.quantizations:
        raise ValueError(f"{model_id} ({quant_level}) is not listed in {manifest_path}")
    if reasoning_effort == ReasoningEffort.LOW and not model_spec.supports_reasoning_low:
        raise ValueError(
            f"{model_id} is not in the designated reasoning=low router subset; "
            "run with reasoning_effort=ReasoningEffort.OFF."
        )

    qspec = model_spec.quantizations[quant_level]
    preflight_vram_check(
        model_id=model_id,
        quant_level=quant_level,
        est_total_vram_mb=qspec.est_total_vram_mb,
        usable_vram_budget_mb=manifest.usable_vram_mb,
        monitor=monitor,
    )

    prompts_cfg = load_prompts_config(prompts_path)
    machine_tag = MachineTag(settings.fmos_machine_tag)
    mode_suffix = format_mode_suffix(adaptation_mode, reasoning_effort)
    out_path = output_path or (
        settings.fmos_results_dir
        / machine_tag.value
        / f"{model_id}_{quant_level}_{mode_suffix}_{template_id}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_keys = _load_completed_keys(out_path)

    model_tag_for_backend = model_spec.ollama_tag or model_spec.model_id
    arch_type = ArchitectureType.ANCHOR if split_tag == "anchor" else ArchitectureType.LOCAL_ROUTER
    chat_kwargs = (
        {"enable_thinking": True}
        if reasoning_effort == ReasoningEffort.LOW and model_spec.family == "Qwen3.5"
        else None
    )

    async with aiofiles.open(out_path, mode="a", encoding="utf-8") as fh:
        for rec in records:
            dedup_key = f"{rec.prompt_id}:{template_id}:{adaptation_mode}:{reasoning_effort.value}"
            if dedup_key in done_keys:
                continue

            messages = build_router_messages(
                rec,
                prompts_config=prompts_cfg,
                template_id=template_id,
                adaptation_mode=adaptation_mode,
            )
            ctx_win = (
                settings.fmos_ctx_c16 if rec.category_id == "C16" else settings.fmos_ctx_standard
            )
            use_schema = OLLAMA_4CLASS_JSON_SCHEMA if runner.backend_name == "ollama" else None

            res = await runner.generate(
                model_tag=model_tag_for_backend,
                messages=messages,
                context_window=ctx_win,
                temperature=0.0,
                max_tokens=32,
                seed=settings.fmos_seed,
                reasoning_effort=reasoning_effort,
                thinking_budget_tokens=model_spec.thinking_budget_tokens,
                grammar_path=grammar_path if runner.backend_name == "llama_cpp" else None,
                json_schema_format=use_schema,
                chat_template_kwargs=chat_kwargs,
            )

            parse_error: str | None = None
            try:
                predicted = parse_4class_label(res.visible_text)
            except ValueError as exc:
                predicted = Label4Class.SLOW_MODEL_TRAP
                parse_error = str(exc)
                try:
                    parsed_obj = json.loads(res.visible_text)
                    if isinstance(parsed_obj, dict) and "label" in parsed_obj:
                        predicted = Label4Class(str(parsed_obj["label"]).upper())
                        parse_error = None
                except Exception:
                    pass

            log_rec = RoutingLogRecord(
                prompt_id=rec.prompt_id,
                split=split_tag,
                expected_label=rec.expected_label,
                predicted_label=predicted,
                model_name=model_id,
                quantization=quant_level,
                adaptation_mode=adaptation_mode,
                prompt_template_id=template_id,
                machine_tag=machine_tag,
                reasoning_effort=reasoning_effort,
                reasoning_tokens=res.reasoning_tokens,
                completion_tokens=res.completion_tokens,
                latency_ms=res.latency_ms,
                peak_vram_mb=res.peak_vram_mb,
                peak_ram_mb=res.peak_ram_mb,
                gpu_power_wh=res.gpu_power_wh,
                raw_output=res.visible_text[:300],
                category_id=rec.category_id,
                architecture_type=arch_type,
                backend=runner.backend_name,  # type: ignore[arg-type]
                secondary_traps=list(rec.secondary_traps),
                prompt_tokens=res.prompt_tokens,
                tokens_per_sec=res.tokens_per_sec,
                gpu_layers_offloaded=res.gpu_layers_offloaded,
                total_layers=res.total_layers,
                cpu_offload_detected=res.cpu_offload_detected,
                context_window=ctx_win,
                kv_cache_quant=settings.fmos_kv_cache_quant,
                gpu_power_watts=res.gpu_power_watts,
                seed=settings.fmos_seed,
                thought_trace=res.thought_trace[:1000],
                extra={"parse_error": parse_error} if parse_error else {},
            )
            await fh.write(log_rec.model_dump_json() + "\n")
            await fh.flush()
            done_keys.add(dedup_key)

    return out_path
