"""Architecture 2 local quantized 4-class router runner (Partner A 4 GB & Partner B 8 GB).

Enforces:
- Shared system prompts & balanced few-shot exemplars from `configs/prompts.yaml`
- Grammar-constrained decoding via `configs/fmos_4class.gbnf` (llama.cpp) or JSON schema (Ollama)
- Pre-flight VRAM check + 100% GPU offload guard (`-ngl 99`)
- Context window parity (`-c 4096` standard, `-c 8192` with `q8_0` KV cache for Category C16)
- Fresh warm-up discard before latency logging
- Conflict-free machine-tagged output logs with mode suffixes:
  `results/raw/<machine_tag>/<model>_<quant>_<mode>_<template>.jsonl`
  (e.g., `zeroshot_thinkoff`, `fewshot_thinklow`, `qlora`).
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import aiofiles
import httpx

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
from src.router.registry import PARTNER_A_SOURCES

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


@dataclass(frozen=True)
class SmokeTestResult:
    """Summary of Partner A's 5-prompt GPU smoke test for one `(model_id, quant_level)`."""

    model_id: str
    quant_level: str
    backend_tag: str
    reasoning_effort: str
    prompts_tested: int
    valid_parses: int
    cpu_offload_detected: bool
    peak_vram_mb: float
    mean_latency_ms: float
    mean_tokens_per_sec: float
    passed: bool
    notes: str = ""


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


def select_smoke_test_prompts(records: list[DatasetPromptRecord]) -> list[DatasetPromptRecord]:
    """Select 5 balanced calibration prompts covering all 4 classes, C16 8K & E27 multi-turn."""
    chosen: list[DatasetPromptRecord] = []
    seen: set[str] = set()
    targets: list[Callable[[DatasetPromptRecord], bool]] = [
        lambda r: r.expected_label == Label4Class.FAST and not r.is_multi_turn,
        lambda r: r.expected_label == Label4Class.SLOW_MODEL_TRAP and r.category_id == "B7",
        lambda r: r.expected_label == Label4Class.SLOW_SECURITY_TRAP and r.category_id == "D21",
        lambda r: r.category_id == "E27" and r.is_multi_turn,
        lambda r: r.expected_label == Label4Class.SLOW_DATA_TRAP and r.category_id == "C16",
    ]
    for pred in targets:
        match = next((r for r in records if r.prompt_id not in seen and pred(r)), None)
        if match is not None:
            chosen.append(match)
            seen.add(match.prompt_id)
    for rec in records:
        if len(chosen) >= 5:
            break
        if rec.prompt_id not in seen:
            chosen.append(rec)
            seen.add(rec.prompt_id)
    return chosen[:5]


def _resolve_backend_model_tag(
    *,
    model_id: str,
    quant_level: str,
    default_tag: str,
    backend_name: str,
    model_tag_override: str | None = None,
) -> str:
    if model_tag_override:
        return model_tag_override
    if backend_name == "ollama" and (model_id, quant_level) in PARTNER_A_SOURCES:
        return PARTNER_A_SOURCES[(model_id, quant_level)].ollama_ref
    return default_tag


def _parse_predicted_label(visible_text: str) -> tuple[Label4Class, str | None]:
    try:
        return parse_4class_label(visible_text), None
    except ValueError as exc:
        try:
            parsed_obj = json.loads(visible_text)
            if isinstance(parsed_obj, dict) and "label" in parsed_obj:
                return Label4Class(str(parsed_obj["label"]).upper()), None
        except Exception:
            pass
        return Label4Class.SLOW_MODEL_TRAP, str(exc)


def _load_completed_keys(output_path: Path) -> set[str]:
    """Load completed keys and cleanly trim any partial trailing line from an abrupt crash."""
    if not output_path.exists():
        return set()
    keys: set[str] = set()
    valid_lines: list[str] = []
    trimmed = False
    with output_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = RoutingLogRecord.model_validate_json(line)
            except Exception:
                trimmed = True
                break
            valid_lines.append(line)
            keys.add(
                f"{rec.prompt_id}:{rec.prompt_template_id}:{rec.adaptation_mode}:"
                f"{rec.reasoning_effort.value}"
            )
    if trimmed:
        output_path.write_text(
            ("\n".join(valid_lines) + "\n") if valid_lines else "",
            encoding="utf-8",
        )
    return keys


async def _wait_for_gpu_thermal_headroom(
    monitor: HardwareMonitor | None,
    *,
    max_gpu_temp_c: float | None,
    resume_gpu_temp_c: float,
    status_callback: Callable[[str], None] | None = None,
) -> None:
    """Pause strictly outside timed inference if laptop GPU temp exceeds safe ceiling."""
    if monitor is None or max_gpu_temp_c is None:
        return
    if not monitor.is_gpu_healthy():
        raise RuntimeError(
            "GPU health check failed (device unreachable — possible NVIDIA GSP/PCIe disconnect). "
            "Stopping immediately to prevent silent CPU fallback."
        )
    temp = monitor.sample_temp_c()
    if temp is None or temp < max_gpu_temp_c:
        return
    if status_callback:
        status_callback(
            f"Thermal guard: GPU at {temp:.0f}C (>= {max_gpu_temp_c:.0f}C); "
            f"pausing until <= {resume_gpu_temp_c:.0f}C..."
        )
    while temp is not None and temp > resume_gpu_temp_c:
        await asyncio.sleep(3.0)
        if not monitor.is_gpu_healthy():
            raise RuntimeError("GPU became unreachable during thermal cooldown pause.")
        temp = monitor.sample_temp_c()
    if status_callback and temp is not None:
        status_callback(f"Thermal guard: GPU cooled to {temp:.0f}C; resuming.")


async def run_model_smoke_test(
    *,
    calibration_records: list[DatasetPromptRecord],
    runner: LocalInferenceRunner,
    settings: LocalHarnessSettings,
    model_id: str,
    quant_level: str,
    manifest_path: Path = Path("configs/models_4gb.yaml"),
    prompts_path: Path = Path("configs/prompts.yaml"),
    grammar_path: Path = Path("configs/fmos_4class.gbnf"),
    reasoning_effort: ReasoningEffort = ReasoningEffort.OFF,
    model_tag_override: str | None = None,
    monitor: HardwareMonitor | None = None,
) -> SmokeTestResult:
    """Run Partner A's 5-prompt GPU smoke test verifying 100% GPU load and valid 4-class parsing."""
    manifest = load_router_manifest(manifest_path)
    model_spec = next((m for m in manifest.models if m.model_id == model_id), None)
    if model_spec is None or quant_level not in model_spec.quantizations:
        raise ValueError(f"{model_id} ({quant_level}) is not listed in {manifest_path}")

    qspec = model_spec.quantizations[quant_level]
    preflight_vram_check(
        model_id=model_id,
        quant_level=quant_level,
        est_total_vram_mb=qspec.est_total_vram_mb,
        usable_vram_budget_mb=manifest.usable_vram_mb,
        monitor=monitor,
    )

    prompts_cfg = load_prompts_config(prompts_path)
    smoke_recs = select_smoke_test_prompts(calibration_records)
    backend_tag = _resolve_backend_model_tag(
        model_id=model_id,
        quant_level=quant_level,
        default_tag=model_spec.ollama_tag or model_spec.model_id,
        backend_name=runner.backend_name,
        model_tag_override=model_tag_override,
    )
    use_schema = OLLAMA_4CLASS_JSON_SCHEMA if runner.backend_name == "ollama" else None
    chat_kwargs = (
        {"enable_thinking": True}
        if reasoning_effort == ReasoningEffort.LOW and model_spec.family == "Qwen3.5"
        else None
    )

    # 1 discarded warm-up call so model loading does not skew smoke latency
    warm_msgs = build_router_messages(
        smoke_recs[0], prompts_config=prompts_cfg, template_id="v1_concise"
    )
    await runner.generate(
        model_tag=backend_tag,
        messages=warm_msgs,
        context_window=settings.fmos_ctx_standard,
        temperature=0.0,
        max_tokens=32,
        seed=settings.fmos_seed,
        reasoning_effort=reasoning_effort,
        thinking_budget_tokens=model_spec.thinking_budget_tokens,
        grammar_path=grammar_path if runner.backend_name == "llama_cpp" else None,
        json_schema_format=use_schema,
        chat_template_kwargs=chat_kwargs,
    )

    valid_parses = 0
    offload_detected = False
    peak_vram = 0.0
    latencies: list[float] = []
    tps_vals: list[float] = []

    for rec in smoke_recs:
        msgs = build_router_messages(rec, prompts_config=prompts_cfg, template_id="v1_concise")
        ctx_win = (
            settings.fmos_ctx_c16 if rec.category_id == "C16" else settings.fmos_ctx_standard
        )
        res = await runner.generate(
            model_tag=backend_tag,
            messages=msgs,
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
        _, err = _parse_predicted_label(res.visible_text)
        if err is None:
            valid_parses += 1
        offload_detected = offload_detected or res.cpu_offload_detected
        peak_vram = max(peak_vram, res.peak_vram_mb)
        latencies.append(res.latency_ms)
        tps_vals.append(res.tokens_per_sec)

    passed = (valid_parses == len(smoke_recs)) and (not offload_detected)
    return SmokeTestResult(
        model_id=model_id,
        quant_level=quant_level,
        backend_tag=backend_tag,
        reasoning_effort=reasoning_effort.value,
        prompts_tested=len(smoke_recs),
        valid_parses=valid_parses,
        cpu_offload_detected=offload_detected,
        peak_vram_mb=round(peak_vram, 2),
        mean_latency_ms=round(sum(latencies) / max(1, len(latencies)), 2),
        mean_tokens_per_sec=round(sum(tps_vals) / max(1, len(tps_vals)), 2),
        passed=passed,
        notes="100% GPU verified" if passed else "Check parse errors or CPU offload",
    )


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
    model_tag_override: str | None = None,
    warmup: bool = False,
    cooldown_ms: int = 0,
    batch_rest_every: int = 0,
    batch_rest_s: float = 0.0,
    max_gpu_temp_c: float | None = None,
    resume_gpu_temp_c: float = 68.0,
    max_retries: int = 2,
    progress_callback: Callable[[int, int, str], None] | None = None,
    status_callback: Callable[[str], None] | None = None,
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

    model_tag_for_backend = _resolve_backend_model_tag(
        model_id=model_id,
        quant_level=quant_level,
        default_tag=model_spec.ollama_tag or model_spec.model_id,
        backend_name=runner.backend_name,
        model_tag_override=model_tag_override,
    )
    arch_type = ArchitectureType.ANCHOR if split_tag == "anchor" else ArchitectureType.LOCAL_ROUTER
    use_schema = OLLAMA_4CLASS_JSON_SCHEMA if runner.backend_name == "ollama" else None
    chat_kwargs = (
        {"enable_thinking": True}
        if reasoning_effort == ReasoningEffort.LOW and model_spec.family == "Qwen3.5"
        else None
    )

    # Group standard 4K prompts before C16 8K prompts so Ollama/llama.cpp switches
    # context window only ONCE per sweep (4096 -> 8192) instead of twice.
    pending_4k = [
        rec
        for rec in records
        if rec.category_id != "C16"
        and f"{rec.prompt_id}:{template_id}:{adaptation_mode}:{reasoning_effort.value}"
        not in done_keys
    ]
    pending_8k = [
        rec
        for rec in records
        if rec.category_id == "C16"
        and f"{rec.prompt_id}:{template_id}:{adaptation_mode}:{reasoning_effort.value}"
        not in done_keys
    ]
    pending = [*pending_4k, *pending_8k]
    if not pending:
        return out_path

    # Optional fresh warm-up call (discarded from logs) so model load doesn't skew latency
    if warmup:
        warm_msgs = build_router_messages(
            pending[0],
            prompts_config=prompts_cfg,
            template_id=template_id,
            adaptation_mode=adaptation_mode,
        )
        await runner.generate(
            model_tag=model_tag_for_backend,
            messages=warm_msgs,
            context_window=settings.fmos_ctx_standard,
            temperature=0.0,
            max_tokens=32,
            seed=settings.fmos_seed,
            reasoning_effort=reasoning_effort,
            thinking_budget_tokens=model_spec.thinking_budget_tokens,
            grammar_path=grammar_path if runner.backend_name == "llama_cpp" else None,
            json_schema_format=use_schema,
            chat_template_kwargs=chat_kwargs,
        )

    total = len(records)
    completed = total - len(pending)
    since_rest = 0

    async with aiofiles.open(out_path, mode="a", encoding="utf-8") as fh:
        for rec in pending:
            # All thermal/duty-cycle safeguards run strictly OUTSIDE timed inference
            await _wait_for_gpu_thermal_headroom(
                monitor,
                max_gpu_temp_c=max_gpu_temp_c,
                resume_gpu_temp_c=resume_gpu_temp_c,
                status_callback=status_callback,
            )

            dedup_key = f"{rec.prompt_id}:{template_id}:{adaptation_mode}:{reasoning_effort.value}"
            messages = build_router_messages(
                rec,
                prompts_config=prompts_cfg,
                template_id=template_id,
                adaptation_mode=adaptation_mode,
            )
            ctx_win = (
                settings.fmos_ctx_c16 if rec.category_id == "C16" else settings.fmos_ctx_standard
            )

            last_exc: Exception | None = None
            res = None
            for attempt in range(max_retries + 1):
                try:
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
                    break
                except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                    last_exc = exc
                    if monitor is not None and not monitor.is_gpu_healthy():
                        raise RuntimeError(
                            f"GPU disconnected during {rec.prompt_id} ({exc}); aborting safely."
                        ) from exc
                    if attempt >= max_retries:
                        raise
                    if status_callback:
                        status_callback(
                            f"Transient runner error on {rec.prompt_id} (attempt {attempt + 1}): "
                            f"{exc}; cooling 8s before retry..."
                        )
                    await asyncio.sleep(8.0)

            if res is None:
                assert last_exc is not None
                raise last_exc

            predicted, parse_error = _parse_predicted_label(res.visible_text)
            extra_meta: dict[str, Any] = {}
            if parse_error:
                extra_meta["parse_error"] = parse_error
            if res.extra.get("bounded_closeout_used"):
                extra_meta["bounded_closeout_used"] = True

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
                extra=extra_meta,
            )
            await fh.write(log_rec.model_dump_json() + "\n")
            await fh.flush()
            done_keys.add(dedup_key)
            completed += 1
            since_rest += 1
            if progress_callback is not None:
                progress_callback(completed, total, rec.prompt_id)

            if batch_rest_every > 0 and batch_rest_s > 0.0 and since_rest >= batch_rest_every:
                since_rest = 0
                if status_callback:
                    temp_now = monitor.sample_temp_c() if monitor is not None else None
                    t_str = f" (GPU {temp_now:.0f}C)" if temp_now is not None else ""
                    status_callback(f"Laptop cooldown rest: {batch_rest_s:.0f}s{t_str}")
                await asyncio.sleep(batch_rest_s)
            elif cooldown_ms > 0:
                await asyncio.sleep(cooldown_ms / 1000.0)

    return out_path
