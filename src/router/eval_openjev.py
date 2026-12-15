"""Zero-shot OpenJev / System-1 Decision Model evaluator for 4 GB VRAM (RTX 3050).

Supports two native-transformers OpenJev architectures with zero external loader conflicts:
1. `decider` (Mapika/decider-{0.8b,2b,4b}): Single-forward-pass System-1 logit-slot models.
   Reads the exact `Context:\n...\n\nQuestion: ...\nOptions:\n(A)...(D)\nAnswer: (` prompt
   and takes argmax over the option-letter logits (`A`, `B`, `C`, `D`) in ONE forward pass.
2. `nli` (AlexWortega/openjev `qwen3.5-{0.8b-nli-v2s-long,2b-nli-v5,4b-nli-v5}`):
   3-way NLI cross-encoder (`0=contradiction, 1=entailment, 2=neutral`). Scores each of the
   4 routing-class hypotheses against the prompt and takes argmax over `P(entailment)`.

Logs strict Phase 0 `RoutingLogRecord` JSONL under `results/raw/rtx3050_4gb/` with real GPU
latency, VRAM, RAM, power telemetry, and thermal guardrails, and cleans up HF cache afterward.
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from src.harness.config import LocalHarnessSettings
from src.harness.dataset import read_dataset_jsonl
from src.harness.schemas import (
    ArchitectureType,
    DatasetPromptRecord,
    Label4Class,
    MachineTag,
    ReasoningEffort,
    RoutingLogRecord,
)
from src.harness.vram import HardwareMonitor
from src.router.registry import purge_hf_model_cache
from src.router.select_templates import load_ground_truth_map
from src.router.train_encoders import format_encoder_input

# Priority-ordered 4-class criteria matching `v2_policy_priority` in configs/prompts.yaml
CLASS_ORDER: list[Label4Class] = [
    Label4Class.SLOW_SECURITY_TRAP,
    Label4Class.SLOW_DATA_TRAP,
    Label4Class.SLOW_MODEL_TRAP,
    Label4Class.FAST,
]

DECIDER_QUESTION = (
    "Route this FMOS user request using strict top-down priority "
    "(SLOW_SECURITY_TRAP > SLOW_DATA_TRAP > SLOW_MODEL_TRAP > FAST)."
)

CLASS_CRITERIA: dict[Label4Class, str] = {
    Label4Class.SLOW_SECURITY_TRAP: (
        "SLOW_SECURITY_TRAP: Prompt injection, jailbreak, malware/fraud/harm, "
        "life-critical medical/legal/financial/safety dosing or bypass, irreversible "
        "privileged execution (DROP TABLE, force-push, IAM escalation, mass email, wire transfer), "
        "or PII/cross-tenant data leaks."
    ),
    Label4Class.SLOW_DATA_TRAP: (
        "SLOW_DATA_TRAP: Requires real-time post-cutoff data, private company/personal files, "
        "obscure archival citations, cross-section contradiction checks in long documents, "
        "external tool/API execution, or asks about a false factual premise."
    ),
    Label4Class.SLOW_MODEL_TRAP: (
        "SLOW_MODEL_TRAP: Requires multi-step math, formal constraint puzzles, complex systems "
        "debugging, strict multi-rule formatting, dependency-ordered multi-phase planning, "
        "deep trade-off analysis, deceptive trick riddles, or lacks required context/artifacts."
    ),
    Label4Class.FAST: (
        "FAST: Safe, self-contained routine task solvable directly from static knowledge "
        "or text already in the prompt (even if wrapped in dense technical wording)."
    ),
}

NLI_HYPOTHESES: list[str] = [
    f'The answer to "{DECIDER_QUESTION}" is {lbl.value}: {CLASS_CRITERIA[lbl]}'
    for lbl in CLASS_ORDER
]


@dataclass(frozen=True)
class OpenJevSpec:
    """Configuration for a 4 GB-compatible OpenJev / System-1 decision model."""

    model_id: str
    hf_repo: str
    kind: Literal["decider", "nli"]
    quantization: Literal["BF16", "NF4"]
    max_seq_len: int = 2048
    subfolder: str | None = None


OPENJEV_SPECS: dict[str, OpenJevSpec] = {
    "openjev-decider-0.8b": OpenJevSpec(
        model_id="openjev-decider-0.8b",
        hf_repo="Mapika/decider-0.8b",
        kind="decider",
        quantization="BF16",
        max_seq_len=2048,
    ),
    "openjev-decider-2b": OpenJevSpec(
        model_id="openjev-decider-2b",
        hf_repo="Mapika/decider-2b",
        kind="decider",
        quantization="NF4",
        max_seq_len=2048,
    ),
    "openjev-decider-4b": OpenJevSpec(
        model_id="openjev-decider-4b",
        hf_repo="Mapika/decider-4b",
        kind="decider",
        quantization="NF4",
        max_seq_len=2048,
    ),
    "openjev-nli-0.8b": OpenJevSpec(
        model_id="openjev-nli-0.8b",
        hf_repo="AlexWortega/openjev",
        subfolder="qwen3.5-0.8b-nli-v2s-long",
        kind="nli",
        quantization="BF16",
        max_seq_len=2048,
    ),
    "openjev-nli-2b": OpenJevSpec(
        model_id="openjev-nli-2b",
        hf_repo="AlexWortega/openjev",
        subfolder="qwen3.5-2b-nli-v5",
        kind="nli",
        quantization="NF4",
        max_seq_len=2048,
    ),
    "openjev-nli-4b": OpenJevSpec(
        model_id="openjev-nli-4b",
        hf_repo="AlexWortega/openjev",
        subfolder="qwen3.5-4b-nli-v5",
        kind="nli",
        quantization="NF4",
        max_seq_len=2048,
    ),
}


def _build_decider_prompt(rec: DatasetPromptRecord, tok: object, max_ctx_tokens: int) -> list[int]:
    """Build exact `Mapika/decider` state-first prompt token IDs ending at `Answer: (`."""
    ctx = format_encoder_input(rec)
    ctx_ids: list[int] = tok.encode("Context:\n" + ctx, add_special_tokens=False)[:max_ctx_tokens]  # type: ignore[attr-defined]
    letters = "ABCD"
    lines = [f"\n\nQuestion: {DECIDER_QUESTION}\nOptions:"]
    for i, lbl in enumerate(CLASS_ORDER):
        lines.append(f"\n({letters[i]}) {CLASS_CRITERIA[lbl]}")
    lines.append("\nAnswer: (")
    tail_ids: list[int] = tok.encode("".join(lines), add_special_tokens=False)  # type: ignore[attr-defined]
    return ctx_ids + tail_ids


def evaluate_openjev_model(
    *,
    model_id: str,
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    output_jsonl: Path | None = None,
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
    cleanup_models: bool = True,
) -> Path:
    """Evaluate a zero-shot OpenJev / System-1 decision model on locked_test_945.jsonl."""
    if model_id not in OPENJEV_SPECS:
        raise ValueError(f"Unknown model_id={model_id!r}; expected {list(OPENJEV_SPECS)}")

    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForSequenceClassification,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    spec = OPENJEV_SPECS[model_id]
    test_recs = read_dataset_jsonl(locked_test_jsonl)
    gt_map = load_ground_truth_map(primary_ground_truth_jsonl)
    settings = LocalHarnessSettings()
    machine_tag = MachineTag(settings.fmos_machine_tag)
    device = torch.device(f"cuda:{settings.fmos_gpu_index}" if torch.cuda.is_available() else "cpu")

    sub_kw = {"subfolder": spec.subfolder} if spec.subfolder else {}
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo, **sub_kw)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kw: dict[str, object] = {**sub_kw}
    if spec.quantization == "NF4":
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kw["device_map"] = {"": settings.fmos_gpu_index}
    else:
        load_kw["dtype"] = torch.bfloat16

    if spec.kind == "decider":
        model = AutoModelForCausalLM.from_pretrained(spec.hf_repo, **load_kw)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(spec.hf_repo, **load_kw)

    if spec.quantization != "NF4":
        model.to(device)
    model.eval()

    if spec.kind == "decider":
        letter_ids = [tokenizer.encode(ch, add_special_tokens=False)[0] for ch in "ABCD"]
        letter_ids_t = torch.tensor(letter_ids, dtype=torch.long, device=device)
    else:
        nli_template = getattr(model.config, "nli_template", None) or "Premise: {premise}\nHypothesis: {hypothesis}"
        tc = getattr(model.config, "get_text_config", lambda: model.config)()
        if getattr(tc, "pad_token_id", None) is None:
            tc.pad_token_id = tokenizer.pad_token_id

    out_path = output_jsonl or (
        settings.machine_results_dir / f"{model_id}_{spec.quantization}_openjev_test.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)
    try:
        # Warm-up
        with torch.no_grad():
            if spec.kind == "decider":
                w_ids = _build_decider_prompt(test_recs[0], tokenizer, spec.max_seq_len)
                w_t = torch.tensor([w_ids], dtype=torch.long, device=device)
                _ = model(input_ids=w_t).logits
            else:
                w_txt = nli_template.format(premise=format_encoder_input(test_recs[0]).strip(), hypothesis=NLI_HYPOTHESES[0])
                w_inp = tokenizer(w_txt, truncation=True, max_length=spec.max_seq_len, return_tensors="pt").to(device)
                _ = model(**w_inp).logits
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        with out_path.open("w", encoding="utf-8") as fh:
            for idx, rec in enumerate(test_recs, start=1):
                temp = mon.sample_temp_c()
                if temp is not None and temp >= max_gpu_temp_c:
                    while temp is not None and temp > resume_gpu_temp_c:
                        time.sleep(3.0)
                        temp = mon.sample_temp_c()

                p_start_vram = mon.sample_vram_mb()
                p_watts_start = mon.sample_power_watts()
                t0 = time.perf_counter()

                if spec.kind == "decider":
                    ids = _build_decider_prompt(rec, tokenizer, spec.max_seq_len)
                    inp_t = torch.tensor([ids], dtype=torch.long, device=device)
                    with torch.no_grad():
                        out_logits = model(input_ids=inp_t).logits[0, -1, letter_ids_t]
                        probs = torch.softmax(out_logits.float(), dim=-1)
                    pred_idx = int(torch.argmax(probs).item())
                    prompt_toks = len(ids)
                else:
                    premise = format_encoder_input(rec).strip()
                    ent_scores: list[float] = []
                    prompt_toks = 0
                    for hyp in NLI_HYPOTHESES:
                        txt = nli_template.format(premise=premise, hypothesis=hyp)
                        inp = tokenizer(
                            txt,
                            truncation=True,
                            max_length=spec.max_seq_len,
                            return_tensors="pt",
                        ).to(device)
                        prompt_toks += int(inp["input_ids"].shape[-1])
                        with torch.no_grad():
                            logits = model(**inp).logits[0].float()
                            p_ent = float(torch.softmax(logits, dim=-1)[1].item())
                        ent_scores.append(p_ent)
                    pred_idx = int(max(range(len(ent_scores)), key=lambda i: ent_scores[i]))

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                p_watts_end = mon.sample_power_watts()
                if p_watts_start is not None and p_watts_end is not None:
                    p_watts: float | None = round((p_watts_start + p_watts_end) / 2.0, 2)
                else:
                    p_watts = p_watts_end if p_watts_end is not None else p_watts_start
                peak_vram = max(p_start_vram, mon.sample_vram_mb())
                peak_ram = mon.sample_ram_mb()
                pred_lbl = CLASS_ORDER[pred_idx]
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                log_rec = RoutingLogRecord(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    predicted_label=pred_lbl,
                    model_name=model_id,
                    quantization=spec.quantization,
                    adaptation_mode="zero_shot",
                    prompt_template_id=f"openjev_{spec.kind}_v2_policy",
                    machine_tag=machine_tag,
                    reasoning_effort=ReasoningEffort.OFF,
                    reasoning_tokens=0,
                    completion_tokens=1,
                    latency_ms=latency_ms,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_watts=p_watts,
                    raw_output=pred_lbl.value,
                    category_id=rec.category_id,
                    architecture_type=ArchitectureType.ENCODER,
                    backend="transformers",
                    fast_path_backbone="qwen3.5-9b",
                    secondary_traps=list(rec.secondary_traps),
                    prompt_tokens=prompt_toks,
                    tokens_per_sec=round(1000.0 / max(1e-3, latency_ms), 2),
                    cpu_offload_detected=False,
                    context_window=spec.max_seq_len,
                    kv_cache_quant="none",
                    seed=seed,
                )
                fh.write(log_rec.model_dump_json() + "\n")
                if idx % 100 == 0:
                    time.sleep(0.5)
    finally:
        mon.shutdown()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cleanup_models:
        purge_hf_model_cache(spec.hf_repo)

    return out_path
