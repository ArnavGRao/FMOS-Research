"""Partner A Step 5b: 4-Class 4-Bit QLoRA fine-tuning (4 GB VRAM safe) & CPU GGUF export.

Implements Section 2.2 Mode B (Page 7) & Subsection 6.4 Step 5 (Page 18):
- Candidates: `Qwen/Qwen3-1.7B` and `Qwen/Qwen3.5-2B` (`lora_candidate: true`).
- 4-bit NF4 base weights + gradient checkpointing + paged 8-bit AdamW + batch size 1
  with gradient accumulation so fine-tuning fits cleanly inside RTX 3050 4 GB VRAM.
- Trained strictly on `data/calibration_405.jsonl` + Partner B's primary
  `data/ground_truth/ground_truth_qwen3.5_9b.jsonl`.
- Merges adapters to FP16 on CPU/system RAM and quantizes to GGUF (`Q4_K_M`, `Q3_K_M`, `Q2_K`)
  using `llama-quantize` (auto-detecting Homebrew Ollama's bundled `llama-quantize`).
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.harness.config import LocalHarnessSettings
from src.harness.dataset import read_dataset_jsonl
from src.harness.manifests import load_prompts_config
from src.harness.reasoning import parse_4class_label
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
from src.router.runner import build_router_messages
from src.router.select_templates import load_ground_truth_map


@dataclass(frozen=True)
class QLoRACandidateSpec:
    """4 GB VRAM-safe QLoRA training hyperparameters for 1.7B-2B routers."""

    model_id: str
    hf_repo: str
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    max_seq_len: int = 2048
    epochs: int = 3
    learning_rate: float = 2e-4
    grad_accum_steps: int = 8


QLORA_CANDIDATES: dict[str, QLoRACandidateSpec] = {
    "qwen3-1.7b": QLoRACandidateSpec(model_id="qwen3-1.7b", hf_repo="Qwen/Qwen3-1.7B"),
    "qwen3.5-2b": QLoRACandidateSpec(model_id="qwen3.5-2b", hf_repo="Qwen/Qwen3.5-2B"),
}


def find_llama_quantize_binary() -> tuple[Path | None, dict[str, str]]:
    """Locate `llama-quantize` in PATH or inside Homebrew Ollama's bundled lib/ollama directory."""
    direct = shutil.which("llama-quantize")
    if direct:
        return Path(direct), dict(os.environ)
    ollama_bin = shutil.which("ollama")
    if ollama_bin:
        libdir = Path(ollama_bin).resolve().parent.parent / "lib" / "ollama"
        bundled = libdir / "llama-quantize"
        if bundled.exists():
            env = dict(os.environ)
            prev = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{libdir}:{prev}" if prev else str(libdir)
            return bundled, env
    return None, dict(os.environ)


def _render_chat_text(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
) -> str:
    """Render chat messages with thinking explicitly disabled for Qwen3 / Qwen3.5."""
    try:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        )
    except TypeError:
        return str(
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
        )


def build_qlora_sft_examples(
    *,
    calibration_records: list[DatasetPromptRecord],
    ground_truth_jsonl: Path,
    prompts_path: Path = Path("configs/prompts.yaml"),
    template_id: str = "v1_concise",
) -> list[dict[str, Any]]:
    """Construct supervised chat examples (`messages`) strictly from the 405 Calibration split."""
    prompts_cfg = load_prompts_config(prompts_path)
    gt_map = load_ground_truth_map(ground_truth_jsonl)
    examples: list[dict[str, Any]] = []
    for rec in calibration_records:
        if rec.split != "calibration":
            raise ValueError(f"Refusing non-calibration record {rec.prompt_id} in QLoRA training")
        msgs = build_router_messages(
            rec,
            prompts_config=prompts_cfg,
            template_id=template_id,
            adaptation_mode="zero_shot",
        )
        target_lbl = gt_map.get(rec.prompt_id, rec.expected_label).value
        target_json = json.dumps({"label": target_lbl})
        examples.append(
            {
                "prompt_id": rec.prompt_id,
                "messages": [
                    *[m.model_dump(exclude_none=True) for m in msgs],
                    {"role": "assistant", "content": target_json},
                ],
            }
        )
    return examples


def train_4class_qlora(
    *,
    model_id: str,
    calibration_jsonl: Path = Path("data/calibration_405.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    prompts_path: Path = Path("configs/prompts.yaml"),
    template_id: str = "v1_concise",
    output_dir: Path = Path("models/qlora"),
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
) -> Path:
    """Train a 4-bit QLoRA 4-class router adapter safely within RTX 3050 4 GB VRAM."""
    if model_id not in QLORA_CANDIDATES:
        raise ValueError(
            f"Unsupported QLoRA model_id={model_id!r}; choose {list(QLORA_CANDIDATES)}"
        )
    if not primary_ground_truth_jsonl.exists():
        raise FileNotFoundError(
            f"Primary Tier-2 ground truth missing: {primary_ground_truth_jsonl}. "
            "Wait for Partner B's Mid-Fork Sync PR before Phase 2 QLoRA training."
        )

    import torch
    from datasets import Dataset as HFDataset
    from peft import LoraConfig
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        TrainerCallback,
    )
    from trl import SFTConfig, SFTTrainer

    spec = QLORA_CANDIDATES[model_id]
    cal_recs = read_dataset_jsonl(calibration_jsonl)
    examples = build_qlora_sft_examples(
        calibration_records=cal_recs,
        ground_truth_jsonl=primary_ground_truth_jsonl,
        prompts_path=prompts_path,
        template_id=template_id,
    )

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rendered = [
        {
            "prompt_id": ex["prompt_id"],
            "prompt": _render_chat_text(
                tokenizer, ex["messages"][:-1], add_generation_prompt=True
            ),
            "completion": str(ex["messages"][-1]["content"]) + (tokenizer.eos_token or ""),
        }
        for ex in examples
    ]

    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_repo,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=compute_dtype,
    )
    model.config.use_cache = False
    # Freeze 4-bit base weights & enable input grads without upcasting large vocab embeddings
    # (e.g. Qwen3.5's 248k vocab table) from bf16 to fp32 inside 4 GB VRAM.
    for param in model.parameters():
        param.requires_grad = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=spec.lora_r,
        lora_alpha=spec.lora_alpha,
        lora_dropout=spec.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )

    settings = LocalHarnessSettings()
    adapter_dir = output_dir / f"{model_id}_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    train_mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=50)

    class _ThermalCallback(TrainerCallback):
        def _cool(self, pause_s: float = 0.0) -> None:
            temp = train_mon.sample_temp_c()
            if temp is not None and temp >= max_gpu_temp_c:
                while temp is not None and temp > resume_gpu_temp_c:
                    time.sleep(3.0)
                    temp = train_mon.sample_temp_c()
            elif pause_s > 0.0:
                time.sleep(pause_s)

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self._cool(0.1)
            return control

        def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self._cool(5.0)
            return control

    sft_cfg = SFTConfig(
        output_dir=str(adapter_dir),
        num_train_epochs=spec.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=spec.grad_accum_steps,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        learning_rate=spec.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=0.1,
        bf16=use_bf16,
        fp16=not use_bf16,
        max_length=min(spec.max_seq_len, 1536),
        completion_only_loss=True,
        seed=seed,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        report_to=[],
    )

    ds = HFDataset.from_list(rendered)
    trainer: Any = None
    try:
        trainer = SFTTrainer(
            model=model,
            args=sft_cfg,
            train_dataset=ds,
            processing_class=tokenizer,
            peft_config=lora_cfg,
            callbacks=[_ThermalCallback()],
        )
        trainer.train()
        trainer.save_model(str(adapter_dir / "final"))
        tokenizer.save_pretrained(str(adapter_dir / "final"))
    finally:
        train_mon.shutdown()
        for ckpt in adapter_dir.glob("checkpoint-*"):
            shutil.rmtree(ckpt, ignore_errors=True)
        del trainer
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return adapter_dir / "final"


def evaluate_qlora_peft_on_test(
    *,
    model_id: str,
    adapter_dir: Path,
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    prompts_path: Path = Path("configs/prompts.yaml"),
    template_id: str = "v1_concise",
    output_jsonl: Path | None = None,
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
) -> Path:
    """Evaluate a 4-bit NF4 QLoRA adapter on 945 Locked Test prompts with Phase 0 JSONL logging."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    settings = LocalHarnessSettings()
    machine_tag = MachineTag(settings.fmos_machine_tag)
    spec = QLORA_CANDIDATES[model_id]
    prompts_cfg = load_prompts_config(prompts_path)
    test_recs = read_dataset_jsonl(locked_test_jsonl)
    gt_map = load_ground_truth_map(primary_ground_truth_jsonl)

    out_path = output_jsonl or (
        settings.machine_results_dir / f"test_{model_id}_NF4_qlora_thinkoff_{template_id}.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                done_ids.add(RoutingLogRecord.model_validate_json(ln).prompt_id)

    pending = [r for r in test_recs if r.prompt_id not in done_ids]
    if not pending:
        return out_path

    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        spec.hf_repo,
        quantization_config=bnb_config,
        device_map={"": 0},
        dtype=compute_dtype,
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model.eval()
    device = torch.device(f"cuda:{settings.fmos_gpu_index}" if torch.cuda.is_available() else "cpu")

    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)
    try:
        # Fresh warm-up
        warm_msgs = [
            m.model_dump(exclude_none=True)
            for m in build_router_messages(
                pending[0],
                prompts_config=prompts_cfg,
                template_id=template_id,
                adaptation_mode="zero_shot",
            )
        ]
        warm_txt = _render_chat_text(tokenizer, warm_msgs, add_generation_prompt=True)
        warm_inp = tokenizer(warm_txt, truncation=True, max_length=2048, return_tensors="pt").to(
            device
        )
        with torch.no_grad():
            _ = model.generate(
                **warm_inp,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        with out_path.open("a", encoding="utf-8") as fh:
            for idx, rec in enumerate(pending, start=1):
                temp = mon.sample_temp_c()
                if temp is not None and temp >= max_gpu_temp_c:
                    while temp is not None and temp > resume_gpu_temp_c:
                        time.sleep(3.0)
                        temp = mon.sample_temp_c()

                msgs = [
                    m.model_dump(exclude_none=True)
                    for m in build_router_messages(
                        rec,
                        prompts_config=prompts_cfg,
                        template_id=template_id,
                        adaptation_mode="zero_shot",
                    )
                ]
                prompt_txt = _render_chat_text(tokenizer, msgs, add_generation_prompt=True)
                max_len = 4096 if rec.category_id == "C16" else 2048
                p_start_vram = mon.sample_vram_mb()
                p_watts_start = mon.sample_power_watts()
                t0 = time.perf_counter()
                inp = tokenizer(
                    prompt_txt, truncation=True, max_length=max_len, return_tensors="pt"
                ).to(device)
                prompt_toks = int(inp["input_ids"].shape[-1])
                with torch.no_grad():
                    out_ids = model.generate(
                        **inp,
                        max_new_tokens=20,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                p_watts_end = mon.sample_power_watts()
                if p_watts_start is not None and p_watts_end is not None:
                    p_watts: float | None = round((p_watts_start + p_watts_end) / 2.0, 2)
                else:
                    p_watts = p_watts_end if p_watts_end is not None else p_watts_start
                gen_ids = out_ids[0][prompt_toks:]
                comp_toks = int(gen_ids.shape[-1])
                raw_txt = str(tokenizer.decode(gen_ids, skip_special_tokens=True)).strip()
                peak_vram = max(p_start_vram, mon.sample_vram_mb())
                peak_ram = mon.sample_ram_mb()

                parsed: Label4Class | None = None
                parse_err: str | None = None
                try:
                    data = json.loads(raw_txt)
                    if isinstance(data, dict) and isinstance(data.get("label"), str):
                        parsed = parse_4class_label(data["label"])
                except Exception:
                    pass
                if parsed is None:
                    try:
                        parsed = parse_4class_label(raw_txt)
                    except ValueError:
                        parsed = None
                if parsed is None:
                    parsed = Label4Class.SLOW_MODEL_TRAP
                    parse_err = f"unparseable_qlora_output:{raw_txt[:80]}"

                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)
                log_rec = RoutingLogRecord(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    predicted_label=parsed,
                    model_name=model_id,
                    quantization="NF4",
                    adaptation_mode="qlora",
                    prompt_template_id=template_id,
                    machine_tag=machine_tag,
                    reasoning_effort=ReasoningEffort.OFF,
                    reasoning_tokens=0,
                    completion_tokens=comp_toks,
                    latency_ms=latency_ms,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_watts=p_watts,
                    raw_output=raw_txt[:300],
                    category_id=rec.category_id,
                    architecture_type=ArchitectureType.LOCAL_ROUTER,
                    backend="transformers",
                    fast_path_backbone="qwen3.5-9b",
                    secondary_traps=list(rec.secondary_traps),
                    prompt_tokens=prompt_toks,
                    tokens_per_sec=round(comp_toks / max(1e-4, latency_ms / 1000.0), 2),
                    cpu_offload_detected=False,
                    context_window=max_len,
                    kv_cache_quant="none",
                    seed=seed,
                    extra={"parse_error": parse_err} if parse_err else {},
                )
                fh.write(log_rec.model_dump_json() + "\n")
                fh.flush()
                if idx % 100 == 0 or idx == len(pending):
                    t_c = mon.sample_temp_c()
                    t_s = f" | GPU {t_c:.0f}C" if t_c is not None else ""
                    print(f"    QLoRA NF4 progress: {len(done_ids) + idx}/{len(test_recs)}{t_s}")
                if idx % 50 == 0:
                    time.sleep(3.0)
                else:
                    time.sleep(0.05)
    finally:
        mon.shutdown()
        del model
        del base
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return out_path


def export_qlora_to_ollama_quants(
    *,
    model_id: str,
    adapter_dir: Path,
    merged_fp16_dir: Path,
    ollama_host: str = "http://127.0.0.1:11434",
    target_quants: tuple[str, ...] = ("Q4_K_M", "Q3_K_M", "Q2_K"),
    convert_script: Path = Path("scripts/llama_cpp_conv/convert_hf_to_gguf.py"),
    cleanup_fp16_after: bool = True,
) -> dict[str, str]:
    """Merge LoRA adapter on CPU FP16, convert to GGUF via llama-quantize, & import into Ollama."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = QLORA_CANDIDATES[model_id]
    quant_bin, quant_env = find_llama_quantize_binary()
    if quant_bin is None or not convert_script.exists():
        print(
            f"  Skipping GGUF export (quant_bin={quant_bin}, "
            f"convert_script={convert_script.exists()})"
        )
        return {}

    base_model = AutoModelForCausalLM.from_pretrained(
        spec.hf_repo,
        dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    merged_fp16_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_fp16_dir), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(str(merged_fp16_dir))
    del merged
    del base_model
    gc.collect()

    gguf_dir = merged_fp16_dir.parent / f"{model_id}_gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    fp16_gguf = gguf_dir / f"{model_id}-qlora-f16.gguf"

    env = dict(os.environ)
    env["OLLAMA_HOST"] = ollama_host
    created_tags: dict[str, str] = {}
    try:
        conv_proc = subprocess.run(
            [
                sys.executable,
                str(convert_script),
                str(merged_fp16_dir),
                "--outfile",
                str(fp16_gguf),
                "--outtype",
                "f16",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if conv_proc.returncode != 0:
            err = (conv_proc.stderr or conv_proc.stdout or "").strip()
            print(f"  convert_hf_to_gguf failed for {model_id}: {err[-400:]}")
            return {}

        if cleanup_fp16_after:
            shutil.rmtree(merged_fp16_dir, ignore_errors=True)

        for q in target_quants:
            q_gguf = gguf_dir / f"{model_id}-qlora-{q.lower()}.gguf"
            q_proc = subprocess.run(
                [str(quant_bin), str(fp16_gguf), str(q_gguf), q],
                env=quant_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if q_proc.returncode != 0:
                err = (q_proc.stderr or q_proc.stdout or "").strip()
                print(f"  llama-quantize {q} failed: {err[-300:]}")
                continue

            modelfile = gguf_dir / f"Modelfile.{q.lower()}"
            modelfile.write_text(f"FROM {q_gguf.resolve()}\n", encoding="utf-8")
            tag = f"fmos-qlora-{model_id}:{q.lower()}"
            c_proc = subprocess.run(
                ["ollama", "create", tag, "-f", str(modelfile)],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if c_proc.returncode == 0:
                created_tags[q] = tag
            else:
                err = (c_proc.stderr or c_proc.stdout or "").strip()
                print(f"  ollama create {tag} failed: {err[-300:]}")
            q_gguf.unlink(missing_ok=True)
            modelfile.unlink(missing_ok=True)
    finally:
        fp16_gguf.unlink(missing_ok=True)
        if cleanup_fp16_after:
            shutil.rmtree(merged_fp16_dir, ignore_errors=True)
            shutil.rmtree(gguf_dir, ignore_errors=True)
    return created_tags


def cleanup_qlora_artifacts(
    model_id: str,
    *,
    output_dir: Path = Path("models/qlora"),
    purge_hf_cache: bool = True,
) -> None:
    """Remove QLoRA adapters, staging directories, and downloaded base HF weights."""
    for sub in (f"{model_id}_adapter", f"{model_id}_merged_fp16", f"{model_id}_gguf"):
        shutil.rmtree(output_dir / sub, ignore_errors=True)
    if output_dir.exists() and not any(output_dir.iterdir()):
        output_dir.rmdir()
    if purge_hf_cache and model_id in QLORA_CANDIDATES:
        purge_hf_model_cache(QLORA_CANDIDATES[model_id].hf_repo)


def merge_qlora_on_cpu_and_quantize_gguf(
    *,
    model_id: str,
    adapter_dir: Path,
    merged_fp16_dir: Path,
    gguf_output_dir: Path,
    convert_hf_to_gguf_script: Path | None = None,
    target_quants: tuple[str, ...] = ("Q4_K_M", "Q3_K_M", "Q2_K"),
) -> dict[str, Path]:
    """Merge LoRA adapter back to FP16 on CPU/RAM and quantize to Q4_K_M, Q3_K_M, Q2_K GGUFs."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = QLORA_CANDIDATES[model_id]
    base_model = AutoModelForCausalLM.from_pretrained(
        spec.hf_repo,
        dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )
    merged = PeftModel.from_pretrained(base_model, str(adapter_dir)).merge_and_unload()
    merged_fp16_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_fp16_dir), safe_serialization=True)
    AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(str(merged_fp16_dir))

    gguf_output_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {"merged_fp16_dir": merged_fp16_dir}

    if convert_hf_to_gguf_script is None or not convert_hf_to_gguf_script.exists():
        return outputs

    fp16_gguf = gguf_output_dir / f"{model_id}-qlora-f16.gguf"
    subprocess.run(
        [
            sys.executable,
            str(convert_hf_to_gguf_script),
            str(merged_fp16_dir),
            "--outfile",
            str(fp16_gguf),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    outputs["F16"] = fp16_gguf

    quant_bin, env = find_llama_quantize_binary()
    if quant_bin is None:
        return outputs

    for q in target_quants:
        q_path = gguf_output_dir / f"{model_id}-qlora-{q.lower()}.gguf"
        subprocess.run([str(quant_bin), str(fp16_gguf), str(q_path), q], env=env, check=True)
        outputs[q] = q_path
    return outputs
