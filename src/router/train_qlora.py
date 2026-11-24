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

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.harness.dataset import read_dataset_jsonl
from src.harness.manifests import load_prompts_config
from src.harness.schemas import DatasetPromptRecord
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
        examples.append(
            {
                "prompt_id": rec.prompt_id,
                "messages": [
                    *[m.model_dump(exclude_none=True) for m in msgs],
                    {"role": "assistant", "content": target_lbl},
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
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    spec = QLORA_CANDIDATES[model_id]
    cal_recs = read_dataset_jsonl(calibration_jsonl)
    examples = build_qlora_sft_examples(
        calibration_records=cal_recs,
        ground_truth_jsonl=primary_ground_truth_jsonl,
        prompts_path=prompts_path,
        template_id=template_id,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        spec.hf_repo,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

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

    adapter_dir = output_dir / f"{model_id}_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    sft_cfg = SFTConfig(
        output_dir=str(adapter_dir),
        num_train_epochs=spec.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=spec.grad_accum_steps,
        gradient_checkpointing=True,
        optim="paged_adamw_8bit",
        learning_rate=spec.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        fp16=True,
        max_length=spec.max_seq_len,
        seed=seed,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=1,
        report_to=[],
    )

    ds = HFDataset.from_list(examples)
    trainer = SFTTrainer(
        model=model,
        args=sft_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )
    trainer.train()
    trainer.save_model(str(adapter_dir / "final"))
    tokenizer.save_pretrained(str(adapter_dir / "final"))
    return adapter_dir / "final"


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
        torch_dtype=torch.float16,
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
            "python3",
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
