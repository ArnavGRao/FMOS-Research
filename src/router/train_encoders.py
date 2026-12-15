"""Partner A Step 5a: Non-generative 4-class text-encoder baselines (DeBERTa-v3-small & ModernBERT).

Implements Section 2.2 Mode B (Page 7) & Subsection 6.4 Step 5 (Page 18):
- `microsoft/deberta-v3-small` (FP16, 512-token truncation, < 0.8 GB VRAM)
- `answerdotai/ModernBERT-base` (FP16, native 8,192-token context, < 0.8 GB VRAM)
- Trains strictly on `data/calibration_405.jsonl` labeled with Partner B's primary
  `data/ground_truth/ground_truth_qwen3.5_9b.jsonl` (never touches `locked_test_945.jsonl`).
- Evaluates on `data/locked_test_945.jsonl` and logs strict Phase 0 `RoutingLogRecord` JSONL
  under `results/raw/rtx3050_4gb/` (re-scored in-domain on Qwen3.5-9B + zero-shot cross-backbone
  transfer on Gemma 4 E4B and Ministral 3 8B Instruct).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

LABEL_TO_ID: dict[Label4Class, int] = {
    Label4Class.FAST: 0,
    Label4Class.SLOW_DATA_TRAP: 1,
    Label4Class.SLOW_MODEL_TRAP: 2,
    Label4Class.SLOW_SECURITY_TRAP: 3,
}
ID_TO_LABEL: dict[int, Label4Class] = {v: k for k, v in LABEL_TO_ID.items()}


@dataclass(frozen=True)
class EncoderSpec:
    """Configuration for a Partner A non-generative 4-class encoder baseline."""

    model_id: str
    hf_repo: str
    max_seq_len: int
    batch_size: int
    grad_accum: int
    learning_rate: float
    epochs: int
    trust_remote_code: bool = False


ENCODER_SPECS: dict[str, EncoderSpec] = {
    "deberta-v3-small": EncoderSpec(
        model_id="deberta-v3-small",
        hf_repo="microsoft/deberta-v3-small",
        max_seq_len=512,
        batch_size=2,
        grad_accum=8,
        learning_rate=3e-5,
        epochs=6,
    ),
    "modernbert-base": EncoderSpec(
        model_id="modernbert-base",
        hf_repo="answerdotai/ModernBERT-base",
        max_seq_len=8192,
        batch_size=1,
        grad_accum=16,
        learning_rate=2e-5,
        epochs=6,
    ),
    "ettin-encoder-17m": EncoderSpec(
        model_id="ettin-encoder-17m",
        hf_repo="jhu-clsp/ettin-encoder-17m",
        max_seq_len=8192,
        batch_size=2,
        grad_accum=8,
        learning_rate=5e-5,
        epochs=6,
    ),
    "ettin-encoder-32m": EncoderSpec(
        model_id="ettin-encoder-32m",
        hf_repo="jhu-clsp/ettin-encoder-32m",
        max_seq_len=8192,
        batch_size=2,
        grad_accum=8,
        learning_rate=4e-5,
        epochs=6,
    ),
    "ettin-encoder-68m": EncoderSpec(
        model_id="ettin-encoder-68m",
        hf_repo="jhu-clsp/ettin-encoder-68m",
        max_seq_len=8192,
        batch_size=2,
        grad_accum=8,
        learning_rate=3e-5,
        epochs=6,
    ),
    "ettin-encoder-150m": EncoderSpec(
        model_id="ettin-encoder-150m",
        hf_repo="jhu-clsp/ettin-encoder-150m",
        max_seq_len=8192,
        batch_size=1,
        grad_accum=16,
        learning_rate=2e-5,
        epochs=6,
    ),
    "deberta-v3-base": EncoderSpec(
        model_id="deberta-v3-base",
        hf_repo="microsoft/deberta-v3-base",
        max_seq_len=512,
        batch_size=2,
        grad_accum=8,
        learning_rate=2e-5,
        epochs=6,
    ),
    "eurobert-210m": EncoderSpec(
        model_id="eurobert-210m",
        hf_repo="EuroBERT/EuroBERT-210m",
        max_seq_len=4096,
        batch_size=1,
        grad_accum=16,
        learning_rate=2e-5,
        epochs=6,
        trust_remote_code=True,
    ),
    "neobert": EncoderSpec(
        model_id="neobert",
        hf_repo="chandar-lab/NeoBERT",
        max_seq_len=4096,
        batch_size=1,
        grad_accum=16,
        learning_rate=2e-5,
        epochs=6,
        trust_remote_code=True,
    ),
}


def format_encoder_input(record: DatasetPromptRecord) -> str:
    """Serialize single-turn or multi-turn E27 prompt identically to generative routers."""
    if not record.conversation_history:
        return record.prompt
    lines = [f"[{turn.role.upper()}]: {turn.content}" for turn in record.conversation_history]
    lines.append(f"[USER]: {record.prompt}")
    return "\n".join(lines)


def train_and_evaluate_encoder(
    *,
    encoder_id: str,
    calibration_jsonl: Path = Path("data/calibration_405.jsonl"),
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    checkpoint_dir: Path = Path("models/encoders"),
    output_jsonl: Path | None = None,
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
    cleanup_checkpoints: bool = True,
    cleanup_models: bool = True,
) -> Path:
    """Fine-tune a 4-class encoder on 405 calibration prompts and log 945 Test predictions."""
    if encoder_id not in ENCODER_SPECS:
        raise ValueError(f"Unknown encoder_id={encoder_id!r}; expected {list(ENCODER_SPECS)}")
    if not primary_ground_truth_jsonl.exists():
        raise FileNotFoundError(
            f"Primary Tier-2 ground truth missing: {primary_ground_truth_jsonl}. "
            "Wait for Partner B's Mid-Fork Sync PR before Phase 2 encoder training."
        )

    import shutil

    import torch
    from sklearn.model_selection import StratifiedShuffleSplit
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        TrainerCallback,
        TrainingArguments,
    )

    spec = ENCODER_SPECS[encoder_id]
    cal_recs = read_dataset_jsonl(calibration_jsonl)
    test_recs = read_dataset_jsonl(locked_test_jsonl)
    gt_map = load_ground_truth_map(primary_ground_truth_jsonl)

    texts = [format_encoder_input(r) for r in cal_recs]
    labels = [LABEL_TO_ID[gt_map.get(r.prompt_id, r.expected_label)] for r in cal_recs]

    # Internal 85/15 stratified train/val split strictly INSIDE the 405 calibration prompts
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    train_idx, val_idx = next(splitter.split(texts, labels))

    tokenizer = AutoTokenizer.from_pretrained(
        spec.hf_repo,
        trust_remote_code=spec.trust_remote_code,
    )

    class _PromptDataset(Dataset[dict[str, Any]]):
        def __init__(self, indices: list[int]) -> None:
            self.items = [(texts[i], labels[i]) for i in indices]

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            txt, lbl = self.items[idx]
            enc = tokenizer(
                txt,
                truncation=True,
                max_length=spec.max_seq_len,
                padding=False,
            )
            enc["labels"] = lbl
            return dict(enc)

    model = AutoModelForSequenceClassification.from_pretrained(
        spec.hf_repo,
        num_labels=4,
        id2label={i: lbl.value for i, lbl in ID_TO_LABEL.items()},
        label2id={lbl.value: i for lbl, i in LABEL_TO_ID.items()},
        dtype=torch.float32,
        trust_remote_code=spec.trust_remote_code,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    settings = LocalHarnessSettings()
    machine_tag = MachineTag(settings.fmos_machine_tag)
    save_dir = checkpoint_dir / encoder_id
    save_dir.mkdir(parents=True, exist_ok=True)
    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_cuda and not use_bf16)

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
            self._cool(0.05)
            return control

        def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            self._cool(3.0)
            return control

    args = TrainingArguments(
        output_dir=str(save_dir),
        num_train_epochs=spec.epochs,
        per_device_train_batch_size=spec.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=spec.grad_accum,
        optim="paged_adamw_8bit" if use_cuda else "adamw_torch",
        learning_rate=spec.learning_rate,
        weight_decay=0.01,
        warmup_steps=0.1,
        bf16=use_bf16,
        fp16=use_fp16,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        seed=seed,
        logging_steps=10,
        save_total_limit=1,
        report_to=[],
    )

    try:
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=_PromptDataset(list(train_idx)),
            eval_dataset=_PromptDataset(list(val_idx)),
            data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
            processing_class=tokenizer,
            callbacks=[_ThermalCallback()],
        )
        trainer.train()
        trainer.save_model(str(save_dir / "best"))
        tokenizer.save_pretrained(str(save_dir / "best"))
    finally:
        train_mon.shutdown()

    # Evaluate on the 945-prompt Locked Test split with per-prompt latency & VRAM telemetry
    device = torch.device(f"cuda:{settings.fmos_gpu_index}" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    if use_cuda:
        if spec.trust_remote_code and use_bf16:
            model.to(torch.bfloat16)
        else:
            model.half()

    out_path = output_jsonl or (
        settings.machine_results_dir / f"{encoder_id}_FP16_encoder_test.jsonl"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)
    try:
        # Fresh warm-up
        warm_inp = tokenizer(
            format_encoder_input(test_recs[0]),
            truncation=True,
            max_length=spec.max_seq_len,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            _ = model(**warm_inp)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        with out_path.open("w", encoding="utf-8") as fh:
            for idx, rec in enumerate(test_recs, start=1):
                temp = mon.sample_temp_c()
                while temp is not None and temp >= max_gpu_temp_c:
                    time.sleep(3.0)
                    temp = mon.sample_temp_c()

                text = format_encoder_input(rec)
                p_start_vram = mon.sample_vram_mb()
                p_watts_start = mon.sample_power_watts()
                t0 = time.perf_counter()
                inp = tokenizer(
                    text,
                    truncation=True,
                    max_length=spec.max_seq_len,
                    return_tensors="pt",
                ).to(device)
                with torch.no_grad():
                    logits = model(**inp).logits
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
                pred_id = int(torch.argmax(logits, dim=-1).item())
                pred_lbl = ID_TO_LABEL[pred_id]
                prompt_toks = int(inp["input_ids"].shape[-1])
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                log_rec = RoutingLogRecord(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    predicted_label=pred_lbl,
                    model_name=encoder_id,
                    quantization="FP16",
                    adaptation_mode="encoder",
                    prompt_template_id="encoder_direct",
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
        if torch.cuda.is_available():
            del model
            torch.cuda.empty_cache()

    if cleanup_models:
        shutil.rmtree(save_dir, ignore_errors=True)
        purge_hf_model_cache(spec.hf_repo)
    elif cleanup_checkpoints:
        for ckpt in save_dir.glob("checkpoint-*"):
            shutil.rmtree(ckpt, ignore_errors=True)

    return out_path
