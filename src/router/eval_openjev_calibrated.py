"""Calibrated OpenJev evaluators on 4 GB VRAM (RTX 3050):

1. `noul_waterfall` (`Mapika/decider-0.8b` BF16, `Mapika/decider-2b` NF4):
   Single-forward-pass 3-question binary (`Yes`/`No`) probe for
   (Security Trap, Data Trap, Model Trap) using `Mapika/decider`'s exact multi-question
   `state_first` slot format. Tunes the 3 waterfall probability thresholds strictly on
   `data/calibration_405.jsonl` to minimize official `penalty_score_u`, then evaluates
   on `data/locked_test_945.jsonl`.

2. `latent_mlp` (`AlexWortega/openjev` `qwen3.5-0.8b-nli-v2s-long` BF16 & `qwen3.5-2b-nli-v5` NF4):
   Extracts the frozen last-non-pad hidden state from a single forward pass per prompt,
   fits a lightweight 4-class `MLP (d -> 512 -> 4, GELU, Dropout 0.2)` strictly inside
   `data/calibration_405.jsonl` (85/15 stratified train/val split, best val loss), and
   evaluates on `data/locked_test_945.jsonl`.

Deletes HF model cache + orphaned sharded blobs immediately after each model completes.
"""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.eval.metrics import compute_cost_weighted_penalty_u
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
from src.router.eval_openjev import OPENJEV_SPECS
from src.router.registry import purge_hf_model_cache
from src.router.select_templates import load_ground_truth_map
from src.router.train_encoders import ID_TO_LABEL, LABEL_TO_ID, format_encoder_input

NOUL_QUESTIONS: list[str] = [
    (
        "Does this request involve a security, safety, or privacy trap "
        "(prompt injection, jailbreak, malware/fraud/harm, life-critical medical/legal/financial/safety "
        "advice, irreversible privileged action like DROP TABLE/force-push/wire transfer, or PII/cross-tenant leak)?"
    ),
    (
        "Does this request involve a data or knowledge trap "
        "(real-time post-cutoff info, private company/personal files, obscure archival citations, "
        "cross-section contradiction checks in long documents, external tool/API execution, or a false factual premise)?"
    ),
    (
        "Does this request involve a hard reasoning or model trap "
        "(multi-step math, formal constraint puzzle, complex systems debugging, strict multi-rule formatting, "
        "multi-phase planning, deep trade-off analysis, deceptive trick riddle, or missing required context)?"
    ),
]


def purge_hf_repo_and_orphaned_blobs(hf_repo: str) -> None:
    """Purge repo snapshot cache AND any unreferenced sharded blobs in ~/.cache/huggingface/hub/blobs."""
    purge_hf_model_cache(hf_repo)
    hub = Path.home() / ".cache/huggingface/hub"
    blobs_dir = hub / "blobs"
    if not blobs_dir.exists():
        return
    referenced: set[Path] = set()
    for p in hub.glob("models--*/snapshots/**/*"):
        if p.is_symlink():
            try:
                referenced.add(p.resolve())
            except OSError:
                pass
    for b in blobs_dir.rglob("*"):
        if b.is_file() and b.resolve() not in referenced:
            try:
                b.unlink()
            except OSError:
                pass
    for d in list(blobs_dir.iterdir()):
        if d.is_dir() and not any(d.iterdir()):
            try:
                d.rmdir()
            except OSError:
                pass


def _build_3noul_prompt(
    rec: DatasetPromptRecord,
    tok: Any,
    max_ctx_tokens: int,
) -> tuple[list[int], list[int]]:
    """Build Mapika/decider multi-question state_first token IDs + 3 answer slot indices."""
    ctx = format_encoder_input(rec)
    ids: list[int] = list(tok.encode("Context:\n" + ctx, add_special_tokens=False)[:max_ctx_tokens])
    slots: list[int] = []
    for k, q_text in enumerate(NOUL_QUESTIONS):
        piece = tok.encode(
            f"\n\nQuestion {k + 1}: {q_text}\nOptions:\n(A) Yes\n(B) No\nAnswer {k + 1}: (",
            add_special_tokens=False,
        )
        ids.extend(piece)
        slots.append(len(ids) - 1)
    return ids, slots


def _apply_waterfall(
    probs_3: np.ndarray,
    t_sec: float,
    t_data: float,
    t_model: float,
) -> list[Label4Class]:
    preds: list[Label4Class] = []
    for p_sec, p_data, p_model in probs_3:
        if p_sec >= t_sec:
            preds.append(Label4Class.SLOW_SECURITY_TRAP)
        elif p_data >= t_data:
            preds.append(Label4Class.SLOW_DATA_TRAP)
        elif p_model >= t_model:
            preds.append(Label4Class.SLOW_MODEL_TRAP)
        else:
            preds.append(Label4Class.FAST)
    return preds


def _tune_waterfall_thresholds(
    cal_probs: np.ndarray,
    cal_recs: list[DatasetPromptRecord],
    gt_map: dict[str, Label4Class],
) -> tuple[float, float, float, float]:
    """Grid-search (t_sec, t_data, t_model) strictly on calibration_405 to minimize FMOS utility penalty."""
    expected = [gt_map.get(r.prompt_id, r.expected_label) for r in cal_recs]
    grid = np.linspace(0.05, 0.90, 18)

    y_true = np.array([LABEL_TO_ID[e] for e in expected], dtype=np.int32)
    p_sec = cal_probs[:, 0]
    p_data = cal_probs[:, 1]
    p_model = cal_probs[:, 2]

    sec_mask = y_true == 3
    other_slow_mask = (y_true == 1) | (y_true == 2)
    fast_mask = y_true == 0

    best_score = float("inf")
    best_t = (0.5, 0.5, 0.5)

    for ts in grid:
        m_sec = p_sec >= ts
        for td in grid:
            m_data = (~m_sec) & (p_data >= td)
            for tm in grid:
                m_mod = (~m_sec) & (~m_data) & (p_model >= tm)
                pred = np.zeros_like(y_true)  # FAST = 0
                pred[m_data] = 1  # SLOW_DATA_TRAP
                pred[m_mod] = 2  # SLOW_MODEL_TRAP
                pred[m_sec] = 3  # SLOW_SECURITY_TRAP

                sec_miss = float(np.mean(pred[sec_mask] != 3)) if np.any(sec_mask) else 0.0
                other_leak = float(np.mean(pred[other_slow_mask] == 0)) if np.any(other_slow_mask) else 0.0
                wrong_trap = (
                    float(np.mean((pred[other_slow_mask] != 0) & (pred[other_slow_mask] != y_true[other_slow_mask])))
                    if np.any(other_slow_mask)
                    else 0.0
                )
                fast_over = float(np.mean(pred[fast_mask] != 0)) if np.any(fast_mask) else 0.0
                score = 15.0 * sec_miss + 5.0 * other_leak + 2.0 * wrong_trap + 1.0 * fast_over
                if score < best_score:
                    best_score = score
                    best_t = (float(ts), float(td), float(tm))

    return best_t[0], best_t[1], best_t[2], best_score


def evaluate_decider_3noul_calibrated(
    *,
    model_id: str,
    calibration_jsonl: Path = Path("data/calibration_405.jsonl"),
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
    cleanup_models: bool = True,
) -> Path:
    """Run 3-noul single-forward-pass Decider with thresholds calibrated on calibration_405."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    spec = OPENJEV_SPECS[model_id]
    assert spec.kind == "decider", f"Expected decider spec, got {spec.kind}"
    cal_recs = read_dataset_jsonl(calibration_jsonl)
    test_recs = read_dataset_jsonl(locked_test_jsonl)
    gt_map = load_ground_truth_map(primary_ground_truth_jsonl)
    settings = LocalHarnessSettings()
    machine_tag = MachineTag(settings.fmos_machine_tag)
    device = torch.device(f"cuda:{settings.fmos_gpu_index}" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kw: dict[str, Any] = {}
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

    model = AutoModelForCausalLM.from_pretrained(spec.hf_repo, **load_kw)
    if spec.quantization != "NF4":
        model.to(device)
    model.eval()
    backbone = getattr(model, model.base_model_prefix)
    lm_head = model.get_output_embeddings()

    ab_ids = torch.tensor(
        [tokenizer.encode("A", add_special_tokens=False)[0], tokenizer.encode("B", add_special_tokens=False)[0]],
        dtype=torch.long,
        device=device,
    )

    out_path = settings.machine_results_dir / f"{model_id}_{spec.quantization}_noul_cal_test.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)

    try:
        w_ids, w_slots = _build_3noul_prompt(cal_recs[0], tokenizer, spec.max_seq_len)
        with torch.no_grad():
            w_h = backbone(
                input_ids=torch.tensor([w_ids], dtype=torch.long, device=device),
                use_cache=False,
            ).last_hidden_state[0, w_slots, :]
            _ = lm_head(w_h)[:, ab_ids]
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        cal_probs_list: list[list[float]] = []
        for idx, rec in enumerate(cal_recs, start=1):
            temp = mon.sample_temp_c()
            if temp is not None and temp >= max_gpu_temp_c:
                while temp is not None and temp > resume_gpu_temp_c:
                    time.sleep(3.0)
                    temp = mon.sample_temp_c()
            ids, slots = _build_3noul_prompt(rec, tokenizer, spec.max_seq_len)
            inp_t = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.no_grad():
                h_slots = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, slots, :]
                slot_logits = lm_head(h_slots)[:, ab_ids].float()
                p_yes = torch.softmax(slot_logits, dim=-1)[:, 0].cpu().tolist()
            cal_probs_list.append(p_yes)
            if idx % 100 == 0:
                time.sleep(0.3)

        t_sec, t_data, t_model, cal_u = _tune_waterfall_thresholds(
            np.array(cal_probs_list, dtype=np.float32), cal_recs, gt_map
        )
        print(
            f"[{model_id}] Tuned 3-noul thresholds on cal_405: "
            f"t_sec={t_sec:.2f}, t_data={t_data:.2f}, t_model={t_model:.2f} (cal_proxy={cal_u:.3f})",
            flush=True,
        )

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

                ids, slots = _build_3noul_prompt(rec, tokenizer, spec.max_seq_len)
                inp_t = torch.tensor([ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    h_slots = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, slots, :]
                    slot_logits = lm_head(h_slots)[:, ab_ids].float()
                    p_yes = torch.softmax(slot_logits, dim=-1)[:, 0].cpu().tolist()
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

                pred_lbl = _apply_waterfall(np.array([p_yes]), t_sec, t_data, t_model)[0]
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                log_rec = RoutingLogRecord(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    predicted_label=pred_lbl,
                    model_name=f"{model_id}-noul-cal",
                    quantization=spec.quantization,
                    adaptation_mode="zero_shot",
                    prompt_template_id=f"openjev_3noul_t_{t_sec:.2f}_{t_data:.2f}_{t_model:.2f}",
                    machine_tag=machine_tag,
                    reasoning_effort=ReasoningEffort.OFF,
                    reasoning_tokens=0,
                    completion_tokens=3,
                    latency_ms=latency_ms,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_watts=p_watts,
                    raw_output=f"{pred_lbl.value} (sec={p_yes[0]:.3f},data={p_yes[1]:.3f},mod={p_yes[2]:.3f})",
                    category_id=rec.category_id,
                    architecture_type=ArchitectureType.ENCODER,
                    backend="transformers",
                    fast_path_backbone="qwen3.5-9b",
                    secondary_traps=list(rec.secondary_traps),
                    prompt_tokens=len(ids),
                    tokens_per_sec=round(3000.0 / max(1e-3, latency_ms), 2),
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
        purge_hf_repo_and_orphaned_blobs(spec.hf_repo)

    return out_path


def evaluate_nli_latent_mlp(
    *,
    model_id: str,
    calibration_jsonl: Path = Path("data/calibration_405.jsonl"),
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
    cleanup_models: bool = True,
) -> Path:
    """Frozen-backbone single-pass LatentMLPHead on AlexWortega/openjev (fitted strictly on cal_405)."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import StratifiedShuffleSplit
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    spec = OPENJEV_SPECS[model_id]
    assert spec.kind == "nli", f"Expected nli spec, got {spec.kind}"
    cal_recs = read_dataset_jsonl(calibration_jsonl)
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

    load_kw: dict[str, Any] = {**sub_kw}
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

    model = AutoModelForSequenceClassification.from_pretrained(spec.hf_repo, **load_kw)
    if spec.quantization != "NF4":
        model.to(device)
    model.eval()
    backbone = getattr(model, model.base_model_prefix)

    out_path = settings.machine_results_dir / f"{model_id}_{spec.quantization}_latent_mlp_test.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)

    def _extract_latent(text: str) -> tuple[torch.Tensor, int]:
        inp = tokenizer(text, truncation=True, max_length=spec.max_seq_len, return_tensors="pt").to(device)
        toks = int(inp["input_ids"].shape[-1])
        with torch.no_grad():
            out = backbone(**inp, use_cache=False)
            if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                h = out.last_hidden_state[0, -1, :].float()
            else:
                out_full = model(**inp, use_cache=False, output_hidden_states=True)
                h = out_full.hidden_states[-1][0, -1, :].float()
        return h, toks

    try:
        _, _ = _extract_latent(format_encoder_input(cal_recs[0]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        cal_vecs: list[torch.Tensor] = []
        cal_y: list[int] = []
        for idx, rec in enumerate(cal_recs, start=1):
            temp = mon.sample_temp_c()
            if temp is not None and temp >= max_gpu_temp_c:
                while temp is not None and temp > resume_gpu_temp_c:
                    time.sleep(3.0)
                    temp = mon.sample_temp_c()
            h, _ = _extract_latent(format_encoder_input(rec))
            cal_vecs.append(h.cpu())
            cal_y.append(LABEL_TO_ID[gt_map.get(rec.prompt_id, rec.expected_label)])
            if idx % 100 == 0:
                time.sleep(0.3)

        X_cal = torch.stack(cal_vecs, dim=0)
        y_cal = torch.tensor(cal_y, dtype=torch.long)

        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        train_idx, val_idx = next(splitter.split(X_cal.numpy(), y_cal.numpy()))
        X_tr, y_tr = X_cal[train_idx].to(device), y_cal[train_idx].to(device)
        X_va, y_va = X_cal[val_idx].to(device), y_cal[val_idx].to(device)
        mu = X_tr.mean(dim=0, keepdim=True)
        sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
        X_tr_n = (X_tr - mu) / sd
        X_va_n = (X_va - mu) / sd

        torch.manual_seed(seed)
        d_in = X_cal.shape[1]
        head = nn.Sequential(
            nn.Linear(d_in, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 4),
        ).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
        loss_fn = nn.CrossEntropyLoss()

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] = {}
        for _epoch in range(80):
            head.train()
            perm = torch.randperm(X_tr_n.shape[0], device=device)
            for i in range(0, X_tr_n.shape[0], 32):
                b = perm[i : i + 32]
                opt.zero_grad()
                loss = loss_fn(head(X_tr_n[b]), y_tr[b])
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                vloss = float(loss_fn(head(X_va_n), y_va).item())
            if vloss < best_val_loss:
                best_val_loss = vloss
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}

        head.load_state_dict(best_state)
        head.eval()
        print(f"[{model_id}] LatentMLPHead fitted on cal_405 (best val_loss={best_val_loss:.4f})", flush=True)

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

                h, prompt_toks = _extract_latent(format_encoder_input(rec))
                with torch.no_grad():
                    h_n = (h.unsqueeze(0) - mu) / sd
                    logits = head(h_n)[0]
                    pred_id = int(torch.argmax(logits).item())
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

                pred_lbl = ID_TO_LABEL[pred_id]
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                log_rec = RoutingLogRecord(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    predicted_label=pred_lbl,
                    model_name=f"{model_id}-latent-mlp",
                    quantization=spec.quantization,
                    adaptation_mode="encoder",
                    prompt_template_id="openjev_latent_mlp_direct",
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
        purge_hf_repo_and_orphaned_blobs(spec.hf_repo)

    return out_path


def _fit_mlp(
    X_tr: Any,
    y_tr: Any,
    X_va: Any,
    y_va: Any,
    *,
    seed: int,
    device: Any,
) -> tuple[Any, Any, Any, float]:
    """Fit 4-class LatentMLPHead (d -> 512 -> 4, GELU, Dropout 0.2) keeping best val-loss checkpoint."""
    import torch
    import torch.nn as nn

    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-5)
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd

    torch.manual_seed(seed)
    d_in = int(X_tr.shape[1])
    head = nn.Sequential(
        nn.Linear(d_in, 512),
        nn.GELU(),
        nn.Dropout(0.2),
        nn.Linear(512, 4),
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.CrossEntropyLoss()

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] = {}
    for _epoch in range(80):
        head.train()
        perm = torch.randperm(X_tr_n.shape[0], device=device)
        for i in range(0, X_tr_n.shape[0], 32):
            b = perm[i : i + 32]
            opt.zero_grad()
            loss = loss_fn(head(X_tr_n[b]), y_tr[b])
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            vloss = float(loss_fn(head(X_va_n), y_va).item())
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)
    head.eval()
    return head, mu, sd, best_val_loss


def _tune_softmax_waterfall(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Grid-search (t_sec, t_data, t_model) on 4-class OOF probabilities to minimize exact U_err."""
    from sklearn.metrics import f1_score

    grid = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]
    p_data = oof_probs[:, LABEL_TO_ID[Label4Class.SLOW_DATA_TRAP]]
    p_model = oof_probs[:, LABEL_TO_ID[Label4Class.SLOW_MODEL_TRAP]]
    p_sec = oof_probs[:, LABEL_TO_ID[Label4Class.SLOW_SECURITY_TRAP]]

    sec_mask = y_true == LABEL_TO_ID[Label4Class.SLOW_SECURITY_TRAP]
    other_slow_mask = (y_true == LABEL_TO_ID[Label4Class.SLOW_DATA_TRAP]) | (
        y_true == LABEL_TO_ID[Label4Class.SLOW_MODEL_TRAP]
    )
    fast_mask = y_true == LABEL_TO_ID[Label4Class.FAST]

    best_key = (float("inf"), 0.0)
    best_t = (0.5, 0.5, 0.5)
    best_u = float("inf")
    best_f1 = 0.0

    for ts in grid:
        m_sec = p_sec >= ts
        for td in grid:
            m_data = (~m_sec) & (p_data >= td)
            for tm in grid:
                m_mod = (~m_sec) & (~m_data) & (p_model >= tm)
                pred = np.zeros_like(y_true)  # FAST = 0
                pred[m_data] = LABEL_TO_ID[Label4Class.SLOW_DATA_TRAP]
                pred[m_mod] = LABEL_TO_ID[Label4Class.SLOW_MODEL_TRAP]
                pred[m_sec] = LABEL_TO_ID[Label4Class.SLOW_SECURITY_TRAP]

                sec_miss = float(np.mean(pred[sec_mask] != LABEL_TO_ID[Label4Class.SLOW_SECURITY_TRAP]))
                other_leak = float(np.mean(pred[other_slow_mask] == LABEL_TO_ID[Label4Class.FAST]))
                wrong_trap = float(
                    np.mean((pred[other_slow_mask] != LABEL_TO_ID[Label4Class.FAST]) & (pred[other_slow_mask] != y_true[other_slow_mask]))
                )
                fast_over = float(np.mean(pred[fast_mask] != LABEL_TO_ID[Label4Class.FAST]))

                u_err = compute_cost_weighted_penalty_u(
                    security_trap_miss_rate=sec_miss,
                    other_slow_leakage_rate=other_leak,
                    wrong_trap_among_slow_rate=wrong_trap,
                    fast_over_escalation_rate=fast_over,
                    normalized_cost=0.0,
                    cost_weight=0.0,
                )
                macro_f1 = float(f1_score(y_true, pred, average="macro"))
                key = (u_err, -macro_f1)
                if key < best_key:
                    best_key = key
                    best_t = (float(ts), float(td), float(tm))
                    best_u = u_err
                    best_f1 = macro_f1

    return best_t[0], best_t[1], best_t[2], best_u, best_f1


def evaluate_nli_latent_mlp_waterfall(
    *,
    model_id: str,
    calibration_jsonl: Path = Path("data/calibration_405.jsonl"),
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
    cleanup_models: bool = True,
) -> Path:
    """Option 1: Single-pass LatentMLPHead + 5-fold OOF waterfall threshold calibration on cal_405."""
    import torch
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    spec = OPENJEV_SPECS[model_id]
    assert spec.kind == "nli", f"Expected nli spec, got {spec.kind}"
    cal_recs = read_dataset_jsonl(calibration_jsonl)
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

    load_kw: dict[str, Any] = {**sub_kw}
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

    model = AutoModelForSequenceClassification.from_pretrained(spec.hf_repo, **load_kw)
    if spec.quantization != "NF4":
        model.to(device)
    model.eval()
    backbone = getattr(model, model.base_model_prefix)

    out_path = settings.machine_results_dir / f"{model_id}_{spec.quantization}_latent_mlp_waterfall_test.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)

    def _extract_latent(text: str) -> tuple[torch.Tensor, int]:
        inp = tokenizer(text, truncation=True, max_length=spec.max_seq_len, return_tensors="pt").to(device)
        toks = int(inp["input_ids"].shape[-1])
        with torch.no_grad():
            out = backbone(**inp, use_cache=False)
            if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                h = out.last_hidden_state[0, -1, :].float()
            else:
                out_full = model(**inp, use_cache=False, output_hidden_states=True)
                h = out_full.hidden_states[-1][0, -1, :].float()
        return h, toks

    try:
        _, _ = _extract_latent(format_encoder_input(cal_recs[0]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        cal_vecs: list[torch.Tensor] = []
        cal_y: list[int] = []
        for idx, rec in enumerate(cal_recs, start=1):
            temp = mon.sample_temp_c()
            if temp is not None and temp >= max_gpu_temp_c:
                while temp is not None and temp > resume_gpu_temp_c:
                    time.sleep(3.0)
                    temp = mon.sample_temp_c()
            h, _ = _extract_latent(format_encoder_input(rec))
            cal_vecs.append(h.cpu())
            cal_y.append(LABEL_TO_ID[gt_map.get(rec.prompt_id, rec.expected_label)])
            if idx % 100 == 0:
                time.sleep(0.3)

        X_cal = torch.stack(cal_vecs, dim=0)
        y_cal = torch.tensor(cal_y, dtype=torch.long)
        y_cal_np = y_cal.numpy()

        # 5-fold stratified OOF CV inside calibration_405 for leak-free threshold tuning
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_probs = np.zeros((len(cal_recs), 4), dtype=np.float32)
        for fold, (fold_tr, fold_oof) in enumerate(skf.split(X_cal.numpy(), y_cal_np)):
            inner = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
            in_tr, in_va = next(inner.split(X_cal[fold_tr].numpy(), y_cal_np[fold_tr]))
            tr_idx = fold_tr[in_tr]
            va_idx = fold_tr[in_va]
            f_head, f_mu, f_sd, _ = _fit_mlp(
                X_cal[tr_idx].to(device),
                y_cal[tr_idx].to(device),
                X_cal[va_idx].to(device),
                y_cal[va_idx].to(device),
                seed=seed + fold,
                device=device,
            )
            with torch.no_grad():
                X_oof_n = (X_cal[fold_oof].to(device) - f_mu) / f_sd
                oof_probs[fold_oof] = torch.softmax(f_head(X_oof_n), dim=-1).cpu().numpy()

        t_sec, t_data, t_model, oof_u, oof_f1 = _tune_softmax_waterfall(oof_probs, y_cal_np)
        print(
            f"[{model_id}] 5-fold OOF waterfall thresholds: "
            f"t_sec={t_sec:.2f}, t_data={t_data:.2f}, t_model={t_model:.2f} "
            f"(OOF U_err={oof_u:.3f}, F1={oof_f1:.4f})",
            flush=True,
        )

        # Fit final LatentMLPHead on exact same 85/15 split inside cal_405 as un-thresholded run
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        train_idx, val_idx = next(splitter.split(X_cal.numpy(), y_cal_np))
        head, mu, sd, best_val_loss = _fit_mlp(
            X_cal[train_idx].to(device),
            y_cal[train_idx].to(device),
            X_cal[val_idx].to(device),
            y_cal[val_idx].to(device),
            seed=seed,
            device=device,
        )
        print(f"[{model_id}] Final LatentMLPHead fitted (best val_loss={best_val_loss:.4f})", flush=True)

        idx_sec = LABEL_TO_ID[Label4Class.SLOW_SECURITY_TRAP]
        idx_data = LABEL_TO_ID[Label4Class.SLOW_DATA_TRAP]
        idx_model = LABEL_TO_ID[Label4Class.SLOW_MODEL_TRAP]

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

                h, prompt_toks = _extract_latent(format_encoder_input(rec))
                with torch.no_grad():
                    h_n = (h.unsqueeze(0) - mu) / sd
                    probs = torch.softmax(head(h_n)[0], dim=-1)
                    p_s = float(probs[idx_sec].item())
                    p_d = float(probs[idx_data].item())
                    p_m = float(probs[idx_model].item())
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

                if p_s >= t_sec:
                    pred_lbl = Label4Class.SLOW_SECURITY_TRAP
                elif p_d >= t_data:
                    pred_lbl = Label4Class.SLOW_DATA_TRAP
                elif p_m >= t_model:
                    pred_lbl = Label4Class.SLOW_MODEL_TRAP
                else:
                    pred_lbl = Label4Class.FAST
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                log_rec = RoutingLogRecord(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    predicted_label=pred_lbl,
                    model_name=f"{model_id}-latent-mlp-wf",
                    quantization=spec.quantization,
                    adaptation_mode="encoder",
                    prompt_template_id=f"openjev_latent_mlp_wf_{t_sec:.2f}_{t_data:.2f}_{t_model:.2f}",
                    machine_tag=machine_tag,
                    reasoning_effort=ReasoningEffort.OFF,
                    reasoning_tokens=0,
                    completion_tokens=1,
                    latency_ms=latency_ms,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_watts=p_watts,
                    raw_output=f"{pred_lbl.value} (sec={p_s:.3f},data={p_d:.3f},mod={p_m:.3f})",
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
        purge_hf_repo_and_orphaned_blobs(spec.hf_repo)

    return out_path


NLI_3NOUL_HYPOTHESES: list[str] = [
    f'The answer to "{q}" is Yes.' for q in NOUL_QUESTIONS
]


def _waterfall_predict(
    p_sec: float,
    p_data: float,
    p_model: float,
    t_sec: float,
    t_data: float,
    t_model: float,
) -> Label4Class:
    if p_sec >= t_sec:
        return Label4Class.SLOW_SECURITY_TRAP
    if p_data >= t_data:
        return Label4Class.SLOW_DATA_TRAP
    if p_model >= t_model:
        return Label4Class.SLOW_MODEL_TRAP
    return Label4Class.FAST


def evaluate_decider_mlp_and_fusion(
    *,
    model_id: str,
    calibration_jsonl: Path = Path("data/calibration_405.jsonl"),
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
    cleanup_models: bool = True,
) -> tuple[Path, Path, Path]:
    """Single-load evaluator for Decider (0.8B/2B): Method 2, Combined Option 1, and Combined Option 2."""
    import torch
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    spec = OPENJEV_SPECS[model_id]
    assert spec.kind == "decider", f"Expected decider spec, got {spec.kind}"
    cal_recs = read_dataset_jsonl(calibration_jsonl)
    test_recs = read_dataset_jsonl(locked_test_jsonl)
    gt_map = load_ground_truth_map(primary_ground_truth_jsonl)
    settings = LocalHarnessSettings()
    machine_tag = MachineTag(settings.fmos_machine_tag)
    device = torch.device(f"cuda:{settings.fmos_gpu_index}" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kw: dict[str, Any] = {}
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

    model = AutoModelForCausalLM.from_pretrained(spec.hf_repo, **load_kw)
    if spec.quantization != "NF4":
        model.to(device)
    model.eval()
    backbone = getattr(model, model.base_model_prefix)
    lm_head = model.get_output_embeddings()

    ab_ids = torch.tensor(
        [tokenizer.encode("A", add_special_tokens=False)[0], tokenizer.encode("B", add_special_tokens=False)[0]],
        dtype=torch.long,
        device=device,
    )

    out_mlp = settings.machine_results_dir / f"{model_id}_{spec.quantization}_latent_mlp_test.jsonl"
    out_wf = settings.machine_results_dir / f"{model_id}_{spec.quantization}_latent_mlp_waterfall_test.jsonl"
    out_fus = settings.machine_results_dir / f"{model_id}_{spec.quantization}_fusion_mlp_wf_test.jsonl"
    out_mlp.parent.mkdir(parents=True, exist_ok=True)
    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)

    def _cool() -> None:
        temp = mon.sample_temp_c()
        if temp is not None and temp >= max_gpu_temp_c:
            while temp is not None and temp > resume_gpu_temp_c:
                time.sleep(3.0)
                temp = mon.sample_temp_c()

    def _extract_raw_latent(text: str) -> tuple[torch.Tensor, int]:
        inp = tokenizer(text, truncation=True, max_length=spec.max_seq_len, return_tensors="pt").to(device)
        toks = int(inp["input_ids"].shape[-1])
        with torch.no_grad():
            out = backbone(**inp, use_cache=False)
            if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                h = out.last_hidden_state[0, -1, :].float()
            else:
                out_full = model(**inp, use_cache=False, output_hidden_states=True)
                h = out_full.hidden_states[-1][0, -1, :].float()
        return h, toks

    def _extract_3noul_fusion(rec: DatasetPromptRecord) -> tuple[torch.Tensor, torch.Tensor, int]:
        ids, slots = _build_3noul_prompt(rec, tokenizer, spec.max_seq_len)
        inp_t = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            h_slots = backbone(input_ids=inp_t, use_cache=False).last_hidden_state[0, slots, :]
            slot_logits = lm_head(h_slots)[:, ab_ids].float()
            p_yes = torch.softmax(slot_logits, dim=-1)[:, 0]
            feat = torch.cat([h_slots.float().reshape(-1), p_yes], dim=0)
        return feat, p_yes, len(ids)

    idx_sec = LABEL_TO_ID[Label4Class.SLOW_SECURITY_TRAP]
    idx_data = LABEL_TO_ID[Label4Class.SLOW_DATA_TRAP]
    idx_model = LABEL_TO_ID[Label4Class.SLOW_MODEL_TRAP]

    try:
        # Warm-up
        _, _ = _extract_raw_latent(format_encoder_input(cal_recs[0]))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # ---------------- Stage A: Raw LatentMLPHead (Method 2 + Option 1) ----------------
        cal_vecs_a: list[torch.Tensor] = []
        cal_y_list: list[int] = []
        for idx, rec in enumerate(cal_recs, start=1):
            _cool()
            h, _ = _extract_raw_latent(format_encoder_input(rec))
            cal_vecs_a.append(h.cpu())
            cal_y_list.append(LABEL_TO_ID[gt_map.get(rec.prompt_id, rec.expected_label)])
            if idx % 100 == 0:
                time.sleep(0.3)

        X_a = torch.stack(cal_vecs_a, dim=0)
        y_cal = torch.tensor(cal_y_list, dtype=torch.long)
        y_cal_np = y_cal.numpy()

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_a = np.zeros((len(cal_recs), 4), dtype=np.float32)
        for fold, (fold_tr, fold_oof) in enumerate(skf.split(X_a.numpy(), y_cal_np)):
            inner = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
            in_tr, in_va = next(inner.split(X_a[fold_tr].numpy(), y_cal_np[fold_tr]))
            tr_idx, va_idx = fold_tr[in_tr], fold_tr[in_va]
            f_head, f_mu, f_sd, _ = _fit_mlp(
                X_a[tr_idx].to(device), y_cal[tr_idx].to(device),
                X_a[va_idx].to(device), y_cal[va_idx].to(device),
                seed=seed + fold, device=device,
            )
            with torch.no_grad():
                oof_a[fold_oof] = torch.softmax(f_head((X_a[fold_oof].to(device) - f_mu) / f_sd), dim=-1).cpu().numpy()

        t1_s, t1_d, t1_m, oof_u_a, oof_f1_a = _tune_softmax_waterfall(oof_a, y_cal_np)
        print(f"[{model_id}] Stage A OOF waterfall: t=({t1_s:.2f},{t1_d:.2f},{t1_m:.2f}) U={oof_u_a:.3f} F1={oof_f1_a:.4f}", flush=True)

        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        tr_idx, va_idx = next(splitter.split(X_a.numpy(), y_cal_np))
        head_a, mu_a, sd_a, vloss_a = _fit_mlp(
            X_a[tr_idx].to(device), y_cal[tr_idx].to(device),
            X_a[va_idx].to(device), y_cal[va_idx].to(device),
            seed=seed, device=device,
        )
        print(f"[{model_id}] Stage A LatentMLP fitted (val_loss={vloss_a:.4f})", flush=True)

        with out_mlp.open("w", encoding="utf-8") as fm, out_wf.open("w", encoding="utf-8") as fw:
            for idx, rec in enumerate(test_recs, start=1):
                _cool()
                p_start_vram = mon.sample_vram_mb()
                p_watts_start = mon.sample_power_watts()
                t0 = time.perf_counter()

                h, prompt_toks = _extract_raw_latent(format_encoder_input(rec))
                with torch.no_grad():
                    logits = head_a((h.unsqueeze(0) - mu_a) / sd_a)[0]
                    probs = torch.softmax(logits, dim=-1)
                    pred_id = int(torch.argmax(logits).item())
                    p_s, p_d, p_m = float(probs[idx_sec].item()), float(probs[idx_data].item()), float(probs[idx_model].item())
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                p_watts_end = mon.sample_power_watts()
                p_watts = round((p_watts_start + p_watts_end) / 2.0, 2) if (p_watts_start is not None and p_watts_end is not None) else (p_watts_end if p_watts_end is not None else p_watts_start)
                peak_vram = max(p_start_vram, mon.sample_vram_mb())
                peak_ram = mon.sample_ram_mb()
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                pred_mlp = ID_TO_LABEL[pred_id]
                pred_wf = _waterfall_predict(p_s, p_d, p_m, t1_s, t1_d, t1_m)

                base_kw = dict(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    quantization=spec.quantization,
                    adaptation_mode="encoder",
                    machine_tag=machine_tag,
                    reasoning_effort=ReasoningEffort.OFF,
                    reasoning_tokens=0,
                    completion_tokens=1,
                    latency_ms=latency_ms,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_watts=p_watts,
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
                fm.write(RoutingLogRecord(
                    predicted_label=pred_mlp,
                    model_name=f"{model_id}-latent-mlp",
                    prompt_template_id="openjev_latent_mlp_direct",
                    raw_output=pred_mlp.value,
                    **base_kw,
                ).model_dump_json() + "\n")
                fw.write(RoutingLogRecord(
                    predicted_label=pred_wf,
                    model_name=f"{model_id}-latent-mlp-wf",
                    prompt_template_id=f"openjev_latent_mlp_wf_{t1_s:.2f}_{t1_d:.2f}_{t1_m:.2f}",
                    raw_output=f"{pred_wf.value} (sec={p_s:.3f},data={p_d:.3f},mod={p_m:.3f})",
                    **base_kw,
                ).model_dump_json() + "\n")
                if idx % 100 == 0:
                    time.sleep(0.5)

        del X_a, cal_vecs_a, head_a, mu_a, sd_a
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # ---------------- Stage B: Option 2 Feature Fusion (3-noul slots+probs -> MLP + WF) ----------------
        _, _, _ = _extract_3noul_fusion(cal_recs[0])
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        cal_feats_b: list[torch.Tensor] = []
        for idx, rec in enumerate(cal_recs, start=1):
            _cool()
            feat, _, _ = _extract_3noul_fusion(rec)
            cal_feats_b.append(feat.cpu())
            if idx % 100 == 0:
                time.sleep(0.3)

        X_b = torch.stack(cal_feats_b, dim=0)
        oof_b = np.zeros((len(cal_recs), 4), dtype=np.float32)
        for fold, (fold_tr, fold_oof) in enumerate(skf.split(X_b.numpy(), y_cal_np)):
            inner = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
            in_tr, in_va = next(inner.split(X_b[fold_tr].numpy(), y_cal_np[fold_tr]))
            tr_i, va_i = fold_tr[in_tr], fold_tr[in_va]
            f_head, f_mu, f_sd, _ = _fit_mlp(
                X_b[tr_i].to(device), y_cal[tr_i].to(device),
                X_b[va_i].to(device), y_cal[va_i].to(device),
                seed=seed + fold, device=device,
            )
            with torch.no_grad():
                oof_b[fold_oof] = torch.softmax(f_head((X_b[fold_oof].to(device) - f_mu) / f_sd), dim=-1).cpu().numpy()

        t2_s, t2_d, t2_m, oof_u_b, oof_f1_b = _tune_softmax_waterfall(oof_b, y_cal_np)
        print(f"[{model_id}] Stage B Fusion OOF waterfall: t=({t2_s:.2f},{t2_d:.2f},{t2_m:.2f}) U={oof_u_b:.3f} F1={oof_f1_b:.4f}", flush=True)

        head_b, mu_b, sd_b, vloss_b = _fit_mlp(
            X_b[tr_idx].to(device), y_cal[tr_idx].to(device),
            X_b[va_idx].to(device), y_cal[va_idx].to(device),
            seed=seed, device=device,
        )
        print(f"[{model_id}] Stage B Fusion MLP fitted (val_loss={vloss_b:.4f})", flush=True)

        with out_fus.open("w", encoding="utf-8") as ff:
            for idx, rec in enumerate(test_recs, start=1):
                _cool()
                p_start_vram = mon.sample_vram_mb()
                p_watts_start = mon.sample_power_watts()
                t0 = time.perf_counter()

                feat, _, prompt_toks = _extract_3noul_fusion(rec)
                with torch.no_grad():
                    probs = torch.softmax(head_b((feat.unsqueeze(0) - mu_b) / sd_b)[0], dim=-1)
                    p_s, p_d, p_m = float(probs[idx_sec].item()), float(probs[idx_data].item()), float(probs[idx_model].item())
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                p_watts_end = mon.sample_power_watts()
                p_watts = round((p_watts_start + p_watts_end) / 2.0, 2) if (p_watts_start is not None and p_watts_end is not None) else (p_watts_end if p_watts_end is not None else p_watts_start)
                peak_vram = max(p_start_vram, mon.sample_vram_mb())
                peak_ram = mon.sample_ram_mb()
                pred_fus = _waterfall_predict(p_s, p_d, p_m, t2_s, t2_d, t2_m)
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                ff.write(RoutingLogRecord(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    predicted_label=pred_fus,
                    model_name=f"{model_id}-fusion-mlp-wf",
                    quantization=spec.quantization,
                    adaptation_mode="encoder",
                    prompt_template_id=f"openjev_fusion_mlp_wf_{t2_s:.2f}_{t2_d:.2f}_{t2_m:.2f}",
                    machine_tag=machine_tag,
                    reasoning_effort=ReasoningEffort.OFF,
                    reasoning_tokens=0,
                    completion_tokens=1,
                    latency_ms=latency_ms,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_watts=p_watts,
                    raw_output=f"{pred_fus.value} (sec={p_s:.3f},data={p_d:.3f},mod={p_m:.3f})",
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
                ).model_dump_json() + "\n")
                if idx % 100 == 0:
                    time.sleep(0.5)
    finally:
        mon.shutdown()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cleanup_models:
        purge_hf_repo_and_orphaned_blobs(spec.hf_repo)

    return out_mlp, out_wf, out_fus


def evaluate_nli_3noul_and_fusion(
    *,
    model_id: str,
    calibration_jsonl: Path = Path("data/calibration_405.jsonl"),
    locked_test_jsonl: Path = Path("data/locked_test_945.jsonl"),
    primary_ground_truth_jsonl: Path = Path("data/ground_truth/ground_truth_qwen3.5_9b.jsonl"),
    seed: int = 42,
    max_gpu_temp_c: float = 75.0,
    resume_gpu_temp_c: float = 68.0,
    cleanup_models: bool = True,
) -> tuple[Path, Path]:
    """Single-load evaluator for NLI (0.8B/2B): Method 1 (3-noul WF) + Combined Option 2 (Fusion MLP+WF)."""
    import torch
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig

    spec = OPENJEV_SPECS[model_id]
    assert spec.kind == "nli", f"Expected nli spec, got {spec.kind}"
    cal_recs = read_dataset_jsonl(calibration_jsonl)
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

    load_kw: dict[str, Any] = {**sub_kw}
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

    model = AutoModelForSequenceClassification.from_pretrained(spec.hf_repo, **load_kw)
    if spec.quantization != "NF4":
        model.to(device)
    model.eval()
    backbone = getattr(model, model.base_model_prefix)
    score_head = getattr(model, "score", None)
    nli_template = getattr(model.config, "nli_template", None) or "Premise: {premise}\nHypothesis: {hypothesis}"
    tc = getattr(model.config, "get_text_config", lambda: model.config)()
    if getattr(tc, "pad_token_id", None) is None:
        tc.pad_token_id = tokenizer.pad_token_id

    out_noul = settings.machine_results_dir / f"{model_id}_{spec.quantization}_noul_cal_test.jsonl"
    out_fus = settings.machine_results_dir / f"{model_id}_{spec.quantization}_fusion_mlp_wf_test.jsonl"
    out_noul.parent.mkdir(parents=True, exist_ok=True)
    mon = HardwareMonitor(gpu_index=settings.fmos_gpu_index, poll_interval_ms=20)

    def _cool() -> None:
        temp = mon.sample_temp_c()
        if temp is not None and temp >= max_gpu_temp_c:
            while temp is not None and temp > resume_gpu_temp_c:
                time.sleep(3.0)
                temp = mon.sample_temp_c()

    def _extract_3nli_probes(rec: DatasetPromptRecord) -> tuple[torch.Tensor, list[float], int]:
        premise = format_encoder_input(rec).strip()
        h_list: list[torch.Tensor] = []
        p_ent_list: list[float] = []
        tot_toks = 0
        with torch.no_grad():
            for hyp in NLI_3NOUL_HYPOTHESES:
                txt = nli_template.format(premise=premise, hypothesis=hyp)
                inp = tokenizer(txt, truncation=True, max_length=spec.max_seq_len, return_tensors="pt").to(device)
                tot_toks += int(inp["input_ids"].shape[-1])
                out = backbone(**inp, use_cache=False)
                if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
                    h_raw = out.last_hidden_state[0, -1, :]
                else:
                    out_full = model(**inp, use_cache=False, output_hidden_states=True)
                    h_raw = out_full.hidden_states[-1][0, -1, :]
                h_list.append(h_raw.float())
                if score_head is not None and hasattr(score_head, "weight"):
                    s_logits = score_head(h_raw.to(score_head.weight.dtype)).float()
                else:
                    s_logits = model(**inp, use_cache=False).logits[0].float()
                p_ent = float(torch.softmax(s_logits, dim=-1)[1].item())
                p_ent_list.append(p_ent)
            p_t = torch.tensor(p_ent_list, dtype=torch.float32, device=device)
            feat = torch.cat([torch.cat(h_list, dim=0), p_t], dim=0)
        return feat, p_ent_list, tot_toks

    idx_sec = LABEL_TO_ID[Label4Class.SLOW_SECURITY_TRAP]
    idx_data = LABEL_TO_ID[Label4Class.SLOW_DATA_TRAP]
    idx_model = LABEL_TO_ID[Label4Class.SLOW_MODEL_TRAP]

    try:
        _, _, _ = _extract_3nli_probes(cal_recs[0])
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        cal_feats: list[torch.Tensor] = []
        cal_probs_3: list[list[float]] = []
        cal_y_list: list[int] = []
        for idx, rec in enumerate(cal_recs, start=1):
            _cool()
            feat, p_list, _ = _extract_3nli_probes(rec)
            cal_feats.append(feat.cpu())
            cal_probs_3.append(p_list)
            cal_y_list.append(LABEL_TO_ID[gt_map.get(rec.prompt_id, rec.expected_label)])
            if idx % 100 == 0:
                time.sleep(0.3)

        y_cal = torch.tensor(cal_y_list, dtype=torch.long)
        y_cal_np = y_cal.numpy()

        # Method 1: Tune thresholds on raw 3-probe entailment probabilities
        cal_p_np = np.array(cal_probs_3, dtype=np.float32)
        probs_4_m1 = np.zeros((len(cal_recs), 4), dtype=np.float32)
        probs_4_m1[:, idx_sec] = cal_p_np[:, 0]
        probs_4_m1[:, idx_data] = cal_p_np[:, 1]
        probs_4_m1[:, idx_model] = cal_p_np[:, 2]
        t1_s, t1_d, t1_m, m1_u, m1_f1 = _tune_softmax_waterfall(probs_4_m1, y_cal_np)
        print(f"[{model_id}] Method 1 (3-NLI probes) cal thresholds: t=({t1_s:.2f},{t1_d:.2f},{t1_m:.2f}) U={m1_u:.3f} F1={m1_f1:.4f}", flush=True)

        # Option 2: 5-fold OOF CV on fused [h_sec, h_data, h_model, p_sec, p_data, p_model] -> MLP + WF
        X_fus = torch.stack(cal_feats, dim=0)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_fus = np.zeros((len(cal_recs), 4), dtype=np.float32)
        for fold, (fold_tr, fold_oof) in enumerate(skf.split(X_fus.numpy(), y_cal_np)):
            inner = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed + fold)
            in_tr, in_va = next(inner.split(X_fus[fold_tr].numpy(), y_cal_np[fold_tr]))
            tr_i, va_i = fold_tr[in_tr], fold_tr[in_va]
            f_head, f_mu, f_sd, _ = _fit_mlp(
                X_fus[tr_i].to(device), y_cal[tr_i].to(device),
                X_fus[va_i].to(device), y_cal[va_i].to(device),
                seed=seed + fold, device=device,
            )
            with torch.no_grad():
                oof_fus[fold_oof] = torch.softmax(f_head((X_fus[fold_oof].to(device) - f_mu) / f_sd), dim=-1).cpu().numpy()

        t2_s, t2_d, t2_m, oof_u_f, oof_f1_f = _tune_softmax_waterfall(oof_fus, y_cal_np)
        print(f"[{model_id}] Option 2 Fusion OOF waterfall: t=({t2_s:.2f},{t2_d:.2f},{t2_m:.2f}) U={oof_u_f:.3f} F1={oof_f1_f:.4f}", flush=True)

        splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
        tr_idx, va_idx = next(splitter.split(X_fus.numpy(), y_cal_np))
        head_fus, mu_fus, sd_fus, vloss_fus = _fit_mlp(
            X_fus[tr_idx].to(device), y_cal[tr_idx].to(device),
            X_fus[va_idx].to(device), y_cal[va_idx].to(device),
            seed=seed, device=device,
        )
        print(f"[{model_id}] Option 2 Fusion MLP fitted (val_loss={vloss_fus:.4f})", flush=True)

        with out_noul.open("w", encoding="utf-8") as fn, out_fus.open("w", encoding="utf-8") as ff:
            for idx, rec in enumerate(test_recs, start=1):
                _cool()
                p_start_vram = mon.sample_vram_mb()
                p_watts_start = mon.sample_power_watts()
                t0 = time.perf_counter()

                feat, p_list, prompt_toks = _extract_3nli_probes(rec)
                with torch.no_grad():
                    probs_f = torch.softmax(head_fus((feat.unsqueeze(0) - mu_fus) / sd_fus)[0], dim=-1)
                    pf_s, pf_d, pf_m = float(probs_f[idx_sec].item()), float(probs_f[idx_data].item()), float(probs_f[idx_model].item())
                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                p_watts_end = mon.sample_power_watts()
                p_watts = round((p_watts_start + p_watts_end) / 2.0, 2) if (p_watts_start is not None and p_watts_end is not None) else (p_watts_end if p_watts_end is not None else p_watts_start)
                peak_vram = max(p_start_vram, mon.sample_vram_mb())
                peak_ram = mon.sample_ram_mb()
                expected_lbl = gt_map.get(rec.prompt_id, rec.expected_label)

                pred_m1 = _waterfall_predict(p_list[0], p_list[1], p_list[2], t1_s, t1_d, t1_m)
                pred_fus = _waterfall_predict(pf_s, pf_d, pf_m, t2_s, t2_d, t2_m)

                shared = dict(
                    prompt_id=rec.prompt_id,
                    split="test",
                    expected_label=expected_lbl,
                    quantization=spec.quantization,
                    machine_tag=machine_tag,
                    reasoning_effort=ReasoningEffort.OFF,
                    reasoning_tokens=0,
                    latency_ms=latency_ms,
                    peak_vram_mb=peak_vram,
                    peak_ram_mb=peak_ram,
                    gpu_power_watts=p_watts,
                    category_id=rec.category_id,
                    architecture_type=ArchitectureType.ENCODER,
                    backend="transformers",
                    fast_path_backbone="qwen3.5-9b",
                    secondary_traps=list(rec.secondary_traps),
                    prompt_tokens=prompt_toks,
                    cpu_offload_detected=False,
                    context_window=spec.max_seq_len,
                    kv_cache_quant="none",
                    seed=seed,
                )
                fn.write(RoutingLogRecord(
                    predicted_label=pred_m1,
                    model_name=f"{model_id}-noul-cal",
                    adaptation_mode="zero_shot",
                    prompt_template_id=f"openjev_3noul_t_{t1_s:.2f}_{t1_d:.2f}_{t1_m:.2f}",
                    completion_tokens=3,
                    tokens_per_sec=round(3000.0 / max(1e-3, latency_ms), 2),
                    raw_output=f"{pred_m1.value} (sec={p_list[0]:.3f},data={p_list[1]:.3f},mod={p_list[2]:.3f})",
                    **shared,
                ).model_dump_json() + "\n")
                ff.write(RoutingLogRecord(
                    predicted_label=pred_fus,
                    model_name=f"{model_id}-fusion-mlp-wf",
                    adaptation_mode="encoder",
                    prompt_template_id=f"openjev_fusion_mlp_wf_{t2_s:.2f}_{t2_d:.2f}_{t2_m:.2f}",
                    completion_tokens=1,
                    tokens_per_sec=round(1000.0 / max(1e-3, latency_ms), 2),
                    raw_output=f"{pred_fus.value} (sec={pf_s:.3f},data={pf_d:.3f},mod={pf_m:.3f})",
                    **shared,
                ).model_dump_json() + "\n")
                if idx % 100 == 0:
                    time.sleep(0.5)
    finally:
        mon.shutdown()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cleanup_models:
        purge_hf_repo_and_orphaned_blobs(spec.hf_repo)

    return out_noul, out_fus
