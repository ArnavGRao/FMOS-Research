# FMOS Routing Research: Open-Source Cascade vs. Local Quantized Router (Dual-GPU Team Plan)

100% open-source, zero-cloud-API-cost evaluation of **4-class FMOS routing** (`FAST`, `SLOW_DATA_TRAP`, `SLOW_MODEL_TRAP`, `SLOW_SECURITY_TRAP`) divided cleanly across two local GPUs using `llama.cpp` (`llama-server` / `llama-cli`) as the primary execution engine:

- **Partner A (`rtx3050_4gb` — NVIDIA RTX 3050, 4 GB VRAM / ~3.2 GB usable)**: Lightweight 0.8B–4B quantized routers (`FP16`–`Q2_K`, weight files strictly `< 2.7 GB`, actual `0.55–2.60 GB`), non-generative 4-class encoders (`DeBERTa-v3-small` 512-tok & `ModernBERT-base` 8,192-tok), 4-class QLoRA (`Qwen3-1.7B`, `Qwen3.5-2B`), dataset locking, schema validation, and joint evaluation.
- **Partner B (`rtx4060_8gb` — NVIDIA RTX 4060, 8 GB VRAM / ~7.2 GB usable)**: Open-source fast-path backbones (`Qwen3.5-9B` primary, `Gemma 4 E4B` secondary, `Ministral 3 8B Instruct` tertiary — text-only GGUFs without `mmproj`, `Q8_0` KV cache) for disjoint Tier-2 ground-truth batches (`seeds=[101..105]`) and Cascade 5-run replay batches (`seeds=[201..205]`), plus heavier 3B–9B routers (`3.0–6.4 GB` text-only weights).
- **Shared Cross-GPU Calibration Anchor**: Both machines run `Phi-4-mini-instruct (Q4_K_M)` on the exact same 100-prompt anchor subset (`data/anchor_100.jsonl`, `T=0`, `seed=42`) to verify 0% accuracy drift and normalize Partner A's RTX 3050 latencies onto Partner B's RTX 4060 reference GPU scale.

## Repository Layout (Section 6.1)

```text
fmos_routing_test_cases.jsonl   # Locked 1,350-prompt 4-class benchmark (50/cat x 27, 405 cal / 945 test, 100 anchor)
configs/
  fmos_4class.gbnf              # Strict 4-class grammar (Architecture 2)
  fmos_3trap.gbnf               # Strict 3-trap SLOW_* grammar (Architecture 1 post-disagreement)
  fmos_4class_json.gbnf         # Optional JSON grammar
  models_4gb.yaml               # Partner A (RTX 3050 4 GB) router & encoder manifest (< 2.7 GB weights)
  models_8gb.yaml               # Partner B (RTX 4060 8 GB) heavy router & anchor manifest (<= 6.4 GB weights)
  fast_path_models.yaml         # Partner B 3 text-only fast-path workers + disjoint seed config
  prompts.yaml                  # 3 zero-shot/few-shot prompt variations + SLOW_* 3-trap prompt
data/
  dataset_1350.jsonl            # Locked 1,350 prompts across all 27 categories (50/category)
  calibration_405.jsonl         # Locked 30% stratified Calibration/Training split (15/category, seed=42)
  locked_test_945.jsonl         # Locked 70% stratified Test split (35/category, untouched until final eval)
  anchor_100.jsonl              # 100-prompt Cross-GPU Anchor subset inside locked_test (19x4 + 8x3)
  manifest.json                 # SHA-256 checksums for all locked data & config files
  ground_truth/                 # Partner B pushes per-fast-path-model ground truth here:
                                #   ground_truth_qwen3.5_9b.jsonl
                                #   ground_truth_gemma4_e4b.jsonl
                                #   ground_truth_ministral3_8b.jsonl
src/
  harness/                      # Shared llama.cpp / Ollama wrappers, VRAM guard, Phase 0 schemas & validator, CLI
  cascade/                      # Architecture 1 offline replay evaluator (k=2, 3, 5) & Tier-2 graders
  router/                       # Architecture 2 4-class local router runner & trainers
  eval/                         # Unified Section 5 metrics, 4x4 confusion matrix, RTX 4060 anchor norm, Penalty U
results/raw/
  rtx3050_4gb/                  # Partner A hardware_profile.json & machine-tagged run logs
  rtx4060_8gb/                  # Partner B hardware_profile.json & machine-tagged run logs
```

## Git Branching & PR Workflow (Section 6.1)

- `main`: Protected; holds locked Phase 0 schemas, `data/` splits, `configs/` grammars/manifests, and merged code (`v1.0-contracts-locked` fork point).
- **Partner A (RTX 3050 4 GB)**: Develops on `feat/router-eval`, commits results under `results/raw/rtx3050_4gb/` on `runs/rtx3050`.
- **Partner B (RTX 4060 8 GB)**: Develops on `feat/cascade-fastpath`, commits results under `results/raw/rtx4060_8gb/` on `runs/rtx4060`.
- Every PR runs automated schema & checksum validation:
  ```bash
  .venv/bin/python -m src.harness validate
  .venv/bin/pytest -q
  ```

## Quick Commands

```bash
# Phase 0: Lock 1,350-prompt dataset splits, 100-prompt anchor, SHA-256 manifest & hardware_profile.json
.venv/bin/python -m src.harness lock-phase0

# Inspect hardware-divided model manifests
.venv/bin/python -m src.harness models --manifest-name 4gb
.venv/bin/python -m src.harness models --manifest-name 8gb
.venv/bin/python -m src.harness models --manifest-name fast_path

# Run strict pre-flight VRAM check before loading any local model
.venv/bin/python -m src.harness preflight --model-id phi-4-mini-instruct --quant Q4_K_M

# Validate locked configs, splits, and all raw JSONL result files
.venv/bin/python -m src.harness validate
```
