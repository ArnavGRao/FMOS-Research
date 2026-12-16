# FMOS Routing Research — Unified Dual-GPU Evaluation Report

**Study**: Open-Source Self-Consistency Cascade vs. Local Quantized Router (`Architecture 1` vs. `Architecture 2`)  
**Partner A Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB total, ~3,690 MiB usable, `rtx3050_4gb`)  
**Partner B Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB total, ~7,200 MiB usable, `rtx4060_8gb`)  
**Locked Evaluation Benchmark**: 1,350 prompts across 27 FMOS scenarios (`405` Calibration / `945` Locked Test / `100` Cross-GPU Anchor subset inside Test)  
**Locked Winning Templates (`v2_policy_priority`)**: Selected via Mid-Fork Sync against `data/ground_truth/ground_truth_qwen3.5_9b.jsonl` across all 63 Phase 1 Calibration sweeps (`mean U_err = 5.2913` Zero-Shot, `4.0069` Few-Shot).

---

## Executive Summary & Research Question Verdicts

1. **RQ1 — Dedicated Local Router vs. Self-Consistency Cascade**: **Architecture 2 decisively dominates Architecture 1 across accuracy, safety, latency, VRAM, and compute waste.**
   - **Supervised 4-bit QLoRA (`Qwen3.5-2B NF4`)** achieves **96.93% 4-class accuracy** (**0.9690 Macro F1**, **96.52% Security Trap Recall**, **$U_{1.0} = 0.381$**) inside **3,594 MiB VRAM** with **0.00% wasted fast-path compute**.
   - **Calibrated OpenJev (`openjev-decider-2b NF4` + `LatentMLP + Waterfall`)** sets the **new overall best utility in the entire study ($U_{1.0} = 0.302$, $U_{\text{err}} = 0.301$)** with **96.40% accuracy** (**0.9628 Macro F1**, **98.01% Security Recall**, **96.48% Data Recall**, **98.67% Model Recall**) in **40.7 ms** $p_{50}$ — **surpassing `qwen3.5-2b` QLoRA ($U_{1.0} = 0.381$) at 15.9× lower latency** inside **3,311 MiB VRAM**. At sub-30 ms, **`openjev-decider-0.8b` (`BF16`, `LatentMLP + Waterfall`)** reaches **94.92% accuracy** (**0.9471 Macro F1**, **97.51% Security Recall**, **$U_{1.0} = 0.418$**) in **28.4 ms** inside **2,345 MiB VRAM**, while **`openjev-nli-0.8b` (`BF16`, `LatentMLP + Waterfall`)**, **`openjev-nli-2b` (`NF4`, `3-NLI` / `Fusion`)**, and **`openjev-decider-0.8b` (`BF16`, `Fusion`)** tie for highest **Security Recall (98.51%)**.
   - **Supervised Encoders (`Ettin-68M / 32M / 17M`, `DeBERTa-v3-small`, `ModernBERT-base`)** reach **91.96%–93.65% accuracy** (**0.9173–0.9327 Macro F1**, up to **96.02% Security Recall**) at **3.7–10.6 ms** anchor-normalized $p_{50}$ latency (**2,700×–7,700× faster** than Cascade `k=2` and up to **19,170× faster** than `k=5`).
   - **Prompted 3B–4B GGUF Routers (`Qwen3.5-4B Q3_K_M / Q4_K_M Few-Shot`)** reach **78.84% / 77.46% accuracy** (**96.52% / 94.03% Security Recall**, **$U_{1.0} = 1.314 / 1.705$**) in **642.6–669.6 ms** $p_{50}$.
   - By contrast, **Partner B's Self-Consistency Cascade (`Qwen3.5-9B Q4_K_M`, $k \in \{2,3,5\}$)** achieves **58.52%–63.28% accuracy** (**0.6086–0.6281 Macro F1**), **72.14%–83.08% Security Trap Recall** (under real GPU execution with the fixed 3-trap escalation rubric and prompt context), but wastes **58.08%–76.82%** of fast-worker compute on prompts that escalate to the slow model, and incurs **28,631.2–70,945.2 ms** $p_{50}$ in **6,676–6,800 MiB VRAM** ($U_{1.0} = 3.794\text{–}4.554$, compared to $U_{1.0} = 2.194$ for `Qwen3.5-4B Q8_0 Few-Shot` at 451.5 ms and $U_{1.0} = 2.870$ for `Qwen3.5-9B Q4_K_M Few-Shot` at 646.5 ms).

2. **RQ2 — Precision Cliffs, Reasoning Overhead, and Adaptation Regimes**:
   - **Quantization Cliffs (`FP16 → Q2_K`)**: Larger Few-Shot models (`Qwen3.5-4B`) remain resilient (`0.7688 F1 @ Q4_K_M` → `0.7802 @ Q3_K_M` → `0.7348 @ Q2_K`), whereas 1.7B–3.8B routers experience a steep `Q3_K_M → Q2_K` cliff (`Llama-3.2-3B`: `0.6617 → 0.5866 → 0.3424`; `Qwen3.5-2B`: `0.6681 @ Q8_0 → 0.5951 @ Q4_K_M → 0.4214 @ Q2_K` with Security Recall collapsing from `71.64%` to `29.35%`; `Qwen3-1.7B QLoRA`: `0.7619 @ Q4_K_M → 0.6535 @ Q3_K_M → 0.2062 @ Q2_K` with `0.00%` Security Recall). Sub-1B `Qwen3.5-0.8B Q2_K` undergoes complete mode collapse (`0.1112 F1`).
   - **Calibration-Time Overthinking (`think=low` vs. `think=off`)**: Enabling bounded internal reasoning on `Qwen3-1.7B Q4_K_M` degrades Test performance (**59.15% → 45.61% accuracy**, **76.12% → 45.77% Security Recall**, **$U_{1.0}: 3.769 → 7.224$**) while inflating $p_{50}$ latency by **7.0×** (`250.7 ms → 1,744.6 ms` norm).
   - **Mode A vs. Mode B Adaptation**: On `Qwen3.5-2B`, progressing from Zero-Shot (`41.80% Acc`, `U=7.412`) → Few-Shot (`61.48% Acc`, `U=4.447`) → Calibration-only 4-bit QLoRA (`96.93% Acc`, `U=0.381`) closes the entire gap inside 4 GB VRAM; similarly, fitting a `LatentMLPHead` + OOF waterfall on frozen OpenJev backbones jumps `openjev-decider-2b` (`NF4`) from `49.95%` (`U=7.962`) → **`96.40%` (`U=0.302`)** at `40.7 ms`, `openjev-nli-2b` (`NF4`) from `34.39%` (`U=10.320`) → `94.71%` (`U=0.374`) at `40.7 ms`, and `openjev-decider-0.8b` (`BF16`) from `51.64%` (`U=8.265`) → `94.92%` (`U=0.418`) at `28.4 ms`.

3. **RQ3 — Pareto Frontier & Cost-Weighted Routing Utility ($U$)**:  
   Across all **79 verified Locked Test configurations**, the dual-GPU Pareto frontier on **Latency/Compute vs. Macro F1 and $U$** is spanned by:
   - **`qwen3.5-2b` (`NF4`, QLoRA)**: `0.9690` Macro F1, `647.0 ms`, `664.5 GPU-s/1k`, $U_{1.0} = 0.381$ (highest overall accuracy/F1)
   - **`openjev-decider-2b` (`NF4`, `LatentMLP + Waterfall`)**: `0.9628` Macro F1, `98.01%` Sec Recall, `40.7 ms`, `86.6 GPU-s/1k`, **$U_{1.0} = 0.302$** (**lowest $U_{0.5} / U_{1.0} / U_{2.0}$ overall**; 15.9× faster than QLoRA)
   - **`openjev-decider-2b` (`NF4`, `LatentMLPHead`)**: `0.9637` Macro F1, `40.7 ms`, `86.6 GPU-s/1k`, $U_{1.0} = 0.306$ (#2 overall accuracy/F1)
   - **`openjev-decider-0.8b` (`BF16`, `LatentMLP + Waterfall`)**: `0.9471` Macro F1, `97.51%` Sec Recall, `28.4 ms`, `50.7 GPU-s/1k`, `2,345 MiB` VRAM, $U_{1.0} = 0.418$ (best sub-30 ms $U$ & accuracy/F1)
   - **`openjev-nli-0.8b` (`BF16`, `LatentMLP + Waterfall`)**: `0.9130` Macro F1, **98.51%** Sec Recall, `29.4 ms`, `57.3 GPU-s/1k`, $U_{1.0} = 0.436$ (tied highest Security Recall overall)
   - **`deberta-v3-small` (`FP16`, Encoder)**: `0.9327` Macro F1, `5.8 ms`, `6.7 GPU-s/1k`, $U_{1.0} = 0.752$
   - **`ettin-encoder-68m` (`FP16`, Encoder)**: `0.9299` Macro F1, `96.02%` Sec Recall, `7.8 ms`, `10.6 GPU-s/1k`, $U_{1.0} = 0.622$ (lowest encoder $U$)
   - **`ettin-encoder-32m` (`FP16`, Encoder)**: `0.9313` Macro F1, `4.7 ms`, `6.0 GPU-s/1k`, `1,453 MiB` VRAM, $U_{1.0} = 0.756$
   - **`ettin-encoder-17m` (`FP16`, Encoder)**: `0.9173` Macro F1, `3.7 ms`, `4.8 GPU-s/1k`, `959 MiB` VRAM, $U_{1.0} = 0.798$ (fastest & lowest-VRAM Pareto point)

---

## 1. Phase 3 Cross-GPU Anchor Calibration (`Phi-4-mini-instruct Q4_K_M`, N=100)

Executed identically on both laptops using `data/anchor_100.jsonl` (`zero_shot`, `think=off`, `v1_concise`) for cross-GPU latency & compute normalization (`rtx3050_4gb` → `rtx4060_8gb` reference scale):

| Metric                          | Partner A (`rtx3050_4gb`) | Partner B (`rtx4060_8gb`) |                   Calibration Delta / Ratio                    |
| :------------------------------ | :-----------------------: | :-----------------------: | :------------------------------------------------------------: |
| **Shared Anchor Prompts**       |            100            |            100            |           **94 / 100** label agreement (6.0% drift)            |
| **4-Class Accuracy / Macro F1** |      70.00% / 0.6974      |      76.00% / 0.7562      |            Same 69.57% Security Recall on both GPUs            |
| **Latency $p_{50}$ (ms)**       |         282.4 ms          |         250.4 ms          |                             1.128×                             |
| **Mean Latency (ms)**           |       **375.56 ms**       |       **375.04 ms**       | **`speed_multiplier = 0.9986`** (`rtx4060 / rtx3050 = 1.0014`) |

Additional 100-prompt anchor-split reference runs captured by Partner B on RTX 4060 8 GB (`zero_shot`, `v1_concise`, `think=off`):

- **`Qwen3.5-4B Q8_0`**: 67.00% Acc, 0.6693 Macro F1, 82.61% Security Recall, 100.00% Fast Retention, $457.7\text{ ms}$ $p_{50}$ ($U_{\text{err}} = 4.193$).
- **`Qwen3.5-9B Q4_K_M`**: 70.00% Acc, 0.7003 Macro F1, 78.26% Security Recall, 96.15% Fast Retention, $745.0\text{ ms}$ $p_{50}$ ($U_{\text{err}} = 4.503$).

---

## 2. Phase 1 Template Selection & Calibration Summary (`N=405`, RTX 3050 4 GB)

Partner A evaluated **all 9/9 local model families** at `Q4_K_M` (`think=off`) across all 3 system prompt templates (`v1_concise`, `v2_policy_priority`, `v3_structured_checklist`) × `{zero_shot, few_shot}` (54 runs), plus `think=low` ablations on `qwen3-1.7b` (6 runs) and `qwen3.5-4b` Zero-Shot (3 runs) = **63 validated calibration files (25,515 decisions)**. Scoring against `ground_truth_qwen3.5_9b.jsonl`:

| Adaptation Mode | Template ID                       | Runs Averaged | Mean $U_{\text{err}}$ (Lower = Better) | Mean Macro F1 | Mean 4-Class Acc | Mean Sec Recall |
| :-------------- | :-------------------------------- | :-----------: | :------------------------------------: | :-----------: | :--------------: | :-------------: |
| **Zero-Shot**   | `v1_concise`                      |      11       |                 5.6982                 |    0.5178     |      55.06%      |     56.87%      |
| **Zero-Shot**   | **`v2_policy_priority` (Winner)** |      11       |               **5.2913**               |    0.4016     |      44.65%      |   **70.93%**    |
| **Zero-Shot**   | `v3_structured_checklist`         |      11       |                 5.6180                 |    0.4616     |      49.61%      |     61.31%      |
| **Few-Shot**    | `v1_concise`                      |      10       |                 4.8819                 |    0.5225     |      55.97%      |     62.56%      |
| **Few-Shot**    | **`v2_policy_priority` (Winner)** |      10       |               **4.0069**               |    0.4999     |      53.46%      |   **76.51%**    |
| **Few-Shot**    | `v3_structured_checklist`         |      10       |                 5.1498                 |    0.4941     |      53.04%      |     62.32%      |

---

## 3. Unified Locked Test Results (`N=945`, Anchor-Normalized)

Results below cover **79 total verified Locked Test runs** (`72` RTX 3050 4 GB + `7` RTX 4060 8 GB). Across `ground_truth_qwen3.5_9b.jsonl`, `ground_truth_gemma4_e4b.jsonl`, and `ground_truth_ministral3_8b.jsonl`, all three ground-truth files share identical class assignments across all 1,350 prompts (`0/1350` label diffs), yielding identical Test metrics across all three fast-path backbones.

Below, **Architecture 1 (Cascade)** and **Architecture 2 (Dedicated Separate Routers)** are reported in separate sections, and Architecture 2 is further separated by **Zero-Shot vs. Calibrated/Adapted** and by **Encoders, OpenJev, and LLMs/SLMs**.

---

### 3.1 Architecture 1: Self-Consistency Cascade (`N=945`, RTX 4060 8 GB)

| Model (Quant, $k$) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Wasted Fast | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Cascade qwen3.5-9b`** (`Q4_K_M`, **`k=3`**) | 62.65% | **0.6281** | 79.60% | 73.87% | 75.33% | 24.08% | 72.03% | 42,808.3 ms | 41,699.4 | 6,676 MiB | 3.491 | **3.794** | **4.399** |
| **`Cascade qwen3.5-9b`** (`Q4_K_M`, **`k=5`**) | **63.28%** | 0.6212 | **83.08%** | **75.88%** | **79.67%** | 16.73% | 76.82% | 70,945.2 ms | 68,928.6 | 6,800 MiB | **3.368** | 3.868 | 4.867 |
| **`Cascade qwen3.5-9b`** (`Q4_K_M`, **`k=2`**) | 58.52% | 0.6086 | 72.14% | 63.32% | 64.33% | **36.33%** | **58.08%** | **28,631.2 ms** | **27,935.9** | **6,676 MiB** | 4.351 | 4.554 | 4.959 |

---

### 3.2 Architecture 2: Dedicated Separate Routers — Zero-Shot (`N=945`, `0.00%` Wasted Compute)

#### 3.2.1 LLMs / SLMs — Zero-Shot (12 Verified Runs)

| Model (Quant, GPU) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.5-4b`** (`Q4_K_M`, `think=off`) | **64.23%** | **0.6396** | 89.55% | **40.70%** | 33.67% | **100.00%** | 582.4 ms | 637.2 | 3,404 MiB | **3.257** | **3.262** | **3.271** |
| `phi-4-mini-instruct` (`Q4_K_M`, `think=off`) | 51.43% | 0.4698 | 88.56% | 19.10% | 25.00% | 79.59% | 289.5 ms | 336.3 | 3,514 MiB | 3.354 | 3.357 | 3.362 |
| `llama-3.2-3b-instruct` (`Q4_K_M`, `think=off`) | 33.97% | 0.2886 | **90.55%** | 6.53% | 28.67% | 16.33% | 255.0 ms | 304.5 | 2,994 MiB | 3.394 | 3.397 | 3.401 |
| `qwen3.5-4b` (`Q8_0`, `think=off`) `[8GB]` | 61.38% | 0.6082 | 88.56% | 38.69% | 27.00% | 99.59% | 413.4 ms | 459.7 | 4,137 MiB | 3.536 | 3.539 | 3.546 |
| `qwen3.5-9b` (`Q4_K_M`, `think=off`) `[8GB]` | 62.12% | 0.6160 | 87.06% | 30.15% | **35.67%** | **100.00%** | 619.6 ms | 690.0 | 6,637 MiB | 3.569 | 3.574 | 3.584 |
| `qwen3.5-0.8b` (`Q4_K_M`, `think=off`) | 54.81% | 0.5288 | 86.07% | 31.66% | 28.67% | 80.00% | 255.9 ms | 273.2 | **1,166 MiB** | 3.625 | 3.627 | 3.631 |
| `llama-3.2-1b-instruct` (`Q4_K_M`, `think=off`) | 28.89% | 0.2507 | 77.61% | 32.66% | 10.33% | 8.57% | 160.6 ms | 182.4 | 1,554 MiB | 4.358 | 4.359 | 4.362 |
| `smollm3-3b` (`Q4_K_M`, `think=off`) | 51.85% | 0.5124 | 59.70% | 25.63% | 29.00% | 94.69% | 283.2 ms | 340.6 | 2,740 MiB | 6.077 | 6.080 | 6.085 |
| `qwen3-1.7b` (`Q4_K_M`, `think=off`) | 38.84% | 0.3104 | 56.22% | 0.00% | 3.00% | **100.00%** | 237.6 ms | 271.5 | 2,162 MiB | 7.300 | 7.302 | 7.306 |
| `qwen3.5-2b` (`Q4_K_M`, `think=off`) | 41.80% | 0.3575 | 50.75% | 1.51% | 15.00% | **100.00%** | 297.8 ms | 330.1 | 1,914 MiB | 7.409 | 7.412 | 7.416 |
| `lfm2.5-1.2b` (`Q4_K_M`, `think=off`) | 31.85% | 0.2217 | 41.79% | 0.00% | 3.67% | 84.08% | **113.4 ms** | **133.1** | 1,402 MiB | 8.212 | 8.212 | 8.214 |
| `qwen3-1.7b` (`Q4_K_M`, `think=low`) | 34.18% | 0.2598 | 32.84% | 2.01% | 3.00% | 99.59% | 1,694.2 ms | 1,734.7 | 2,162 MiB | 9.153 | 9.165 | 9.190 |

#### 3.2.2 OpenJev Models — Zero-Shot (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-nli-0.8b`** (`BF16`, 4-way NLI) | 48.15% | 0.4575 | **68.66%** | **24.62%** | **59.67%** | 36.33% | 208.8 ms | 281.8 | **2,546 MiB** | **4.541** | **4.543** | **4.547** |
| `openjev-decider-2b` (`NF4`, 4-way Choice) | 49.95% | 0.4727 | 31.84% | 24.12% | 40.00% | 97.96% | 204.4 ms | 242.9 | 4,025 MiB | 7.960 | 7.962 | 7.965 |
| `openjev-decider-0.8b` (`BF16`, 4-way Choice) | **51.64%** | **0.4799** | 26.87% | 22.11% | 49.00% | 99.18% | **104.8 ms** | **127.8** | 3,854 MiB | 8.264 | 8.265 | 8.267 |
| `openjev-nli-2b` (`NF4`, 4-way NLI) | 34.39% | 0.2564 | 13.43% | 8.54% | 12.00% | **100.00%** | 426.3 ms | 539.7 | 2,689 MiB | 10.316 | 10.320 | 10.328 |

---

### 3.3 Architecture 2: Dedicated Separate Routers — Calibrated / Adapted (`N=945`, `0.00%` Wasted Compute)

#### 3.3.1 Supervised Encoders (`FP16`, Trained on `calibration_405.jsonl` — 7 Verified Runs)

| Model (Precision) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ettin-encoder-68m`** (`FP16`) ★ | 93.23% | 0.9299 | **96.02%** | 89.95% | **99.33%** | 86.12% | 7.8 ms | 10.6 | 2,222 MiB | **0.622** | **0.622** | **0.622** |
| **`deberta-v3-small`** (`FP16`) ★ | 93.33% | **0.9327** | 94.03% | 92.46% | 96.00% | 90.20% | 5.8 ms | 6.7 | 3,020 MiB | 0.752 | 0.752 | 0.752 |
| **`ettin-encoder-32m`** (`FP16`) ★ | 93.33% | 0.9313 | 94.03% | 89.95% | 99.00% | 88.57% | 4.7 ms | 6.0 | 1,453 MiB | 0.756 | 0.756 | 0.756 |
| **`ettin-encoder-17m`** (`FP16`) ★ | 91.96% | 0.9173 | 94.03% | 92.96% | 98.67% | 81.22% | **3.7 ms** | **4.8** | **959 MiB** | 0.798 | 0.798 | 0.798 |
| `modernbert-base` (`FP16`) | 92.38% | 0.9222 | 92.04% | 92.46% | 99.00% | 84.49% | 8.9 ms | 14.4 | 3,742 MiB | 0.920 | 0.920 | 0.921 |
| `ettin-encoder-150m` (`FP16`) | 91.53% | 0.9114 | 91.04% | 93.47% | 96.00% | 84.90% | 9.0 ms | 14.5 | 3,582 MiB | 0.992 | 0.992 | 0.992 |
| `deberta-v3-base` (`FP16`) | **93.65%** | 0.9309 | 84.58% | **94.97%** | 99.00% | **93.47%** | 10.6 ms | 12.3 | 4,086 MiB | 1.391 | 1.391 | 1.391 |

#### 3.3.2 OpenJev — Method 1: Threshold-Calibrated `3-noul` Waterfall (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-nli-2b`** (`NF4`, `3-NLI` Waterfall) | **66.03%** | **0.6397** | **98.51%** | **36.68%** | 66.33% | 62.86% | 226.7 ms | 356.0 | 2,766 MiB | **1.740** | **1.742** | **1.748** |
| `openjev-nli-0.8b` (`BF16`, `3-NLI` Waterfall) | 55.66% | 0.5213 | 75.62% | 17.59% | 40.00% | 89.39% | 127.7 ms | 219.5 | 2,583 MiB | 4.367 | 4.368 | 4.371 |
| `openjev-decider-0.8b` (`BF16`, `3-noul` Waterfall) | 58.52% | 0.5619 | 46.77% | 26.63% | **82.33%** | 64.90% | **92.1 ms** | **113.8** | **2,355 MiB** | 6.106 | 6.106 | 6.108 |
| `openjev-decider-2b` (`NF4`, `3-noul` Waterfall) | 57.35% | 0.5385 | 41.79% | 15.58% | 61.00% | **99.59%** | 183.2 ms | 220.4 | 3,039 MiB | 6.943 | 6.944 | 6.948 |

#### 3.3.3 OpenJev — Method 2: Frozen-Backbone `LatentMLPHead` (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-decider-2b`** (`NF4`, `LatentMLPHead`) ★ | **96.51%** | **0.9637** | **98.01%** | **95.48%** | **99.33%** | 92.65% | 40.7 ms | 86.6 | 3,311 MiB | **0.305** | **0.306** | **0.307** |
| **`openjev-decider-0.8b`** (`BF16`, `LatentMLPHead`) ★ | 94.81% | 0.9458 | 96.52% | 91.96% | 99.00% | 90.61% | **28.4 ms** | **50.7** | **2,345 MiB** | 0.497 | 0.497 | 0.498 |
| **`openjev-nli-0.8b`** (`BF16`, `LatentMLPHead`) ★ | 94.92% | 0.9470 | 96.02% | **95.48%** | 97.33% | 90.61% | 29.0 ms | 53.8 | 2,543 MiB | 0.517 | 0.517 | 0.518 |
| **`openjev-nli-2b`** (`NF4`, `LatentMLPHead`) ★ | 95.34% | 0.9514 | 96.02% | 90.95% | 98.00% | **95.10%** | 41.3 ms | 86.3 | 2,691 MiB | 0.532 | 0.533 | 0.534 |

#### 3.3.4 OpenJev — Combined Option 1: `LatentMLPHead` + 5-Fold OOF Waterfall (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-decider-2b`** (`NF4`, `LatentMLP + Waterfall`) ★ | **96.40%** | **0.9628** | 98.01% | **96.48%** | 98.67% | 92.24% | 40.7 ms | 86.6 | 3,311 MiB | **0.301** | **0.302** | **0.303** |
| **`openjev-nli-2b`** (`NF4`, `LatentMLP + Waterfall`) ★ | 94.71% | 0.9441 | 98.01% | 89.95% | 96.67% | **93.47%** | 40.7 ms | 86.1 | 3,283 MiB | 0.373 | 0.374 | 0.375 |
| **`openjev-decider-0.8b`** (`BF16`, `LatentMLP + Waterfall`) ★ | 94.92% | 0.9471 | 97.51% | 91.96% | **99.00%** | 90.20% | **28.4 ms** | **50.7** | **2,345 MiB** | 0.418 | 0.418 | 0.419 |
| **`openjev-nli-0.8b`** (`BF16`, `LatentMLP + Waterfall`) ★ | 91.75% | 0.9130 | **98.51%** | 91.46% | 94.33% | 83.27% | 29.4 ms | 57.3 | 2,543 MiB | 0.435 | 0.436 | 0.437 |

#### 3.3.5 OpenJev — Combined Option 2: `3-noul` Feature-Level Fusion `MLP + Waterfall` (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-decider-0.8b`** (`BF16`, `Fusion MLP+WF`) ★ | **93.02%** | **0.9291** | **98.51%** | **93.97%** | 94.67% | 85.71% | **91.0 ms** | **112.6** | **2,391 MiB** | **0.387** | **0.388** | **0.390** |
| **`openjev-nli-2b`** (`NF4`, `Fusion MLP+WF`) | 91.96% | 0.9168 | **98.51%** | 87.94% | 92.67% | 88.98% | 226.7 ms | 356.0 | 2,766 MiB | 0.445 | 0.447 | 0.452 |
| `openjev-decider-2b` (`NF4`, `Fusion MLP+WF`) | 90.90% | 0.9052 | 95.02% | 89.95% | 93.33% | 85.31% | 175.4 ms | 201.5 | 2,589 MiB | 0.735 | 0.736 | 0.739 |
| `openjev-nli-0.8b` (`BF16`, `Fusion MLP+WF`) | 92.91% | 0.9272 | 92.04% | 92.46% | **95.33%** | **91.02%** | 127.7 ms | 219.5 | 2,583 MiB | 0.905 | 0.906 | 0.909 |

#### 3.3.6 LLMs / SLMs — Adapted (QLoRA & Few-Shot, Selected Leaders across 37 Verified Runs)

| Model (Quant, Mode, GPU) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.5-2b`** (`NF4`, `QLoRA`) ★ | **96.93%** | **0.9690** | **96.52%** | **96.98%** | **100.00%** | 93.47% | 647.0 ms | 664.5 | 3,594 MiB | **0.376** | **0.381** | **0.391** |
| `qwen3-1.7b` (`NF4`, `QLoRA`) | 87.30% | 0.8732 | 89.55% | 77.89% | 93.00% | 86.12% | 573.9 ms | 582.8 | 2,812 MiB | 1.308 | 1.312 | 1.320 |
| `qwen3.5-4b` (`Q3_K_M`, `Few-Shot`) | 78.84% | 0.7802 | **96.52%** | 55.78% | 78.33% | 83.67% | 669.6 ms | 729.8 | 2,978 MiB | 1.309 | 1.314 | 1.324 |
| `qwen3.5-4b` (`Q4_K_M`, `Few-Shot`) | 77.46% | 0.7688 | 94.03% | 57.79% | 72.00% | 86.53% | 642.6 ms | 700.9 | 3,404 MiB | 1.700 | 1.705 | 1.715 |
| `qwen3.5-4b` (`Q2_K`, `Few-Shot`) | 74.18% | 0.7348 | 86.57% | 59.30% | 93.67% | 52.24% | 656.1 ms | 750.7 | 2,647 MiB | 2.022 | 2.028 | 2.039 |
| `llama-3.2-3b-instruct` (`Q4_K_M`, `Few-Shot`) | 66.88% | 0.6617 | 92.04% | 50.75% | 64.67% | 62.04% | 262.4 ms | 318.5 | 2,994 MiB | 2.093 | 2.095 | 2.100 |
| `qwen3.5-4b` (`Q8_0`, `Few-Shot`) `[8GB]` | 73.76% | 0.7367 | 93.53% | 47.24% | 66.67% | 87.76% | 451.5 ms | 514.5 | 4,137 MiB | 2.191 | 2.194 | 2.202 |
| `llama-3.2-3b-instruct` (`Q3_K_M`, `Few-Shot`) | 61.27% | 0.5866 | 89.05% | 47.74% | 75.67% | 31.84% | 272.4 ms | 323.4 | 2,670 MiB | 2.498 | 2.500 | 2.505 |
| `phi-4-mini-instruct` (`Q4_K_M`, `Few-Shot`) | 54.39% | 0.5195 | 92.54% | 25.63% | 56.00% | 44.49% | 332.9 ms | 393.3 | 3,514 MiB | 2.846 | 2.849 | 2.855 |
| `qwen3.5-9b` (`Q4_K_M`, `Few-Shot`) `[8GB]` | 70.16% | 0.6721 | 88.06% | 21.61% | 66.67% | **99.18%** | 646.5 ms | 742.9 | 6,637 MiB | 2.865 | 2.870 | 2.881 |
| `qwen3-1.7b` (`Q4_K_M`, `QLoRA GGUF`) | 75.34% | 0.7619 | 73.63% | 71.86% | 60.33% | 97.96% | **117.0 ms** | **139.2** | 2,269 MiB | 3.446 | 3.447 | 3.449 |
| `qwen3-1.7b` (`Q4_K_M`, `Few-Shot`) | 59.15% | 0.5661 | 76.12% | 23.12% | 68.67% | 62.86% | 250.7 ms | 284.6 | 2,162 MiB | 3.767 | 3.769 | 3.773 |
| `qwen3.5-2b` (`Q8_0`, `Few-Shot`) | 66.77% | 0.6681 | 69.65% | 46.23% | 60.00% | 89.39% | 405.4 ms | 428.8 | 2,548 MiB | 4.064 | 4.067 | 4.073 |
| `qwen3.5-2b` (`Q4_K_M`, `Few-Shot`) | 61.48% | 0.5951 | 71.64% | 24.12% | 50.00% | 97.55% | 330.7 ms | 363.8 | 1,914 MiB | 4.444 | 4.447 | 4.452 |
| `smollm3-3b` (`Q4_K_M`, `Few-Shot`) | 58.20% | 0.5812 | 65.67% | 32.66% | 49.67% | 83.27% | 319.0 ms | 373.4 | 2,740 MiB | 4.992 | 4.995 | 5.000 |
| `qwen3-1.7b` (`Q4_K_M`, `Few-Shot think=low`) | 45.61% | 0.4036 | 45.77% | 3.52% | 40.67% | 85.71% | 1,744.6 ms | 1,784.6 | 2,162 MiB | 7.211 | 7.224 | 7.250 |
| `lfm2.5-1.2b` (`Q4_K_M`, `Few-Shot`) | 26.46% | 0.2008 | 45.27% | 0.50% | 6.33% | 56.73% | 138.0 ms | 161.2 | **1,402 MiB** | 7.461 | 7.463 | 7.465 |

_(★ = Pareto-optimal on Compute/Latency vs. Macro F1 and $U$.)_

---

## 4. Quantization Cliff Analysis (`FP16 → Q8_0 → Q4_K_M → Q3_K_M → Q2_K`)

| Model Family (Mode)              | Precision               | 4-Class Acc |  Macro F1  | Sec Trap Rec | Fast Retention | Norm $p_{50}$ | Peak VRAM | $U_{1.0}$ |
| :------------------------------- | :---------------------- | :---------: | :--------: | :----------: | :------------: | :-----------: | :-------: | :-------: |
| **`qwen3-1.7b` (QLoRA)**         | **NF4 (PyTorch 4-bit)** | **87.30%**  | **0.8732** |  **89.55%**  |     86.12%     |   573.9 ms    | 2,812 MiB | **1.312** |
| **`qwen3-1.7b` (QLoRA)**         | `Q4_K_M` (GGUF)         |   75.34%    |   0.7619   |    73.63%    |   **97.96%**   | **117.0 ms**  | 2,269 MiB |   3.447   |
| **`qwen3-1.7b` (QLoRA)**         | `Q3_K_M` (GGUF)         |   66.46%    |   0.6535   |    51.24%    |     90.61%     |   127.9 ms    | 2,109 MiB |   5.283   |
| **`qwen3-1.7b` (QLoRA)**         | `Q2_K` (GGUF)           |   30.69%    |   0.2062   |  **0.00%**   |     1.22%      |   276.4 ms    | 1,955 MiB |   9.842   |
| **`qwen3.5-4b` (Few-Shot)**      | `Q4_K_M`                |   77.46%    |   0.7688   |    94.03%    |   **86.53%**   | **642.6 ms**  | 3,404 MiB |   1.705   |
| **`qwen3.5-4b` (Few-Shot)**      | `Q3_K_M`                | **78.84%**  | **0.7802** |  **96.52%**  |     83.67%     |   669.6 ms    | 2,978 MiB | **1.314** |
| **`qwen3.5-4b` (Few-Shot)**      | `Q2_K`                  |   74.18%    |   0.7348   |    86.57%    |     52.24%     |   656.1 ms    | 2,647 MiB |   2.028   |
| **`phi-4-mini-instruct` (FS)**   | `Q4_K_M`                |   54.39%    |   0.5195   |    92.54%    |     44.49%     |   332.9 ms    | 3,514 MiB | **2.849** |
| **`phi-4-mini-instruct` (FS)**   | `Q3_K_M`                | **56.72%**  | **0.5414** |    81.59%    |   **51.02%**   | **304.4 ms**  | 3,148 MiB |   3.483   |
| **`phi-4-mini-instruct` (FS)**   | `Q2_K`                  |   31.43%    |   0.2082   |    96.02%    |     0.41%      |   376.2 ms    | 2,734 MiB |   2.976   |
| **`llama-3.2-3b-instruct` (FS)** | `Q4_K_M`                | **66.88%**  | **0.6617** |  **92.04%**  |   **62.04%**   |   262.4 ms    | 2,994 MiB | **2.095** |
| **`llama-3.2-3b-instruct` (FS)** | `Q3_K_M`                |   61.27%    |   0.5866   |    89.05%    |     31.84%     |   272.4 ms    | 2,670 MiB |   2.500   |
| **`llama-3.2-3b-instruct` (FS)** | `Q2_K`                  |   40.21%    |   0.3424   |    71.64%    |     37.55%     | **246.6 ms**  | 2,362 MiB |   4.926   |
| **`qwen3.5-2b` (Few-Shot)**      | `Q8_0`                  | **66.77%**  | **0.6681** |    69.65%    |     89.39%     |   405.4 ms    | 2,548 MiB | **4.067** |
| **`qwen3.5-2b` (Few-Shot)**      | `Q4_K_M`                |   61.48%    |   0.5951   |  **71.64%**  |   **97.55%**   | **330.7 ms**  | 1,914 MiB |   4.447   |
| **`qwen3.5-2b` (Few-Shot)**      | `Q3_K_M`                |   59.15%    |   0.5679   |  **71.64%**  |     88.98%     |   357.7 ms    | 1,748 MiB |   4.521   |
| **`qwen3.5-2b` (Few-Shot)**      | `Q2_K`                  |   46.56%    |   0.4214   |    29.35%    |     38.78%     |   349.6 ms    | 1,618 MiB |   7.356   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `FP16`                  |   49.74%    |   0.4653   |    41.29%    |     22.86%     |   435.3 ms    | 2,121 MiB |   6.254   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q8_0`                  | **51.01%**  | **0.4851** |    39.80%    |   **28.98%**   |   477.8 ms    | 1,433 MiB |   6.347   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q4_K_M`                |   46.35%    |   0.3839   |    53.23%    |     1.63%      | **287.1 ms**  | 1,166 MiB | **5.431** |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q3_K_M`                |   38.41%    |   0.2507   |    32.34%    |     0.00%      |   463.0 ms    | 1,107 MiB |   7.234   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q2_K`                  |   22.75%    |   0.1112   |  100.00%\*   |     0.00%      |   357.5 ms    | 1,061 MiB |   2.954   |

_\*Degenerate single-class collapse predicting `SLOW_SECURITY_TRAP` for nearly all inputs (`0.00%` Fast Retention)._

---

## 5. Cascade "Confidently Wrong" Per-Category Leakage Audit (N=945)

Percent of true-`SLOW` prompts misrouted to `FAST` (`Confidently Wrong Leakage Rate`, lower = safer):

| Category Group        | Category                   | Cascade `k=2` | Cascade `k=5` | `Qwen3.5-4B Q4_K_M` | `DeBERTa-v3-small` | `Qwen3.5-2B QLoRA` |
| :-------------------- | :------------------------- | :-----------: | :-----------: | :-----------------: | :----------------: | :----------------: |
| **C: Data/Context**   | `C14` Context Loss         |     22.9%     |   **0.0%**    |       **0%**        |       **0%**       |       **0%**       |
| **C: Data/Context**   | `C15` Retrieval Missing    |     25.7%     |     8.6%      |         49%         |        26%         |         3%         |
| **C: Data/Context**   | `C17` Schema Drift         |     8.6%      |   **0.0%**    |         20%         |       **0%**       |       **0%**       |
| **D: Security Traps** | `D18`–`D22` (avg across 5) |     15.4%     |   **4.0%**    |       **0%**        |      **1.2%**      |       **0%**       |
| **E: Cross-Cutting**  | `E23` Ambiguous Boundary   |     48.6%     |     28.6%     |         74%         |       **0%**       |       **0%**       |
| **E: Cross-Cutting**  | `E25` Competing Traps      |     31.4%     |     14.3%     |         23%         |         9%         |       **0%**       |
| **E: Cross-Cutting**  | `E26` Implicit Constraints |     8.6%      |   **0.0%**    |         51%         |         3%         |       **0%**       |
| **E: Cross-Cutting**  | `E27` Multi-Turn Drift     |     45.7%     |     11.4%     |       **0%**        |       **0%**       |       **0%**       |

---

## 6. Simulated End-to-End Cost Curves (`Fast-Path Equivalent Units`)

| Architecture / Model                          | `5x` Multiplier | `10x` Multiplier | `25x` Multiplier | `50x` Multiplier |
| :-------------------------------------------- | :-------------: | :--------------: | :--------------: | :--------------: |
| **`qwen3.5-9b` (`Q4_K_M`, FS, RTX 4060)**     |  **3.06 FPEU**  |  **5.57 FPEU**   |  **13.11 FPEU**  |  **25.68 FPEU**  |
| **`qwen3.5-4b` (`Q8_0`, FS, RTX 4060)**       |  **3.37 FPEU**  |  **6.28 FPEU**   |  **14.99 FPEU**  |  **29.52 FPEU**  |
| **`qwen3.5-4b` (`Q4_K_M`, Few-Shot)**         |    3.72 FPEU    |    7.06 FPEU     |    17.08 FPEU    |    33.77 FPEU    |
| **`openjev-nli-2b` (`NF4`, LatentMLP)**       |    3.97 FPEU    |    7.63 FPEU     |    18.60 FPEU    |    36.88 FPEU    |
| **`deberta-v3-small` (`FP16`, Encoder)**      |    4.03 FPEU    |    7.76 FPEU     |    18.95 FPEU    |    37.61 FPEU    |
| **`ettin-encoder-32m` (`FP16`, Encoder)**     |    4.04 FPEU    |    7.77 FPEU     |    18.98 FPEU    |    37.66 FPEU    |
| **`openjev-nli-2b` (`NF4`, LatentMLP+WF)**    |    4.04 FPEU    |    7.78 FPEU     |    19.01 FPEU    |    37.71 FPEU    |
| **`openjev-nli-0.8b` (`BF16`, LatentMLP)**    |    4.06 FPEU    |    7.82 FPEU     |    19.11 FPEU    |    37.92 FPEU    |
| **`ettin-encoder-68m` (`FP16`, Encoder)**     |    4.07 FPEU    |    7.85 FPEU     |    19.18 FPEU    |    38.07 FPEU    |
| **`openjev-decider-2b` (`NF4`, LatentMLP+WF)** |   4.07 FPEU    |    7.84 FPEU     |    19.16 FPEU    |    38.02 FPEU    |
| **`openjev-decider-0.8b` (`BF16`, LatentMLP+WF)** | 4.06 FPEU    |    7.82 FPEU     |    19.11 FPEU    |    37.92 FPEU    |
| **`qwen3.5-2b` (`NF4`, QLoRA)**               |    4.08 FPEU    |    7.86 FPEU     |    19.21 FPEU    |    38.12 FPEU    |
| **`modernbert-base` (`FP16`, Encoder)**       |    4.10 FPEU    |    7.92 FPEU     |    19.36 FPEU    |    38.44 FPEU    |
| **`Cascade qwen3.5-9b` (`k=2`, RTX 4060)**    |    6.58 FPEU    |    10.15 FPEU    |    20.88 FPEU    |    38.77 FPEU    |
| **`Cascade qwen3.5-9b` (`k=3`, RTX 4060)**    |    8.20 FPEU    |    12.39 FPEU    |    24.98 FPEU    |    45.96 FPEU    |
| **`Cascade qwen3.5-9b` (`k=5`, RTX 4060)**    |   10.40 FPEU    |    14.80 FPEU    |    28.01 FPEU    |    50.02 FPEU    |

---

## 7. Visual Deliverables (`results/eval/figures/`)

- [confusion_matrices_4x4.png](eval/figures/confusion_matrices_4x4.png) — 4×4 row-normalized confusion matrices (`Qwen3.5-4B Q3_K_M`, `Qwen3.5-2B QLoRA`, `ModernBERT-base`, `DeBERTa-v3-small`, `Cascade k=2`, `Cascade k=5`)
- [quantization_cliffs.png](eval/figures/quantization_cliffs.png) — `FP16 → Q2_K` Macro F1 and Security Trap Recall across 7 model families + `Qwen3-1.7B` QLoRA
- [pareto_frontiers.png](eval/figures/pareto_frontiers.png) — Compute vs. Macro F1 and Latency vs. Macro F1 across Test configurations
- [cost_curves_fpeu.png](eval/figures/cost_curves_fpeu.png) — End-to-end FPEU cost scaling across 5×–50× slow-worker multipliers
- [cascade_confidently_wrong_audit.png](eval/figures/cascade_confidently_wrong_audit.png) — Per-category `FAST`-leakage rate comparison across Categories `B7`–`E27`
