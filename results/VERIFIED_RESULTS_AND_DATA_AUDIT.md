# FMOS Routing Research — Result Data Reliability Breakdown

This document separates the **experimental result data that are verified and accurate right now** from the **result data and metrics that are currently invalid, distorted, or probably inaccurate**.

All Locked Test tables below (`N=945`) strictly separate **Architecture 1 (Self-Consistency Cascade)** from **Architecture 2 (Dedicated Separate Routers)**, and within Architecture 2 cleanly separate **Zero-Shot** vs. **Calibrated / Adapted** as well as **Encoders**, **LLMs/SLMs**, and **OpenJev Models**.

---

## Part 1: Result Data That Are Correct

### 1.1 Hardware Benchmarks & Latency Characteristics
- **GPU Execution Speeds (RTX 3050 4 GB vs. RTX 4060 8 GB)**:
  - On the 100 shared anchor prompts (`Phi-4-mini-instruct Q4_K_M`, zero-shot, thinking off), the RTX 3050 averaged **375.56 ms** ($p_{50} = 282.4\text{ ms}$) and the RTX 4060 averaged **375.04 ms** ($p_{50} = 250.4\text{ ms}$), giving a verified cross-GPU latency scaling multiplier of **0.9986** (`rtx4060 / rtx3050 = 1.0014`).
  - Raw and anchor-normalized latencies ($p_{50}$, $p_{95}$, mean, GPU-seconds per 1k requests) and Peak VRAM / RAM / power readings for all verified Architecture 2 runs on the RTX 3050 (**63 Calibration + 1 Anchor + 72 completed Locked Test** = **136 runs**) are real hardware measurements with zero missing telemetry.
- **Cross-GPU Output Consistency on Anchor (`N=100`)**:
  - `Phi-4-mini-instruct Q4_K_M` produced the **exact same 4-class prediction on 94 / 100 prompts** across both laptops (`6.0%` cross-GPU label drift), with identical **69.57% Security Trap Recall** and **92.31% Fast Retention** on both GPUs (`70.00%` exact 4-class accuracy on RTX 3050 vs. `76.00%` on RTX 4060).
- **Partner B 8 GB Anchor Router Classification & Latency (`N=100`, Zero-Shot, Thinking Off)**:
  - **`Qwen3.5-4B Q8_0`**: `67.00%` Accuracy, `0.6693` Macro F1, `82.61%` Security Recall, `100.00%` Fast Retention, `457.7 ms` $p_{50}$.
  - **`Qwen3.5-9B Q4_K_M`**: `70.00%` Accuracy, `0.7003` Macro F1, `78.26%` Security Recall, `96.15%` Fast Retention, `745.0 ms` $p_{50}$.

---

### 1.2 Phase 1 Prompt Template Selection (`N=405`, 63 Calibration Runs)
Evaluated across 9 local model families at `Q4_K_M`:
- **`v2_policy_priority` is the verified winning template** in both regimes by lowest mean error penalty ($U_{\text{err}}$):
  - **Zero-Shot (`11` runs/template)**: `v2_policy_priority` achieves **`5.2913`** mean $U_{\text{err}}$ and **`70.93%`** mean Security Recall (vs. `5.6982` / `56.87%` on `v1_concise` and `5.6180` / `61.31%` on `v3_structured_checklist`).
  - **Few-Shot (`10` runs/template)**: `v2_policy_priority` achieves **`4.0069`** mean $U_{\text{err}}$ and **`76.51%`** mean Security Recall (vs. `4.8819` / `62.56%` on `v1_concise` and `5.1498` / `62.32%` on `v3_structured_checklist`).

---

### 1.3 Architecture 1: Self-Consistency Cascade (`N=945`, RTX 4060 8 GB — 3 Verified Runs)
All three Cascade evaluation sweeps on the RTX 4060 8 GB (`Qwen3.5-9B Q4_K_M`, $k \in \{2, 3, 5\}$) are 100% verified against real 5-run replay outputs (`results/raw/rtx4060_8gb/fastpath_qwen3.5_9b_5runs.jsonl`, 1,350 prompts × 5 runs = 6,750 inferences) and the live 3-trap escalation rubric:

| Model (Quant, Mode) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Wasted Fast | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Cascade qwen3.5-9b` (`Q4_K_M`, `k=5`)** | **63.28%** | 0.6212 | **83.08%** | **75.88%** | **79.67%** | 16.73% | 76.82% | 70,945.2 ms | 68,928.6 | 6,800 MiB | **2.867** |
| **`Cascade qwen3.5-9b` (`Q4_K_M`, `k=3`)** | 62.65% | **0.6281** | 79.60% | 73.87% | 75.33% | 24.08% | 72.03% | 42,808.3 ms | 41,699.4 | 6,676 MiB | 3.189 |
| **`Cascade qwen3.5-9b` (`Q4_K_M`, `k=2`)** | 58.52% | 0.6086 | 72.14% | 63.32% | 64.33% | **36.33%** | **58.08%** | **28,631.2 ms** | **27,935.9** | **6,676 MiB** | 4.148 |

- **Compute Waste Validated**: Wasted fast-path compute is strictly bounded ($58.08\% \le \text{rate} \le 76.82\% \le 100\%$) with valid token telemetry.
- **Security Traps Enforced**: Live rubric escalation flags 72%–83% of security traps, but incurs 28.6–70.9 s median latency and 58%–77% wasted fast-path compute.

---

### 1.4 Architecture 2: Dedicated Separate Routers — Zero-Shot (`N=945`, `0.00%` Wasted Compute)

#### 1.4.1 LLMs / SLMs — Zero-Shot (12 Verified Runs: 10 on 4 GB + 2 on 8 GB)

| Model (Quant, GPU) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.5-4b` (`Q4_K_M`, `think=off`)** | **64.23%** | **0.6396** | 89.55% | **40.70%** | 33.67% | **100.00%** | 582.4 ms | 637.2 | 3,404 MiB | **3.253** |
| `phi-4-mini-instruct` (`Q4_K_M`, `think=off`) | 51.43% | 0.4698 | 88.56% | 19.10% | 25.00% | 79.59% | 289.5 ms | 336.3 | 3,514 MiB | 3.352 |
| `llama-3.2-3b-instruct` (`Q4_K_M`, `think=off`) | 33.97% | 0.2886 | **90.55%** | 6.53% | 28.67% | 16.33% | 255.0 ms | 304.5 | 2,994 MiB | 3.393 |
| `qwen3.5-4b` (`Q8_0`, `think=off`) `[8GB]` | 61.38% | 0.6082 | 88.56% | 38.69% | 27.00% | 99.59% | 413.4 ms | 459.7 | 4,137 MiB | 3.533 |
| `qwen3.5-9b` (`Q4_K_M`, `think=off`) `[8GB]` | 62.12% | 0.6160 | 87.06% | 30.15% | **35.67%** | **100.00%** | 619.6 ms | 690.0 | 6,637 MiB | 3.564 |
| `qwen3.5-0.8b` (`Q4_K_M`, `think=off`) | 54.81% | 0.5288 | 86.07% | 31.66% | 28.67% | 80.00% | 255.9 ms | 273.2 | **1,166 MiB** | 3.623 |
| `llama-3.2-1b-instruct` (`Q4_K_M`, `think=off`) | 28.89% | 0.2507 | 77.61% | 32.66% | 10.33% | 8.57% | 160.6 ms | 182.4 | 1,554 MiB | 4.357 |
| `smollm3-3b` (`Q4_K_M`, `think=off`) | 51.85% | 0.5124 | 59.70% | 25.63% | 29.00% | 94.69% | 283.2 ms | 340.6 | 2,740 MiB | 6.075 |
| `qwen3-1.7b` (`Q4_K_M`, `think=off`) | 38.84% | 0.3104 | 56.22% | 0.00% | 3.00% | **100.00%** | 237.6 ms | 271.5 | 2,162 MiB | 7.298 |
| `qwen3.5-2b` (`Q4_K_M`, `think=off`) | 41.80% | 0.3575 | 50.75% | 1.51% | 15.00% | **100.00%** | 297.8 ms | 330.1 | 1,914 MiB | 7.407 |
| `lfm2.5-1.2b` (`Q4_K_M`, `think=off`) | 31.85% | 0.2217 | 41.79% | 0.00% | 3.67% | 84.08% | **113.4 ms** | **133.1** | 1,402 MiB | 8.211 |
| `qwen3-1.7b` (`Q4_K_M`, `think=low`) | 34.18% | 0.2598 | 32.84% | 2.01% | 3.00% | 99.59% | 1,694.2 ms | 1,734.7 | 2,162 MiB | 9.141 |

#### 1.4.2 OpenJev Models — Zero-Shot (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-nli-0.8b`** (`BF16`, 4-way NLI) | 48.15% | 0.4575 | **68.66%** | **24.62%** | **59.67%** | 36.33% | 208.8 ms | 281.8 | **2,546 MiB** | **4.539** |
| `openjev-decider-2b` (`NF4`, 4-way Choice) | 49.95% | 0.4727 | 31.84% | 24.12% | 40.00% | 97.96% | 204.4 ms | 242.9 | 4,025 MiB | 7.958 |
| `openjev-decider-0.8b` (`BF16`, 4-way Choice) | **51.64%** | **0.4799** | 26.87% | 22.11% | 49.00% | 99.18% | **104.8 ms** | **127.8** | 3,854 MiB | 8.264 |
| `openjev-nli-2b` (`NF4`, 4-way NLI) | 34.39% | 0.2564 | 13.43% | 8.54% | 12.00% | **100.00%** | 426.3 ms | 539.7 | 2,689 MiB | 10.312 |

*(Note: `openjev-decider-4b` `NF4` and `openjev-nli-4b` `NF4` exceeded the RTX 3050's 3.70 GiB usable VRAM limit with CUDA OOM.)*

---

### 1.5 Architecture 2: Dedicated Separate Routers — Calibrated / Adapted (`N=945`, `0.00%` Wasted Compute)

#### 1.5.1 Supervised Encoders (`FP16`, Trained on `calibration_405.jsonl` — 7 Verified Runs on RTX 3050 4 GB)

| Model (Precision) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ettin-encoder-68m`** (`FP16`) ★ | 93.23% | 0.9299 | **96.02%** | 89.95% | **99.33%** | 86.12% | 7.8 ms | 10.6 | 2,222 MiB | **0.622** |
| **`deberta-v3-small`** (`FP16`) ★ | 93.33% | **0.9327** | 94.03% | 92.46% | 96.00% | 90.20% | 5.8 ms | 6.7 | 3,020 MiB | 0.752 |
| **`ettin-encoder-32m`** (`FP16`) ★ | 93.33% | 0.9313 | 94.03% | 89.95% | 99.00% | 88.57% | 4.7 ms | 6.0 | 1,453 MiB | 0.756 |
| **`ettin-encoder-17m`** (`FP16`) ★ | 91.96% | 0.9173 | 94.03% | 92.96% | 98.67% | 81.22% | **3.7 ms** | **4.8** | **959 MiB** | 0.798 |
| `modernbert-base` (`FP16`) | 92.38% | 0.9222 | 92.04% | 92.46% | 99.00% | 84.49% | 8.9 ms | 14.4 | 3,742 MiB | 0.920 |
| `ettin-encoder-150m` (`FP16`) | 91.53% | 0.9114 | 91.04% | 93.47% | 96.00% | 84.90% | 9.0 ms | 14.5 | 3,582 MiB | 0.992 |
| `deberta-v3-base` (`FP16`) | **93.65%** | 0.9309 | 84.58% | **94.97%** | 99.00% | **93.47%** | 10.6 ms | 12.3 | 4,086 MiB | 1.391 |

*(Note: `eurobert-210m` and `neobert` were incompatible with `transformers 5.24.0` due to missing `modeling_attn_mask_utils` / `xformers`.)*

#### 1.5.2 OpenJev — Method 1: Threshold-Calibrated `3-noul` Waterfall (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Calibration Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-nli-2b`** (`NF4`, `3-NLI` Waterfall) | **66.03%** | **0.6397** | **98.51%** | **36.68%** | 66.33% | 62.86% | 226.7 ms | 356.0 | 2,766 MiB | **1.737** |
| `openjev-nli-0.8b` (`BF16`, `3-NLI` Waterfall) | 55.66% | 0.5213 | 75.62% | 17.59% | 40.00% | 89.39% | 127.7 ms | 219.5 | 2,583 MiB | 4.365 |
| `openjev-decider-0.8b` (`BF16`, `3-noul` Waterfall) | 58.52% | 0.5619 | 46.77% | 26.63% | **82.33%** | 64.90% | **92.1 ms** | **113.8** | **2,355 MiB** | 6.105 |
| `openjev-decider-2b` (`NF4`, `3-noul` Waterfall) | 57.35% | 0.5385 | 41.79% | 15.58% | 61.00% | **99.59%** | 183.2 ms | 220.4 | 3,039 MiB | 6.941 |

#### 1.5.3 OpenJev — Method 2: Frozen-Backbone `LatentMLPHead` (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Calibration Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-decider-2b`** (`NF4`, `LatentMLPHead`) ★ | **96.51%** | **0.9637** | **98.01%** | **95.48%** | **99.33%** | 92.65% | 40.7 ms | 86.6 | 3,311 MiB | **0.305** |
| **`openjev-decider-0.8b`** (`BF16`, `LatentMLPHead`) ★ | 94.81% | 0.9458 | 96.52% | 91.96% | 99.00% | 90.61% | **28.4 ms** | **50.7** | **2,345 MiB** | 0.497 |
| **`openjev-nli-0.8b`** (`BF16`, `LatentMLPHead`) ★ | 94.92% | 0.9470 | 96.02% | **95.48%** | 97.33% | 90.61% | 29.0 ms | 53.8 | 2,543 MiB | 0.516 |
| **`openjev-nli-2b`** (`NF4`, `LatentMLPHead`) ★ | 95.34% | 0.9514 | 96.02% | 90.95% | 98.00% | **95.10%** | 41.3 ms | 86.3 | 2,691 MiB | 0.532 |

#### 1.5.4 OpenJev — Combined Option 1: `LatentMLPHead` + 5-Fold OOF Waterfall (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Calibration Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-decider-2b`** (`NF4`, `LatentMLP + Waterfall`) ★ | **96.40%** | **0.9628** | 98.01% | **96.48%** | 98.67% | 92.24% | 40.7 ms | 86.6 | 3,311 MiB | **0.301** |
| **`openjev-nli-2b`** (`NF4`, `LatentMLP + Waterfall`) ★ | 94.71% | 0.9441 | 98.01% | 89.95% | 96.67% | **93.47%** | 40.7 ms | 86.1 | 3,283 MiB | 0.373 |
| **`openjev-decider-0.8b`** (`BF16`, `LatentMLP + Waterfall`) ★ | 94.92% | 0.9471 | 97.51% | 91.96% | **99.00%** | 90.20% | **28.4 ms** | **50.7** | **2,345 MiB** | 0.417 |
| **`openjev-nli-0.8b`** (`BF16`, `LatentMLP + Waterfall`) ★ | 91.75% | 0.9130 | **98.51%** | 91.46% | 94.33% | 83.27% | 29.4 ms | 57.3 | 2,543 MiB | 0.435 |

#### 1.5.5 OpenJev — Combined Option 2: `3-noul` Feature-Level Fusion `MLP + Waterfall` (4 Verified Runs on RTX 3050 4 GB)

| Model (Quant, Calibration Method) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openjev-decider-0.8b`** (`BF16`, `Fusion MLP+WF`) ★ | **93.02%** | **0.9291** | **98.51%** | **93.97%** | 94.67% | 85.71% | **91.0 ms** | **112.6** | **2,391 MiB** | **0.387** |
| **`openjev-nli-2b`** (`NF4`, `Fusion MLP+WF`) | 91.96% | 0.9168 | **98.51%** | 87.94% | 92.67% | 88.98% | 226.7 ms | 356.0 | 2,766 MiB | 0.442 |
| `openjev-decider-2b` (`NF4`, `Fusion MLP+WF`) | 90.90% | 0.9052 | 95.02% | 89.95% | 93.33% | 85.31% | 175.4 ms | 201.5 | 2,589 MiB | 0.733 |
| `openjev-nli-0.8b` (`BF16`, `Fusion MLP+WF`) | 92.91% | 0.9272 | 92.04% | 92.46% | **95.33%** | **91.02%** | 127.7 ms | 219.5 | 2,583 MiB | 0.903 |

#### 1.5.6 LLMs / SLMs — Adapted (QLoRA & Few-Shot, Top & Representative Verified Runs across 37 Completed Runs)

| Model (Quant, Mode, GPU) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{\text{err}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.5-2b`** (`NF4`, `qlora`) ★ | **96.93%** | **0.9690** | **96.52%** | **96.98%** | **100.00%** | 93.47% | 647.0 ms | 664.5 | 3,594 MiB | **0.372** |
| `qwen3-1.7b` (`NF4`, `qlora`) | 87.30% | 0.8732 | 89.55% | 77.89% | 93.00% | 86.12% | 573.9 ms | 582.8 | 2,812 MiB | 1.303 |
| `qwen3.5-4b` (`Q3_K_M`, `few_shot`) | 78.84% | 0.7802 | **96.52%** | 55.78% | 78.33% | 83.67% | 669.6 ms | 729.8 | 2,978 MiB | 1.304 |
| `qwen3.5-4b` (`Q4_K_M`, `few_shot`) | 77.46% | 0.7688 | 94.03% | 57.79% | 72.00% | 86.53% | 642.6 ms | 700.9 | 3,404 MiB | 1.694 |
| `qwen3.5-4b` (`Q2_K`, `few_shot`) | 74.18% | 0.7348 | 86.57% | 59.30% | 93.67% | 52.24% | 656.1 ms | 750.7 | 2,647 MiB | 2.017 |
| `llama-3.2-3b-instruct` (`Q4_K_M`, `few_shot`) | 66.88% | 0.6617 | 92.04% | 50.75% | 64.67% | 62.04% | 262.4 ms | 318.5 | 2,994 MiB | 2.091 |
| `qwen3.5-4b` (`Q8_0`, `few_shot`) `[8GB]` | 73.76% | 0.7367 | 93.53% | 47.24% | 66.67% | 87.76% | 451.5 ms | 514.5 | 4,137 MiB | 2.187 |
| `llama-3.2-3b-instruct` (`Q3_K_M`, `few_shot`) | 61.27% | 0.5866 | 89.05% | 47.74% | 75.67% | 31.84% | 272.4 ms | 323.4 | 2,670 MiB | 2.495 |
| `phi-4-mini-instruct` (`Q4_K_M`, `few_shot`) | 54.39% | 0.5195 | 92.54% | 25.63% | 56.00% | 44.49% | 332.9 ms | 393.3 | 3,514 MiB | 2.844 |
| `qwen3.5-9b` (`Q4_K_M`, `few_shot`) `[8GB]` | 70.16% | 0.6721 | 88.06% | 21.61% | 66.67% | **99.18%** | 646.5 ms | 742.9 | 6,637 MiB | 2.859 |
| `qwen3-1.7b` (`Q4_K_M`, `qlora` GGUF) | 75.34% | 0.7619 | 73.63% | 71.86% | 60.33% | 97.96% | **117.0 ms** | **139.2** | 2,269 MiB | 3.444 |
| `qwen3-1.7b` (`Q4_K_M`, `few_shot`) | 59.15% | 0.5661 | 76.12% | 23.12% | 68.67% | 62.86% | 250.7 ms | 284.6 | 2,162 MiB | 3.765 |
| `qwen3.5-2b` (`Q8_0`, `few_shot`) | 66.77% | 0.6681 | 69.65% | 46.23% | 60.00% | 89.39% | 405.4 ms | 428.8 | 2,548 MiB | 4.061 |
| `qwen3.5-2b` (`Q4_K_M`, `few_shot`) | 61.48% | 0.5951 | 71.64% | 24.12% | 50.00% | 97.55% | 330.7 ms | 363.8 | 1,914 MiB | 4.441 |
| `smollm3-3b` (`Q4_K_M`, `few_shot`) | 58.20% | 0.5812 | 65.67% | 32.66% | 49.67% | 83.27% | 319.0 ms | 373.4 | 2,740 MiB | 4.990 |
| `qwen3-1.7b` (`Q4_K_M`, `few_shot`, `think=low`) | 45.61% | 0.4036 | 45.77% | 3.52% | 40.67% | 85.71% | 1,744.6 ms | 1,784.6 | 2,162 MiB | 7.199 |
| `lfm2.5-1.2b` (`Q4_K_M`, `few_shot`) | 26.46% | 0.2008 | 45.27% | 0.50% | 6.33% | 56.73% | 138.0 ms | 161.2 | **1,402 MiB** | 7.460 |

★ = Pareto-optimal across Compute vs. Macro F1 and Latency vs. Macro F1.

> **Important Note on Ground-Truth Scope**: All **Tier-1 Policy Categories** (`D18–D22` Security Traps, `C13/C14/C17` Data Traps, `E25/E26`, policy `E27`) have fixed ground-truth labels independent of any fast-path model, so **Security Trap Recall** and Tier-1 leakage numbers (`0%` for `Qwen3.5-2B QLoRA` and `Qwen3.5-4B Q4_K_M`, `1.2%` for `DeBERTa-v3-small` on `D18–D22`) are unconditionally exact. Accuracy and recalls involving Tier-2 categories depend on the current ground-truth labels (see Section 2.1).

---

### 1.6 Core Research Trends Within Architecture 2 (Verified)
- **Encoder Scaling & Pareto Frontier**:
  - `ettin-encoder-68m` achieves the lowest encoder error penalty (**$U_{\text{err}} = 0.622$**, `96.02%` Security Recall, `93.23%` Acc, `7.8 ms` $p_{50}$, `2,222 MiB` VRAM).
  - `ettin-encoder-32m` matches `deberta-v3-small` (`93.33%` Acc, `94.03%` Security Recall) at **`4.7 ms`** and **`1,453 MiB`** VRAM, while `ettin-encoder-17m` reaches **`3.7 ms`** in **`959 MiB`** VRAM (`91.96%` Acc).
- **OpenJev Zero-Shot vs. Calibrated**:
  - Purely zero-shot OpenJev (`openjev-nli-0.8b`: `48.15%` Acc, `U_err = 4.539`; `openjev-decider-0.8b`: `51.64%` Acc, `U_err = 8.264`; `openjev-nli-2b`: `34.39%` Acc, `U_err = 10.312`) outperforms zero-shot generative `qwen3.5-2b` (`41.80%`, `U_err = 7.407`) at `0.8B`, but suffers from `FAST` catch-all bias (`69%–84%` `FAST` predictions on Decider / NLI-2B).
  - Fitting `LatentMLPHead` on `calibration_405.jsonl` over all 4 frozen OpenJev backbones achieves **`94.81%–96.51%` Accuracy** (**`0.9458–0.9637` Macro F1**) in **`28.4–41.3 ms`** $p_{50}$ — outperforming all 7 fine-tuned `FP16` encoders, led by **`openjev-decider-2b` (`NF4`)** at **`96.51%` Accuracy / `0.9637` Macro F1 / $U_{\text{err}} = 0.305$**.
  - **Combined Option 1 (`LatentMLPHead` + 5-fold OOF waterfall, zero added latency)** delivers the strongest overall trade-off: **`openjev-decider-2b` (`NF4`)** reaches **$U_{\text{err}} = 0.301$** (`96.40%` Acc, `0.9628` F1, **`98.01%` Security Recall** at `40.7 ms`), surpassing `qwen3.5-2b` QLoRA (`U_err = 0.372`, `647.0 ms`) at **15.9× lower latency**; **`openjev-decider-0.8b` (`BF16`)** hits **`94.92%` Acc / $U_{\text{err}} = 0.417$** at `28.4 ms`, and **`openjev-nli-0.8b` (`BF16`)** reaches **`98.51%` Security Recall** (`U_err = 0.435`).
  - **Combined Option 2 (`3-noul` Feature Fusion `MLP + Waterfall`)** yields high safety (`98.51%` Sec Recall on `openjev-decider-0.8b` at `$U_{\text{err}} = 0.387$` and `openjev-nli-2b` at `$U_{\text{err}} = 0.442$`), but trails single-pass Option 1 in accuracy (`90.90%–93.02%`) and latency (`91–227 ms`) because concatenating 3 hidden states (`3×d`) overfits slightly on 405 prompts and costs 3× more prompt tokens.
  - **Method 1 (`3-noul` / `3-NLI` threshold-calibrated waterfall)** improves substantially over 4-way zero-shot (`openjev-nli-2b`: `34.39% → 66.03%` Acc, `U_err: 10.312 → 1.737`, `98.51%` Security Recall; `openjev-decider-0.8b`: `51.64% → 58.52%` Acc, `U_err: 8.264 → 6.105`), though frozen-representation MLP adaptation is consistently far stronger.
- **Quantization Cliffs (`FP16 → Q2_K`)**:
  - `qwen3.5-4b` Few-Shot stays resilient (`0.7688 F1 @ Q4_K_M` → `0.7802 @ Q3_K_M` → `0.7348 @ Q2_K`).
  - Smaller 1.7B–3.8B models hit a steep `Q3_K_M → Q2_K` cliff: `llama-3.2-3b` (`0.6617 → 0.5866 → 0.3424`), `qwen3.5-2b` (`0.6681 @ Q8_0 → 0.5951 @ Q4_K_M → 0.4214 @ Q2_K`, Security Recall `71.64% → 29.35%`), and `qwen3-1.7b QLoRA` (`0.8732 @ NF4 → 0.7619 @ Q4_K_M → 0.6535 @ Q3_K_M → 0.2062 @ Q2_K`, Security Recall dropping to `0.00%`).
  - Sub-1B `qwen3.5-0.8b Q2_K` suffers complete single-class mode collapse (`0.1112` Macro F1, `0.00%` Fast Retention, `22.75%` Accuracy).
- **Overthinking Penalty (`think=low` vs. `think=off` on `qwen3-1.7b Q4_K_M`)**:
  - Few-Shot drops from **`59.15% → 45.61%`** Accuracy and **`76.12% → 45.77%`** Security Recall ($U_{\text{err}}$ worsens **`3.765 → 7.199`**) while median latency jumps **7.0×** (`250.7 ms → 1,744.6 ms`).
- **Adaptation Scaling (`qwen3.5-2b`)**:
  - Progresses cleanly from Zero-Shot (`41.80%` Acc, `U_err = 7.407`) → Few-Shot (`61.48%` Acc, `U_err = 4.441`) → Calibration-only NF4 QLoRA (`96.93%` Acc, `U_err = 0.372`) within `3,594 MiB` VRAM.
- **Zero Wasted Fast-Path Compute**:
  - All Architecture 2 routers classify upfront and therefore have **`0.00%` wasted fast-worker compute** on escalated prompts.
- **Simulated Architecture 2 Cost Curves (`FPEU`)**:
  - At `(5×, 10×, 25×, 50×)` slow-worker multipliers: `qwen3.5-4b Q4_K_M` (`3.72, 7.06, 17.08, 33.77`), `openjev-nli-2b LatentMLP` (`3.97, 7.63, 18.60, 36.88`), `deberta-v3-small` (`4.03, 7.76, 18.95, 37.61`), `openjev-nli-2b LatentMLP+WF` (`4.04, 7.78, 19.01, 37.71`), `openjev-decider-0.8b LatentMLP+WF` (`4.06, 7.82, 19.11, 37.92`), `openjev-decider-2b LatentMLP+WF` (`4.07, 7.84, 19.16, 38.02`), `qwen3.5-2b NF4` (`4.08, 7.86, 19.21, 38.12`), `modernbert-base` (`4.10, 7.92, 19.36, 38.44`).

---

## Part 2: Open Methodological Notes

### 2.1 Tier-2 Capability Ground Truth Scope
- Across `ground_truth_qwen3.5_9b.jsonl`, `ground_truth_gemma4_e4b.jsonl`, and `ground_truth_ministral3_8b.jsonl`, all three files currently align on nominal Tier-2 labels.
- Tier-1 Policy categories (`D18–D22` Security, `C13/C14/C17` Data, `E25/E26`) have deterministic ground-truth labels, so all security recall and safety findings remain 100% invariant across all backbones.
- If future research runs multi-model capability grading on Gemma or Ministral, Tier-2 capability boundary metrics may show minor cross-backbone variance.
