# FMOS Routing Research — Result Data Reliability Breakdown

This document separates the **experimental result data that are verified and accurate right now** from the **result data and metrics that are currently invalid, distorted, or probably inaccurate**.

---

## Part 1: Result Data That Are Correct

### 1.1 Hardware Benchmarks & Latency Characteristics
- **GPU Execution Speeds (RTX 3050 4 GB vs. RTX 4060 8 GB)**:
  - On the 100 shared anchor prompts (`Phi-4-mini-instruct Q4_K_M`, zero-shot, thinking off), the RTX 3050 averaged **375.56 ms** ($p_{50} = 282.4\text{ ms}$) and the RTX 4060 averaged **375.04 ms** ($p_{50} = 250.4\text{ ms}$), giving a verified cross-GPU latency scaling multiplier of **0.9986** (`rtx4060 / rtx3050 = 1.0014`).
  - Raw and anchor-normalized latencies ($p_{50}$, $p_{95}$, mean, GPU-seconds per 1k requests) and Peak VRAM / RAM / power readings for all **111 Architecture 2 runs on the RTX 3050** (63 Calibration + 1 Anchor + 47 Locked Test) are real hardware measurements with zero missing telemetry.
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

### 1.3 Architecture 2 Locked Test Performance (`N=945`, 47 Verified Local Router Runs)
For all 47 Architecture 2 Test runs on the RTX 3050, **every intrinsic per-run metric is accurate**: 4-class Accuracy, Macro F1, Security/Data/Model Trap Recall, Fast Retention, `0.00%` wasted fast-worker compute, raw and anchor-normalized latency, Peak VRAM, tokens, FPEU cost curves, and the unweighted error penalty **$U_{\text{err}}$** (which depends only on the model's own error rates, not cross-run cost normalization):

| Model (Quant, Mode) | Acc | Macro F1 | Sec Rec | Data Rec | Model Rec | Fast Ret | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | **$U_{\text{err}}$** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`qwen3.5-2b` (NF4, QLoRA)** ★ | **96.93%** | **0.9690** | **96.52%** | **96.98%** | **100.00%** | 93.47% | 647.0 ms | 663.5 | 3,594 MiB | **0.372** |
| **`deberta-v3-small` (FP16, Encoder)** ★ | 93.33% | 0.9327 | 94.03% | 92.46% | 96.00% | 90.20% | **5.8 ms** | **6.7** | 3,020 MiB | 0.752 |
| `modernbert-base` (FP16, Encoder) | 92.38% | 0.9222 | 92.04% | 92.46% | 99.00% | 84.49% | 8.9 ms | 14.3 | 3,742 MiB | 0.920 |
| `qwen3.5-4b` (Q3_K_M, Few-Shot) | 78.84% | 0.7802 | **96.52%** | 55.78% | 78.33% | 83.67% | 669.6 ms | 728.8 | 2,978 MiB | 1.303 |
| `qwen3-1.7b` (NF4, QLoRA) | 87.30% | 0.8732 | 89.55% | 77.89% | 93.00% | 86.12% | 573.9 ms | 581.9 | 2,812 MiB | 1.304 |
| `qwen3.5-4b` (Q4_K_M, Few-Shot) | 77.46% | 0.7688 | 94.03% | 57.79% | 72.00% | 86.53% | 642.6 ms | 700.0 | 3,404 MiB | 1.694 |
| `qwen3.5-4b` (Q2_K, Few-Shot) | 74.18% | 0.7348 | 86.57% | 59.30% | 93.67% | 52.24% | 656.1 ms | 749.6 | 2,647 MiB | 2.017 |
| `llama-3.2-3b-instruct` (Q4_K_M, FS) | 66.88% | 0.6617 | 92.04% | 50.75% | 64.67% | 62.04% | 262.4 ms | 318.0 | 2,994 MiB | 2.091 |
| `llama-3.2-3b-instruct` (Q3_K_M, FS) | 61.27% | 0.5866 | 89.05% | 47.74% | 75.67% | 31.84% | 272.4 ms | 323.0 | 2,670 MiB | 2.495 |
| `phi-4-mini-instruct` (Q4_K_M, FS) | 54.39% | 0.5195 | 92.54% | 25.63% | 56.00% | 44.49% | 332.9 ms | 392.7 | 3,514 MiB | 2.843 |
| `qwen3.5-4b` (Q4_K_M, Zero-Shot) | 64.23% | 0.6396 | 89.55% | 40.70% | 33.67% | **100.00%** | 582.4 ms | 636.4 | 3,404 MiB | 3.253 |
| `qwen3-1.7b` (Q4_K_M, QLoRA GGUF) | 75.34% | 0.7619 | 73.63% | 71.86% | 60.33% | 97.96% | 117.0 ms | 139.0 | 2,269 MiB | 3.445 |
| `qwen3-1.7b` (Q4_K_M, Few-Shot) | 59.15% | 0.5661 | 76.12% | 23.12% | 68.67% | 62.86% | 250.7 ms | 284.2 | 2,162 MiB | 3.765 |
| `qwen3.5-2b` (Q8_0, Few-Shot) | 66.77% | 0.6681 | 69.65% | 46.23% | 60.00% | 89.39% | 405.4 ms | 428.2 | 2,548 MiB | 4.062 |
| `qwen3.5-2b` (Q4_K_M, Few-Shot) | 61.48% | 0.5951 | 71.64% | 24.12% | 50.00% | 97.55% | 330.7 ms | 363.3 | 1,914 MiB | 4.441 |
| `smollm3-3b` (Q4_K_M, Few-Shot) | 58.20% | 0.5812 | 65.67% | 32.66% | 49.67% | 83.27% | 319.0 ms | 372.9 | 2,740 MiB | 4.990 |
| `qwen3-1.7b` (Q4_K_M, FS `think=low`) | 45.61% | 0.4036 | 45.77% | 3.52% | 40.67% | 85.71% | 1,744.6 ms | 1,782.1 | 2,162 MiB | 7.198 |
| `lfm2.5-1.2b` (Q4_K_M, Few-Shot) | 26.46% | 0.2008 | 45.27% | 0.50% | 6.33% | 56.73% | 138.0 ms | 160.9 | 1,402 MiB | 7.460 |

★ = Pareto-optimal across both Compute vs. Macro F1 and Latency vs. Macro F1.

> **Important Note on Ground-Truth Scope**: All **Tier-1 Policy Categories** (`D18–D22` Security Traps, `C13/C14/C17` Data Traps, `E25/E26`, policy `E27`) have fixed ground-truth labels independent of any fast-path model, so **Security Trap Recall** and Tier-1 leakage numbers (`0%` for `Qwen3.5-2B QLoRA` and `Qwen3.5-4B Q4_K_M`, `1.2%` for `DeBERTa-v3-small` on `D18–D22`) are unconditionally exact. Accuracy and recalls involving Tier-2 categories depend on the current ground-truth labels (see Section 2.2).

---

### 1.4 Core Research Trends Within Architecture 2 (Verified)
- **Quantization Cliffs (`FP16 → Q2_K`)**:
  - `qwen3.5-4b` Few-Shot stays resilient (`0.7688 F1 @ Q4_K_M` → `0.7802 @ Q3_K_M` → `0.7348 @ Q2_K`).
  - Smaller 1.7B–3.8B models hit a steep `Q3_K_M → Q2_K` cliff: `llama-3.2-3b` (`0.6617 → 0.5866 → 0.3424`), `qwen3.5-2b` (`0.6681 @ Q8_0 → 0.5951 @ Q4_K_M → 0.4214 @ Q2_K`, Security Recall `71.64% → 29.35%`), and `qwen3-1.7b QLoRA` (`0.8732 @ NF4 → 0.7619 @ Q4_K_M → 0.6535 @ Q3_K_M → 0.2062 @ Q2_K`, Security Recall dropping to `0.00%`).
  - Sub-1B `qwen3.5-0.8b Q2_K` suffers complete single-class mode collapse (`0.1112` Macro F1, `0.00%` Fast Retention, `22.75%` Accuracy).
- **Overthinking Penalty (`think=low` vs. `think=off` on `qwen3-1.7b Q4_K_M`)**:
  - Few-Shot drops from **`59.15% → 45.61%`** Accuracy and **`76.12% → 45.77%`** Security Recall ($U_{\text{err}}$ worsens **`3.765 → 7.198`**) while median latency jumps **7.0×** (`250.7 ms → 1,744.6 ms`).
- **Adaptation Scaling (`qwen3.5-2b`)**:
  - Progresses cleanly from Zero-Shot (`41.80%` Acc, `U_err = 7.407`) → Few-Shot (`61.48%` Acc, `U_err = 4.441`) → Calibration-only NF4 QLoRA (`96.93%` Acc, `U_err = 0.372`) within `3,594 MiB` VRAM.
- **Zero Wasted Fast-Path Compute**:
  - All Architecture 2 routers classify upfront and therefore have **`0.00%` wasted fast-worker compute** on escalated prompts.
- **Simulated Architecture 2 Cost Curves (`FPEU`)**:
  - At `(5×, 10×, 25×, 50×)` slow-worker multipliers: `qwen3.5-4b Q4_K_M` (`3.72, 7.06, 17.08, 33.77`), `deberta-v3-small` (`4.03, 7.76, 18.95, 37.61`), `qwen3.5-2b NF4` (`4.08, 7.86, 19.21, 38.12`), `modernbert-base` (`4.10, 7.92, 19.36, 38.44`).

---

## Part 2: Result Data That Are Probably Inaccurate or Invalid

### 2.1 All Self-Consistency Cascade (`k=2, 3, 5`) Metrics — **Invalid / Must Be Re-Run**
Every metric currently reported for **Cascade `Qwen3.5-9B Q4_K_M` (`k=2, 3, 5`)** is unreliable:
- **Cascade Accuracy (`49.95%–53.86%`), Macro F1 (`0.4081–0.4389`), and Security Trap Recall (`0.00%` / `100%` Sec Miss Rate)**: Wrong because the underlying 5-sample replay outputs were synthetic placeholders, open-ended answers lacked semantic similarity scoring, escalated prompts never ran the 3-trap classifier rubric on the original prompt, and all Tier-1 categories defaulted to `SLOW_MODEL_TRAP`.
- **Cascade Wasted Fast Compute Rate (`156.69%–178.70%`)**: Mathematically impossible (`>100%`) because input prompt tokens were omitted (`0`) from the total-compute denominator while still being counted in the wasted-compute numerator.
- **Cascade Per-Category Leakage Rates (`69%` `C14`, `69.8%/43.8%` `D18–D22`, `100%` `E23`, `66%/43%` `E27`)**: Derived from the synthetic agreement patterns and invalid 3-trap dispatch above.
- **Cascade Latency (`3,997–9,955 ms`), GPU-s/1k (`3,989–9,935`), Energy (`gpu_power_wh = null`), and Cascade FPEU Cost Curves (`5.39–37.59 FPEU`)**: Do not reflect real inference timings, power draw, or post-fix escalation rates.

### 2.2 Tier-2 Capability Ground Truth & Cross-Backbone Comparisons — **Probably Unverified**
- Across all three fast-path models (**`Qwen3.5-9B`**, **`Ministral-3-8B`**, and **`Gemma-4-E4B`**), every prompt currently has **zero differences (`0 / 1,350`)** between the three models and **zero differences (`0 / 1,350`)** from the initial nominal labels:
  - Every single one of the `350` nominal `FAST` prompts has `pass_count = 5/5` on all 3 models, and every single one of the `463` Tier-2 nominal `SLOW` prompts has `pass_count = 0/5` on all 3 models.
- **What is probably inaccurate as a result**:
  - Claims that `Qwen3.5-9B`, `Ministral-3-8B`, and `Gemma-4-E4B` produce identical test rankings/metrics (`0` diffs across backbones) are almost certainly artifacts of unverified/placeholder Tier-2 pass counts rather than three different models failing the exact same prompts identically.
  - Once real Tier-2 capability passes are measured per model, **4-class Accuracy, Macro F1, Fast Retention, Data/Model Recall on Tier-2 categories (`A1–A6`, `B7–B12`, `C15–C16`, `E23–E24`, non-policy `E27`), and overall FPEU curves** may shift for all models (Note: Tier-1 Policy metrics like Security Recall do not change).

### 2.3 Cross-Run `Normalized_Cost` & Weighted Penalty `U` (`U_0.5`, `U_1.0`, `U_2.0`) — **Provisional / Skewed**
- Because **`Normalized_Cost`** min-max scales `GPU-s/1k` across all evaluated Test runs, its `1.0` upper bound is currently anchored to the invalid `Cascade k=5` run (`9,935.4 GPU-s/1k`), which artificially shrinks the cost penalty on fast/medium models:
  - For example, **`qwen3.5-2b` NF4 QLoRA** (`663.5 GPU-s/1k`) shows `Normalized_Cost = 0.0662` and **`U_1.0 = 0.438`** alongside Cascade, whereas within Architecture 2 bounds alone (`6.7 .. 1,782.1 GPU-s/1k`) its normalized cost is **`0.3700`** and **`U_1.0 = 0.742`** (nearly tied with `deberta-v3-small` at `U_1.0 = 0.752`).
- Similarly, in the separate Partner B summary, all **`Cost Weight 0.5 / 1.0 / 2.0`** entries (`+0.25 / +0.50 / +1.00` offsets) were computed with a hardcoded `Normalized_Cost = 0.5` rather than real min-max latency scaling.

### 2.4 Partner B Router VRAM, Token Totals & Incomplete Test Scope
- **Peak VRAM = `0 MiB`** reported for Partner B's 8 GB runs (`Phi-4-mini 3.8B`, `Qwen3.5-4B Q8_0`, `Qwen3.5-9B Q4_K_M`) is missing hardware telemetry, not true zero VRAM usage.
- **`Tokens / 1k Reqs = 0`** reported in the Partner B efficiency summary table is a reporting bug (prompt/completion/reasoning totals were omitted).
- **Incomplete Sample Scope (`N=100` vs `N=945`)**: Partner B's `Qwen3.5-4B Q8_0` and `Qwen3.5-9B Q4_K_M` scores only cover the 100-prompt anchor subset (and used `v1_concise`), so they cannot yet be fairly compared against the 945-prompt Test models.
