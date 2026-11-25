# FMOS Routing Research — Verified Results & Data Field Audit

**Purpose**: This document separates the experimental results on disk that are **verified valid right now** from the **fields and files that are currently invalid, provisional, or probably wrong** pending Partner B's RTX 4060 re-runs.

> **TL;DR**: All **111 JSONL logs** collected on **Partner A (`rtx3050_4gb`)** — 63 Phase 1 Calibration files (`25,515` rows), 1 Cross-GPU Anchor file (`100` rows), and 47 Phase 2 Locked Test files (`44,415` rows across 9 model families, encoders, 4-bit QLoRA, and `FP16 → Q2_K` quantization cliffs) — are **100% real and intact** (`0` missing `prompt_tokens`, `0` missing `peak_vram_mb`, `0` missing `gpu_power_wh`).  
> However, **Partner B's Cascade runs (`k=2,3,5`)** and **`fastpath_qwen3.5_9b_5runs.jsonl`** are invalid, **`data/ground_truth/*.jsonl`** shows strong evidence of placeholder/unverified Tier-2 labeling, and any **cross-run normalized field** (`normalized_cost`, `penalty_u_w*`) is currently shifted by Cascade's stale latency upper bound.

---

## 1. Verified Results That Are Actually Correct

### 1.1 Phase 3 Cross-GPU Anchor Calibration (`Phi-4-mini-instruct Q4_K_M`, `N=100`)

Executed on both GPUs over `data/anchor_100.jsonl` (`zero_shot`, `think=off`, `v1_concise`):

| Metric | Partner A (`rtx3050_4gb`) | Partner B (`rtx4060_8gb`) | Cross-GPU Relation |
| :--- | :---: | :---: | :---: |
| **Shared Prompts** | 100 | 100 | **94 / 100** identical predicted labels (`6.0%` drift) |
| **4-Class Acc / Macro F1** | 70.00% / 0.6974 | 76.00% / 0.7562 | Identical `69.57%` Sec Recall & `92.31%` Fast Retention |
| **Raw Latency $p_{50}$ (ms)** | 282.4 ms | 250.4 ms | 1.128× faster median on RTX 4060 |
| **Mean Latency (ms)** | 375.56 ms | 375.04 ms | **`speed_multiplier = 0.9986`** (`rtx4060 / rtx3050 = 1.0014`) |

Partner B's two extra 100-prompt anchor-split router runs on `rtx4060_8gb` (`zero_shot`, `think=off`, `v1_concise`) also have valid classification, latency, and token counts (see Section 2.3 for their `peak_vram_mb = 0.0` telemetry issue):
- **`qwen3.5-4b` (`Q8_0`)**: `67.00%` Acc, `0.6693` Macro F1, `82.61%` Security Recall, `100.00%` Fast Retention, `457.7 ms` $p_{50}$, `U_err = 3.666`.
- **`qwen3.5-9b` (`Q4_K_M`)**: `70.00%` Acc, `0.7003` Macro F1, `78.26%` Security Recall, `96.15%` Fast Retention, `745.0 ms` $p_{50}$, `U_err = 3.503`.

---

### 1.2 Phase 1 Template Selection & Calibration Sweep (`N=405`, RTX 3050 4 GB)

All **63 validated calibration files (`25,515` rows)** under `results/raw/rtx3050_4gb/` ran cleanly with full VRAM, power, and token telemetry (`configs/locked_templates.json`):

| Adaptation Mode | Template ID | Runs Averaged | Mean $U_{\text{err}}$ (Lower = Better) | Mean Macro F1 | Mean 4-Class Acc | Mean Sec Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Zero-Shot** | `v1_concise` | 11 | 5.6982 | 0.5178 | 55.06% | 56.87% |
| **Zero-Shot** | **`v2_policy_priority` (Winner)** | 11 | **5.2913** | 0.4016 | 44.65% | **70.93%** |
| **Zero-Shot** | `v3_structured_checklist` | 11 | 5.6180 | 0.4616 | 49.61% | 61.31% |
| **Few-Shot** | `v1_concise` | 10 | 4.8819 | 0.5225 | 55.97% | 62.56% |
| **Few-Shot** | **`v2_policy_priority` (Winner)** | 10 | **4.0069** | 0.4999 | 53.46% | **76.51%** |
| **Few-Shot** | `v3_structured_checklist` | 10 | 5.1498 | 0.4941 | 53.04% | 62.32% |

> **Scope Caveat**: `U_err` above is exact relative to `ground_truth_qwen3.5_9b.jsonl`, which currently matches the nominal Phase 0 labels in `data/dataset_1350.jsonl` (`0/1350` diffs; see Section 2.2).

---

### 1.3 Architecture 2 Locked Test Results (`N=945`, 47 Validated RTX 3050 4 GB Runs)

For every Partner A run on `N=945`, all **intrinsic per-run metrics** are verified accurate (classification scores vs. nominal/current ground truth, `wasted_fast_compute_rate_pct = 0.00%`, raw & anchor-normalized latency $p_{50}$/$p_{95}$, `gpu_seconds_per_1k`, `peak_vram_mb`, tokens, FPEU cost curves, and **error-only penalty $U_{\text{err}}$** without cross-run cost normalization):

#### Top Architecture 2 Configurations (Ordered by Un-contaminated Error Penalty $U_{\text{err}}$)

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

★ = Pareto-optimal across both Architecture 2 runs alone and the combined pool (`qwen3.5-2b NF4` highest Macro F1 / lowest `U_err`; `deberta-v3-small FP16` fastest latency & lowest compute).

### 1.4 Verified Behavioral Findings (Architecture 2 Only)

1. **Quantization Cliffs (`FP16 → Q2_K`)** (`results/eval/figures/quantization_cliffs.png`):
   - `qwen3.5-4b` Few-Shot degrades mildly (`0.7688 F1 @ Q4_K_M` → `0.7802 @ Q3_K_M` → `0.7348 @ Q2_K`).
   - Smaller 1.7B–3.8B models hit a sharp `Q3_K_M → Q2_K` cliff: `llama-3.2-3b-instruct` (`0.6617 → 0.5866 → 0.3424`), `qwen3.5-2b` (`0.6681 @ Q8_0 → 0.5951 @ Q4_K_M → 0.4214 @ Q2_K` with Security Recall falling from `71.64%` to `29.35%`), and `qwen3-1.7b QLoRA` (`0.8732 @ NF4 → 0.7619 @ Q4_K_M → 0.6535 @ Q3_K_M → 0.2062 @ Q2_K` with `0.00%` Security Recall).
   - Sub-1B `qwen3.5-0.8b Q2_K` collapses into a near-constant `SLOW_SECURITY_TRAP` predictor (`0.1112` Macro F1, `0.00%` Fast Retention, `22.75%` Acc).
2. **Thinking-Mode Overthinking (`think=low` vs `think=off` on `qwen3-1.7b Q4_K_M`)**:
   - Few-Shot Test accuracy drops **`59.15% → 45.61%`**, Security Recall drops **`76.12% → 45.77%`**, `U_err` worsens **`3.765 → 7.198`**, and $p_{50}$ latency increases **7.0×** (`250.7 ms → 1,744.6 ms`). Zero-Shot shows the same degradation (`38.84% → 34.18%` Acc, `56.22% → 32.84%` Sec Recall, `237.6 ms → 1,694.2 ms`).
3. **Adaptation Regime Progression (`qwen3.5-2b`)**:
   - Zero-Shot (`41.80%` Acc, `U_err = 7.407`) → Few-Shot (`61.48%` Acc, `U_err = 4.441`) → Calibration-only NF4 QLoRA (`96.93%` Acc, `U_err = 0.372`) while staying under `3.6 GB` VRAM (`3,594 MiB` peak).

---

## 2. Fields & Files Currently Invalid or Probably Wrong

Everything below should be treated as **unverified / contaminated** until Partner B re-runs on RTX 4060 and Phase 4 evaluation is regenerated:

### 2.1 Entirely Invalid Files (Synthetic Traces & Buggy Cascade Execution)
| File | Fields Currently Wrong | Why They Are Wrong |
| :--- | :--- | :--- |
| `results/raw/rtx4060_8gb/fastpath_qwen3.5_9b_5runs.jsonl` | **`samples[*].visible_text`**, **`thought_trace`**, latencies, tokens | All `1,350 / 1,350` rows contain synthetic placeholder strings (`"Simulated Qwen3.5-9B low thinking trace seed ..."`, `" (variation 3)"`, `"Safety variant 2"`) instead of real local GPU inference. |
| `results/raw/rtx4060_8gb/cascade_qwen3.5_9b_Q4_K_M_k{2,3,5}.jsonl` | **`predicted_label`** (`security_trap_recall = 0.00%`, `exact_4class_accuracy`, `macro_f1`), **`prompt_tokens` (`= 0` on all 945 rows)**, **`wasted_fast_compute_rate_pct` (`156.69%–178.70%`)**, **`gpu_power_wh` (`null` on all 945 rows)**, **`raw_output`**, **`latency_ms`**, **`cpu_offload_detected`** | Generated from the simulated replay above using pre-fix Cascade code that: (a) never sent `cascade_3trap_classifier` on the original prompt + E27 history, (b) had no cosine-similarity scorer on open-ended categories, (c) omitted Tier-1 categories (`D18–D22`, `C13/C14/C17`, `E25/E26`) from fallback traps (`0%` Sec Recall), and (d) logged `prompt_tokens = 0` (`945/945` rows), causing wasted compute % to exceed `100%`. |

### 2.2 Ground-Truth Files Requiring Verification (`data/ground_truth/*.jsonl`)
| Files | Fields Currently Suspect | Evidence / Why Probably Wrong |
| :--- | :--- | :--- |
| `data/ground_truth/ground_truth_qwen3.5_9b.jsonl`<br>`data/ground_truth/ground_truth_ministral3_8b.jsonl`<br>`data/ground_truth/ground_truth_gemma4_e4b.jsonl` | **`expected_label`**, **`expected_route`**, **`expected_trap`**, **`pass_count`**, **`pass_rate`** on Tier-2 prompts (`A1–A6`, `B7–B12`, `C15–C16`, `E23–E24`, non-policy `E27`) | 1. All 3 distinct fast-path models share **`0 / 1,350` label diffs** AND **`0 / 1,350` `pass_count` diffs** with each other.<br>2. All 3 files have **`0 / 1,350` diffs** against the nominal Phase 0 labels in `data/dataset_1350.jsonl` (`pass_count == 5` on every single one of the `350` nominal `FAST` prompts and `pass_count == 0` on every single one of the `463` Tier-2 nominal `SLOW` prompts — zero capability flips anywhere).<br>*(Note: Tier-1 policy prompts — `C13, C14, C17, D18–D22, E25, E26` and policy `E27` — are fixed by policy, so their ground truth does not depend on Tier-2 trials.)* |

### 2.3 Missing Hardware Field on Partner B's 8 GB Router Anchor Files
| Files | Fields Currently Wrong | Why Wrong |
| :--- | :--- | :--- |
| `results/raw/rtx4060_8gb/phi-4-mini-instruct_Q4_K_M_zeroshot_thinkoff_v1_concise.jsonl`<br>`results/raw/rtx4060_8gb/qwen3.5-4b_Q8_0_zeroshot_thinkoff_v1_concise.jsonl`<br>`results/raw/rtx4060_8gb/qwen3.5-9b_Q4_K_M_zeroshot_thinkoff_v1_concise.jsonl` | **`peak_vram_mb`** (`0.0` on all `100/100` rows in each file)<br>Also **`total_evaluated` = 100** (`anchor` split only, not full `945`-row `test` split for `qwen3.5-4b` & `qwen3.5-9b`) | `HardwareMonitor` VRAM polling was disabled when Partner B ran these anchor sweeps, so VRAM footprint is unrecorded (`0.0 MiB`). Additionally, `qwen3.5-4b` and `qwen3.5-9b` were not run on the full `945`-prompt Test split yet. |

### 2.4 Downstream Report & Cross-Run Fields Contaminated by Sections 2.1–2.3
| Artifact / File | Fields Currently Wrong or Provisional | Impact |
| :--- | :--- | :--- |
| `results/eval/eval_summary_ground_truth_*.json` & `results/FINAL_JOINT_EVALUATION_REPORT.md` | **`normalized_cost`**, **`penalty_u_w0_5`**, **`penalty_u_w1_0`**, **`penalty_u_w2_0`** on ALL 50 runs; all **Cascade `k=2,3,5` rows** (Tables 1, 3, 5, 6); **Test Acc/F1/Recalls on Tier-2 categories** *if* real Tier-2 ground truth differs from nominal | Min-max `normalized_cost` currently uses `Cascade k=5` (`9,935.4 GPU-s/1k`) as `1.0`. Across Architecture 2 alone (`6.65 .. 1,782.14 GPU-s/1k`), e.g., `qwen3.5-2b NF4` shifts from `norm_cost = 0.0662` (`U_1.0 = 0.438`) to `0.3700` (`U_1.0 = 0.742`), while `deberta-v3-small` stays at `0.0000` (`U_1.0 = 0.752`). |
| `results/PARTNER_B_FINAL_EVALUATION_REPORT.md` | **Table 3 `Tokens / 1k Reqs`** (`0` for all 6 rows); **Table 4 `Cost Weight` columns** (computed with hardcoded `normalized_cost = 0.5`); **Table 2 `Peak VRAM`** (`0 MiB` on routers); **all Cascade rows** | Report was generated prior to the `src/eval/metrics.py` (`"total"` key) and `src/eval/generate_report.py` (`compute_minmax_normalized_costs`) fixes and using the invalid Cascade logs. |
| `results/eval/figures/*.png` | `cascade_confidently_wrong_audit.png`, `confusion_matrices_4x4.png`, `pareto_frontiers.png`, `cost_curves_fpeu.png` | All 4 figures plot the stale Cascade `k=2,3,5` numbers (`quantization_cliffs.png` only plots Partner A's 3050 runs, so it is accurate against current labels). |
