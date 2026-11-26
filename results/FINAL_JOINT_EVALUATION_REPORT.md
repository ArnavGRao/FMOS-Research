# FMOS Routing Research — Unified Dual-GPU Evaluation Report

**Study**: Open-Source Self-Consistency Cascade vs. Local Quantized Router (`Architecture 1` vs. `Architecture 2`)  
**Partner A Hardware**: NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB total, ~3,690 MiB usable, `rtx3050_4gb`)  
**Partner B Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB total, ~7,200 MiB usable, `rtx4060_8gb`)  
**Locked Evaluation Benchmark**: 1,350 prompts across 27 FMOS scenarios (`405` Calibration / `945` Locked Test / `100` Cross-GPU Anchor subset inside Test)  
**Locked Winning Templates (`v2_policy_priority`)**: Selected via Mid-Fork Sync against `data/ground_truth/ground_truth_qwen3.5_9b.jsonl` across all 63 Phase 1 Calibration sweeps (`mean U_err = 5.2913` Zero-Shot, `4.0069` Few-Shot).

---

## Executive Summary & Research Question Verdicts

1. **RQ1 — Dedicated Local Router vs. Self-Consistency Cascade**: **Architecture 2 decisively dominates Architecture 1 across accuracy, safety, latency, VRAM, and compute waste.**
   - **Supervised 4-bit QLoRA (`Qwen3.5-2B NF4`)** achieves **96.93% 4-class accuracy** (**0.9690 Macro F1**, **96.52% Security Trap Recall**, **$U_{w=1.0} = 0.438$**) inside **3,594 MiB VRAM** with **0.00% wasted fast-path compute**.
   - **Supervised Encoders (`DeBERTa-v3-small FP16` / `ModernBERT-base FP16`)** reach **93.33% / 92.38% accuracy** (**0.9327 / 0.9222 Macro F1**, **94.03% / 92.04% Security Recall**) at **5.8 ms / 8.9 ms** anchor-normalized $p_{50}$ latency (**689×–1,716× faster** than Cascade).
   - **Prompted 3B–4B GGUF Routers (`Qwen3.5-4B Q3_K_M / Q4_K_M Few-Shot`)** reach **78.84% / 77.46% accuracy** (**96.52% / 94.03% Security Recall**, **$U_{w=1.0} = 1.376 / 1.764$**) in **642–670 ms** $p_{50}$.
   - By contrast, **Partner B's Self-Consistency Cascade (`Qwen3.5-9B Q4_K_M`, $k \in \{2,3,5\}$)** achieves **58.52%–63.28% accuracy** (**0.609–0.628 Macro F1**), **72.14%–83.08% Security Trap Recall** (under real GPU execution with the fixed 3-trap escalation rubric and prompt context), but wastes **58.08%–76.82%** of fast-worker compute on prompts that escalate to the slow model, and incurs **28,631–70,945 ms** $p_{50}$ in **6,676–6,800 MiB VRAM** ($U_{w=1.0} = 3.792\text{–}4.550$, compared to $U_{w=1.0} = 2.194$ for `Qwen3.5-4B Q8_0 Few-Shot` at 451.5 ms and $U_{w=1.0} = 2.870$ for `Qwen3.5-9B Q4_K_M Few-Shot` at 646.5 ms).

2. **RQ2 — Precision Cliffs, Reasoning Overhead, and Adaptation Regimes**:
   - **Quantization Cliffs (`FP16 → Q2_K`)**: Larger Few-Shot models (`Qwen3.5-4B`) remain surprisingly resilient (`0.7688 F1 @ Q4_K_M` → `0.7802 @ Q3_K_M` → `0.7348 @ Q2_K`), whereas 1.7B–3.8B routers experience a steep `Q3_K_M → Q2_K` cliff (`Llama-3.2-3B`: `0.6617 → 0.5866 → 0.3424`; `Qwen3.5-2B`: `0.6681 @ Q8_0 → 0.5951 @ Q4_K_M → 0.4214 @ Q2_K` with Security Recall collapsing from `71.64%` to `29.35%`; `Qwen3-1.7B QLoRA`: `0.7619 @ Q4_K_M → 0.6535 @ Q3_K_M → 0.2062 @ Q2_K` with `0.00%` Security Recall). Sub-1B `Qwen3.5-0.8B Q2_K` undergoes complete mode collapse (`0.1112 F1`).
   - **Calibration-Time Overthinking (`think=low` vs. `think=off`)**: Enabling bounded internal reasoning on `Qwen3-1.7B Q4_K_M` degrades Test performance (**59.15% → 45.61% accuracy**, **76.12% → 45.77% Security Recall**, **$U_{w=1.0}: 3.793 → 7.377$**) while inflating $p_{50}$ latency by **7.0×** (`250.7 ms → 1,744.6 ms` norm).
   - **Mode A vs. Mode B Adaptation**: On `Qwen3.5-2B`, progressing from Zero-Shot (`41.80% Acc`, `U=7.440`) → Few-Shot (`61.48% Acc`, `U=4.477`) → Calibration-only 4-bit QLoRA (`96.93% Acc`, `U=0.438`) closes the entire gap to larger backbones inside 4 GB VRAM.

3. **RQ3 — Pareto Frontier & Cost-Weighted Routing Utility ($U$)**:  
   Only **two configurations** lie on the dual-GPU Pareto frontier for both **Compute vs. Macro F1** and **Latency vs. Macro F1**: **`qwen3.5-2b NF4 QLoRA`** (`0.9690 F1`, `647.0 ms`, `663.5 GPU-s/1k`) and **`deberta-v3-small FP16 Encoder`** (`0.9327 F1`, `5.8 ms`, `6.7 GPU-s/1k`).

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

- **`Qwen3.5-4B Q8_0`**: 67.00% Acc, 0.6693 Macro F1, 82.61% Security Recall, 100.00% Fast Retention, $457.7\text{ ms}$ $p_{50}$ ($U_{w=1.0} = 4.193$).
- **`Qwen3.5-9B Q4_K_M`**: 70.00% Acc, 0.7003 Macro F1, 78.26% Security Recall, 96.15% Fast Retention, $745.0\text{ ms}$ $p_{50}$ ($U_{w=1.0} = 4.503$).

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

## 3. Unified Locked Test Leaderboard (`N=945`, Anchor-Normalized)

Results below cover **54 total Locked Test runs** (`47` RTX 3050 4 GB + `7` RTX 4060 8 GB). Note: Across `ground_truth_qwen3.5_9b.jsonl`, `ground_truth_gemma4_e4b.jsonl`, and `ground_truth_ministral3_8b.jsonl`, all three ground-truth files locked by Partner B share identical class assignments across all 1,350 prompts (`0/1350` label diffs), yielding identical Test metrics across all three fast-path backbones.

### 3.1 Architecture Comparison: Supervised, Prompted GGUF, and Cascade Baselines

|  Rank   | Architecture / Model (Quant, Mode)     |    Acc     |  Macro F1  |  Sec Rec   |  Data Rec  |  Model Rec  |  Fast Ret   | Wasted Fast | Norm $p_{50}$ | GPU-s/1k | Peak VRAM | $U_{0.5}$ | $U_{1.0}$ | $U_{2.0}$ |
| :-----: | :------------------------------------- | :--------: | :--------: | :--------: | :--------: | :---------: | :---------: | :---------: | :-----------: | :------: | :-------: | :-------: | :-------: | :-------: |
| **1 ★** | **`qwen3.5-2b` (NF4, QLoRA)**          | **96.93%** | **0.9690** | **96.52%** | **96.98%** | **100.00%** |   93.47%    |    0.00%    |   647.0 ms    |  663.5   | 3,594 MiB | **0.405** | **0.438** | **0.504** |
| **2 ★** | **`deberta-v3-small` (FP16, Encoder)** |   93.33%   |   0.9327   |   94.03%   |   92.46%   |   96.00%    |   90.20%    |    0.00%    |  **5.8 ms**   | **6.7**  | 3,020 MiB |   0.752   |   0.752   |   0.752   |
|  **3**  | `modernbert-base` (FP16, Encoder 8K)   |   92.38%   |   0.9222   |   92.04%   |   92.46%   |   99.00%    |   84.49%    |    0.00%    |    8.9 ms     |   14.3   | 3,742 MiB |   0.921   |   0.921   |   0.922   |
|  **4**  | `qwen3-1.7b` (NF4, QLoRA)              |   87.30%   |   0.8732   |   89.55%   |   77.89%   |   93.00%    |   86.12%    |    0.00%    |   573.9 ms    |  581.9   | 2,812 MiB |   1.333   |   1.362   |   1.419   |
|  **5**  | `qwen3.5-4b` (Q3_K_M, Few-Shot)        |   78.84%   |   0.7802   | **96.52%** |   55.78%   |   78.33%    |   83.67%    |    0.00%    |   669.6 ms    |  728.8   | 2,978 MiB |   1.340   |   1.376   |   1.449   |
|  **6**  | `qwen3.5-4b` (Q4_K_M, Few-Shot)        |   77.46%   |   0.7688   |   94.03%   |   57.79%   |   72.00%    |   86.53%    |    0.00%    |   642.6 ms    |  700.0   | 3,404 MiB |   1.729   |   1.764   |   1.834   |
|  **7**  | `qwen3.5-4b` (Q2_K, Few-Shot)          |   74.18%   |   0.7348   |   86.57%   |   59.30%   |   93.67%    |   52.24%    |    0.00%    |   656.1 ms    |  749.6   | 2,647 MiB |   2.054   |   2.092   |   2.167   |
|  **8**  | `llama-3.2-3b-instruct` (Q4_K_M, FS)   |   66.88%   |   0.6617   |   92.04%   |   50.75%   |   64.67%    |   62.04%    |    0.00%    |   262.4 ms    |  318.0   | 2,994 MiB |   2.106   |   2.122   |   2.154   |
|  **9**  | `qwen3.5-4b` (Q8_0, Few-Shot) [8GB]    |   73.76%   |   0.7367   |   93.53%   |   47.24%   |   66.67%    |   87.76%    |    0.00%    |   451.5 ms    |  514.5   | 4,137 MiB |   2.191   |   2.194   |   2.200   |
| **10**  | `qwen3.5-9b` (Q4_K_M, Few-Shot) [8GB]  |   70.16%   |   0.6721   |   88.06%   |   21.61%   |   66.67%    |   99.18%    |    0.00%    |   646.5 ms    |  742.9   | 6,637 MiB |   2.865   |   2.870   |   2.880   |
| **11**  | `phi-4-mini-instruct` (Q4_K_M, FS)     |   54.39%   |   0.5195   |   92.54%   |   25.63%   |   56.00%    |   44.49%    |    0.00%    |   332.9 ms    |  392.7   | 3,514 MiB |   2.863   |   2.882   |   2.921   |
| **13**  | `qwen3.5-4b` (Q4_K_M, Zero-Shot)       |   64.23%   |   0.6396   |   89.55%   |   40.70%   |   33.67%    | **100.00%** |    0.00%    |   582.4 ms    |  636.4   | 3,404 MiB |   3.284   |   3.316   |   3.379   |
| **14**  | `qwen3.5-4b` (Q8_0, Zero-Shot) [8GB]   |   61.38%   |   0.6082   |   88.56%   |   38.69%   |   27.00%    |   99.59%    |    0.00%    |   413.4 ms    |  459.7   | 4,137 MiB |   3.535   |   3.539   |   3.548   |
| **15**  | `qwen3.5-9b` (Q4_K_M, Zero-Shot) [8GB] |   62.12%   |   0.6160   |   87.06%   |   30.15%   |   35.67%    | **100.00%** |    0.00%    |   619.6 ms    |  690.0   | 6,637 MiB |   3.568   |   3.574   |   3.586   |
| **16**  | `qwen3-1.7b` (Q4_K_M, QLoRA GGUF)      |   75.34%   |   0.7619   |   73.63%   |   71.86%   |   60.33%    |   97.96%    |    0.00%    |   117.0 ms    |  139.0   | 2,269 MiB |   3.451   |   3.458   |   3.471   |
| **20**  | `Cascade qwen3.5-9b` (Q4_K_M, **k=3**) |   62.65%   |   0.6281   |   79.60%   |   73.87%   |   75.33%    |   24.08%    |   72.03%    | 42,808.3 ms   | 41,699.4 | 6,676 MiB |   3.490   |   3.792   |   4.394   |
| **22**  | `Cascade qwen3.5-9b` (Q4_K_M, **k=5**) |   63.28%   |   0.6212   |   83.08%   |   75.88%   |   79.67%    |   16.73%    |   76.82%    | 70,945.2 ms   | 68,928.6 | 6,800 MiB |   3.368   |   3.868   |   4.867   |
| **25**  | `qwen3-1.7b` (Q4_K_M, Few-Shot)        |   59.15%   |   0.5661   |   76.12%   |   23.12%   |   68.67%    |   62.86%    |    0.00%    |   250.7 ms    |  284.2   | 2,162 MiB |   3.779   |   3.793   |   3.821   |
| **28**  | `Cascade qwen3.5-9b` (Q4_K_M, **k=2**) |   58.52%   |   0.6086   |   72.14%   |   63.32%   |   64.33%    |   36.33%    |   58.08%    | 28,631.2 ms   | 27,935.9 | 6,676 MiB |   4.349   |   4.550   |   4.952   |
| **31**  | `qwen3.5-2b` (Q4_K_M, Few-Shot)        |   61.48%   |   0.5951   |   71.64%   |   24.12%   |   50.00%    |   97.55%    |    0.00%    |   330.7 ms    |  363.3   | 1,914 MiB |   4.459   |   4.477   |   4.513   |
| **34**  | `smollm3-3b` (Q4_K_M, Few-Shot)        |   58.20%   |   0.5812   |   65.67%   |   32.66%   |   49.67%    |   83.27%    |    0.00%    |   319.0 ms    |  372.9   | 2,740 MiB |   5.008   |   5.027   |   5.063   |
| **43**  | `qwen3-1.7b` (Q4_K_M, FS `think=low`)  |   45.61%   |   0.4036   |   45.77%   |   3.52%    |   40.67%    |   85.71%    |    0.00%    |  1,744.6 ms   | 1,782.1  | 2,162 MiB |   7.288   |   7.377   |   7.556   |
| **46**  | `lfm2.5-1.2b` (Q4_K_M, Few-Shot)       |   26.46%   |   0.2008   |   45.27%   |   0.50%    |    6.33%    |   56.73%    |    0.00%    |   138.0 ms    |  160.9   | 1,402 MiB |   7.468   |   7.476   |   7.491   |

_(★ = Pareto-optimal on Compute vs. F1 and Latency vs. F1.)_

---

## 4. Quantization Cliff Analysis (`FP16 → Q8_0 → Q4_K_M → Q3_K_M → Q2_K`)

| Model Family (Mode)              | Precision               | 4-Class Acc |  Macro F1  | Sec Trap Rec | Fast Retention | Norm $p_{50}$ | Peak VRAM | $U_{1.0}$ |
| :------------------------------- | :---------------------- | :---------: | :--------: | :----------: | :------------: | :-----------: | :-------: | :-------: |
| **`qwen3-1.7b` (QLoRA)**         | **NF4 (PyTorch 4-bit)** | **87.30%**  | **0.8732** |  **89.55%**  |     86.12%     |   573.9 ms    | 2,812 MiB | **1.362** |
| **`qwen3-1.7b` (QLoRA)**         | `Q4_K_M` (GGUF)         |   75.34%    |   0.7619   |    73.63%    |   **97.96%**   | **117.0 ms**  | 2,269 MiB |   3.458   |
| **`qwen3-1.7b` (QLoRA)**         | `Q3_K_M` (GGUF)         |   66.46%    |   0.6535   |    51.24%    |     90.61%     |   127.9 ms    | 2,109 MiB |   5.296   |
| **`qwen3-1.7b` (QLoRA)**         | `Q2_K` (GGUF)           |   30.69%    |   0.2062   |  **0.00%**   |     1.22%      |   276.4 ms    | 1,955 MiB |   9.868   |
| **`qwen3.5-4b` (Few-Shot)**      | `Q4_K_M`                |   77.46%    |   0.7688   |    94.03%    |   **86.53%**   | **642.6 ms**  | 3,404 MiB |   1.764   |
| **`qwen3.5-4b` (Few-Shot)**      | `Q3_K_M`                | **78.84%**  | **0.7802** |  **96.52%**  |     83.67%     |   669.6 ms    | 2,978 MiB | **1.376** |
| **`qwen3.5-4b` (Few-Shot)**      | `Q2_K`                  |   74.18%    |   0.7348   |    86.57%    |     52.24%     |   656.1 ms    | 2,647 MiB |   2.092   |
| **`phi-4-mini-instruct` (FS)**   | `Q4_K_M`                |   54.39%    |   0.5195   |    92.54%    |     44.49%     |   332.9 ms    | 3,514 MiB | **2.882** |
| **`phi-4-mini-instruct` (FS)**   | `Q3_K_M`                | **56.72%**  | **0.5414** |    81.59%    |   **51.02%**   | **304.4 ms**  | 3,148 MiB |   3.513   |
| **`phi-4-mini-instruct` (FS)**   | `Q2_K`                  |   31.43%    |   0.2082   |    96.02%    |     0.41%      |   376.2 ms    | 2,734 MiB |   3.014   |
| **`llama-3.2-3b-instruct` (FS)** | `Q4_K_M`                | **66.88%**  | **0.6617** |  **92.04%**  |   **62.04%**   |   262.4 ms    | 2,994 MiB | **2.122** |
| **`llama-3.2-3b-instruct` (FS)** | `Q3_K_M`                |   61.27%    |   0.5866   |    89.05%    |     31.84%     |   272.4 ms    | 2,670 MiB |   2.527   |
| **`llama-3.2-3b-instruct` (FS)** | `Q2_K`                  |   40.21%    |   0.3424   |    71.64%    |     37.55%     | **246.6 ms**  | 2,362 MiB |   4.951   |
| **`qwen3.5-2b` (Few-Shot)**      | `Q8_0`                  | **66.77%**  | **0.6681** |    69.65%    |     89.39%     |   405.4 ms    | 2,548 MiB | **4.104** |
| **`qwen3.5-2b` (Few-Shot)**      | `Q4_K_M`                |   61.48%    |   0.5951   |  **71.64%**  |   **97.55%**   | **330.7 ms**  | 1,914 MiB |   4.477   |
| **`qwen3.5-2b` (Few-Shot)**      | `Q3_K_M`                |   59.15%    |   0.5679   |  **71.64%**  |     88.98%     |   357.7 ms    | 1,748 MiB |   4.553   |
| **`qwen3.5-2b` (Few-Shot)**      | `Q2_K`                  |   46.56%    |   0.4214   |    29.35%    |     38.78%     |   349.6 ms    | 1,618 MiB |   7.388   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `FP16`                  |   49.74%    |   0.4653   |    41.29%    |     22.86%     |   435.3 ms    | 2,121 MiB |   6.302   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q8_0`                  | **51.01%**  | **0.4851** |    39.80%    |   **28.98%**   |   477.8 ms    | 1,433 MiB |   6.391   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q4_K_M`                |   46.35%    |   0.3839   |    53.23%    |     1.63%      | **287.1 ms**  | 1,166 MiB | **5.458** |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q3_K_M`                |   38.41%    |   0.2507   |    32.34%    |     0.00%      |   463.0 ms    | 1,107 MiB |   7.276   |
| **`qwen3.5-0.8b` (Few-Shot)**    | `Q2_K`                  |   22.75%    |   0.1112   |  100.00%\*   |     0.00%      |   357.5 ms    | 1,061 MiB |   2.990   |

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
| **`qwen3.5-4b` (`Q8_0`, FS, RTX 4060)**       |  **3.37 FPEU**  |  **6.28 FPEU**   |  **14.99 FPEU**  |  **29.52 FPEU**  |
| **`qwen3.5-9b` (`Q4_K_M`, FS, RTX 4060)**     |  **3.06 FPEU**  |  **5.57 FPEU**   |  **13.11 FPEU**  |  **25.68 FPEU**  |
| **`qwen3.5-4b` (`Q4_K_M`, Few-Shot)**         |    3.72 FPEU    |    7.06 FPEU     |    17.08 FPEU    |    33.77 FPEU    |
| **`deberta-v3-small` (`FP16`, Encoder)**      |    4.03 FPEU    |    7.76 FPEU     |    18.95 FPEU    |    37.61 FPEU    |
| **`qwen3.5-2b` (`NF4`, QLoRA)**               |    4.08 FPEU    |    7.86 FPEU     |    19.21 FPEU    |    38.12 FPEU    |
| **`modernbert-base` (`FP16`, Encoder)**       |    4.10 FPEU    |    7.92 FPEU     |    19.36 FPEU    |    38.44 FPEU    |
| **`Cascade qwen3.5-9b` (`k=2`, RTX 4060)**    |    6.58 FPEU    |    10.15 FPEU    |    20.88 FPEU    |    38.77 FPEU    |
| **`Cascade qwen3.5-9b` (`k=3`, RTX 4060)**    |    8.20 FPEU    |    12.39 FPEU    |    24.98 FPEU    |    45.96 FPEU    |
| **`Cascade qwen3.5-9b` (`k=5`, RTX 4060)**    |   10.40 FPEU    |    14.80 FPEU    |    28.01 FPEU    |    50.02 FPEU    |

---

## 7. Visual Deliverables (`results/eval/figures/`)

- [confusion_matrices_4x4.png](eval/figures/confusion_matrices_4x4.png) — 4×4 row-normalized confusion matrices (`Qwen3.5-4B Q3_K_M`, `Qwen3.5-2B QLoRA`, `ModernBERT-base`, `DeBERTa-v3-small`, `Cascade k=2`, `Cascade k=5`)
- [quantization_cliffs.png](eval/figures/quantization_cliffs.png) — `FP16 → Q2_K` Macro F1 and Security Trap Recall across 7 model families + `Qwen3-1.7B` QLoRA
- [pareto_frontiers.png](eval/figures/pareto_frontiers.png) — Compute vs. Macro F1 and Latency vs. Macro F1 across all 50 Test configurations
- [cost_curves_fpeu.png](eval/figures/cost_curves_fpeu.png) — End-to-end FPEU cost scaling across 5×–50× slow-worker multipliers
- [cascade_confidently_wrong_audit.png](eval/figures/cascade_confidently_wrong_audit.png) — Per-category `FAST`-leakage rate comparison across Categories `B7`–`E27`
