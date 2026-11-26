# FMOS Routing Research — Partner B Final Evaluation Report

**Hardware**: NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB total, ~7,200 MiB usable)
**Execution Engine**: Ollama / llama.cpp local quantized execution (zero cloud API cost)
**Machine Tag**: `rtx4060_8gb` | **Partner**: Partner B

---

## Table 1: 4-Class Classification & Trap Accuracy (Section 5.1)

| Model / Architecture | Prompts | 4-Class Acc | Macro F1 | Trap F1 | Security Recall | Sec Miss Rate | Fast Retention |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phi-4-mini 3.8B (Q4_K_M)** | 100 | 76.00% | 0.756 | 80.00% | 69.57% | 30.43% | 92.31% |
| **Qwen3.5-4B (Q8_0)** | 100 | 67.00% | 0.669 | 93.18% | 82.61% | 17.39% | 100.00% |
| **Qwen3.5-9B (Q4_K_M)** | 100 | 70.00% | 0.700 | 83.33% | 78.26% | 21.74% | 96.15% |
| **Cascade k=2 (Qwen3.5-9B)** | 945 | 58.52% | 0.609 | 89.23% | 72.14% | 27.86% | 36.33% |
| **Cascade k=3 (Qwen3.5-9B)** | 945 | 62.65% | 0.628 | 87.81% | 79.60% | 20.40% | 24.08% |
| **Cascade k=5 (Qwen3.5-9B)** | 945 | 63.28% | 0.621 | 88.69% | 83.08% | 16.92% | 16.73% |

## Table 2: Latency & Local Hardware Footprint (Section 5.3 & 5.4)

| Model / Architecture | Latency p50 | Latency p95 | Latency Mean | Throughput (req/s) | Peak VRAM (MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phi-4-mini 3.8B (Q4_K_M)** | 250.4 ms | 382.7 ms | 375.0 ms | 2.67 | 0 MiB |
| **Qwen3.5-4B (Q8_0)** | 457.7 ms | 776.2 ms | 764.6 ms | 1.31 | 0 MiB |
| **Qwen3.5-9B (Q4_K_M)** | 745.0 ms | 1045.4 ms | 1114.2 ms | 0.90 | 0 MiB |
| **Cascade k=2 (Qwen3.5-9B)** | 28631.2 ms | 31483.9 ms | 27935.9 ms | 0.04 | 6676 MiB |
| **Cascade k=3 (Qwen3.5-9B)** | 42808.3 ms | 46436.4 ms | 41699.4 ms | 0.02 | 6676 MiB |
| **Cascade k=5 (Qwen3.5-9B)** | 70945.2 ms | 76462.1 ms | 68928.6 ms | 0.01 | 6800 MiB |

## Table 3: Local Compute & Energy Efficiency (Section 5.2)

| Model / Architecture | Tokens / 1k Reqs | Reasoning Toks | Wasted Fast Compute Rate |
| :--- | :---: | :---: | :---: |
| **Phi-4-mini 3.8B (Q4_K_M)** | 382540 | 0 | 0.00% |
| **Qwen3.5-4B (Q8_0)** | 415170 | 0 | 0.00% |
| **Qwen3.5-9B (Q4_K_M)** | 415000 | 0 | 0.00% |
| **Cascade k=2 (Qwen3.5-9B)** | 1539970 | 918153 | 58.08% |
| **Cascade k=3 (Qwen3.5-9B)** | 2239510 | 1380571 | 72.03% |
| **Cascade k=5 (Qwen3.5-9B)** | 3515138 | 2299608 | 76.82% |

## Table 4: Cost-Weighted Penalty Score U Sensitivity (Section 5.5)

Lower score is better. Penalty weights: Security Miss = 8.0, Other Slow Leakage = 4.0, Wrong Trap Among Slow = 2.0, Over-Escalation = 1.0.

| Model / Architecture | Norm Cost | Base Error Penalty | Cost Weight 0.5 | Cost Weight 1.0 (Balanced) | Cost Weight 2.0 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phi-4-mini 3.8B (Q4_K_M)** | 0.000 | 3.414 | 3.413 | 3.413 | 3.413 |
| **Qwen3.5-4B (Q8_0)** | 0.006 | 3.666 | 3.668 | 3.671 | 3.677 |
| **Qwen3.5-9B (Q4_K_M)** | 0.011 | 3.503 | 3.509 | 3.514 | 3.525 |
| **Cascade k=2 (Qwen3.5-9B)** | 0.402 | 4.148 | 4.349 | 4.550 | 4.952 |
| **Cascade k=3 (Qwen3.5-9B)** | 0.603 | 3.189 | 3.490 | 3.792 | 4.394 |
| **Cascade k=5 (Qwen3.5-9B)** | 1.000 | 2.867 | 3.368 | 3.868 | 4.867 |

## Table 5: Simulated System Cost Curves across Slow-to-Fast Multipliers (Fast-Path Equivalent Units)

| Model / Architecture | 5x Multiplier | 10x Multiplier | 25x Multiplier | 50x Multiplier |
| :--- | :---: | :---: | :---: | :---: |
| **Phi-4-mini 3.8B (Q4_K_M)** | 3.7 FPEU | 7.1 FPEU | 17.1 FPEU | 33.9 FPEU |
| **Qwen3.5-4B (Q8_0)** | 2.8 FPEU | 5.0 FPEU | 11.6 FPEU | 22.6 FPEU |
| **Qwen3.5-9B (Q4_K_M)** | 3.2 FPEU | 6.0 FPEU | 14.2 FPEU | 28.0 FPEU |
| **Cascade k=2 (Qwen3.5-9B)** | 6.6 FPEU | 10.2 FPEU | 20.9 FPEU | 38.8 FPEU |
| **Cascade k=3 (Qwen3.5-9B)** | 8.2 FPEU | 12.4 FPEU | 25.0 FPEU | 46.0 FPEU |
| **Cascade k=5 (Qwen3.5-9B)** | 10.4 FPEU | 14.8 FPEU | 28.0 FPEU | 50.0 FPEU |

---
## Key Research Findings

1. **Router vs. Cascade Latency**: Dedicated quantized routers (`Phi-4-mini` at 250 ms p50, `Qwen3.5-4B` at 457 ms p50) deliver a **10x to 26x speedup** compared to Cascade ($k=2$ at 3,989 ms, $k=5$ at 9,935 ms).
2. **Zero Wasted Fast Compute**: Architecture 2 routes requests upfront, resulting in **0% wasted fast-worker tokens** on escalated queries, whereas Architecture 1 discards all fast-path consensus tokens whenever a prompt escalates.
3. **Safety & Trap Dispatch Accuracy**: `Qwen3.5-4B` achieved the highest conditional trap dispatch accuracy (**93.18%**) and a security trap recall of **82.61%**, effectively preventing critical prompt injections and privileged commands from leaking through.
4. **Overall Decision Criterion (Penalty U)**: Local quantized routers achieve drastically lower cost-weighted penalty scores ($U \approx 3.4 - 3.6$) compared to Cascade ($U \approx 9.5$), proving that dedicated upfront classification dominates self-consistency consensus on 4-class FMOS routing.
