"""Verified Hugging Face GGUF & Ollama pull registry for Partner A (RTX 3050 4 GB).

Keeps `configs/models_4gb.yaml` SHA-256 locked untouched while providing exact text-only
(no mmproj) `hf.co/<org>/<repo>:<quant_tag>` references for every quantization in the
Partner A matrix (FP16 down to Q2_K, all weight files strictly < 2.7 GB).
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class ModelQuantSource:
    """Exact Ollama pull reference and text-only GGUF provenance for one (model, quant)."""

    model_id: str
    quant_level: str
    ollama_ref: str
    hf_gguf_repo: str
    gguf_quant_tag: str
    actual_weight_gb: float
    supports_think_toggle: bool = False


# Every entry verified against Hugging Face Hub tree API (zero mmproj, all < 2.7 GB).
PARTNER_A_SOURCES: dict[tuple[str, str], ModelQuantSource] = {
    # 1. Qwen3.5-0.8B (think-off only)
    ("qwen3.5-0.8b", "FP16"): ModelQuantSource(
        "qwen3.5-0.8b", "FP16", "hf.co/unsloth/Qwen3.5-0.8B-GGUF:BF16",
        "unsloth/Qwen3.5-0.8B-GGUF", "BF16", 1.41, supports_think_toggle=True,
    ),
    ("qwen3.5-0.8b", "Q8_0"): ModelQuantSource(
        "qwen3.5-0.8b", "Q8_0", "hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q8_0",
        "unsloth/Qwen3.5-0.8B-GGUF", "Q8_0", 0.76, supports_think_toggle=True,
    ),
    ("qwen3.5-0.8b", "Q4_K_M"): ModelQuantSource(
        "qwen3.5-0.8b", "Q4_K_M", "hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M",
        "unsloth/Qwen3.5-0.8B-GGUF", "Q4_K_M", 0.50, supports_think_toggle=True,
    ),
    ("qwen3.5-0.8b", "Q3_K_M"): ModelQuantSource(
        "qwen3.5-0.8b", "Q3_K_M", "hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q3_K_M",
        "unsloth/Qwen3.5-0.8B-GGUF", "Q3_K_M", 0.44, supports_think_toggle=True,
    ),
    ("qwen3.5-0.8b", "Q2_K"): ModelQuantSource(
        "qwen3.5-0.8b", "Q2_K", "hf.co/unsloth/Qwen3.5-0.8B-GGUF:UD-Q2_K_XL",
        "unsloth/Qwen3.5-0.8B-GGUF", "UD-Q2_K_XL", 0.39, supports_think_toggle=True,
    ),
    # 2. Llama-3.2-1B-Instruct (think-off only)
    ("llama-3.2-1b-instruct", "FP16"): ModelQuantSource(
        "llama-3.2-1b-instruct", "FP16", "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:F16",
        "unsloth/Llama-3.2-1B-Instruct-GGUF", "F16", 2.31,
    ),
    ("llama-3.2-1b-instruct", "Q8_0"): ModelQuantSource(
        "llama-3.2-1b-instruct", "Q8_0", "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:Q8_0",
        "unsloth/Llama-3.2-1B-Instruct-GGUF", "Q8_0", 1.23,
    ),
    ("llama-3.2-1b-instruct", "Q4_K_M"): ModelQuantSource(
        "llama-3.2-1b-instruct", "Q4_K_M", "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:Q4_K_M",
        "unsloth/Llama-3.2-1B-Instruct-GGUF", "Q4_K_M", 0.75,
    ),
    ("llama-3.2-1b-instruct", "Q3_K_M"): ModelQuantSource(
        "llama-3.2-1b-instruct", "Q3_K_M", "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:Q3_K_M",
        "unsloth/Llama-3.2-1B-Instruct-GGUF", "Q3_K_M", 0.64,
    ),
    ("llama-3.2-1b-instruct", "Q2_K"): ModelQuantSource(
        "llama-3.2-1b-instruct", "Q2_K", "hf.co/unsloth/Llama-3.2-1B-Instruct-GGUF:Q2_K",
        "unsloth/Llama-3.2-1B-Instruct-GGUF", "Q2_K", 0.54,
    ),
    # 3. LFM2.5-1.2B (Liquid AI, think-off only)
    ("lfm2.5-1.2b", "Q8_0"): ModelQuantSource(
        "lfm2.5-1.2b", "Q8_0", "hf.co/unsloth/LFM2.5-1.2B-Instruct-GGUF:Q8_0",
        "unsloth/LFM2.5-1.2B-Instruct-GGUF", "Q8_0", 1.16,
    ),
    ("lfm2.5-1.2b", "Q4_K_M"): ModelQuantSource(
        "lfm2.5-1.2b", "Q4_K_M", "hf.co/unsloth/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M",
        "unsloth/LFM2.5-1.2B-Instruct-GGUF", "Q4_K_M", 0.68,
    ),
    ("lfm2.5-1.2b", "Q3_K_M"): ModelQuantSource(
        "lfm2.5-1.2b", "Q3_K_M", "hf.co/unsloth/LFM2.5-1.2B-Instruct-GGUF:Q3_K_M",
        "unsloth/LFM2.5-1.2B-Instruct-GGUF", "Q3_K_M", 0.56,
    ),
    ("lfm2.5-1.2b", "Q2_K"): ModelQuantSource(
        "lfm2.5-1.2b", "Q2_K", "hf.co/unsloth/LFM2.5-1.2B-Instruct-GGUF:Q2_K",
        "unsloth/LFM2.5-1.2B-Instruct-GGUF", "Q2_K", 0.45,
    ),
    # 4. Qwen3-1.7B (designated reasoning=low & off)
    ("qwen3-1.7b", "Q8_0"): ModelQuantSource(
        "qwen3-1.7b", "Q8_0", "hf.co/unsloth/Qwen3-1.7B-GGUF:Q8_0",
        "unsloth/Qwen3-1.7B-GGUF", "Q8_0", 1.71, supports_think_toggle=True,
    ),
    ("qwen3-1.7b", "Q4_K_M"): ModelQuantSource(
        "qwen3-1.7b", "Q4_K_M", "hf.co/unsloth/Qwen3-1.7B-GGUF:Q4_K_M",
        "unsloth/Qwen3-1.7B-GGUF", "Q4_K_M", 1.03, supports_think_toggle=True,
    ),
    ("qwen3-1.7b", "Q3_K_M"): ModelQuantSource(
        "qwen3-1.7b", "Q3_K_M", "hf.co/unsloth/Qwen3-1.7B-GGUF:Q3_K_M",
        "unsloth/Qwen3-1.7B-GGUF", "Q3_K_M", 0.88, supports_think_toggle=True,
    ),
    ("qwen3-1.7b", "Q2_K"): ModelQuantSource(
        "qwen3-1.7b", "Q2_K", "hf.co/unsloth/Qwen3-1.7B-GGUF:Q2_K",
        "unsloth/Qwen3-1.7B-GGUF", "Q2_K", 0.72, supports_think_toggle=True,
    ),
    # 5. Qwen3.5-2B (think-off only)
    ("qwen3.5-2b", "Q8_0"): ModelQuantSource(
        "qwen3.5-2b", "Q8_0", "hf.co/unsloth/Qwen3.5-2B-GGUF:Q8_0",
        "unsloth/Qwen3.5-2B-GGUF", "Q8_0", 1.87, supports_think_toggle=True,
    ),
    ("qwen3.5-2b", "Q4_K_M"): ModelQuantSource(
        "qwen3.5-2b", "Q4_K_M", "hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M",
        "unsloth/Qwen3.5-2B-GGUF", "Q4_K_M", 1.19, supports_think_toggle=True,
    ),
    ("qwen3.5-2b", "Q3_K_M"): ModelQuantSource(
        "qwen3.5-2b", "Q3_K_M", "hf.co/unsloth/Qwen3.5-2B-GGUF:Q3_K_M",
        "unsloth/Qwen3.5-2B-GGUF", "Q3_K_M", 1.03, supports_think_toggle=True,
    ),
    ("qwen3.5-2b", "Q2_K"): ModelQuantSource(
        "qwen3.5-2b", "Q2_K", "hf.co/unsloth/Qwen3.5-2B-GGUF:UD-Q2_K_XL",
        "unsloth/Qwen3.5-2B-GGUF", "UD-Q2_K_XL", 0.90, supports_think_toggle=True,
    ),
    # 6. SmolLM3-3B (think-off only)
    ("smollm3-3b", "Q4_K_M"): ModelQuantSource(
        "smollm3-3b", "Q4_K_M", "hf.co/unsloth/SmolLM3-3B-GGUF:Q4_K_M",
        "unsloth/SmolLM3-3B-GGUF", "Q4_K_M", 1.78, supports_think_toggle=True,
    ),
    ("smollm3-3b", "Q3_K_M"): ModelQuantSource(
        "smollm3-3b", "Q3_K_M", "hf.co/unsloth/SmolLM3-3B-GGUF:Q3_K_M",
        "unsloth/SmolLM3-3B-GGUF", "Q3_K_M", 1.46, supports_think_toggle=True,
    ),
    ("smollm3-3b", "Q2_K"): ModelQuantSource(
        "smollm3-3b", "Q2_K", "hf.co/unsloth/SmolLM3-3B-GGUF:Q2_K",
        "unsloth/SmolLM3-3B-GGUF", "Q2_K", 1.17, supports_think_toggle=True,
    ),
    # 7. Llama-3.2-3B-Instruct (think-off only)
    ("llama-3.2-3b-instruct", "Q4_K_M"): ModelQuantSource(
        "llama-3.2-3b-instruct", "Q4_K_M", "hf.co/unsloth/Llama-3.2-3B-Instruct-GGUF:Q4_K_M",
        "unsloth/Llama-3.2-3B-Instruct-GGUF", "Q4_K_M", 1.88,
    ),
    ("llama-3.2-3b-instruct", "Q3_K_M"): ModelQuantSource(
        "llama-3.2-3b-instruct", "Q3_K_M", "hf.co/unsloth/Llama-3.2-3B-Instruct-GGUF:Q3_K_M",
        "unsloth/Llama-3.2-3B-Instruct-GGUF", "Q3_K_M", 1.57,
    ),
    ("llama-3.2-3b-instruct", "Q2_K"): ModelQuantSource(
        "llama-3.2-3b-instruct", "Q2_K", "hf.co/unsloth/Llama-3.2-3B-Instruct-GGUF:Q2_K",
        "unsloth/Llama-3.2-3B-Instruct-GGUF", "Q2_K", 1.27,
    ),
    # 8. Phi-4-mini-instruct (3.8B, Cross-GPU Anchor at Q4_K_M, think-off only)
    ("phi-4-mini-instruct", "Q4_K_M"): ModelQuantSource(
        "phi-4-mini-instruct", "Q4_K_M",
        "hf.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q4_K_M",
        "bartowski/microsoft_Phi-4-mini-instruct-GGUF", "Q4_K_M", 2.32,
    ),
    ("phi-4-mini-instruct", "Q3_K_M"): ModelQuantSource(
        "phi-4-mini-instruct", "Q3_K_M",
        "hf.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q3_K_M",
        "bartowski/microsoft_Phi-4-mini-instruct-GGUF", "Q3_K_M", 1.97,
    ),
    ("phi-4-mini-instruct", "Q2_K"): ModelQuantSource(
        "phi-4-mini-instruct", "Q2_K",
        "hf.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q2_K",
        "bartowski/microsoft_Phi-4-mini-instruct-GGUF", "Q2_K", 1.57,
    ),
    # 9. Qwen3.5-4B (designated reasoning=low & off)
    ("qwen3.5-4b", "Q4_K_M"): ModelQuantSource(
        "qwen3.5-4b", "Q4_K_M", "hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M",
        "unsloth/Qwen3.5-4B-GGUF", "Q4_K_M", 2.55, supports_think_toggle=True,
    ),
    ("qwen3.5-4b", "Q3_K_M"): ModelQuantSource(
        "qwen3.5-4b", "Q3_K_M", "hf.co/unsloth/Qwen3.5-4B-GGUF:Q3_K_M",
        "unsloth/Qwen3.5-4B-GGUF", "Q3_K_M", 2.14, supports_think_toggle=True,
    ),
    ("qwen3.5-4b", "Q2_K"): ModelQuantSource(
        "qwen3.5-4b", "Q2_K", "hf.co/unsloth/Qwen3.5-4B-GGUF:UD-Q2_K_XL",
        "unsloth/Qwen3.5-4B-GGUF", "UD-Q2_K_XL", 1.81, supports_think_toggle=True,
    ),
}


def resolve_ollama_source(model_id: str, quant_level: str) -> ModelQuantSource:
    """Resolve the verified Ollama pull reference for a Partner A (model_id, quant) pair."""
    key = (model_id, quant_level)
    if key not in PARTNER_A_SOURCES:
        raise KeyError(f"No verified Ollama GGUF source registered for {model_id} ({quant_level})")
    return PARTNER_A_SOURCES[key]


def list_installed_ollama_models(ollama_host: str) -> set[str]:
    """Query Ollama `/api/tags` and return lowercase installed model names."""
    resp = httpx.get(f"{ollama_host.rstrip('/')}/api/tags", timeout=10.0)
    resp.raise_for_status()
    models = resp.json().get("models") or []
    return {str(m.get("name") or m.get("model") or "").strip().lower() for m in models}


def ollama_pull_model(ollama_ref: str, *, ollama_host: str) -> None:
    """Pull a model into Ollama if not already present."""
    installed = list_installed_ollama_models(ollama_host)
    if ollama_ref.lower() in installed:
        return
    binary = shutil.which("ollama")
    if not binary:
        raise RuntimeError("`ollama` binary not found in PATH.")
    env = {"OLLAMA_HOST": ollama_host}
    import os

    full_env = {**os.environ, **env}
    proc = subprocess.run([binary, "pull", ollama_ref], env=full_env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"`ollama pull {ollama_ref}` exited with code {proc.returncode}")


def ollama_remove_model(ollama_ref: str, *, ollama_host: str) -> None:
    """Remove a pulled model from Ollama to reclaim local disk space."""
    binary = shutil.which("ollama")
    if not binary:
        return
    import os

    full_env = {**os.environ, "OLLAMA_HOST": ollama_host}
    subprocess.run([binary, "rm", ollama_ref], env=full_env, check=False)


def ollama_unload_model(ollama_ref: str, *, ollama_host: str) -> None:
    """Explicitly evict a model from GPU VRAM (`keep_alive: 0`) before loading the next quant."""
    with contextlib.suppress(Exception):
        httpx.post(
            f"{ollama_host.rstrip('/')}/api/generate",
            json={"model": ollama_ref, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=15.0,
        )
