"""Verified Hugging Face GGUF & Ollama pull registry for Partner A (RTX 3050 4 GB).

Keeps `configs/models_4gb.yaml` SHA-256 locked untouched while providing exact text-only
(no mmproj) `hf.co/<org>/<repo>:<quant_tag>` references for every quantization in the
Partner A matrix (FP16 down to Q2_K, all weight files strictly < 2.7 GB).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from src.harness.manifests import RouterModelEntry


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


# Known Hugging Face text-only GGUF repositories for Partner B's 8 GB manifest (`models_8gb.yaml`)
_HF_GGUF_REPO_BY_MODEL_ID: dict[str, str] = {
    "phi-4-mini-instruct": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
    "llama-3.2-3b-instruct": "unsloth/Llama-3.2-3B-Instruct-GGUF",
    "smollm3-3b": "unsloth/SmolLM3-3B-GGUF",
    "qwen3.5-4b": "unsloth/Qwen3.5-4B-GGUF",
    "qwen3.5-9b": "unsloth/Qwen3.5-9B-GGUF",
    "qwen3-8b": "unsloth/Qwen3-8B-GGUF",
    "gemma-4-e2b": "unsloth/gemma-4-E2B-it-GGUF",
    "gemma-4-e4b": "unsloth/gemma-4-E4B-it-GGUF",
    "ministral-3-8b-instruct": "unsloth/Ministral-3-8B-Instruct-2512-GGUF",
}


def resolve_ollama_source(model_id: str, quant_level: str) -> ModelQuantSource:
    """Resolve the verified Ollama pull reference for a Partner A (model_id, quant) pair."""
    key = (model_id, quant_level)
    if key not in PARTNER_A_SOURCES:
        raise KeyError(f"No verified Ollama GGUF source registered for {model_id} ({quant_level})")
    return PARTNER_A_SOURCES[key]


def resolve_ollama_source_for_entry(
    model: RouterModelEntry,
    quant_level: str,
) -> ModelQuantSource:
    """Resolve Ollama GGUF pull metadata for any Partner A (4 GB) or Partner B (8 GB) entry."""
    key = (model.model_id, quant_level)
    if key in PARTNER_A_SOURCES:
        return PARTNER_A_SOURCES[key]

    qspec = model.quantizations.get(quant_level)
    est_gb = float(qspec.est_weight_gb) if qspec is not None else 0.0
    gguf_tag = "F16" if quant_level.upper() == "FP16" else quant_level
    hf_gguf_repo = _HF_GGUF_REPO_BY_MODEL_ID.get(model.model_id)
    if hf_gguf_repo:
        ollama_ref = f"hf.co/{hf_gguf_repo}:{gguf_tag}"
    else:
        ollama_ref = model.ollama_tag or f"hf.co/{model.hf_repo}:{gguf_tag}"
        hf_gguf_repo = model.hf_repo
    return ModelQuantSource(
        model_id=model.model_id,
        quant_level=quant_level,
        ollama_ref=ollama_ref,
        hf_gguf_repo=hf_gguf_repo,
        gguf_quant_tag=gguf_tag,
        actual_weight_gb=est_gb,
        supports_think_toggle=model.supports_reasoning_low,
    )


def _normalize_ollama_endpoint(host: str) -> str:
    raw = host.strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.replace("://0.0.0.0:", "://127.0.0.1:").rstrip("/")


def list_installed_ollama_models(ollama_host: str) -> set[str]:
    """Query Ollama `/api/tags` and return lowercase installed model names."""
    endpoint = _normalize_ollama_endpoint(ollama_host)
    resp = httpx.get(f"{endpoint}/api/tags", timeout=10.0)
    resp.raise_for_status()
    models = resp.json().get("models") or []
    return {str(m.get("name") or m.get("model") or "").strip().lower() for m in models}


def _manifest_path_for_ref(ollama_ref: str) -> Path | None:
    """Resolve `~/.ollama/models/manifests/...` path for an `hf.co/<org>/<repo>:<tag>` ref."""
    if ":" not in ollama_ref:
        return None
    repo_part, tag_part = ollama_ref.rsplit(":", 1)
    base = Path.home() / ".ollama" / "models" / "manifests"
    cand = base / repo_part / tag_part
    if cand.exists():
        return cand
    # Ollama stores some tags case-insensitively on disk
    parent = base / repo_part
    if parent.exists():
        for child in parent.iterdir():
            if child.name.lower() == tag_part.lower() and child.is_file():
                return child
    return None


def ensure_text_only_ollama_model(
    source: ModelQuantSource,
    *,
    ollama_host: str,
    remove_bloated_original: bool = True,
) -> str:
    """Strip any auto-pulled `mmproj` vision projector layer so Ollama runs strictly text-only.

    Phase 0 Step 3 requires `text_only_no_mmproj=true`. When Hugging Face GGUF repos (e.g.
    `unsloth/Qwen3.5-*`) include an `mmproj` file, Ollama pulls it as a `projector` layer
    consuming up to ~640 MiB extra VRAM. Creating a local `fmos-textonly-*` tag referencing ONLY
    the model GGUF blob drops the projector cleanly with zero extra download or disk duplication.
    """
    textonly_tag = f"fmos-textonly-{source.model_id}:{source.quant_level.lower()}"
    installed = list_installed_ollama_models(ollama_host)
    if textonly_tag.lower() in installed:
        return textonly_tag

    mpath = _manifest_path_for_ref(source.ollama_ref)
    if mpath is None:
        return source.ollama_ref

    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    layers = manifest.get("layers") or []
    has_projector = any("projector" in str(layer.get("mediaType", "")).lower() for layer in layers)
    if not has_projector:
        return source.ollama_ref

    model_layer = next(
        (layer for layer in layers if str(layer.get("mediaType", "")).endswith(".model")),
        None,
    )
    if model_layer is None:
        return source.ollama_ref

    digest = str(model_layer["digest"]).replace(":", "-")
    blob_path = Path.home() / ".ollama" / "models" / "blobs" / digest
    if not blob_path.exists():
        return source.ollama_ref

    binary = shutil.which("ollama")
    if not binary:
        return source.ollama_ref

    full_env = {**os.environ, "OLLAMA_HOST": ollama_host}
    with tempfile.NamedTemporaryFile(
        "w", suffix=".Modelfile", delete=False, encoding="utf-8"
    ) as tf:
        tf.write(f"FROM {blob_path}\n")
        mf_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [binary, "create", textonly_tag, "-f", str(mf_path)],
            env=full_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed creating text-only Ollama tag {textonly_tag}: {proc.stderr.strip()}"
            )
    finally:
        mf_path.unlink(missing_ok=True)

    if remove_bloated_original:
        ollama_remove_model(source.ollama_ref, ollama_host=ollama_host)
    return textonly_tag


def ollama_pull_model(
    ollama_ref: str,
    *,
    ollama_host: str,
    source: ModelQuantSource | None = None,
) -> str:
    """Pull a model into Ollama if missing and strip any `mmproj` vision projector layer."""
    installed = list_installed_ollama_models(ollama_host)
    if source is not None:
        textonly_tag = f"fmos-textonly-{source.model_id}:{source.quant_level.lower()}"
        if textonly_tag.lower() in installed:
            return textonly_tag
    if ollama_ref.lower() not in installed:
        binary = shutil.which("ollama")
        if not binary:
            raise RuntimeError("`ollama` binary not found in PATH.")
        full_env = {**os.environ, "OLLAMA_HOST": ollama_host}
        proc = subprocess.run([binary, "pull", ollama_ref], env=full_env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"`ollama pull {ollama_ref}` exited with code {proc.returncode}")

    if source is not None:
        return ensure_text_only_ollama_model(source, ollama_host=ollama_host)
    return ollama_ref


def ollama_remove_model(ollama_ref: str, *, ollama_host: str) -> None:
    """Remove a pulled model from Ollama to reclaim local disk space."""
    binary = shutil.which("ollama")
    if not binary:
        return
    full_env = {**os.environ, "OLLAMA_HOST": ollama_host}
    subprocess.run(
        [binary, "rm", ollama_ref],
        env=full_env,
        capture_output=True,
        text=True,
        check=False,
    )


def ollama_cleanup_source(
    source: ModelQuantSource,
    active_tag: str | None = None,
    *,
    ollama_host: str,
) -> None:
    """Unload and remove every Ollama tag associated with a pulled Partner A quant."""
    candidates = {
        tag
        for tag in (
            active_tag,
            f"fmos-textonly-{source.model_id}:{source.quant_level.lower()}",
            source.ollama_ref,
        )
        if tag
    }
    try:
        installed = list_installed_ollama_models(ollama_host)
    except Exception:
        installed = set()

    for tag in sorted(candidates):
        ollama_unload_model(tag, ollama_host=ollama_host)
        if not installed or tag.lower() in installed:
            ollama_remove_model(tag, ollama_host=ollama_host)


def purge_hf_model_cache(hf_repo: str) -> None:
    """Remove a downloaded Hugging Face Hub model cache directory after training/eval finishes."""
    cache_root = Path(
        os.environ.get("HF_HUB_CACHE")
        or (Path(os.environ["HF_HOME"]) / "hub" if "HF_HOME" in os.environ else "")
        or (Path.home() / ".cache" / "huggingface" / "hub")
    )
    repo_dir = cache_root / f"models--{hf_repo.replace('/', '--')}"
    if repo_dir.exists():
        shutil.rmtree(repo_dir, ignore_errors=True)


def ollama_unload_model(ollama_ref: str, *, ollama_host: str) -> None:
    """Explicitly evict a model from GPU VRAM (`keep_alive: 0`) before loading the next quant."""
    endpoint = _normalize_ollama_endpoint(ollama_host)
    with contextlib.suppress(Exception):
        httpx.post(
            f"{endpoint}/api/generate",
            json={"model": ollama_ref, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=15.0,
        )
