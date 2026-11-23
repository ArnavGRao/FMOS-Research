"""YAML manifest and GBNF grammar loaders & validators for `configs/`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.harness.schemas import CASCADE_REPLAY_SEEDS, TIER2_VERIFICATION_SEEDS

DESIGNATED_REASONING_LOW_ROUTERS: frozenset[str] = frozenset(
    {"qwen3-1.7b", "qwen3.5-4b", "qwen3-8b", "qwen3.5-9b", "gemma-4-e4b"}
)


class QuantSpec(BaseModel):
    """VRAM estimate for a specific model quantization."""

    est_weight_gb: float = Field(..., gt=0.0)
    est_total_vram_mb: int = Field(..., gt=0)
    anchor_only: bool = False


class RouterModelEntry(BaseModel):
    """Single router model entry inside `models_4gb.yaml` or `models_8gb.yaml`."""

    model_id: str
    display_name: str
    family: str
    tier: str
    params_b: float
    hf_repo: str
    ollama_tag: str | None = None
    supports_reasoning_low: bool = False
    reasoning_modes: list[str] = Field(default_factory=lambda: ["off"])
    thinking_budget_tokens: int = 0
    is_cross_gpu_anchor: bool = False
    anchor_quant: str | None = None
    lora_candidate: bool = False
    optional: bool = False
    weight_gb_range: tuple[float, float]
    quantizations: dict[str, QuantSpec]


class EncoderModelEntry(BaseModel):
    """Non-generative 4-class encoder baseline entry."""

    model_id: str
    display_name: str
    hf_repo: str
    params_b: float
    precision: str = "FP16"
    est_total_vram_mb: int
    max_seq_len: int = 512


class RouterManifest(BaseModel):
    """Partner A (`models_4gb.yaml`) or Partner B (`models_8gb.yaml`) router manifest."""

    machine_tag: str
    partner: str
    gpu_name: str
    total_vram_mb: int
    usable_vram_mb: int
    max_weight_gb: float
    text_only_no_mmproj: bool = True
    llama_cpp_release_tag: str = "b5369"
    default_context_standard: int = 4096
    default_context_c16: int = 8192
    kv_cache_quant_c16: str = "q8_0"
    n_gpu_layers: int = 99
    seed: int = 42
    models: list[RouterModelEntry]
    encoders: list[EncoderModelEntry] = Field(default_factory=list)


class FastPathModelEntry(BaseModel):
    """Open-source fast-path worker entry inside `configs/fast_path_models.yaml`."""

    model_id: str
    role: str
    display_name: str
    license: str
    quant: str
    est_weight_gb: float
    est_total_vram_mb: int
    hf_repo: str
    ollama_tag: str
    supports_reasoning_low: bool
    reasoning_effort: str
    thinking_budget_tokens: int
    chat_template_kwargs: dict[str, Any] = Field(default_factory=dict)
    ground_truth_file: str
    notes: str = ""


class FastPathManifest(BaseModel):
    """Partner B fast-path workers & Cascade configuration manifest."""

    machine_tag: str
    partner: str
    total_vram_mb: int
    usable_vram_mb: int
    text_only_no_mmproj: bool = True
    llama_cpp_release_tag: str = "b5369"
    kv_cache_quant: str
    default_context_standard: int
    default_context_c16: int
    n_gpu_layers: int
    cascade_num_samples: int
    cascade_k_values: list[int]
    cascade_temperature: float
    seed: int
    tier2_verification_seeds: list[int] = Field(
        default_factory=lambda: list(TIER2_VERIFICATION_SEEDS)
    )
    cascade_replay_seeds: list[int] = Field(default_factory=lambda: list(CASCADE_REPLAY_SEEDS))
    semantic_embedder: str
    trap_classifier_grammar: str
    fast_path_models: list[FastPathModelEntry]


def load_router_manifest(path: Path) -> RouterManifest:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return RouterManifest.model_validate(raw)


def load_fast_path_manifest(path: Path) -> FastPathManifest:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return FastPathManifest.model_validate(raw)


def load_prompts_config(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return raw


def validate_configs_bundle(configs_dir: Path) -> tuple[bool, list[str]]:
    """Validate all Phase 0 YAML manifests, prompt templates, and GBNF grammar files."""
    errors: list[str] = []
    cdir = Path(configs_dir)

    # 1. Validate GBNF grammars (4-class & 3-trap SLOW_* outputs)
    g4 = cdir / "fmos_4class.gbnf"
    g3 = cdir / "fmos_3trap.gbnf"
    if not g4.exists():
        errors.append(f"Missing 4-class grammar: {g4}")
    else:
        txt = g4.read_text(encoding="utf-8")
        for tok in (
            "root ::=",
            '"FAST"',
            '"SLOW_DATA_TRAP"',
            '"SLOW_MODEL_TRAP"',
            '"SLOW_SECURITY_TRAP"',
        ):
            if tok not in txt:
                errors.append(f"{g4.name} missing required GBNF token: {tok}")

    if not g3.exists():
        errors.append(f"Missing 3-trap grammar: {g3}")
    else:
        txt = g3.read_text(encoding="utf-8")
        for tok in ("root ::=", '"SLOW_DATA_TRAP"', '"SLOW_MODEL_TRAP"', '"SLOW_SECURITY_TRAP"'):
            if tok not in txt:
                errors.append(f"{g3.name} missing required GBNF token: {tok}")

    # 2. Validate 4 GB & 8 GB router manifests + VRAM/weight/reasoning invariants
    for fname, expected_tag in (
        ("models_4gb.yaml", "rtx3050_4gb"),
        ("models_8gb.yaml", "rtx4060_8gb"),
    ):
        fpath = cdir / fname
        if not fpath.exists():
            errors.append(f"Missing manifest: {fpath}")
            continue
        try:
            manifest = load_router_manifest(fpath)
            if manifest.machine_tag != expected_tag:
                errors.append(
                    f"{fname}: expected machine_tag={expected_tag}, got {manifest.machine_tag}"
                )
            if not manifest.text_only_no_mmproj:
                errors.append(f"{fname}: text_only_no_mmproj must be true")
            for model in manifest.models:
                if model.model_id in DESIGNATED_REASONING_LOW_ROUTERS:
                    if not model.supports_reasoning_low or "low" not in model.reasoning_modes:
                        errors.append(
                            f"{fname}: designated reasoning router {model.model_id} must enable "
                            "reasoning_modes=['low', 'off']"
                        )
                elif model.supports_reasoning_low or "low" in model.reasoning_modes:
                    errors.append(
                        f"{fname}: non-designated router {model.model_id} must run strictly in "
                        "thinking-off mode"
                    )
                for qname, qspec in model.quantizations.items():
                    if qspec.est_weight_gb > manifest.max_weight_gb:
                        errors.append(
                            f"{fname}: {model.model_id} {qname} weight {qspec.est_weight_gb} GB "
                            f"> max_weight_gb {manifest.max_weight_gb} GB"
                        )
                    if qspec.est_total_vram_mb > manifest.usable_vram_mb:
                        errors.append(
                            f"{fname}: {model.model_id} {qname} est VRAM "
                            f"{qspec.est_total_vram_mb} MiB > usable {manifest.usable_vram_mb} MiB"
                        )
        except Exception as exc:
            errors.append(f"Failed parsing {fname}: {exc}")

    # 3. Validate fast_path_models.yaml (Partner B RTX 4060 8 GB, disjoint seed sets)
    fp_path = cdir / "fast_path_models.yaml"
    if not fp_path.exists():
        errors.append(f"Missing fast-path manifest: {fp_path}")
    else:
        try:
            fp = load_fast_path_manifest(fp_path)
            if fp.machine_tag != "rtx4060_8gb":
                errors.append(f"fast_path_models.yaml: expected rtx4060_8gb, got {fp.machine_tag}")
            if not fp.text_only_no_mmproj:
                errors.append("fast_path_models.yaml: text_only_no_mmproj must be true")
            if tuple(fp.tier2_verification_seeds) != TIER2_VERIFICATION_SEEDS:
                errors.append(
                    f"fast_path_models.yaml: tier2_verification_seeds must be "
                    f"{list(TIER2_VERIFICATION_SEEDS)}"
                )
            if tuple(fp.cascade_replay_seeds) != CASCADE_REPLAY_SEEDS:
                errors.append(
                    f"fast_path_models.yaml: cascade_replay_seeds must be "
                    f"{list(CASCADE_REPLAY_SEEDS)}"
                )
            if set(fp.tier2_verification_seeds) & set(fp.cascade_replay_seeds):
                errors.append("fast_path_models.yaml: Tier-2 and Cascade seeds must be disjoint")
            if len(fp.fast_path_models) != 3:
                errors.append(f"Expected 3 fast-path models, found {len(fp.fast_path_models)}")
            for m in fp.fast_path_models:
                if m.est_total_vram_mb > fp.usable_vram_mb:
                    errors.append(
                        f"fast_path_models.yaml: {m.model_id} est VRAM {m.est_total_vram_mb} MiB "
                        f"> usable {fp.usable_vram_mb} MiB"
                    )
        except Exception as exc:
            errors.append(f"Failed parsing fast_path_models.yaml: {exc}")

    # 4. Validate prompts.yaml (3 distinct variations + balanced few-shot + SLOW_* 3-trap prompt)
    pr_path = cdir / "prompts.yaml"
    if not pr_path.exists():
        errors.append(f"Missing prompts config: {pr_path}")
    else:
        try:
            prompts = load_prompts_config(pr_path)
            templates = prompts.get("router_4class_templates") or {}
            if len(templates) < 3:
                errors.append(
                    "prompts.yaml must define at least 3 distinct prompt variations (Sec 7.8)"
                )
            few_shots = prompts.get("few_shot_examples") or []
            seen_labels = {ex.get("label") for ex in few_shots}
            expected_labels = {"FAST", "SLOW_DATA_TRAP", "SLOW_MODEL_TRAP", "SLOW_SECURITY_TRAP"}
            if not expected_labels.issubset(seen_labels):
                missing_cls = expected_labels - seen_labels
                errors.append(f"prompts.yaml few_shot_examples missing classes: {missing_cls}")
            valid_3trap = set(prompts.get("valid_3trap_labels") or [])
            if valid_3trap != {"SLOW_DATA_TRAP", "SLOW_MODEL_TRAP", "SLOW_SECURITY_TRAP"}:
                errors.append(
                    "prompts.yaml valid_3trap_labels must be "
                    "[SLOW_DATA_TRAP, SLOW_MODEL_TRAP, SLOW_SECURITY_TRAP]"
                )
            if "cascade_3trap_classifier" not in prompts:
                errors.append("prompts.yaml missing cascade_3trap_classifier prompt")
        except Exception as exc:
            errors.append(f"Failed parsing prompts.yaml: {exc}")

    return len(errors) == 0, errors
