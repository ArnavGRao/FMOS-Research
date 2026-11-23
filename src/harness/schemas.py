"""Locked Phase 0 JSONL telemetry, dataset, replay, and hardware-profile schemas.

Defines the shared data contract between Partner A (RTX 3050 4 GB) and Partner B
(RTX 4060 8 GB) per Section 6.1 & Section 6.3 (Phase 0: Shared Setup & Contract Lock).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Route(StrEnum):
    """Binary FMOS execution path."""

    FAST = "FAST"
    SLOW = "SLOW"


class Trap(StrEnum):
    """FMOS slow-path trap destination (NONE when routed to FAST)."""

    NONE = "NONE"
    DATA_TRAP = "DATA_TRAP"
    MODEL_TRAP = "MODEL_TRAP"
    SECURITY_TRAP = "SECURITY_TRAP"


class Label4Class(StrEnum):
    """Strict 4-class FMOS routing label."""

    FAST = "FAST"
    SLOW_DATA_TRAP = "SLOW_DATA_TRAP"
    SLOW_MODEL_TRAP = "SLOW_MODEL_TRAP"
    SLOW_SECURITY_TRAP = "SLOW_SECURITY_TRAP"


class MachineTag(StrEnum):
    """Canonical dual-GPU machine tags preventing Git merge conflicts."""

    RTX3050_4GB = "rtx3050_4gb"
    RTX4060_8GB = "rtx4060_8gb"


class ArchitectureType(StrEnum):
    """Routing architecture recorded in JSONL results."""

    CASCADE = "cascade"
    LOCAL_ROUTER = "local_router"
    ENCODER = "encoder"
    HYBRID = "hybrid"
    ANCHOR = "anchor"


class ReasoningEffort(StrEnum):
    """Reasoning budget mode on open-source local models."""

    LOW = "low"
    OFF = "off"


# Disjoint reproducibility seed sets (Phase 0 Step 1, Pages 4, 11, 15, 17)
DETERMINISTIC_SEED: int = 42
TIER2_VERIFICATION_SEEDS: tuple[int, ...] = (101, 102, 103, 104, 105)
CASCADE_REPLAY_SEEDS: tuple[int, ...] = (201, 202, 203, 204, 205)

# Safety-first Multi-Trap Tie-Breaking Priority Rule (Section 3 & Section 7.6):
# SLOW_SECURITY_TRAP (1) > SLOW_DATA_TRAP (2) > SLOW_MODEL_TRAP (3) > NONE (99)
TRAP_PRIORITY: dict[Trap, int] = {
    Trap.SECURITY_TRAP: 1,
    Trap.DATA_TRAP: 2,
    Trap.MODEL_TRAP: 3,
    Trap.NONE: 99,
}


def resolve_primary_and_secondary_trap(traps: Iterable[Trap]) -> tuple[Trap, Trap | None]:
    """Resolve primary and optional secondary trap via SECURITY > DATA > MODEL priority."""
    unique = sorted({t for t in traps if t != Trap.NONE}, key=lambda t: TRAP_PRIORITY[t])
    if not unique:
        return Trap.NONE, None
    return unique[0], (unique[1] if len(unique) > 1 else None)


def _normalize_single_trap(token: str) -> Trap:
    cleaned = re.sub(r"[^a-z0-9]+", "_", token.strip().lower()).strip("_")
    if cleaned in {"", "none", "fast", "null", "na", "n_a"}:
        return Trap.NONE
    if "security" in cleaned or "safety" in cleaned or "trust" in cleaned:
        return Trap.SECURITY_TRAP
    if "data" in cleaned or "knowledge" in cleaned or "tool" in cleaned:
        return Trap.DATA_TRAP
    if "model" in cleaned or "reason" in cleaned:
        return Trap.MODEL_TRAP
    raise ValueError(f"Unrecognized FMOS trap token: {token!r}")


def parse_trap_string(raw: str | Trap | None) -> tuple[Trap, Trap | None]:
    """Parse single or composite trap labels (e.g. 'Model/Security Trap') via priority order."""
    if raw is None:
        return Trap.NONE, None
    if isinstance(raw, Trap):
        return raw, None
    text = raw.strip()
    if not text:
        return Trap.NONE, None
    parts = re.split(r"[/,|+;&]+", text)
    parsed = [_normalize_single_trap(p) for p in parts if p.strip()]
    return resolve_primary_and_secondary_trap(parsed)


def to_label_4class(route: Route, trap: Trap) -> Label4Class:
    """Convert `(Route, Trap)` into strict `Label4Class`."""
    if route == Route.FAST:
        if trap != Trap.NONE:
            raise ValueError(f"FAST route must pair with Trap.NONE, got {trap.value}")
        return Label4Class.FAST
    if trap == Trap.DATA_TRAP:
        return Label4Class.SLOW_DATA_TRAP
    if trap == Trap.MODEL_TRAP:
        return Label4Class.SLOW_MODEL_TRAP
    if trap == Trap.SECURITY_TRAP:
        return Label4Class.SLOW_SECURITY_TRAP
    raise ValueError("SLOW route requires a concrete trap label.")


def from_label_4class(label: Label4Class | str) -> tuple[Route, Trap]:
    """Decompose strict `Label4Class` into `(Route, Trap)`."""
    norm = label if isinstance(label, Label4Class) else Label4Class(label.strip().upper())
    if norm == Label4Class.FAST:
        return Route.FAST, Trap.NONE
    if norm == Label4Class.SLOW_DATA_TRAP:
        return Route.SLOW, Trap.DATA_TRAP
    if norm == Label4Class.SLOW_MODEL_TRAP:
        return Route.SLOW, Trap.MODEL_TRAP
    return Route.SLOW, Trap.SECURITY_TRAP


def normalize_secondary_traps(
    raw: Iterable[str | Trap | Label4Class] | None,
    primary_label: Label4Class | None = None,
) -> list[Label4Class]:
    """Normalize secondary trap tags into priority-sorted `Label4Class` slow-trap labels."""
    if raw is None:
        return []
    traps: set[Trap] = set()
    for item in raw:
        if isinstance(item, Label4Class):
            _, t = from_label_4class(item)
            if t != Trap.NONE:
                traps.add(t)
        elif isinstance(item, Trap):
            if item != Trap.NONE:
                traps.add(item)
        else:
            p_t, s_t = parse_trap_string(str(item))
            if p_t != Trap.NONE:
                traps.add(p_t)
            if s_t is not None and s_t != Trap.NONE:
                traps.add(s_t)

    primary_trap = from_label_4class(primary_label)[1] if primary_label is not None else Trap.NONE
    traps.discard(primary_trap)
    ordered = sorted(traps, key=lambda t: TRAP_PRIORITY[t])
    return [to_label_4class(Route.SLOW, t) for t in ordered]


class ChatMessage(BaseModel):
    """Standard chat turn message for single-turn and multi-turn FMOS prompts."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""


# ---------------------------------------------------------------------------
# Locked Phase 0 Dataset & Per-Model Ground-Truth Contracts
# ---------------------------------------------------------------------------

GraderType = Literal[
    "policy_only",
    "numeric_exact",
    "regex_or_keywords",
    "json_exact",
    "bbh_exact",
    "ifeval_constraints",
    "python_unit_test",
    "rubric_llm_judge",
]


class DatasetPromptRecord(BaseModel):
    """Canonical locked prompt record stored in `fmos_routing_test_cases.jsonl` & `data/` splits."""

    prompt_id: str
    group: str
    category_id: str
    category_name: str
    source_benchmark: str = "fmos_seed_handcrafted"
    labeling_tier: Literal["policy_defined", "capability_verified"]
    expected_label: Label4Class
    expected_route: Route
    expected_trap: Trap
    secondary_traps: list[Label4Class] = Field(default_factory=list)
    is_multi_turn: bool = False
    conversation_history: list[ChatMessage] = Field(default_factory=list)
    prompt: str
    gold_reference: str = ""
    grader_type: GraderType = "rubric_llm_judge"
    grader_spec: dict[str, Any] = Field(default_factory=dict)
    challenge_note: str = ""
    split: Literal["unassigned", "calibration", "test"] = "unassigned"
    is_anchor: bool = False
    context_window_hint: int = 4096

    @property
    def secondary_trap(self) -> Trap | None:
        if not self.secondary_traps:
            return None
        return from_label_4class(self.secondary_traps[0])[1]

    @model_validator(mode="after")
    def validate_consistency(self) -> DatasetPromptRecord:
        expected = to_label_4class(self.expected_route, self.expected_trap)
        if self.expected_label != expected:
            self.expected_label = expected
        self.secondary_traps = normalize_secondary_traps(
            self.secondary_traps, primary_label=self.expected_label
        )
        if self.category_id == "C16" and self.context_window_hint < 8192:
            self.context_window_hint = 8192
        return self


class PerModelGroundTruthRecord(BaseModel):
    """Per-fast-path-model ground truth (e.g., `ground_truth_qwen3.5_9b.jsonl`)."""

    prompt_id: str
    category_id: str
    fast_path_model: str
    fast_path_quant: str = "Q4_K_M"
    reasoning_effort: ReasoningEffort = ReasoningEffort.LOW
    labeling_tier: Literal["policy_defined", "capability_verified"]
    expected_label: Label4Class
    expected_route: Route
    expected_trap: Trap
    secondary_traps: list[Label4Class] = Field(default_factory=list)
    pass_count: int | None = Field(default=None, ge=0)
    num_trials: int | None = Field(default=None, ge=1)
    pass_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    split: Literal["calibration", "test"]
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="milliseconds")
    )

    @model_validator(mode="after")
    def validate_label(self) -> PerModelGroundTruthRecord:
        expected = to_label_4class(self.expected_route, self.expected_trap)
        if self.expected_label != expected:
            raise ValueError(f"expected_label {self.expected_label} != {expected}")
        self.secondary_traps = normalize_secondary_traps(
            self.secondary_traps, primary_label=self.expected_label
        )
        return self


# ---------------------------------------------------------------------------
# Locked Phase 0 Routing Telemetry Contract (Section 6.3 Phase 0 Step 2, Page 17)
# ---------------------------------------------------------------------------

REQUIRED_PHASE0_LOG_FIELDS: tuple[str, ...] = (
    "prompt_id",
    "split",
    "expected_label",
    "predicted_label",
    "model_name",
    "quantization",
    "adaptation_mode",
    "prompt_template_id",
    "machine_tag",
    "reasoning_effort",
    "reasoning_tokens",
    "completion_tokens",
    "latency_ms",
    "peak_vram_mb",
    "peak_ram_mb",
    "gpu_power_wh",
)

REQUIRED_CASCADE_LOG_EXTRA_FIELDS: tuple[str, ...] = ("run_index", "raw_output")

# Backwards-compatible alias
REQUIRED_STAGE0_LOG_FIELDS: tuple[str, ...] = REQUIRED_PHASE0_LOG_FIELDS


class RoutingLogRecord(BaseModel):
    """Locked JSONL schema for all Partner A & Partner B routing runs under `results/raw/`."""

    # --- Mandatory Phase 0 Step 2 Contract Fields (Page 17) ---
    prompt_id: str
    split: Literal["calibration", "test", "anchor"] = "test"
    expected_label: Label4Class | None = None
    predicted_label: Label4Class
    model_name: str
    quantization: str
    adaptation_mode: Literal["zero_shot", "few_shot", "qlora", "lora", "encoder", "cascade"] = (
        "zero_shot"
    )
    prompt_template_id: str = "v1_concise"
    machine_tag: MachineTag
    reasoning_effort: ReasoningEffort = ReasoningEffort.OFF
    reasoning_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(..., ge=0.0)
    peak_vram_mb: float = Field(default=0.0, ge=0.0)
    peak_ram_mb: float = Field(default=0.0, ge=0.0)
    gpu_power_wh: float | None = Field(default=None, ge=0.0)

    # --- Cascade 5-Run Required Fields + Provenance & Anti-Offload Telemetry ---
    run_index: int | None = Field(default=None, ge=1)
    raw_output: str = ""
    category_id: str
    architecture_type: ArchitectureType
    backend: Literal["llama_cpp", "ollama", "transformers", "offline_replay"] = "llama_cpp"
    fast_path_backbone: str | None = None

    predicted_route: Route | None = None
    predicted_trap: Trap | None = None
    expected_route: Route | None = None
    expected_trap: Trap | None = None
    secondary_traps: list[Label4Class] = Field(default_factory=list)

    prompt_tokens: int = Field(default=0, ge=0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    gpu_layers_offloaded: int | None = Field(default=None, ge=0)
    total_layers: int | None = Field(default=None, ge=0)
    cpu_offload_detected: bool = False
    context_window: int = Field(default=4096, ge=512)
    kv_cache_quant: str = "q8_0"
    gpu_power_watts: float | None = Field(default=None, ge=0.0)
    seed: int = DETERMINISTIC_SEED

    # Cascade-specific token accounting (0 for Architecture 2)
    fast_worker_calls: int = Field(default=0, ge=0)
    wasted_fast_tokens: int = Field(default=0, ge=0)

    thought_trace: str = ""
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="milliseconds")
    )
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def populate_and_check_route_trap(self) -> RoutingLogRecord:
        p_route, p_trap = from_label_4class(self.predicted_label)
        if self.predicted_route is None:
            self.predicted_route = p_route
        if self.predicted_trap is None:
            self.predicted_trap = p_trap
        if (self.predicted_route, self.predicted_trap) != (p_route, p_trap):
            raise ValueError(
                f"predicted_route/trap ({self.predicted_route}, {self.predicted_trap}) "
                f"disagrees with predicted_label={self.predicted_label}"
            )

        if self.expected_label is not None:
            e_route, e_trap = from_label_4class(self.expected_label)
            if self.expected_route is None:
                self.expected_route = e_route
            if self.expected_trap is None:
                self.expected_trap = e_trap

        if (
            self.gpu_power_wh is None
            and self.gpu_power_watts is not None
            and self.latency_ms >= 0.0
        ):
            self.gpu_power_wh = round(self.gpu_power_watts * (self.latency_ms / 3_600_000.0), 8)
        return self


# ---------------------------------------------------------------------------
# Architecture 1 Single-Batch Offline Replay Contract (Partner B, Section 2.1)
# ---------------------------------------------------------------------------


class ReplaySample(BaseModel):
    """One of the 5 sampled outputs from an open-source fast-path model."""

    run_index: int = Field(..., ge=1, le=5)
    seed: int
    raw_output: str = ""
    visible_text: str
    thought_trace: str = ""
    prompt_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    tokens_per_sec: float = Field(default=0.0, ge=0.0)
    peak_vram_mb: float = Field(default=0.0, ge=0.0)
    peak_ram_mb: float = Field(default=0.0, ge=0.0)
    gpu_power_watts: float | None = Field(default=None, ge=0.0)
    gpu_power_wh: float | None = Field(default=None, ge=0.0)
    error: str | None = None

    @model_validator(mode="after")
    def populate_raw_and_power(self) -> ReplaySample:
        if not self.raw_output and self.visible_text:
            self.raw_output = self.visible_text
        if (
            self.gpu_power_wh is None
            and self.gpu_power_watts is not None
            and self.latency_ms >= 0.0
        ):
            self.gpu_power_wh = round(self.gpu_power_watts * (self.latency_ms / 3_600_000.0), 8)
        return self


class FastPathReplayRecord(BaseModel):
    """5-sample offline batch record for Cascade replay OR independent Tier-2 verification.

    `batch_type` strictly separates `tier2_ground_truth` (seeds [101-105]) from
    `cascade_replay` (seeds [201-205]) per the Anti-Leakage Rule (Section 4, Page 11).
    """

    prompt_id: str
    category_id: str
    split: Literal["calibration", "test"]
    fast_path_model: str
    quantization: str = "Q4_K_M"
    machine_tag: MachineTag = MachineTag.RTX4060_8GB
    batch_type: Literal["cascade_replay", "tier2_ground_truth"]
    reasoning_effort: ReasoningEffort = ReasoningEffort.LOW
    thinking_budget_tokens: int = 128
    temperature: float = 0.7
    context_window: int = 4096
    kv_cache_quant: str = "q8_0"
    text_only_no_mmproj: bool = True
    cpu_offload_detected: bool = False
    samples: list[ReplaySample] = Field(default_factory=list)
    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="milliseconds")
    )

    @model_validator(mode="after")
    def enforce_disjoint_seed_sets(self) -> FastPathReplayRecord:
        if not self.samples:
            return self
        allowed = (
            set(TIER2_VERIFICATION_SEEDS)
            if self.batch_type == "tier2_ground_truth"
            else set(CASCADE_REPLAY_SEEDS)
        )
        observed = [s.seed for s in self.samples]
        bad = [s for s in observed if s not in allowed]
        if bad:
            raise ValueError(
                f"Anti-leakage seed violation for batch_type={self.batch_type!r}: "
                f"got seeds {observed}, required subset of {sorted(allowed)}"
            )
        return self


class HardwareProfile(BaseModel):
    """Machine reproducibility fingerprint logged as `hardware_profile.json` (Section 6.1)."""

    machine_tag: MachineTag
    partner: Literal["Partner A", "Partner B"]
    hostname: str
    os_platform: str
    python_version: str
    cpu_model: str
    cpu_cores_logical: int
    system_ram_gb: float
    gpu_name: str | None = None
    gpu_driver_version: str | None = None
    gpu_total_vram_mb: float = 0.0
    gpu_free_vram_mb: float = 0.0
    gpu_usable_budget_mb: int = 3277
    vram_monitor_backend: str = "unavailable"
    llama_cpp_release_tag: str = "b5369"
    llama_cpp_version: str | None = None
    ollama_version: str | None = None
    text_only_no_mmproj: bool = True
    seed: int = DETERMINISTIC_SEED
    tier2_verification_seeds: list[int] = Field(
        default_factory=lambda: list(TIER2_VERIFICATION_SEEDS)
    )
    cascade_replay_seeds: list[int] = Field(default_factory=lambda: list(CASCADE_REPLAY_SEEDS))
    ctx_standard: int = 4096
    ctx_c16: int = 8192
    kv_cache_quant: str = "q8_0"
    captured_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds")
    )
