"""Shared FMOS local execution harness, schemas, VRAM guards, and dataset lock utilities."""

from src.harness.config import LocalHarnessSettings, get_settings
from src.harness.schemas import (
    REQUIRED_STAGE0_LOG_FIELDS,
    ArchitectureType,
    ChatMessage,
    DatasetPromptRecord,
    FastPathReplayRecord,
    HardwareProfile,
    Label4Class,
    MachineTag,
    PerModelGroundTruthRecord,
    ReasoningEffort,
    Route,
    RoutingLogRecord,
    Trap,
    from_label_4class,
    parse_trap_string,
    resolve_primary_and_secondary_trap,
    to_label_4class,
)

__all__ = [
    "REQUIRED_STAGE0_LOG_FIELDS",
    "ArchitectureType",
    "ChatMessage",
    "DatasetPromptRecord",
    "FastPathReplayRecord",
    "HardwareProfile",
    "Label4Class",
    "LocalHarnessSettings",
    "MachineTag",
    "PerModelGroundTruthRecord",
    "ReasoningEffort",
    "Route",
    "RoutingLogRecord",
    "Trap",
    "from_label_4class",
    "get_settings",
    "parse_trap_string",
    "resolve_primary_and_secondary_trap",
    "to_label_4class",
]
