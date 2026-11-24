"""Configuration for 100% open-source dual-GPU local FMOS experiments."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LocalHarnessSettings(BaseSettings):
    """Runtime settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Dual-GPU machine identity (Partner A: rtx3050_4gb | Partner B: rtx4060_8gb)
    fmos_machine_tag: Literal["rtx3050_4gb", "rtx4060_8gb"] = Field(
        default="rtx3050_4gb",
        description="Machine tag used for conflict-free result paths under results/raw/.",
    )
    fmos_gpu_index: int = Field(default=0, ge=0)
    fmos_gpu_vram_mb: int = Field(default=4096, ge=1024)
    fmos_usable_vram_mb: int = Field(default=3277, ge=512)

    # Local inference engine endpoints (llama.cpp primary, Ollama optional; zero cloud APIs)
    fmos_local_backend: Literal["llama_cpp", "ollama"] = Field(default="llama_cpp")
    ollama_host: str = Field(default="http://localhost:11434")
    llama_cpp_server_url: str = Field(default="http://localhost:8080")
    llama_cpp_binary: str = Field(default="llama-server")
    llama_cpp_release_tag: str = Field(default="b5369")
    fmos_text_only_no_mmproj: bool = Field(default=True)

    # Strict 100% GPU offload & context controls (Section 6.1 & Section 7.4)
    fmos_n_gpu_layers: int = Field(default=99, ge=1)
    fmos_ctx_standard: int = Field(default=4096, ge=512)
    fmos_ctx_c16: int = Field(default=8192, ge=4096)
    fmos_kv_cache_quant: str = Field(default="q8_0")
    fmos_vram_poll_interval_ms: int = Field(default=20, ge=5)

    # Reasoning-low & disjoint seed reproducibility rules (Phase 0 Step 1, Page 17)
    fmos_reasoning_effort: Literal["low", "off"] = Field(default="low")
    fmos_thinking_budget_tokens: int = Field(default=128, ge=0, le=512)
    fmos_seed: int = Field(default=42)
    fmos_tier2_seeds: list[int] = Field(default_factory=lambda: [101, 102, 103, 104, 105])
    fmos_cascade_seeds: list[int] = Field(default_factory=lambda: [201, 202, 203, 204, 205])
    fmos_request_timeout_s: float = Field(default=120.0, ge=5.0)

    # Standard repository paths (Section 6.1)
    fmos_data_dir: Path = Field(default=Path("data"))
    fmos_configs_dir: Path = Field(default=Path("configs"))
    fmos_results_dir: Path = Field(default=Path("results/raw"))

    @property
    def ollama_endpoint(self) -> str:
        raw = self.ollama_host.strip()
        if not raw.startswith(("http://", "https://")):
            raw = f"http://{raw}"
        raw = raw.replace("0.0.0.0", "127.0.0.1")
        return raw.rstrip("/")

    @property
    def machine_results_dir(self) -> Path:
        return self.fmos_results_dir / self.fmos_machine_tag

    @property
    def hardware_profile_path(self) -> Path:
        return self.machine_results_dir / "hardware_profile.json"


@lru_cache(maxsize=1)
def get_settings() -> LocalHarnessSettings:
    """Return cached local harness settings."""
    return LocalHarnessSettings()
