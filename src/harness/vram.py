"""Pre-flight VRAM guardrails, 100% GPU offload verification, NVML monitor, and hardware profile.

Directly implements Section 5.2, Section 5.4, Section 6.1, Section 6.3 Phase 0, and Section 7.4:
- Pre-flight VRAM check failing fast before any layer can spill onto CPU RAM.
- Post-load verification against llama.cpp stderr offload logs and Ollama `/api/ps`.
- Async peak GPU VRAM (MiB), host RAM (MiB), and optional GPU power draw (W / Wh) tracking.
- Reproducible `hardware_profile.json` capture per machine (`rtx3050_4gb` / `rtx4060_8gb`).
"""

from __future__ import annotations

import asyncio
import contextlib
import platform
import re
import shutil
import socket
import subprocess
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import httpx
import psutil

from src.harness.config import LocalHarnessSettings
from src.harness.schemas import HardwareProfile, MachineTag

try:
    import pynvml

    _HAS_PYNVML = True
except Exception:  # pragma: no cover
    pynvml = None
    _HAS_PYNVML = False


class PreFlightVRAMError(RuntimeError):
    """Raised before launching inference when estimated VRAM exceeds safe GPU budget."""


class SilentCPUOffloadError(RuntimeError):
    """Raised immediately if llama.cpp or Ollama spills any neural network layer to CPU RAM."""


@dataclass
class PeakHardwareReading:
    """Peak VRAM, RAM, and average GPU power observed during one routing/inference call."""

    baseline_vram_mb: float = 0.0
    peak_vram_mb: float = 0.0
    baseline_ram_mb: float = 0.0
    peak_ram_mb: float = 0.0
    avg_power_watts: float | None = None
    samples: int = 0


class HardwareMonitor:
    """Samples GPU VRAM (MiB), GPU power (W), and host RSS RAM (MiB) via NVML / nvidia-smi."""

    def __init__(self, gpu_index: int = 0, poll_interval_ms: int = 20) -> None:
        self.gpu_index = gpu_index
        self.poll_interval_s = max(0.005, poll_interval_ms / 1000.0)
        self._process = psutil.Process()
        self._nvml_initialized = False
        self._nvml_handle: object | None = None
        self._gpu_name: str | None = None
        self._driver_version: str | None = None
        self._total_vram_mb: float = 0.0
        self._nvidia_smi_path: str | None = shutil.which("nvidia-smi")
        self._backend: str = "unavailable"
        self.initialize()

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def gpu_name(self) -> str | None:
        return self._gpu_name

    @property
    def driver_version(self) -> str | None:
        return self._driver_version

    @property
    def total_vram_mb(self) -> float:
        return self._total_vram_mb

    def initialize(self) -> None:
        if self._nvml_initialized:
            return
        if _HAS_PYNVML and pynvml is not None:
            try:
                pynvml.nvmlInit()
                self._nvml_initialized = True
                handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
                self._nvml_handle = handle
                raw_name = pynvml.nvmlDeviceGetName(handle)
                self._gpu_name = (
                    raw_name.decode("utf-8", errors="replace")
                    if isinstance(raw_name, bytes)
                    else str(raw_name)
                )
                raw_drv = pynvml.nvmlSystemGetDriverVersion()
                self._driver_version = (
                    raw_drv.decode("utf-8", errors="replace")
                    if isinstance(raw_drv, bytes)
                    else str(raw_drv)
                )
                mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
                self._total_vram_mb = round(float(mem.total) / (1024.0 * 1024.0), 2)
                self._backend = "pynvml"
                return
            except Exception:
                self._nvml_handle = None
                self._nvml_initialized = False

        if self._nvidia_smi_path:
            self._backend = "nvidia-smi"
        else:
            self._backend = "unavailable"

    def shutdown(self) -> None:
        if self._nvml_initialized and _HAS_PYNVML and pynvml is not None:
            with contextlib.suppress(Exception):
                pynvml.nvmlShutdown()
        self._nvml_initialized = False
        self._nvml_handle = None

    def sample_vram_info(self) -> tuple[float, float, float]:
        """Return `(used_mb, free_mb, total_mb)` for the active GPU."""
        if self._backend == "pynvml" and self._nvml_handle is not None and pynvml is not None:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._nvml_handle)
                used = round(float(mem.used) / (1024.0 * 1024.0), 2)
                free = round(float(mem.free) / (1024.0 * 1024.0), 2)
                total = round(float(mem.total) / (1024.0 * 1024.0), 2)
                return used, free, total
            except Exception:
                pass

        if self._nvidia_smi_path:
            try:
                proc = subprocess.run(
                    [
                        self._nvidia_smi_path,
                        f"--id={self.gpu_index}",
                        "--query-gpu=memory.used,memory.free,memory.total",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
                    if len(parts) == 3:
                        return (
                            round(float(parts[0]), 2),
                            round(float(parts[1]), 2),
                            round(float(parts[2]), 2),
                        )
            except Exception:
                pass
        return 0.0, 0.0, 0.0

    def sample_vram_mb(self) -> float:
        used, _, _ = self.sample_vram_info()
        return used

    def sample_power_watts(self) -> float | None:
        """Read instantaneous GPU board power draw in watts (NVML), if supported."""
        if self._backend == "pynvml" and self._nvml_handle is not None and pynvml is not None:
            try:
                mw = pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle)
                return round(float(mw) / 1000.0, 2)
            except Exception:
                return None
        return None

    def sample_temp_c(self) -> float | None:
        """Read current GPU core temperature in Celsius via NVML or nvidia-smi."""
        if self._backend == "pynvml" and self._nvml_handle is not None and pynvml is not None:
            try:
                temp = pynvml.nvmlDeviceGetTemperature(
                    self._nvml_handle, pynvml.NVML_TEMPERATURE_GPU
                )
                return float(temp)
            except Exception:
                return None
        if self._nvidia_smi_path:
            try:
                proc = subprocess.run(
                    [
                        self._nvidia_smi_path,
                        f"--id={self.gpu_index}",
                        "--query-gpu=temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    return float(proc.stdout.strip().splitlines()[0].strip())
            except Exception:
                return None
        return None

    def is_gpu_healthy(self) -> bool:
        """Verify the CUDA GPU is still reachable (catches GSP/PCIe disconnect fail-fast)."""
        if self._backend == "unavailable":
            return True
        _, _, total_mb = self.sample_vram_info()
        return total_mb > 0.0

    def sample_ram_mb(self) -> float:
        try:
            rss = self._process.memory_info().rss
            return round(float(rss) / (1024.0 * 1024.0), 2)
        except Exception:
            return 0.0

    @contextlib.asynccontextmanager
    async def track_peak(self) -> AsyncIterator[PeakHardwareReading]:
        """Track peak GPU VRAM, host RAM, and mean GPU power across an async inference block."""
        start_vram = self.sample_vram_mb()
        start_ram = self.sample_ram_mb()
        power_samples: list[float] = []
        p0 = self.sample_power_watts()
        if p0 is not None:
            power_samples.append(p0)

        reading = PeakHardwareReading(
            baseline_vram_mb=start_vram,
            peak_vram_mb=start_vram,
            baseline_ram_mb=start_ram,
            peak_ram_mb=start_ram,
            samples=1,
        )
        stop_event = asyncio.Event()

        async def _poll() -> None:
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=self.poll_interval_s)
                    break
                except TimeoutError:
                    vram = self.sample_vram_mb()
                    ram = self.sample_ram_mb()
                    if vram > reading.peak_vram_mb:
                        reading.peak_vram_mb = vram
                    if ram > reading.peak_ram_mb:
                        reading.peak_ram_mb = ram
                    pw = self.sample_power_watts()
                    if pw is not None:
                        power_samples.append(pw)
                    reading.samples += 1

        poll_task = asyncio.create_task(_poll())
        try:
            yield reading
        finally:
            stop_event.set()
            with contextlib.suppress(asyncio.CancelledError):
                await poll_task
            end_vram = self.sample_vram_mb()
            end_ram = self.sample_ram_mb()
            if end_vram > reading.peak_vram_mb:
                reading.peak_vram_mb = end_vram
            if end_ram > reading.peak_ram_mb:
                reading.peak_ram_mb = end_ram
            pw_end = self.sample_power_watts()
            if pw_end is not None:
                power_samples.append(pw_end)
            if power_samples:
                reading.avg_power_watts = round(sum(power_samples) / len(power_samples), 2)
            reading.samples += 1


def preflight_vram_check(
    *,
    model_id: str,
    quant_level: str,
    est_total_vram_mb: int,
    usable_vram_budget_mb: int,
    monitor: HardwareMonitor | None = None,
    require_live_free_headroom: bool = True,
) -> dict[str, float | int | str]:
    """Fail fast before running a model if it risks silent CPU layer offloading (Section 7.4)."""
    if est_total_vram_mb > usable_vram_budget_mb:
        raise PreFlightVRAMError(
            f"Pre-flight VRAM guard blocked {model_id} ({quant_level}): estimated "
            f"{est_total_vram_mb} MiB exceeds machine usable budget {usable_vram_budget_mb} MiB."
        )

    used_mb, free_mb, total_mb = (0.0, 0.0, 0.0)
    if monitor is not None and monitor.backend != "unavailable":
        used_mb, free_mb, total_mb = monitor.sample_vram_info()
        if (
            require_live_free_headroom
            and total_mb > 0
            and free_mb < est_total_vram_mb
            and (total_mb - 256.0) < est_total_vram_mb
        ):
            raise PreFlightVRAMError(
                f"Live GPU total VRAM ({total_mb:.0f} MiB) cannot safely hold "
                f"{model_id} ({quant_level}, est={est_total_vram_mb} MiB)."
            )

    return {
        "model_id": model_id,
        "quant_level": quant_level,
        "est_total_vram_mb": est_total_vram_mb,
        "usable_vram_budget_mb": usable_vram_budget_mb,
        "live_used_vram_mb": used_mb,
        "live_free_vram_mb": free_mb,
        "live_total_vram_mb": total_mb,
    }


_LLAMACPP_OFFLOAD_RE = re.compile(
    r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU",
    flags=re.IGNORECASE,
)


def parse_llamacpp_gpu_offload(stderr_text: str) -> tuple[int | None, int | None, bool]:
    """Parse llama.cpp layer offload line and flag silent CPU spill if offloaded < total."""
    matches = _LLAMACPP_OFFLOAD_RE.findall(stderr_text)
    if not matches:
        return None, None, False
    offloaded_s, total_s = matches[-1]
    offloaded, total = int(offloaded_s), int(total_s)
    cpu_spill = offloaded < total
    return offloaded, total, cpu_spill


async def verify_ollama_100pct_gpu(
    ollama_host: str,
    model_tag: str,
    *,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query Ollama `/api/ps` and raise `SilentCPUOffloadError` if any model bytes sit in RAM."""
    owns = http_client is None
    client = http_client or httpx.AsyncClient(base_url=ollama_host.rstrip("/"), timeout=10.0)
    try:
        resp = await client.get("/api/ps")
        resp.raise_for_status()
        payload = resp.json()
    finally:
        if owns:
            await client.aclose()

    models = payload.get("models") or []
    target_norm = model_tag.strip().lower()
    target_repo = target_norm.split(":", 1)[0]

    matched_entry: dict[str, Any] | None = None
    for entry in models:
        name = str(entry.get("name") or entry.get("model") or "").strip().lower()
        if name == target_norm or name == f"{target_norm}:latest":
            matched_entry = entry
            break
    if matched_entry is None:
        for entry in models:
            name = str(entry.get("name") or entry.get("model") or "").strip().lower()
            if name == target_repo or name.startswith(f"{target_repo}:"):
                matched_entry = entry
                break

    if matched_entry is not None:
        name = str(matched_entry.get("name") or matched_entry.get("model") or "").strip().lower()
        total_size = int(matched_entry.get("size") or 0)
        vram_size = int(matched_entry.get("size_vram") or 0)
        if total_size > 0 and vram_size < total_size:
            pct_gpu = (vram_size / total_size) * 100.0
            raise SilentCPUOffloadError(
                f"Silent CPU offload detected for Ollama model {model_tag!r}: only "
                f"{pct_gpu:.1f}% ({vram_size}/{total_size} bytes) is in GPU VRAM."
            )
        return {
            "model": name,
            "size_bytes": total_size,
            "size_vram_bytes": vram_size,
            "gpu_offload_pct": 100.0 if total_size > 0 else 0.0,
            "cpu_offload_detected": False,
        }
    return {"model": model_tag, "found_in_ps": False, "cpu_offload_detected": False}


def _read_cli_version(binary: str, args: list[str]) -> str | None:
    path = shutil.which(binary)
    if not path:
        return None
    try:
        proc = subprocess.run(
            [path, *args], capture_output=True, text=True, timeout=3.0, check=False
        )
        out = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        for ln in lines:
            if "version is" in ln.lower() or "build:" in ln.lower():
                return ln.removeprefix("Warning:").strip()[:120]
        return lines[0][:120] if lines else None
    except Exception:
        return None


def capture_hardware_profile(
    settings: LocalHarnessSettings,
    monitor: HardwareMonitor | None = None,
) -> HardwareProfile:
    """Capture a reproducible `HardwareProfile` snapshot for this machine."""
    owns_monitor = monitor is None
    mon = monitor or HardwareMonitor(
        gpu_index=settings.fmos_gpu_index,
        poll_interval_ms=settings.fmos_vram_poll_interval_ms,
    )
    try:
        _, free_mb, total_mb = mon.sample_vram_info()
        machine_tag = MachineTag(settings.fmos_machine_tag)
        partner: Literal["Partner A", "Partner B"] = (
            "Partner A" if machine_tag == MachineTag.RTX3050_4GB else "Partner B"
        )
        ram_gb = round(psutil.virtual_memory().total / (1024.0**3), 2)
        llama_ver = _read_cli_version(
            settings.llama_cpp_binary, ["--version"]
        ) or _read_cli_version("llama-cli", ["--version"])
        return HardwareProfile(
            machine_tag=machine_tag,
            partner=partner,
            hostname=socket.gethostname(),
            os_platform=f"{platform.system()} {platform.release()} ({platform.machine()})",
            python_version=sys.version.split()[0],
            cpu_model=platform.processor() or platform.machine(),
            cpu_cores_logical=psutil.cpu_count(logical=True) or 1,
            system_ram_gb=ram_gb,
            gpu_name=mon.gpu_name,
            gpu_driver_version=mon.driver_version,
            gpu_total_vram_mb=total_mb or mon.total_vram_mb,
            gpu_free_vram_mb=free_mb,
            gpu_usable_budget_mb=settings.fmos_usable_vram_mb,
            vram_monitor_backend=mon.backend,
            llama_cpp_release_tag=settings.llama_cpp_release_tag,
            llama_cpp_version=llama_ver,
            ollama_version=_read_cli_version("ollama", ["--version"]),
            text_only_no_mmproj=settings.fmos_text_only_no_mmproj,
            seed=settings.fmos_seed,
            tier2_verification_seeds=list(settings.fmos_tier2_seeds),
            cascade_replay_seeds=list(settings.fmos_cascade_seeds),
            ctx_standard=settings.fmos_ctx_standard,
            ctx_c16=settings.fmos_ctx_c16,
            kv_cache_quant=settings.fmos_kv_cache_quant,
        )
    finally:
        if owns_monitor:
            mon.shutdown()


def write_hardware_profile(
    settings: LocalHarnessSettings,
    output_path: Path | None = None,
    monitor: HardwareMonitor | None = None,
) -> tuple[HardwareProfile, Path]:
    """Capture and write `hardware_profile.json` under `results/raw/<machine_tag>/`."""
    profile = capture_hardware_profile(settings, monitor=monitor)
    path = output_path or settings.hardware_profile_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return profile, path
