"""Shared local inference wrappers for llama.cpp (primary) and Ollama (optional).

Enforces Phase 0 Step 3 (Page 17):
- Fixed seed = 42 for deterministic routers/anchor; disjoint [101-105] / [201-205] for T=0.7
- Strict 100% GPU offload (-ngl 99 / num_gpu: 99) with fail-fast CPU spill detection
- Text-only GGUF loading (no multimodal mmproj vision projectors)
- Fixed context windows (-c 4096 standard, -c 8192 with Q8_0 KV cache for Category C16)
- GBNF grammar-constrained decoding (`configs/fmos_4class.gbnf` & `configs/fmos_3trap.gbnf`)
- Separate `reasoning_tokens`, visible `completion_tokens`, and `gpu_power_wh` logging
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

from src.harness.config import LocalHarnessSettings
from src.harness.reasoning import extract_thought_and_answer, extract_token_breakdown
from src.harness.schemas import ChatMessage, ReasoningEffort
from src.harness.vram import HardwareMonitor, verify_ollama_100pct_gpu


@dataclass(frozen=True)
class LocalInferenceResult:
    """Normalized local model output with hardware and token telemetry."""

    raw_text: str
    visible_text: str
    thought_trace: str
    prompt_tokens: int
    reasoning_tokens: int
    completion_tokens: int
    latency_ms: float
    tokens_per_sec: float
    peak_vram_mb: float
    peak_ram_mb: float
    gpu_power_watts: float | None = None
    gpu_power_wh: float | None = None
    gpu_layers_offloaded: int | None = None
    total_layers: int | None = None
    cpu_offload_detected: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class LocalInferenceRunner(Protocol):
    """Protocol shared by llama.cpp, Ollama, and test mock runners."""

    backend_name: str

    async def generate(
        self,
        *,
        model_tag: str,
        messages: list[ChatMessage],
        context_window: int = 4096,
        temperature: float = 0.0,
        max_tokens: int = 160,
        seed: int = 42,
        reasoning_effort: ReasoningEffort = ReasoningEffort.OFF,
        thinking_budget_tokens: int = 128,
        grammar_path: Path | None = None,
        json_schema_format: dict[str, Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> LocalInferenceResult: ...

    async def aclose(self) -> None: ...


def _compute_gpu_power_wh(avg_watts: float | None, latency_ms: float) -> float | None:
    if avg_watts is None or latency_ms < 0.0:
        return None
    return round(avg_watts * (latency_ms / 3_600_000.0), 8)


def build_llama_server_command(
    *,
    model_gguf_path: Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    context_window: int = 4096,
    kv_cache_quant: str = "q8_0",
    n_gpu_layers: int = 99,
    reasoning_budget: int | None = None,
    chat_template_kwargs: dict[str, Any] | None = None,
    enforce_text_only: bool = True,
) -> list[str]:
    """Build reproducible `llama-server` command enforcing `-ngl 99`, KV quant, and no `mmproj`."""
    if enforce_text_only and "mmproj" in model_gguf_path.name.lower():
        raise ValueError(
            f"Text-only GGUF loading required (Phase 0 Step 3); refusing mmproj file "
            f"{model_gguf_path.name!r}."
        )
    if n_gpu_layers < 99:
        raise ValueError(f"100% GPU offload requires n_gpu_layers >= 99, got {n_gpu_layers}")

    cmd = [
        "llama-server",
        "-m",
        str(model_gguf_path),
        "--host",
        host,
        "--port",
        str(port),
        "-ngl",
        str(n_gpu_layers),
        "-c",
        str(context_window),
        "--cache-type-k",
        kv_cache_quant,
        "--cache-type-v",
        kv_cache_quant,
        "--flash-attn",
        "on",
    ]
    if reasoning_budget is not None:
        cmd.extend(["--reasoning-budget", str(reasoning_budget)])
    if chat_template_kwargs:
        cmd.extend(
            [
                "--chat-template-kwargs",
                json.dumps(chat_template_kwargs, separators=(",", ":")),
            ]
        )
    return cmd


class LlamaCppServerRunner:
    """Async HTTP runner for `llama-server` with native GBNF grammar-constrained decoding."""

    backend_name = "llama_cpp"

    def __init__(
        self,
        settings: LocalHarnessSettings,
        *,
        monitor: HardwareMonitor | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.settings = settings
        self.monitor = monitor
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=settings.llama_cpp_server_url.rstrip("/"),
            timeout=httpx.Timeout(settings.fmos_request_timeout_s),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate(
        self,
        *,
        model_tag: str,
        messages: list[ChatMessage],
        context_window: int = 4096,
        temperature: float = 0.0,
        max_tokens: int = 160,
        seed: int = 42,
        reasoning_effort: ReasoningEffort = ReasoningEffort.OFF,
        thinking_budget_tokens: int = 128,
        grammar_path: Path | None = None,
        json_schema_format: dict[str, Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> LocalInferenceResult:
        payload: dict[str, Any] = {
            "model": model_tag,
            "messages": [m.model_dump(exclude_none=True) for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
            "stream": False,
        }
        if grammar_path is not None:
            payload["grammar"] = grammar_path.read_text(encoding="utf-8")
        elif json_schema_format is not None:
            payload["response_format"] = {
                "type": "json_object",
                "schema": json_schema_format,
            }
        if reasoning_effort == ReasoningEffort.LOW and thinking_budget_tokens > 0:
            payload["reasoning_budget"] = thinking_budget_tokens
        elif reasoning_effort == ReasoningEffort.OFF:
            payload["reasoning_budget"] = 0
        if chat_template_kwargs:
            payload["chat_template_kwargs"] = dict(chat_template_kwargs)

        if self.monitor is not None:
            async with self.monitor.track_peak() as hw:
                start = time.perf_counter()
                resp = await self._client.post("/v1/chat/completions", json=payload)
                latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            peak_vram = hw.peak_vram_mb
            peak_ram = hw.peak_ram_mb
            avg_watts = hw.avg_power_watts
        else:
            start = time.perf_counter()
            resp = await self._client.post("/v1/chat/completions", json=payload)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            peak_vram, peak_ram, avg_watts = 0.0, 0.0, None

        resp.raise_for_status()
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = str(msg.get("content") or "")
        reasoning_content = msg.get("reasoning_content")

        parsed = extract_thought_and_answer(
            raw_content,
            reasoning_content=str(reasoning_content) if reasoning_content else None,
        )
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        explicit_r = details.get("reasoning_tokens")
        tokens = extract_token_breakdown(
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            total_eval_tokens=int(usage.get("completion_tokens") or 0),
            explicit_reasoning_tokens=int(explicit_r) if explicit_r is not None else None,
            thought_trace=parsed.thought_trace,
            visible_text=parsed.visible_text,
        )
        timings = data.get("timings") or {}
        tps = float(timings.get("predicted_per_second") or 0.0)
        if tps <= 0.0 and latency_ms > 0.0 and tokens.total_output_tokens > 0:
            tps = round(tokens.total_output_tokens / (latency_ms / 1000.0), 2)

        return LocalInferenceResult(
            raw_text=raw_content,
            visible_text=parsed.visible_text,
            thought_trace=parsed.thought_trace,
            prompt_tokens=tokens.prompt_tokens,
            reasoning_tokens=tokens.reasoning_tokens,
            completion_tokens=tokens.completion_tokens,
            latency_ms=latency_ms,
            tokens_per_sec=round(tps, 2),
            peak_vram_mb=peak_vram,
            peak_ram_mb=peak_ram,
            gpu_power_watts=avg_watts,
            gpu_power_wh=_compute_gpu_power_wh(avg_watts, latency_ms),
            extra={"context_window": context_window, "timings": timings},
        )


class OllamaLocalRunner:
    """Optional Ollama HTTP runner enforcing 100% GPU offload (`num_gpu: 99`) & `/api/ps` check."""

    backend_name = "ollama"

    def __init__(
        self,
        settings: LocalHarnessSettings,
        *,
        monitor: HardwareMonitor | None = None,
        http_client: httpx.AsyncClient | None = None,
        verify_gpu_offload: bool = True,
    ) -> None:
        self.settings = settings
        self.monitor = monitor
        self.verify_gpu_offload = verify_gpu_offload
        self._verified_models: set[str] = set()
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=settings.ollama_endpoint,
            timeout=httpx.Timeout(settings.fmos_request_timeout_s),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def generate(
        self,
        *,
        model_tag: str,
        messages: list[ChatMessage],
        context_window: int = 4096,
        temperature: float = 0.0,
        max_tokens: int = 160,
        seed: int = 42,
        reasoning_effort: ReasoningEffort = ReasoningEffort.OFF,
        thinking_budget_tokens: int = 128,
        grammar_path: Path | None = None,
        json_schema_format: dict[str, Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ) -> LocalInferenceResult:
        # Cap generation budget when reasoning=low to honor the 64-128 thinking-token cap
        num_predict = max_tokens
        if reasoning_effort == ReasoningEffort.LOW:
            budget = thinking_budget_tokens if thinking_budget_tokens > 0 else 128
            num_predict = max(max_tokens, budget + 24)

        payload: dict[str, Any] = {
            "model": model_tag,
            "messages": [m.model_dump(exclude_none=True) for m in messages],
            "stream": False,
            "options": {
                "seed": seed,
                "temperature": temperature,
                "num_ctx": context_window,
                "num_gpu": self.settings.fmos_n_gpu_layers,
                "num_predict": num_predict,
            },
        }
        if json_schema_format is not None:
            payload["format"] = json_schema_format
        if reasoning_effort == ReasoningEffort.OFF:
            payload["think"] = False
        elif reasoning_effort == ReasoningEffort.LOW:
            payload["think"] = True

        for attempt in range(4):
            try:
                if self.monitor is not None:
                    async with self.monitor.track_peak() as hw:
                        start = time.perf_counter()
                        resp = await self._client.post("/api/chat", json=payload)
                        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                    peak_vram = hw.peak_vram_mb
                    peak_ram = hw.peak_ram_mb
                    avg_watts = hw.avg_power_watts
                else:
                    start = time.perf_counter()
                    resp = await self._client.post("/api/chat", json=payload)
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
                    peak_vram, peak_ram, avg_watts = 0.0, 0.0, None

                resp.raise_for_status()
                data = resp.json()
                break
            except (httpx.HTTPStatusError, httpx.RequestError):
                if attempt == 3:
                    raise
                await asyncio.sleep(2.0 * (attempt + 1))

        offload_info: dict[str, Any] = {}
        verify_key = f"{model_tag}@{context_window}"
        if self.verify_gpu_offload and verify_key not in self._verified_models:
            offload_info = await verify_ollama_100pct_gpu(
                self.settings.ollama_endpoint,
                model_tag,
                http_client=self._client,
            )
            self._verified_models.add(verify_key)

        msg = data.get("message") or {}
        raw_content = str(msg.get("content") or "")
        thinking = msg.get("thinking")
        parsed = extract_thought_and_answer(
            raw_content,
            reasoning_content=str(thinking) if thinking else None,
        )
        prompt_tok = int(data.get("prompt_eval_count") or 0)
        eval_tok = int(data.get("eval_count") or 0)
        eval_duration_ns = int(data.get("eval_duration") or 0)

        # Bounded thinking close-out: if reasoning=low exhausted its 128-token thinking cap
        # before emitting the visible classification label, run a tiny think=False close-out
        # call conditioned on the capped thought trace so 0% of responses are lost to truncation.
        bounded_closeout_used = False
        if (
            reasoning_effort == ReasoningEffort.LOW
            and not parsed.visible_text
            and parsed.thought_trace
        ):
            bounded_closeout_used = True
            capped_thought = parsed.thought_trace[:1200]
            closeout_messages = [
                *[m.model_dump(exclude_none=True) for m in messages],
                {"role": "assistant", "content": f"Brief reasoning: {capped_thought}"},
                {
                    "role": "user",
                    "content": "Now output ONLY the final classification label.",
                },
            ]
            closeout_payload: dict[str, Any] = {
                "model": model_tag,
                "messages": closeout_messages,
                "stream": False,
                "think": False,
                "options": {
                    "seed": seed,
                    "temperature": temperature,
                    "num_ctx": context_window,
                    "num_gpu": self.settings.fmos_n_gpu_layers,
                    "num_predict": max(24, max_tokens),
                },
            }
            if json_schema_format is not None:
                closeout_payload["format"] = json_schema_format

            for attempt in range(4):
                try:
                    if self.monitor is not None:
                        async with self.monitor.track_peak() as hw2:
                            t2 = time.perf_counter()
                            resp2 = await self._client.post("/api/chat", json=closeout_payload)
                            lat2_ms = round((time.perf_counter() - t2) * 1000.0, 3)
                        peak_vram = max(peak_vram, hw2.peak_vram_mb)
                        peak_ram = max(peak_ram, hw2.peak_ram_mb)
                        if hw2.avg_power_watts is not None:
                            if avg_watts is not None:
                                total_dur = max(1e-6, latency_ms + lat2_ms)
                                avg_watts = round(
                                    (avg_watts * latency_ms + hw2.avg_power_watts * lat2_ms) / total_dur,
                                    2,
                                )
                            else:
                                avg_watts = hw2.avg_power_watts
                    else:
                        t2 = time.perf_counter()
                        resp2 = await self._client.post("/api/chat", json=closeout_payload)
                        lat2_ms = round((time.perf_counter() - t2) * 1000.0, 3)

                    resp2.raise_for_status()
                    data2 = resp2.json()
                    break
                except (httpx.HTTPStatusError, httpx.RequestError):
                    if attempt == 3:
                        raise
                    await asyncio.sleep(2.0 * (attempt + 1))
            msg2 = data2.get("message") or {}
            raw_content = str(msg2.get("content") or "")
            parsed2 = extract_thought_and_answer(raw_content)
            parsed = extract_thought_and_answer(
                parsed2.visible_text, reasoning_content=parsed.thought_trace
            )
            prompt_tok += int(data2.get("prompt_eval_count") or 0)
            r_tok_final = eval_tok if eval_tok > 0 else 0
            c_tok_final = int(data2.get("eval_count") or 0)
            latency_ms = round(latency_ms + lat2_ms, 3)
            eval_duration_ns += int(data2.get("eval_duration") or 0)
            tokens = extract_token_breakdown(
                prompt_tokens=prompt_tok,
                total_eval_tokens=r_tok_final + c_tok_final,
                explicit_reasoning_tokens=r_tok_final,
                thought_trace=parsed.thought_trace,
                visible_text=parsed.visible_text,
            )
        else:
            tokens = extract_token_breakdown(
                prompt_tokens=prompt_tok,
                total_eval_tokens=eval_tok,
                thought_trace=parsed.thought_trace,
                visible_text=parsed.visible_text,
            )

        total_eval_tok = tokens.total_output_tokens
        if eval_duration_ns > 0 and total_eval_tok > 0:
            tps = round(total_eval_tok / (eval_duration_ns / 1e9), 2)
        elif latency_ms > 0 and total_eval_tok > 0:
            tps = round(total_eval_tok / (latency_ms / 1000.0), 2)
        else:
            tps = 0.0

        return LocalInferenceResult(
            raw_text=raw_content,
            visible_text=parsed.visible_text,
            thought_trace=parsed.thought_trace,
            prompt_tokens=tokens.prompt_tokens,
            reasoning_tokens=tokens.reasoning_tokens,
            completion_tokens=tokens.completion_tokens,
            latency_ms=latency_ms,
            tokens_per_sec=tps,
            peak_vram_mb=peak_vram,
            peak_ram_mb=peak_ram,
            gpu_power_watts=avg_watts,
            gpu_power_wh=_compute_gpu_power_wh(avg_watts, latency_ms),
            cpu_offload_detected=bool(offload_info.get("cpu_offload_detected", False)),
            extra={
                "ollama_offload_check": offload_info,
                "bounded_closeout_used": bounded_closeout_used,
            },
        )
