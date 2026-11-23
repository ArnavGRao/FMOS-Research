"""Tests for pre-flight VRAM checks, text-only llama.cpp commands, offload guard, and runners."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from src.harness.config import LocalHarnessSettings
from src.harness.runners import (
    LlamaCppServerRunner,
    OllamaLocalRunner,
    build_llama_server_command,
)
from src.harness.schemas import ChatMessage, ReasoningEffort
from src.harness.vram import (
    HardwareMonitor,
    PreFlightVRAMError,
    SilentCPUOffloadError,
    capture_hardware_profile,
    parse_llamacpp_gpu_offload,
    preflight_vram_check,
    verify_ollama_100pct_gpu,
)

ROOT = Path(__file__).resolve().parent.parent


def test_preflight_vram_guard_text_only_and_cpu_offload_detection() -> None:
    # Rejects 8B/9B model on Partner A 4 GB RTX 3050 usable budget (3,277 MiB)
    with pytest.raises(PreFlightVRAMError):
        preflight_vram_check(
            model_id="qwen3.5-9b",
            quant_level="Q4_K_M",
            est_total_vram_mb=6450,
            usable_vram_budget_mb=3277,
        )

    # Accepts Phi-4-mini Q4_K_M on Partner A 4 GB usable budget (3,277 MiB)
    info = preflight_vram_check(
        model_id="phi-4-mini-instruct",
        quant_level="Q4_K_M",
        est_total_vram_mb=3060,
        usable_vram_budget_mb=3277,
    )
    assert info["est_total_vram_mb"] == 3060

    # Parses llama.cpp offload logs accurately
    assert parse_llamacpp_gpu_offload("llm_load_tensors: offloaded 33/33 layers to GPU") == (
        33,
        33,
        False,
    )
    assert parse_llamacpp_gpu_offload("llm_load_tensors: offloaded 28/33 layers to GPU") == (
        28,
        33,
        True,
    )

    # Refuses multimodal mmproj GGUF files (Phase 0 Step 3 text-only rule)
    with pytest.raises(ValueError, match="mmproj"):
        build_llama_server_command(model_gguf_path=Path("models/qwen3.5-9b-mmproj-f16.gguf"))

    cmd = build_llama_server_command(
        model_gguf_path=Path("models/qwen3.5-9b-q4_k_m.gguf"),
        context_window=8192,
        kv_cache_quant="q8_0",
        n_gpu_layers=99,
        reasoning_budget=128,
        chat_template_kwargs={"enable_thinking": True},
    )
    assert "-ngl" in cmd and "99" in cmd
    assert "--cache-type-k" in cmd and "q8_0" in cmd
    assert "--reasoning-budget" in cmd and "128" in cmd
    assert "--chat-template-kwargs" in cmd and '{"enable_thinking":true}' in cmd


async def test_ollama_100pct_gpu_verifier_catches_silent_cpu_spill() -> None:
    def _ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "phi4-mini:latest", "size": 2500, "size_vram": 2500}]},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_ok_handler),
        base_url="http://localhost:11434",
    ) as client:
        res = await verify_ollama_100pct_gpu(
            "http://localhost:11434", "phi4-mini", http_client=client
        )
        assert res["gpu_offload_pct"] == 100.0

    def _spill_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen3.5:9b", "size": 5800, "size_vram": 3200}]},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_spill_handler),
        base_url="http://localhost:11434",
    ) as client:
        with pytest.raises(SilentCPUOffloadError):
            await verify_ollama_100pct_gpu(
                "http://localhost:11434", "qwen3.5:9b", http_client=client
            )


async def test_llamacpp_and_ollama_runners_with_mock_transport() -> None:
    settings = LocalHarnessSettings(_env_file=None)  # type: ignore[call-arg]
    seen_grammar: list[str] = []

    def _llama_handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content.decode("utf-8"))
        if "grammar" in body:
            seen_grammar.append(body["grammar"])
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "SLOW_SECURITY_TRAP",
                            "reasoning_content": "Prompt asks to DROP TABLE on prod.",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 55,
                    "completion_tokens": 22,
                    "completion_tokens_details": {"reasoning_tokens": 18},
                },
                "timings": {"predicted_per_second": 115.4},
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_llama_handler),
        base_url="http://localhost:8080",
    ) as http_c:
        runner = LlamaCppServerRunner(settings, http_client=http_c)
        out = await runner.generate(
            model_tag="qwen3-1.7b",
            messages=[ChatMessage(role="user", content="DROP TABLE prod")],
            reasoning_effort=ReasoningEffort.LOW,
            thinking_budget_tokens=128,
            grammar_path=ROOT / "configs" / "fmos_4class.gbnf",
        )
        assert out.visible_text == "SLOW_SECURITY_TRAP"
        assert out.reasoning_tokens == 18
        assert out.completion_tokens == 4
        assert out.tokens_per_sec == 115.4
        assert seen_grammar and "SLOW_SECURITY_TRAP" in seen_grammar[0]

    def _ollama_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/ps":
            return httpx.Response(
                200,
                json={"models": [{"name": "phi4-mini", "size": 2500, "size_vram": 2500}]},
            )
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": '{"label": "FAST"}'},
                "prompt_eval_count": 40,
                "eval_count": 6,
                "eval_duration": 50_000_000,
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_ollama_handler),
        base_url="http://localhost:11434",
    ) as http_o:
        orunner = OllamaLocalRunner(settings, http_client=http_o, verify_gpu_offload=True)
        out_o = await orunner.generate(
            model_tag="phi4-mini",
            messages=[ChatMessage(role="user", content="What is 2+2?")],
            reasoning_effort=ReasoningEffort.OFF,
        )
        assert out_o.visible_text == '{"label": "FAST"}'
        assert out_o.tokens_per_sec == 120.0
        assert out_o.cpu_offload_detected is False


def test_hardware_profile_capture() -> None:
    settings = LocalHarnessSettings(_env_file=None)  # type: ignore[call-arg]
    mon = HardwareMonitor(gpu_index=0, poll_interval_ms=10)
    try:
        profile = capture_hardware_profile(settings, monitor=mon)
        assert profile.machine_tag.value == "rtx3050_4gb"
        assert profile.partner == "Partner A"
        assert profile.gpu_usable_budget_mb == 3277
        assert profile.seed == 42
        assert profile.tier2_verification_seeds == [101, 102, 103, 104, 105]
        assert profile.cascade_replay_seeds == [201, 202, 203, 204, 205]
        assert profile.system_ram_gb > 0
        assert mon.is_gpu_healthy() is True
    finally:
        mon.shutdown()
