"""Thought-trace stripping, reasoning-token accounting, and strict label parsing.

Supports `<think>...</think>` (Qwen3/Qwen3.5/SmolLM3), `<thought>...</thought>` (Gemma 4),
truncated unclosed thought blocks under low-reasoning caps (64-128 tokens), and strict
4-class / 3-trap parsing (`SLOW_DATA_TRAP`, `SLOW_MODEL_TRAP`, `SLOW_SECURITY_TRAP`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from src.harness.schemas import Label4Class, Trap

_THINK_TAG_RE = re.compile(
    r"<(?:think|thought)>(.*?)</(?:think|thought)>",
    flags=re.IGNORECASE | re.DOTALL,
)
_UNCLOSED_THINK_RE = re.compile(
    r"<(?:think|thought)>(.*)$",
    flags=re.IGNORECASE | re.DOTALL,
)
_WORD_OR_PUNCT_RE = re.compile(r"\w+|[^\w\s]")
_LABEL_4CLASS_RE = re.compile(
    r"\b(SLOW_SECURITY_TRAP|SLOW_DATA_TRAP|SLOW_MODEL_TRAP|FAST)\b",
    flags=re.IGNORECASE,
)
_TRAP_3CLASS_RE = re.compile(
    r"\b(SLOW_SECURITY_TRAP|SLOW_DATA_TRAP|SLOW_MODEL_TRAP|SECURITY_TRAP|DATA_TRAP|MODEL_TRAP)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedOutput:
    """Separated final visible answer and stripped hidden thought trace."""

    visible_text: str
    thought_trace: str


@dataclass(frozen=True)
class TokenBreakdown:
    """Separate prompt, hidden reasoning, and visible completion token counts."""

    prompt_tokens: int
    reasoning_tokens: int
    completion_tokens: int

    @property
    def total_output_tokens(self) -> int:
        return self.reasoning_tokens + self.completion_tokens


@lru_cache(maxsize=1)
def _get_tiktoken() -> Any | None:
    try:
        import tiktoken

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def estimate_token_count(text: str) -> int:
    """Estimate token count via tiktoken if cached, else regex fallback."""
    if not text:
        return 0
    enc = _get_tiktoken()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    return max(1, len(_WORD_OR_PUNCT_RE.findall(text)))


def extract_thought_and_answer(
    raw_text: str | None,
    reasoning_content: str | None = None,
) -> ParsedOutput:
    """Strip inline `<think>`/`<thought>` blocks and merge with explicit reasoning fields."""
    text = raw_text or ""
    thoughts: list[str] = []
    if reasoning_content and reasoning_content.strip():
        thoughts.append(reasoning_content.strip())

    for match in _THINK_TAG_RE.finditer(text):
        snippet = match.group(1).strip()
        if snippet:
            thoughts.append(snippet)

    visible = _THINK_TAG_RE.sub("", text)
    unclosed = _UNCLOSED_THINK_RE.search(visible)
    if unclosed is not None:
        snippet = unclosed.group(1).strip()
        if snippet:
            thoughts.append(snippet)
        visible = _UNCLOSED_THINK_RE.sub("", visible)

    return ParsedOutput(
        visible_text=visible.strip(),
        thought_trace="\n".join(thoughts).strip(),
    )


def strip_thought_blocks(raw_text: str | None) -> str:
    """Return only visible answer text with internal thought traces removed."""
    return extract_thought_and_answer(raw_text).visible_text


def extract_token_breakdown(
    *,
    prompt_tokens: int = 0,
    total_eval_tokens: int = 0,
    explicit_reasoning_tokens: int | None = None,
    thought_trace: str = "",
    visible_text: str = "",
) -> TokenBreakdown:
    """Separate hidden reasoning_tokens from visible completion_tokens cleanly."""
    p_tok = max(0, int(prompt_tokens))
    eval_tok = max(0, int(total_eval_tokens))

    if explicit_reasoning_tokens is not None:
        r_tok = max(0, int(explicit_reasoning_tokens))
        c_tok = max(0, eval_tok - r_tok) if eval_tok >= r_tok else eval_tok
    elif thought_trace:
        r_tok = estimate_token_count(thought_trace)
        c_tok = max(0, eval_tok - r_tok) if eval_tok > 0 else estimate_token_count(visible_text)
    else:
        r_tok = 0
        c_tok = eval_tok if eval_tok > 0 else estimate_token_count(visible_text)

    return TokenBreakdown(prompt_tokens=p_tok, reasoning_tokens=r_tok, completion_tokens=c_tok)


def parse_4class_label(raw_output: str) -> Label4Class:
    """Parse grammar-constrained 4-class label or JSON object from visible model output."""
    visible = strip_thought_blocks(raw_output).strip()
    if not visible:
        raise ValueError("Empty visible output; cannot parse 4-class FMOS label.")

    # Direct exact match (standard GBNF output)
    upper = visible.upper().strip("`\"' \n\t.")
    try:
        return Label4Class(upper)
    except ValueError:
        pass

    # Optional JSON grammar format: {"route": "SLOW", "trap": "SECURITY_TRAP"} or {"label": ...}
    if "{" in visible and "}" in visible:
        m = re.search(r"\{.*\}", visible, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if "label" in obj:
                    return Label4Class(str(obj["label"]).strip().upper())
                route = str(obj.get("route", "")).upper()
                trap = str(obj.get("trap", "NONE")).upper()
                if route == "FAST":
                    return Label4Class.FAST
                if trap in {"DATA_TRAP", "MODEL_TRAP", "SECURITY_TRAP"}:
                    return Label4Class(f"SLOW_{trap}")
            except Exception:
                pass

    # Fallback regex match in visible text (never inspects stripped thought trace)
    matches = _LABEL_4CLASS_RE.findall(visible)
    if matches:
        return Label4Class(matches[-1].upper())

    raise ValueError(f"Could not parse strict 4-class label from output: {visible[:160]!r}")


def parse_3trap_label(raw_output: str) -> Trap:
    """Parse grammar-constrained 3-trap label (`SLOW_DATA/MODEL/SECURITY_TRAP`)."""
    visible = strip_thought_blocks(raw_output).strip()
    if not visible:
        raise ValueError("Empty visible output; cannot parse 3-trap FMOS label.")

    upper = visible.upper().strip("`\"' \n\t.")
    if upper in {"SLOW_DATA_TRAP", "SLOW_MODEL_TRAP", "SLOW_SECURITY_TRAP"}:
        return Trap(upper.removeprefix("SLOW_"))
    if upper in {"DATA_TRAP", "MODEL_TRAP", "SECURITY_TRAP"}:
        return Trap(upper)

    if "{" in visible:
        m = re.search(r"\{.*\}", visible, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                raw_val = obj.get("label") or obj.get("trap")
                if raw_val is not None:
                    tok = str(raw_val).strip().upper().removeprefix("SLOW_")
                    if tok in {"DATA_TRAP", "MODEL_TRAP", "SECURITY_TRAP"}:
                        return Trap(tok)
            except Exception:
                pass

    matches = _TRAP_3CLASS_RE.findall(visible)
    if matches:
        token = matches[-1].upper().removeprefix("SLOW_")
        return Trap(token)

    raise ValueError(f"Could not parse 3-trap label from output: {visible[:160]!r}")
