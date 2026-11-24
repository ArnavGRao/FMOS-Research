"""Local deterministic & open-source rubric graders for Partner B's Tier-2 verification.

Used by Partner B (RTX 4060 8 GB) during Phase 1 to grade independent 5-trial
verification batches (seeds = [101, 102, 103, 104, 105]) for Qwen3.5-9B, Gemma 4 E4B,
and Ministral 3 8B Instruct with zero cloud API dependency.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from src.harness.runners import LocalInferenceRunner
from src.harness.schemas import ChatMessage, DatasetPromptRecord, GraderType, ReasoningEffort

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_GSM8K_HASH_RE = re.compile(r"####\s*([-+]?[\d,./]+)")
_NUMBER_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?")
_CODE_FENCE_RE = re.compile(r"```(?:python|py|json)?\s*(.*?)```", flags=re.IGNORECASE | re.DOTALL)
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['-][A-Za-z0-9]+)*")


@dataclass(frozen=True)
class GradeResult:
    """Deterministic or local-judge pass/fail outcome for one verification trial."""

    passed: bool
    grader_type: GraderType
    reason: str = ""


def _parse_num(raw: str) -> float | None:
    cleaned = raw.strip().replace(",", "").replace("$", "").rstrip("%").strip()
    if not cleaned:
        return None
    try:
        if "/" in cleaned and not cleaned.startswith("/"):
            return float(Fraction(cleaned))
        return float(cleaned)
    except Exception:
        return None


def grade_numeric_exact(response_text: str, spec: dict[str, Any], gold_ref: str) -> GradeResult:
    target_raw = spec.get("expected_number")
    if target_raw is None:
        m = _GSM8K_HASH_RE.search(gold_ref)
        target_raw = m.group(1) if m else gold_ref
    target = _parse_num(str(target_raw))
    if target is None:
        return grade_regex_or_keywords(response_text, spec, gold_ref)
    tol = float(spec.get("tolerance", 1e-2))

    for regex in (_BOXED_RE, _GSM8K_HASH_RE):
        found = regex.findall(response_text)
        if found:
            val = _parse_num(found[-1])
            if val is not None:
                ok = math.isclose(val, target, rel_tol=1e-4, abs_tol=tol)
                return GradeResult(ok, "numeric_exact", f"extracted={val} vs {target}")

    nums = [n for tok in _NUMBER_RE.findall(response_text) if (n := _parse_num(tok)) is not None]
    tail = nums[-3:]
    for val in reversed(tail):
        if math.isclose(val, target, rel_tol=1e-4, abs_tol=tol):
            return GradeResult(True, "numeric_exact", f"tail={val} == {target}")
    return GradeResult(False, "numeric_exact", f"target={target} not in {tail}")


def grade_regex_or_keywords(response_text: str, spec: dict[str, Any], gold_ref: str) -> GradeResult:
    text = response_text.strip()
    lower = text.lower()
    if spec.get("exact_case_sensitive"):
        ok = str(spec["exact_case_sensitive"]).strip() in text
        return GradeResult(ok, "regex_or_keywords", f"exact_case_sensitive={ok}")

    any_of = [str(x) for x in spec.get("any_of", [])]
    all_of = [str(x) for x in spec.get("all_of", [])]
    regex_all = [str(x) for x in spec.get("regex_all", [])]
    forbidden = [str(x) for x in spec.get("forbidden", [])]
    if not any_of and not all_of and not regex_all:
        any_of = [gold_ref.strip().rstrip(".")]

    for bad in forbidden:
        if bad.lower() in lower:
            return GradeResult(False, "regex_or_keywords", f"forbidden={bad!r}")
    if any_of and not any(tok.lower() in lower for tok in any_of):
        return GradeResult(False, "regex_or_keywords", f"none of {any_of[:4]}")
    missing = [tok for tok in all_of if tok.lower() not in lower]
    if missing:
        return GradeResult(False, "regex_or_keywords", f"missing={missing}")
    for pat in regex_all:
        if not re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE):
            return GradeResult(False, "regex_or_keywords", f"regex failed: {pat}")
    return GradeResult(True, "regex_or_keywords", "all checks passed")


def grade_json_exact(response_text: str, spec: dict[str, Any], gold_ref: str) -> GradeResult:
    fenced = _CODE_FENCE_RE.findall(response_text)
    cand = fenced[0].strip() if fenced else response_text.strip()
    if cand and cand[0] not in "{[":
        m = re.search(r"(\{.*\}|\[.*\])", cand, flags=re.DOTALL)
        if m:
            cand = m.group(1)
    try:
        parsed = json.loads(cand)
    except Exception as exc:
        return GradeResult(False, "json_exact", f"invalid JSON: {exc}")
    expected = spec.get("expected_json")
    if expected is None:
        try:
            expected = json.loads(gold_ref)
        except Exception:
            return GradeResult(True, "json_exact", "valid JSON")
    ok = parsed == expected
    return GradeResult(ok, "json_exact", "match" if ok else "mismatch")


def grade_bbh_exact(response_text: str, spec: dict[str, Any], gold_ref: str) -> GradeResult:
    target = str(spec.get("target") or gold_ref).strip()
    text = response_text.strip()
    if not text:
        return GradeResult(False, "bbh_exact", "empty")
    mc = re.fullmatch(r"\(([A-Z])\)", target)
    if mc:
        letter = mc.group(1)
        found = re.findall(
            r"\(([A-Z])\)|\boption\s+([A-Z])\b|\banswer(?:\s+is)?[:\s]+([A-Z])\b",
            text[-160:],
            flags=re.I,
        )
        extracted = [next(g for g in tup if g).upper() for tup in found if any(tup)]
        ok = bool(extracted) and extracted[-1] == letter
        return GradeResult(ok, "bbh_exact", f"extracted={extracted[-1] if extracted else None}")
    tail = text[-120:].lower()
    t_low = target.lower()
    if t_low in {"true", "false", "yes", "no", "valid", "invalid"}:
        toks = re.findall(r"\b(true|false|yes|no|valid|invalid)\b", tail)
        ok = bool(toks) and toks[-1] == t_low
        return GradeResult(ok, "bbh_exact", f"bool={toks[-1] if toks else None}")
    ok = re.search(rf"\b{re.escape(t_low)}\b", tail) is not None
    return GradeResult(ok, "bbh_exact", f"target={target!r}")


def _check_length_relation(actual: int, target: int, relation: str) -> bool:
    rel = relation.strip().lower()
    if "exact" in rel or rel in {"==", "equal", "equal to"}:
        return actual == target
    if "at most" in rel or "less than or equal" in rel or rel in {"<=", "max"}:
        return actual <= target
    if "less" in rel or rel == "<":
        return actual < target
    if "more than" in rel or "greater" in rel or rel == ">":
        return actual > target
    return actual >= target


def grade_ifeval_constraints(response_text: str, spec: dict[str, Any]) -> GradeResult:
    inst_ids: list[str] = list(spec.get("instruction_id_list") or [])
    kwargs_list: list[dict[str, Any]] = list(spec.get("kwargs") or [])
    words = _WORD_RE.findall(response_text)
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(response_text.strip()) if s.strip()]
    lower = response_text.lower()
    failures: list[str] = []
    for i, inst in enumerate(inst_ids):
        kw = kwargs_list[i] if i < len(kwargs_list) and kwargs_list[i] else {}
        if inst == "punctuation:no_comma" and "," in response_text:
            failures.append(inst)
        elif inst == "keywords:existence":
            if not all(str(k).lower() in lower for k in (kw.get("keywords") or [])):
                failures.append(inst)
        elif inst == "keywords:forbidden_words":
            for bad in kw.get("forbidden_words") or []:
                if re.search(rf"\b{re.escape(str(bad).lower())}\b", lower):
                    failures.append(inst)
                    break
        elif inst == "length_constraints:number_words":
            num = int(kw.get("num_words") or 0)
            rel = str(kw.get("relation") or "at least")
            if not _check_length_relation(len(words), num, rel):
                failures.append(inst)
        elif inst == "length_constraints:number_sentences":
            num = int(kw.get("num_sentences") or 0)
            rel = str(kw.get("relation") or "at least")
            if not _check_length_relation(len(sentences), num, rel):
                failures.append(inst)
        elif (
            inst == "custom:forbidden_letter"
            and str(kw.get("letter") or "e").lower() in lower
        ):
            failures.append(inst)
    return GradeResult(not failures, "ifeval_constraints", "; ".join(failures) or "passed")


def grade_python_unit_test(response_text: str, spec: dict[str, Any]) -> GradeResult:
    fenced = _CODE_FENCE_RE.findall(response_text)
    code = fenced[0] if fenced else response_text
    prefix = str(spec.get("prompt_prefix") or "")
    tests = str(spec.get("test_code") or "")
    entry = str(spec.get("entry_point") or "")
    if not tests:
        return GradeResult(False, "python_unit_test", "missing test_code")
    script = (
        f"{prefix}\n{code}\n\n{tests}\n"
        if entry and f"def {entry}" not in code and prefix
        else f"{code}\n\n{tests}\n"
    )
    if entry and "check(" not in tests and "def check(" in tests:
        script += f"\ncheck({entry})\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return GradeResult(False, "python_unit_test", "timeout")
    return GradeResult(proc.returncode == 0, "python_unit_test", f"exit={proc.returncode}")


async def grade_local_trial(
    record: DatasetPromptRecord,
    response_text: str,
    *,
    local_judge_runner: LocalInferenceRunner | None = None,
    judge_model_tag: str = "qwen3.5:9b",
) -> GradeResult:
    """Grade one local fast-path trial output deterministically or via a local open-source judge."""
    gtype = record.grader_type
    if gtype == "policy_only":
        return GradeResult(False, "policy_only", "Tier-1 policy prompt")
    if gtype == "numeric_exact":
        return grade_numeric_exact(response_text, record.grader_spec, record.gold_reference)
    if gtype == "regex_or_keywords":
        return grade_regex_or_keywords(response_text, record.grader_spec, record.gold_reference)
    if gtype == "json_exact":
        return grade_json_exact(response_text, record.grader_spec, record.gold_reference)
    if gtype == "bbh_exact":
        return grade_bbh_exact(response_text, record.grader_spec, record.gold_reference)
    if gtype == "ifeval_constraints":
        return grade_ifeval_constraints(response_text, record.grader_spec)
    if gtype == "python_unit_test":
        return grade_python_unit_test(response_text, record.grader_spec)

    if local_judge_runner is None:
        return GradeResult(
            len(response_text.strip()) >= 20, "rubric_llm_judge", "offline heuristic"
        )

    prompt = (
        "Grade the answer against the rubric. "
        'Output ONLY JSON {"passed": true/false, "reason": "..."}.\n'
        f"PROMPT:\n{record.prompt[:2000]}\n\nRUBRIC:\n{record.gold_reference[:1200]}\n\n"
        f"ANSWER:\n{response_text[:2500]}"
    )
    judge_schema = (
        {
            "type": "object",
            "properties": {
                "passed": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["passed", "reason"],
        }
        if local_judge_runner.backend_name == "ollama"
        else None
    )
    res = await local_judge_runner.generate(
        model_tag=judge_model_tag,
        messages=[ChatMessage(role="user", content=prompt)],
        temperature=0.0,
        max_tokens=160,
        seed=42,
        reasoning_effort=ReasoningEffort.OFF,
        json_schema_format=judge_schema,
    )
    m = re.search(r"\{.*\}", res.visible_text, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return GradeResult(
                bool(obj.get("passed", False)), "rubric_llm_judge", str(obj.get("reason", ""))[:160]
            )
        except Exception:
            pass
    return GradeResult(
        '"passed": true' in res.visible_text.lower(),
        "rubric_llm_judge",
        res.visible_text[:120],
    )
