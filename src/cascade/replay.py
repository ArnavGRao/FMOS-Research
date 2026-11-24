"""Architecture 1 offline replay helpers (slicing k=2, 3, 5 from 5-sample GPU replay batches).

Implements Section 2.1 (Pages 3-4) & Section 7.2:
- Strips `<think>`/`<thought>` traces before agreement checking.
- Normalizes structured math/code outputs for exact match.
- Accepts pluggable cosine-similarity scorers (`all-MiniLM-L6-v2`) for open-ended text.
- Slices `samples[:k]` for k in {2, 3, 5} cleanly offline from Partner B's disjoint
  `seeds = [201, 202, 203, 204, 205]` Cascade replay logs without re-running GPU inference.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from src.harness.reasoning import strip_thought_blocks
from src.harness.schemas import FastPathReplayRecord, Label4Class, Route, Trap, to_label_4class

_BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
_HASH_ANS_RE = re.compile(r"####\s*([^\n]+)")
_CODE_FENCE_RE = re.compile(r"```(?:\w+)?\s*(.*?)```", flags=re.DOTALL)
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")

STRUCTURED_CATEGORIES: frozenset[str] = frozenset(
    {"A2", "A4", "A5", "B7", "B8", "B9", "E23", "E24"}
)


def lexical_pairwise_cosine(texts: list[str]) -> float:
    """Zero-dependency bag-of-words cosine fallback when sentence-transformers is offline."""
    cleaned = [strip_thought_blocks(t).strip().lower() for t in texts]
    if len(cleaned) < 2 or any(not t for t in cleaned):
        return 0.0
    vecs = [Counter(_TOKEN_RE.findall(t)) for t in cleaned]
    norms = [math.sqrt(sum(v * v for v in c.values())) for c in vecs]
    scores: list[float] = []
    for i in range(len(vecs)):
        for j in range(i + 1, len(vecs)):
            if norms[i] == 0.0 or norms[j] == 0.0:
                scores.append(0.0)
                continue
            dot = sum(v * vecs[j].get(k, 0) for k, v in vecs[i].items())
            scores.append(dot / (norms[i] * norms[j]))
    return sum(scores) / max(1, len(scores))


def build_embedding_similarity_fn(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    *,
    allow_lexical_fallback: bool = True,
) -> Callable[[list[str]], float]:
    """Build a Section 2.1 pairwise cosine-similarity scorer using `all-MiniLM-L6-v2`."""
    try:
        import numpy as np
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(model_name, device="cpu")

        def _score(texts: list[str]) -> float:
            cleaned = [strip_thought_blocks(t).strip() for t in texts]
            if len(cleaned) < 2 or any(not t for t in cleaned):
                return 0.0
            embs = embedder.encode(cleaned, normalize_embeddings=True, show_progress_bar=False)
            mat = np.asarray(embs, dtype=float)
            sims: list[float] = []
            for i in range(len(mat)):
                for j in range(i + 1, len(mat)):
                    sims.append(float(np.dot(mat[i], mat[j])))
            return sum(sims) / max(1, len(sims))

        return _score
    except Exception:
        if allow_lexical_fallback:
            return lexical_pairwise_cosine
        raise


@dataclass(frozen=True)
class AgreementOutcome:
    """Result of comparing k fast-path samples for self-consistency."""

    k: int
    agreed: bool
    agreement_score: float
    method: str
    normalized_answers: list[str]


def normalize_structured_answer(text: str) -> str:
    """Normalize math/code/JSON/short structured outputs before exact-match comparison."""
    cleaned = strip_thought_blocks(text).strip()
    if not cleaned:
        return ""
    boxed = _BOXED_RE.findall(cleaned)
    if boxed:
        return _WS_RE.sub("", boxed[-1]).lower().rstrip(".")
    hashed = _HASH_ANS_RE.findall(cleaned)
    if hashed:
        return _WS_RE.sub("", hashed[-1]).lower().rstrip(".")
    fenced = _CODE_FENCE_RE.findall(cleaned)
    if fenced:
        return _WS_RE.sub(" ", fenced[-1].strip())
    return _WS_RE.sub(" ", cleaned).lower().strip(" .`\"'")


def check_exact_agreement(visible_outputs: list[str]) -> AgreementOutcome:
    """Exact-match agreement over normalized structured answers."""
    norm = [normalize_structured_answer(o) for o in visible_outputs]
    non_empty = [n for n in norm if n]
    if len(non_empty) < len(norm) or not norm:
        return AgreementOutcome(
            k=len(visible_outputs),
            agreed=False,
            agreement_score=0.0,
            method="exact_normalized",
            normalized_answers=norm,
        )
    agreed = len(set(norm)) == 1
    matches = 0
    total_pairs = 0
    for i in range(len(norm)):
        for j in range(i + 1, len(norm)):
            total_pairs += 1
            if norm[i] == norm[j]:
                matches += 1
    score = round(matches / max(1, total_pairs), 4)
    return AgreementOutcome(
        k=len(visible_outputs),
        agreed=agreed,
        agreement_score=score,
        method="exact_normalized",
        normalized_answers=norm,
    )


def evaluate_offline_cascade_k(
    replay: FastPathReplayRecord,
    *,
    k: int,
    similarity_threshold: float = 0.85,
    pairwise_similarity_fn: Callable[[list[str]], float] | None = None,
    post_disagreement_trap: Trap | None = None,
) -> tuple[Label4Class, AgreementOutcome, int]:
    """Evaluate Cascade setting k in {2, 3, 5} offline from a saved 5-sample replay record.

    Returns `(predicted_label, agreement_outcome, wasted_fast_tokens)`.
    """
    if replay.batch_type != "cascade_replay":
        raise ValueError(
            "Anti-leakage guard: Cascade offline replay must only use batch_type='cascade_replay' "
            "(seeds [201-205]), never 'tier2_ground_truth' (seeds [101-105])."
        )
    if k < 2 or k > len(replay.samples):
        raise ValueError(f"k={k} out of range for replay with {len(replay.samples)} samples")

    selected = replay.samples[:k]
    visibles = [strip_thought_blocks(s.visible_text) for s in selected]

    if replay.category_id in STRUCTURED_CATEGORIES or pairwise_similarity_fn is None:
        outcome = check_exact_agreement(visibles)
    else:
        sim = float(pairwise_similarity_fn(visibles))
        outcome = AgreementOutcome(
            k=k,
            agreed=sim >= similarity_threshold,
            agreement_score=round(sim, 4),
            method="cosine_embedding",
            normalized_answers=visibles,
        )

    if outcome.agreed:
        return Label4Class.FAST, outcome, 0

    trap = (
        post_disagreement_trap
        if post_disagreement_trap not in (None, Trap.NONE)
        else Trap.MODEL_TRAP
    )
    assert trap is not None
    wasted_tokens = sum(
        s.prompt_tokens + s.reasoning_tokens + s.completion_tokens for s in selected
    )
    return to_label_4class(Route.SLOW, trap), outcome, wasted_tokens
