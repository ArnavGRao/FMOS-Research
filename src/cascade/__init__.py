"""Architecture 1: Open-Source Cascade Offline Replay & Agreement Checker (Partner B)."""

from src.cascade.replay import (
    AgreementOutcome,
    check_exact_agreement,
    evaluate_offline_cascade_k,
    normalize_structured_answer,
)

__all__ = [
    "AgreementOutcome",
    "check_exact_agreement",
    "evaluate_offline_cascade_k",
    "normalize_structured_answer",
]
