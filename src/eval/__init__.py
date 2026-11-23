"""Unified Section 5 FMOS evaluation metrics, 4x4 confusion matrices & anchor normalization."""

from src.eval.metrics import (
    EvaluationReport,
    compute_anchor_calibration,
    compute_cost_weighted_penalty_u,
    evaluate_routing_records,
)

__all__ = [
    "EvaluationReport",
    "compute_anchor_calibration",
    "compute_cost_weighted_penalty_u",
    "evaluate_routing_records",
]
