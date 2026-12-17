"""Phase 6 evaluation package: leak-free metrics, experiments, and reports."""
from evaluation.metrics import (ATTACK_FAMILIES, communication_cost, detection_metrics,
                                evaluate_client_test_split, macro_average,
                                measure_detector_latency, per_attack_family_metrics,
                                privacy_budget, training_time_seconds)
from evaluation.reports import render_markdown, write_reports

__all__ = [
    "ATTACK_FAMILIES", "communication_cost", "detection_metrics",
    "evaluate_client_test_split", "macro_average", "measure_detector_latency",
    "per_attack_family_metrics", "privacy_budget", "training_time_seconds",
    "render_markdown", "write_reports",
]
