"""
glass_box/phase5_recursive_enhancement.py
-------------------------------------------
Phase 5 — Recursive Enhancement
The system observes itself learning: tracks how learning strategies evolve,
monitors meta-pattern formation, optimises the optimisation process,
and builds higher-order reasoning about reasoning.

Install before importing:
    pip install numpy>=1.26.0 scikit-learn>=1.4.0
"""

# pip install numpy>=1.26.0
import numpy as np

# pip install scikit-learn>=1.4.0
from sklearn.linear_model import Ridge

import logging
import time
from collections import defaultdict
from datetime import datetime
from typing import Optional

from .models import (
    SemanticCookie, PatternRecord, HeuristicRule,
    ConceptNode, InferenceStep, QueryType
)
from .storage import GlassBoxStorage
from .phase4_self_modification import apply_best_rule

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Meta-Cognitive Observer
# ─────────────────────────────────────────────

class MetaCognitiveObserver:
    """
    Watches the watcher.  Accumulates telemetry across pipeline runs
    and produces higher-order insights about the system's own reasoning.
    """

    def __init__(self, storage: GlassBoxStorage):
        self._storage = storage
        self._run_log: list[dict] = []

    # ── Record one pipeline run ──────────────────────────────────────────

    def record_run(self, cookie: SemanticCookie, phase4_result: dict) -> None:
        entry = {
            "cookie_id":       cookie.id,
            "query_type":      cookie.query_type.value,
            "quality_score":   cookie.outcome.get("quality_score", 0.5),
            "avg_confidence":  cookie.avg_confidence,
            "concept_count":   len(cookie.touched_concepts),
            "inference_steps": len(cookie.inference_chain),
            "decision_points": len(cookie.decision_points),
            "novelty_score":   cookie.novelty_score,
            "reusability":     cookie.reusability_index,
            "rules_created":   phase4_result.get("new_rules", 0),
            "rules_pruned":    phase4_result.get("pruned_rules", 0),
            "total_ms": sum(
                v for k, v in cookie.resource_usage.items()
                if k.endswith("_time_ms") and isinstance(v, (int, float))
            ),
            "timestamp": datetime.utcnow().isoformat(),
        }
        self._run_log.append(entry)
        logger.debug(f"[Phase5] Recorded run for cookie {cookie.id[:8]}")

    # ── Performance Signature ────────────────────────────────────────────

    def compute_performance_signature(self) -> dict:
        """Statistical summary of recent pipeline performance."""
        if not self._run_log:
            return {}

        qualities  = [r["quality_score"]  for r in self._run_log]
        confs      = [r["avg_confidence"] for r in self._run_log]
        latencies  = [r["total_ms"]       for r in self._run_log]

        sig = {
            "run_count":         len(self._run_log),
            "avg_quality":       round(float(np.mean(qualities)), 4),
            "quality_trend":     self._linear_trend(qualities),
            "avg_confidence":    round(float(np.mean(confs)), 4),
            "avg_latency_ms":    round(float(np.mean(latencies)), 2),
            "latency_p95_ms":    round(float(np.percentile(latencies, 95)), 2),
            "strategy_effectiveness": self._strategy_effectiveness_scores(),
        }
        return sig

    # ── Strategy Effectiveness ───────────────────────────────────────────

    def _strategy_effectiveness_scores(self) -> dict[str, float]:
        """Per query-type average quality scores."""
        buckets: dict[str, list[float]] = defaultdict(list)
        for r in self._run_log:
            buckets[r["query_type"]].append(r["quality_score"])
        return {
            qt: round(float(np.mean(scores)), 4)
            for qt, scores in buckets.items()
        }

    # ── Novel Pattern Alert ──────────────────────────────────────────────

    def detect_novel_patterns(self, cookie: SemanticCookie) -> list[str]:
        """
        Compare this cookie's concept signature to past runs.
        Returns alert messages when a genuinely new pattern is detected.
        """
        alerts: list[str] = []
        if cookie.novelty_score > 0.8:
            alerts.append(
                f"HIGH NOVELTY: cookie {cookie.id[:8]} novelty={cookie.novelty_score:.3f} — "
                "new reasoning pathway detected"
            )
        if len(cookie.decision_points) > 5:
            alerts.append(
                f"COMPLEX REASONING: {len(cookie.decision_points)} decision points — "
                "potential meta-strategy candidate"
            )
        return alerts

    # ── Optimisation Recommendations ────────────────────────────────────

    def generate_recommendations(self) -> list[str]:
        """
        Produce actionable optimisation suggestions based on run history.
        """
        recs: list[str] = []
        sig  = self.compute_performance_signature()
        if not sig:
            return ["Insufficient run history for recommendations."]

        if sig.get("quality_trend", 0) < 0:
            recs.append(
                "Quality is trending downward — consider increasing "
                "pattern mining frequency (lower MIN_COOKIES_FOR_CLUSTERING)."
            )
        if sig.get("avg_latency_ms", 0) > 2000:
            recs.append(
                "Pipeline latency > 2 s — consider running Phases 3-4 "
                "asynchronously in a background worker."
            )
        if sig.get("avg_confidence", 0) < 0.5:
            recs.append(
                "Average confidence is low — enrich concept extraction by "
                "upgrading the spaCy model to en_core_web_lg."
            )

        low_qt = [
            qt for qt, score in sig.get("strategy_effectiveness", {}).items()
            if score < 0.4
        ]
        if low_qt:
            recs.append(
                f"Query types with poor performance: {', '.join(low_qt)}. "
                "Consider adding domain-specific rules for these types."
            )

        if not recs:
            recs.append("System is performing well — no immediate optimisations required.")

        return recs

    # ── Linear Trend Helper ──────────────────────────────────────────────

    @staticmethod
    def _linear_trend(values: list[float]) -> float:
        """Returns slope of OLS fit — positive = improving, negative = declining."""
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values)).reshape(-1, 1).astype(np.float32)
        y = np.array(values, dtype=np.float32)
        model = Ridge(alpha=1.0)
        model.fit(x, y)
        return round(float(model.coef_[0]), 6)


# ─────────────────────────────────────────────
# Recursive Reasoning Enhancer
# ─────────────────────────────────────────────

def enhance_cookie_with_past_patterns(
    cookie:         SemanticCookie,
    solution_index: dict,
) -> list[InferenceStep]:
    """
    Inject previously learned heuristic actions into the cookie's
    inference chain as enhancement steps.
    Returns the list of new steps added.
    """
    enhancements: list[InferenceStep] = []

    for position in range(min(3, len(cookie.inference_chain))):
        best_rule = apply_best_rule(cookie.query_type, position, solution_index)
        if best_rule is None:
            continue

        enhancement = InferenceStep(
            rule_applied  = f"[HEURISTIC:{best_rule['rule_id'][:8]}] {best_rule['action']}",
            input_state   = {
                "step_position": position,
                "query_type":    cookie.query_type.value,
                "rule_weight":   best_rule["weight"],
            },
            output_state  = {
                "applied_action": best_rule["action"],
                "precision":      best_rule["precision"],
            },
            confidence    = best_rule["weight"],
            alternatives  = [],
            resolution    = "heuristic_retrieval",
            cost_tokens   = 0,
        )
        cookie.add_inference(enhancement)
        enhancements.append(enhancement)
        logger.debug(
            f"[Phase5] Injected heuristic at step {position}: "
            f"{best_rule['action'][:60]}"
        )

    return enhancements


# ─────────────────────────────────────────────
# Counterfactual Tracker
# ─────────────────────────────────────────────

def track_counterfactuals(cookie: SemanticCookie) -> list[dict]:
    """
    For each decision point, record the paths NOT taken and why.
    These counterfactuals are stored in the cookie's metadata
    for future analysis of unchosen pathways.
    """
    counterfactuals: list[dict] = []
    for dp in cookie.decision_points:
        not_taken = [alt for alt in dp.alternatives if alt != dp.chosen]
        cf = {
            "decision_id":    dp.decision_id,
            "description":    dp.description,
            "chosen":         dp.chosen,
            "not_taken":      not_taken,
            "branch_scores":  dp.branch_scores,
            "reason_avoided": dp.reason,
        }
        counterfactuals.append(cf)

    cookie.resource_usage["counterfactuals"] = counterfactuals
    logger.debug(f"[Phase5] Recorded {len(counterfactuals)} counterfactual paths")
    return counterfactuals


# ─────────────────────────────────────────────
# Uncertainty Quantification
# ─────────────────────────────────────────────

def quantify_uncertainty(cookie: SemanticCookie) -> dict:
    """
    Track confidence evolution and flag high-uncertainty regions.
    """
    traj = cookie.confidence_trajectory
    if not traj:
        return {}

    uncertainty_regions = []
    for i, conf in enumerate(traj):
        if conf < 0.4:
            uncertainty_regions.append({"step": i, "confidence": conf})

    result = {
        "mean_confidence":    round(float(np.mean(traj)), 4),
        "std_confidence":     round(float(np.std(traj)), 4),
        "min_confidence":     round(float(np.min(traj)), 4),
        "max_confidence":     round(float(np.max(traj)), 4),
        "high_uncertainty_steps": uncertainty_regions,
        "uncertainty_ratio":  round(len(uncertainty_regions) / len(traj), 4),
    }
    cookie.resource_usage["uncertainty_quantification"] = result
    return result


# ─────────────────────────────────────────────
# Public Entry Point — Phase 5
# ─────────────────────────────────────────────

def run_phase5(
    cookie:         SemanticCookie,
    storage:        GlassBoxStorage,
    phase4_result:  dict,
    observer:       MetaCognitiveObserver,
) -> dict:
    """
    Execute Phase 5: Recursive Enhancement.

    1. Inject learned heuristics into the current cookie.
    2. Track counterfactual paths not taken.
    3. Quantify confidence uncertainty.
    4. Record this run in the meta-cognitive observer.
    5. Generate novel pattern alerts and optimisation recommendations.
    """
    t_start = time.perf_counter()
    logger.info(f"[Phase5] Recursive enhancement for cookie {cookie.id[:8]}")

    solution_index = phase4_result.get("solution_index", {})

    # Inject heuristics
    enhancements  = enhance_cookie_with_past_patterns(cookie, solution_index)

    # Counterfactuals
    counterfactuals = track_counterfactuals(cookie)

    # Uncertainty
    uncertainty   = quantify_uncertainty(cookie)

    # Meta-cognitive observation
    observer.record_run(cookie, phase4_result)
    sig           = observer.compute_performance_signature()
    alerts        = observer.detect_novel_patterns(cookie)
    recs          = observer.generate_recommendations()

    elapsed = time.perf_counter() - t_start
    cookie.resource_usage["phase5_time_ms"] = round(elapsed * 1000, 2)

    result = {
        "enhancements_injected": len(enhancements),
        "counterfactuals":       len(counterfactuals),
        "uncertainty":           uncertainty,
        "performance_signature": sig,
        "novel_pattern_alerts":  alerts,
        "recommendations":       recs,
        "phase5_time_ms":        round(elapsed * 1000, 2),
    }

    if alerts:
        for alert in alerts:
            logger.warning(f"[Phase5] ALERT: {alert}")
    for rec in recs:
        logger.info(f"[Phase5] RECOMMENDATION: {rec}")

    logger.info(
        f"[Phase5] Complete — {len(enhancements)} heuristics injected, "
        f"uncertainty={uncertainty.get('mean_confidence', 'N/A')}, "
        f"{elapsed*1000:.1f}ms"
    )
    return result
