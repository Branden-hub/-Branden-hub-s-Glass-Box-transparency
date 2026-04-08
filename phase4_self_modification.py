"""
glass_box/phase4_self_modification.py
---------------------------------------
Phase 4 — Self-Modification
Converts patterns into heuristic rules, adjusts rule weights based on feedback,
prunes failing rules, and builds an indexed memory of successful solutions.

Install before importing:
    pip install numpy>=1.26.0
"""

# pip install numpy>=1.26.0
import numpy as np

import logging
import time
from datetime import datetime
from typing import Optional

from .models import PatternRecord, HeuristicRule, SemanticCookie, QueryType
from .storage import GlassBoxStorage

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Heuristic Synthesis
# ─────────────────────────────────────────────

def synthesize_heuristics_from_pattern(pattern: PatternRecord) -> list[HeuristicRule]:
    """
    Convert a PatternRecord into one or more HeuristicRules.
    Each strategy step in the pattern becomes a conditional rule.
    """
    rules: list[HeuristicRule] = []

    qt_labels = [qt.value for qt in pattern.query_types] if pattern.query_types else ["any"]
    query_type_condition = f"query_type IN [{', '.join(qt_labels)}]"

    for i, step in enumerate(pattern.strategy_steps[:5]):
        # Weight is seeded from pattern effectiveness then adjusted over time
        initial_weight = min(1.0, pattern.effectiveness_score + 0.1 * (1.0 / (i + 1)))

        rule = HeuristicRule(
            condition      = (
                f"{query_type_condition} AND pattern_match >= 0.6 "
                f"AND step_position == {i}"
            ),
            action         = step,
            source_pattern = pattern.pattern_id,
            weight         = round(initial_weight, 4),
        )
        rules.append(rule)

    # Add a failure-avoidance rule if predictors exist
    if pattern.failure_predictors:
        predictor_list = ", ".join(pattern.failure_predictors[:3])
        rule = HeuristicRule(
            condition      = (
                f"{query_type_condition} AND rule_applied IN [{predictor_list}]"
            ),
            action         = "SKIP — failure predictor detected, reroute to alternative",
            source_pattern = pattern.pattern_id,
            weight         = 0.95,   # high weight so avoidance fires reliably
        )
        rules.append(rule)

    return rules


# ─────────────────────────────────────────────
# Weight Adjustment
# ─────────────────────────────────────────────

def adjust_rule_weights(
    rules:             list[HeuristicRule],
    quality_score:     float,
    learning_rate:     float = 0.05,
) -> list[HeuristicRule]:
    """
    Bayesian-inspired weight update.
    Rules that contributed to a high-quality outcome get bumped up;
    low-quality outcomes drag weights down.
    """
    delta = learning_rate * (quality_score - 0.5) * 2  # maps [0,1] → [-lr, +lr]
    for rule in rules:
        rule.weight = float(np.clip(rule.weight + delta, 0.01, 1.0))
        if quality_score >= 0.7:
            rule.record_success()
        rule.apply()
        logger.debug(
            f"[Phase4] Rule {rule.rule_id[:8]} weight "
            f"→ {rule.weight:.4f} (Δ={delta:+.4f})"
        )
    return rules


# ─────────────────────────────────────────────
# Pruning
# ─────────────────────────────────────────────

def prune_weak_rules(
    storage:        GlassBoxStorage,
    min_weight:     float = 0.15,
    min_uses:       int   = 3,
    min_precision:  float = 0.3,
) -> list[str]:
    """
    Remove heuristic rules that are too weak, too imprecise,
    or have enough usage data to be judged failures.
    Returns list of pruned rule IDs.
    """
    all_rules  = storage.list_heuristics()
    pruned_ids: list[str] = []

    for rule in all_rules:
        should_prune = (
            rule.weight < min_weight
            or (rule.usage_count >= min_uses and rule.precision < min_precision)
        )
        if should_prune:
            # We mark as pruned by setting weight to 0 (storage keeps record for audit)
            rule.weight = 0.0
            storage.save_heuristic(rule)
            pruned_ids.append(rule.rule_id)
            logger.debug(
                f"[Phase4] Pruned rule {rule.rule_id[:8]} "
                f"(weight={rule.weight:.3f}, precision={rule.precision:.3f})"
            )

    logger.info(f"[Phase4] Pruned {len(pruned_ids)} weak rules")
    return pruned_ids


# ─────────────────────────────────────────────
# Meta-Pattern Index
# ─────────────────────────────────────────────

def build_solution_index(storage: GlassBoxStorage) -> dict:
    """
    Build an in-memory index of the most effective rules grouped
    by query type for fast retrieval during Phase 5.
    """
    rules = storage.list_heuristics(min_weight=0.4)
    patterns = storage.list_patterns(limit=100)

    pattern_by_id = {p.pattern_id: p for p in patterns}
    index: dict[str, list[dict]] = {}

    for rule in rules:
        pattern = pattern_by_id.get(rule.source_pattern)
        if not pattern:
            continue

        for qt in pattern.query_types:
            key = qt.value
            index.setdefault(key, [])
            index[key].append({
                "rule_id":   rule.rule_id,
                "condition": rule.condition,
                "action":    rule.action,
                "weight":    rule.weight,
                "precision": rule.precision,
                "pattern_id": pattern.pattern_id,
            })

    # Sort each bucket by weight descending
    for key in index:
        index[key].sort(key=lambda x: x["weight"], reverse=True)

    return index


# ─────────────────────────────────────────────
# Rule Application (used by Phase 5)
# ─────────────────────────────────────────────

def apply_best_rule(
    query_type: QueryType,
    step_position: int,
    solution_index: dict,
) -> Optional[dict]:
    """
    Retrieve the highest-weight matching rule for a given
    query type and step position.
    """
    candidates = solution_index.get(query_type.value, [])
    for entry in candidates:  # already sorted by weight
        condition = entry.get("condition", "")
        if f"step_position == {step_position}" in condition:
            return entry
    # Fallback: return highest-weight rule regardless of step
    return candidates[0] if candidates else None


# ─────────────────────────────────────────────
# Public Entry Point — Phase 4
# ─────────────────────────────────────────────

def run_phase4(
    patterns:       list[PatternRecord],
    storage:        GlassBoxStorage,
    current_cookie: Optional[SemanticCookie] = None,
    quality_score:  float = 0.5,
) -> dict:
    """
    Execute Phase 4: Self-Modification.

    1. Synthesize heuristic rules from new patterns.
    2. Adjust weights based on current quality score.
    3. Prune failing rules.
    4. Build and return the updated solution index.
    """
    t_start = time.perf_counter()
    logger.info(f"[Phase4] Self-modification — {len(patterns)} new patterns to process")

    new_rules: list[HeuristicRule] = []

    for pattern in patterns:
        rules = synthesize_heuristics_from_pattern(pattern)
        rules = adjust_rule_weights(rules, quality_score)
        for rule in rules:
            storage.save_heuristic(rule)
            new_rules.append(rule)

    pruned_ids = prune_weak_rules(storage)

    solution_index = build_solution_index(storage)

    elapsed = time.perf_counter() - t_start

    if current_cookie:
        current_cookie.resource_usage["phase4_time_ms"]    = round(elapsed * 1000, 2)
        current_cookie.resource_usage["rules_created"]     = len(new_rules)
        current_cookie.resource_usage["rules_pruned"]      = len(pruned_ids)
        current_cookie.resource_usage["index_query_types"] = list(solution_index.keys())

    logger.info(
        f"[Phase4] Complete — {len(new_rules)} rules created, "
        f"{len(pruned_ids)} pruned, "
        f"{sum(len(v) for v in solution_index.values())} active rules indexed, "
        f"{elapsed*1000:.1f}ms"
    )

    return {
        "new_rules":      len(new_rules),
        "pruned_rules":   len(pruned_ids),
        "solution_index": solution_index,
        "phase4_time_ms": round(elapsed * 1000, 2),
    }
