"""
glass_box/phase2_reconstruction.py
------------------------------------
Phase 2 — Path Reconstruction
Replays the entire marked pathway, generates a graph representation,
identifies critical decision points, and calculates path efficiency.

Install before importing:
    pip install networkx>=3.2.0 numpy>=1.26.0
"""

# pip install networkx>=3.2.0
import networkx as nx

# pip install numpy>=1.26.0
import numpy as np

import logging
import time
from datetime import datetime
from typing import Optional

from .models import (
    SemanticCookie, ConceptNode, DecisionPoint, InferenceStep,
    AssociationType, QueryType
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Graph Builder
# ─────────────────────────────────────────────

def build_concept_graph(cookie: SemanticCookie) -> nx.DiGraph:
    """
    Construct a directed concept graph from the cookie's touched nodes.
    Edges represent sequential activation order weighted by confidence.
    """
    G = nx.DiGraph()

    for node in cookie.touched_concepts:
        G.add_node(
            node.concept_id,
            label              = node.label,
            association_type   = node.association_type.value,
            confidence         = node.confidence_score,
            activation_strength = node.activation_strength,
            painted            = node.painted,
            abstraction_level  = node.abstraction_level,
        )

    # Link nodes in activation order (sequential edges)
    nodes = cookie.touched_concepts
    for i in range(len(nodes) - 1):
        src = nodes[i]
        dst = nodes[i + 1]
        weight = (src.confidence_score + dst.confidence_score) / 2.0
        G.add_edge(
            src.concept_id,
            dst.concept_id,
            weight           = weight,
            relation         = f"{src.association_type.value}→{dst.association_type.value}",
            abstraction_delta = dst.abstraction_level - src.abstraction_level,
        )

    return G


# ─────────────────────────────────────────────
# Decision Point Detection
# ─────────────────────────────────────────────

def _confidence_dropped(trajectory: list[float], threshold: float = 0.15) -> list[int]:
    """Return indices where confidence dropped by more than threshold."""
    drops = []
    for i in range(1, len(trajectory)):
        if trajectory[i] < trajectory[i - 1] - threshold:
            drops.append(i)
    return drops


def detect_decision_points(cookie: SemanticCookie) -> list[DecisionPoint]:
    """
    Identify critical branching moments by analysing confidence trajectory drops
    and inference step alternatives.
    """
    trajectory  = cookie.confidence_trajectory
    drop_indices = _confidence_dropped(trajectory)
    decisions: list[DecisionPoint] = []

    for idx in drop_indices:
        if idx >= len(cookie.inference_chain):
            continue
        step = cookie.inference_chain[idx]
        alts = step.alternatives or ["direct_path", "alternative_route"]
        chosen_conf = trajectory[idx]
        prev_conf   = trajectory[idx - 1]

        dp = DecisionPoint(
            description   = f"Confidence drop at inference step {idx}: {prev_conf:.2f} → {chosen_conf:.2f}",
            alternatives  = alts if alts else ["path_a", "path_b"],
            chosen        = alts[0] if alts else "path_a",
            reason        = step.resolution or "best_confidence_match",
            confidence    = chosen_conf,
            branch_scores = {a: round(chosen_conf - 0.05 * j, 3) for j, a in enumerate(alts[:4])},
        )
        cookie.add_decision(dp)
        decisions.append(dp)

    # Always produce at least one decision point for the initial query type selection
    if not decisions:
        qt_alts = ["literal", "metaphorical", "biological", "symbolic"]
        dp = DecisionPoint(
            description   = f"Query type classification → {cookie.query_type.value}",
            alternatives  = qt_alts,
            chosen        = cookie.query_type.value,
            reason        = "keyword_heuristic_classifier",
            confidence    = 0.8,
            branch_scores = {a: round(0.8 - 0.1 * i, 2) for i, a in enumerate(qt_alts)},
        )
        cookie.add_decision(dp)
        decisions.append(dp)

    logger.debug(f"[Phase2] Detected {len(decisions)} decision points")
    return decisions


# ─────────────────────────────────────────────
# Path Efficiency Metrics
# ─────────────────────────────────────────────

def compute_path_efficiency(G: nx.DiGraph, cookie: SemanticCookie) -> dict:
    """
    Calculate graph-theoretic and reasoning efficiency metrics.
    """
    metrics: dict = {}

    if G.number_of_nodes() == 0:
        return {"error": "empty_graph"}

    metrics["node_count"]  = G.number_of_nodes()
    metrics["edge_count"]  = G.number_of_edges()
    metrics["density"]     = round(nx.density(G), 4)

    # Average edge weight (confidence flow)
    if G.number_of_edges() > 0:
        weights = [d["weight"] for _, _, d in G.edges(data=True)]
        metrics["avg_edge_weight"] = round(float(np.mean(weights)), 4)
        metrics["min_edge_weight"] = round(float(np.min(weights)), 4)
    else:
        metrics["avg_edge_weight"] = 0.0
        metrics["min_edge_weight"] = 0.0

    # Longest reasoning path length
    if nx.is_directed_acyclic_graph(G):
        try:
            longest = nx.dag_longest_path_length(G)
            metrics["longest_path_length"] = longest
        except Exception:
            metrics["longest_path_length"] = 0
    else:
        metrics["longest_path_length"] = G.number_of_edges()

    # Confidence trajectory stats
    traj = cookie.confidence_trajectory
    if traj:
        metrics["avg_confidence"]  = round(float(np.mean(traj)), 4)
        metrics["conf_variance"]   = round(float(np.var(traj)), 4)
        metrics["conf_start"]      = round(traj[0], 4)
        metrics["conf_end"]        = round(traj[-1], 4)
        metrics["conf_trend"]      = "rising" if traj[-1] > traj[0] else "falling" if traj[-1] < traj[0] else "flat"

    # Association type distribution
    assoc_counts: dict[str, int] = {}
    for node in cookie.touched_concepts:
        k = node.association_type.value
        assoc_counts[k] = assoc_counts.get(k, 0) + 1
    metrics["association_distribution"] = assoc_counts

    # Concept density
    metrics["painted_node_count"] = sum(1 for n in cookie.touched_concepts if n.painted)

    return metrics


# ─────────────────────────────────────────────
# Reconstruction Report
# ─────────────────────────────────────────────

def generate_path_report(cookie: SemanticCookie, metrics: dict) -> dict:
    """
    Compose the human-readable + machine-readable reconstruction report.
    """
    return {
        "cookie_id":         cookie.id,
        "origin_query":      cookie.origin_query,
        "query_type":        cookie.query_type.value,
        "query_signature":   cookie.query_signature,
        "reconstruction": {
            "concept_count":     metrics.get("node_count", 0),
            "inference_steps":   len(cookie.inference_chain),
            "decision_points":   len(cookie.decision_points),
            "avg_confidence":    metrics.get("avg_confidence", 0.0),
            "confidence_trend":  metrics.get("conf_trend", "unknown"),
            "path_length":       metrics.get("longest_path_length", 0),
            "graph_density":     metrics.get("density", 0.0),
            "association_dist":  metrics.get("association_distribution", {}),
            "painted_concepts":  metrics.get("painted_node_count", 0),
        },
        "critical_decisions": [
            {
                "description": dp.description,
                "chosen":      dp.chosen,
                "confidence":  dp.confidence,
                "alternatives": dp.alternatives,
            }
            for dp in cookie.decision_points
        ],
        "inference_trace": [
            {
                "step":         i,
                "rule":         step.rule_applied,
                "confidence":   step.confidence,
                "resolution":   step.resolution,
            }
            for i, step in enumerate(cookie.inference_chain)
        ],
        "generated_at": datetime.utcnow().isoformat(),
    }


# ─────────────────────────────────────────────
# Public Entry Point — Phase 2
# ─────────────────────────────────────────────

def run_phase2(cookie: SemanticCookie) -> dict:
    """
    Execute Phase 2: Path Reconstruction.

    Mutates the cookie (adds decision points) and returns
    a full reconstruction report dict.
    """
    t_start = time.perf_counter()
    logger.info(f"[Phase2] Reconstructing path for cookie {cookie.id[:8]}")

    # Build concept graph
    G = build_concept_graph(cookie)

    # Detect decision points
    detect_decision_points(cookie)

    # Compute efficiency metrics
    metrics = compute_path_efficiency(G, cookie)

    # Generate final report
    report = generate_path_report(cookie, metrics)

    elapsed = time.perf_counter() - t_start
    cookie.resource_usage["phase2_time_ms"] = round(elapsed * 1000, 2)
    cookie.resource_usage["graph_nodes"]    = G.number_of_nodes()
    cookie.resource_usage["graph_edges"]    = G.number_of_edges()

    report["phase2_time_ms"] = round(elapsed * 1000, 2)

    logger.info(
        f"[Phase2] Complete — {G.number_of_nodes()} nodes, "
        f"{len(cookie.decision_points)} decision points, "
        f"{elapsed*1000:.1f}ms"
    )
    return report
