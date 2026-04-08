"""
glass_box/phase3_pattern_mining.py
------------------------------------
Phase 3 — Pattern Mining
Clusters cookies by semantic similarity, extracts successful strategy patterns,
identifies failure predictors, and discovers emergent reasoning shortcuts.

Install before importing:
    pip install scikit-learn>=1.4.0 numpy>=1.26.0 sentence-transformers>=3.0.0
"""

# pip install scikit-learn>=1.4.0
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

# pip install numpy>=1.26.0
import numpy as np

import logging
import time
from collections import Counter
from datetime import datetime
from typing import Optional

from .models import SemanticCookie, PatternRecord, QueryType
from .storage import GlassBoxStorage

logger = logging.getLogger(__name__)

# Minimum cookies needed before clustering makes sense
MIN_COOKIES_FOR_CLUSTERING = 5


# ─────────────────────────────────────────────
# Embedding Matrix Builder
# ─────────────────────────────────────────────

def build_embedding_matrix(cookies: list[SemanticCookie]) -> Optional[np.ndarray]:
    """
    Stack context embeddings into an (N, D) matrix.
    Returns None if embeddings are unavailable.
    """
    vecs = []
    for c in cookies:
        if c.context_embedding and len(c.context_embedding) > 0:
            vecs.append(c.context_embedding)
    if not vecs:
        return None
    return normalize(np.array(vecs, dtype=np.float32))


# ─────────────────────────────────────────────
# Cluster Assignment
# ─────────────────────────────────────────────

def cluster_cookies(
    cookies: list[SemanticCookie],
    n_clusters: Optional[int] = None,
) -> dict[int, list[SemanticCookie]]:
    """
    Group cookies by semantic similarity using K-Means on their embeddings.
    Falls back to query-type grouping when not enough data for clustering.
    """
    if len(cookies) < MIN_COOKIES_FOR_CLUSTERING:
        # Fallback: group by query type
        groups: dict[int, list[SemanticCookie]] = {}
        qt_map = {qt: i for i, qt in enumerate(QueryType)}
        for c in cookies:
            key = qt_map.get(c.query_type, 0)
            groups.setdefault(key, []).append(c)
        return groups

    matrix = build_embedding_matrix(cookies)
    if matrix is None:
        # Fallback
        return {0: cookies}

    k = n_clusters or max(2, min(8, len(cookies) // 3))
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    labels = km.fit_predict(matrix)

    clusters: dict[int, list[SemanticCookie]] = {}
    for cookie, label in zip(cookies, labels):
        clusters.setdefault(int(label), []).append(cookie)

    logger.debug(f"[Phase3] Clustered {len(cookies)} cookies into {k} groups")
    return clusters


# ─────────────────────────────────────────────
# Strategy Extraction
# ─────────────────────────────────────────────

def extract_strategy_steps(cluster_cookies: list[SemanticCookie]) -> list[str]:
    """
    Mine the most common inference rule sequences from a cluster.
    Returns an ordered list of strategy steps.
    """
    rule_counter: Counter = Counter()
    for c in cluster_cookies:
        for step in c.inference_chain:
            rule_counter[step.rule_applied] += 1

    # Return top rules in frequency order
    return [rule for rule, _ in rule_counter.most_common(10)]


def extract_failure_predictors(cluster_cookies: list[SemanticCookie]) -> list[str]:
    """
    Identify inference rules that appear in low-quality outcomes.
    """
    low_quality = [
        c for c in cluster_cookies
        if c.outcome.get("quality_score", 1.0) < 0.4
    ]
    if not low_quality:
        return []

    predictor_counter: Counter = Counter()
    for c in low_quality:
        for step in c.inference_chain:
            predictor_counter[step.rule_applied] += 1

    return [rule for rule, _ in predictor_counter.most_common(5)]


# ─────────────────────────────────────────────
# Pattern Scoring
# ─────────────────────────────────────────────

def score_cluster(cluster_cookies: list[SemanticCookie]) -> dict:
    """
    Compute quality and effectiveness metrics for a cluster.
    """
    quality_scores = [
        c.outcome.get("quality_score", 0.5)
        for c in cluster_cookies
        if c.outcome
    ]
    avg_quality = float(np.mean(quality_scores)) if quality_scores else 0.5
    avg_novelty = float(np.mean([c.novelty_score for c in cluster_cookies]))

    # Effectiveness = quality × reusability
    avg_reuse        = float(np.mean([c.reusability_index for c in cluster_cookies]))
    effectiveness    = round(avg_quality * 0.6 + avg_reuse * 0.4, 4)

    query_type_counts: Counter = Counter(c.query_type for c in cluster_cookies)
    dominant_types = [qt for qt, _ in query_type_counts.most_common(3)]

    return {
        "avg_quality_score":   round(avg_quality, 4),
        "avg_novelty":         round(avg_novelty, 4),
        "effectiveness_score": effectiveness,
        "dominant_query_types": dominant_types,
        "cluster_size":        len(cluster_cookies),
    }


# ─────────────────────────────────────────────
# Pattern Record Builder
# ─────────────────────────────────────────────

def build_pattern_from_cluster(
    cluster_id: int,
    cluster_cookies: list[SemanticCookie],
) -> PatternRecord:
    scores     = score_cluster(cluster_cookies)
    strategies = extract_strategy_steps(cluster_cookies)
    failures   = extract_failure_predictors(cluster_cookies)

    # Build a human-readable description
    top_concepts: Counter = Counter()
    for c in cluster_cookies:
        for node in c.touched_concepts[:5]:
            top_concepts[node.label] += 1
    top_labels = [label for label, _ in top_concepts.most_common(5)]

    description = (
        f"Cluster {cluster_id}: {scores['cluster_size']} cookies, "
        f"dominant concepts: {', '.join(top_labels)}. "
        f"Avg quality: {scores['avg_quality_score']:.2f}"
    )

    return PatternRecord(
        description         = description,
        source_cookie_ids   = [c.id for c in cluster_cookies],
        frequency           = scores["cluster_size"],
        avg_quality_score   = scores["avg_quality_score"],
        strategy_steps      = strategies,
        query_types         = scores["dominant_query_types"],
        effectiveness_score = scores["effectiveness_score"],
        failure_predictors  = failures,
    )


# ─────────────────────────────────────────────
# Novelty & Reusability Scoring
# ─────────────────────────────────────────────

def score_novelty(cookie: SemanticCookie, all_cookies: list[SemanticCookie]) -> float:
    """
    Cosine-distance–based novelty: how different is this cookie from all others?
    """
    if cookie.context_embedding is None or len(all_cookies) < 2:
        return 0.5

    others = [
        c.context_embedding for c in all_cookies
        if c.id != cookie.id and c.context_embedding
    ]
    if not others:
        return 0.5

    vec     = np.array(cookie.context_embedding, dtype=np.float32).reshape(1, -1)
    others_mat = normalize(np.array(others, dtype=np.float32))
    sims    = cosine_similarity(vec, others_mat)[0]
    avg_sim = float(np.mean(sims))
    return round(1.0 - avg_sim, 4)   # high novelty = low similarity


def score_reusability(cookie: SemanticCookie) -> float:
    """
    Heuristic: cookies with many high-confidence concepts and proven outcomes
    have high reusability.
    """
    confidence_avg = cookie.avg_confidence
    outcome_quality = cookie.outcome.get("quality_score", 0.5)
    concept_richness = min(1.0, len(cookie.touched_concepts) / 20.0)
    return round(confidence_avg * 0.4 + outcome_quality * 0.4 + concept_richness * 0.2, 4)


# ─────────────────────────────────────────────
# Public Entry Point — Phase 3
# ─────────────────────────────────────────────

def run_phase3(
    storage: GlassBoxStorage,
    current_cookie: Optional[SemanticCookie] = None,
    n_clusters: Optional[int] = None,
) -> list[PatternRecord]:
    """
    Execute Phase 3: Pattern Mining.

    Loads all active cookies from storage, clusters them,
    extracts patterns, and saves them back to storage.
    Returns the list of PatternRecords discovered.
    """
    t_start = time.perf_counter()
    logger.info("[Phase3] Starting pattern mining")

    all_cookies = storage.list_cookies(limit=1000)
    if not all_cookies:
        logger.warning("[Phase3] No cookies in storage — skipping mining")
        return []

    # Score novelty / reusability on the current cookie if provided
    if current_cookie:
        current_cookie.novelty_score     = score_novelty(current_cookie, all_cookies)
        current_cookie.reusability_index = score_reusability(current_cookie)
        storage.save_cookie(current_cookie)

    # Cluster
    clusters = cluster_cookies(all_cookies, n_clusters=n_clusters)

    patterns: list[PatternRecord] = []
    for cluster_id, cookies_in_cluster in clusters.items():
        if len(cookies_in_cluster) < 1:
            continue
        pattern = build_pattern_from_cluster(cluster_id, cookies_in_cluster)
        storage.save_pattern(pattern)
        patterns.append(pattern)
        logger.debug(
            f"[Phase3] Pattern {pattern.pattern_id[:8]}: "
            f"{len(cookies_in_cluster)} cookies, "
            f"effectiveness={pattern.effectiveness_score:.3f}"
        )

    elapsed = time.perf_counter() - t_start
    if current_cookie:
        current_cookie.resource_usage["phase3_time_ms"] = round(elapsed * 1000, 2)
        current_cookie.resource_usage["patterns_found"] = len(patterns)

    logger.info(
        f"[Phase3] Complete — {len(patterns)} patterns mined "
        f"from {len(all_cookies)} cookies, {elapsed*1000:.1f}ms"
    )
    return patterns
