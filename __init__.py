"""
glass_box — Branden-hub's Glass Box Transparency System
========================================================
Plug-and-play transparent reasoning engine with five-phase pipeline
and Semantic Cookie propagation network.

Quick start
-----------
    from glass_box import GlassBoxPipeline

    pipeline = GlassBoxPipeline()
    result   = pipeline.process("What fish is gold?")
    print(pipeline.explain(result["cookie_id"]))

All workflows
-------------
    from glass_box.workflows import (
        workflow_single_query_trace,
        workflow_batch_process,
        workflow_cookie_replay,
        workflow_pattern_audit,
        workflow_heuristic_audit,
        workflow_force_prune,
        workflow_visualise_concept_graph,
        workflow_confidence_timeline,
        workflow_performance_dashboard,
        workflow_similarity_search,
        workflow_retroactive_score,
        workflow_export_cookie,
        workflow_storage_stats,
    )
"""

from .pipeline  import GlassBoxPipeline
from .storage   import GlassBoxStorage
from .models    import (
    SemanticCookie,
    ConceptNode,
    InferenceStep,
    DecisionPoint,
    PatternRecord,
    HeuristicRule,
    PhaseRecord,
    QueryType,
    AssociationType,
    CookieStatus,
    PhaseStatus,
)

__all__ = [
    # Core
    "GlassBoxPipeline",
    "GlassBoxStorage",
    # Models
    "SemanticCookie",
    "ConceptNode",
    "InferenceStep",
    "DecisionPoint",
    "PatternRecord",
    "HeuristicRule",
    "PhaseRecord",
    # Enums
    "QueryType",
    "AssociationType",
    "CookieStatus",
    "PhaseStatus",
]

__version__ = "1.0.0"
__author__  = "Branden-hub"
