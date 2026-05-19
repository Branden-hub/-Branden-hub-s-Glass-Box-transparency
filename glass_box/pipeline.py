"""
glass_box/pipeline.py
----------------------
Branden-hub's Glass Box Transparency — Main Orchestrator
Runs the full five-phase pipeline as a single plug-and-play call.

Install all dependencies:
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
"""

import logging
import time
from typing import Optional

# pip install structlog>=24.1.0
import structlog

from .models import SemanticCookie, CookieStatus
from .storage import GlassBoxStorage
from .phase1_marking              import run_phase1
from .phase2_reconstruction       import run_phase2
from .phase3_pattern_mining       import run_phase3
from .phase4_self_modification    import run_phase4
from .phase5_recursive_enhancement import run_phase5, MetaCognitiveObserver

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.dev.ConsoleRenderer(),
    ],
    logger_factory=structlog.stdlib.LoggerFactory(),
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# GlassBoxPipeline
# ─────────────────────────────────────────────

class GlassBoxPipeline:
    """
    Drop-in transparent-reasoning pipeline.

    Usage
    -----
    >>> from glass_box import GlassBoxPipeline
    >>> pipeline = GlassBoxPipeline()
    >>> result   = pipeline.process("What fish is gold?")
    >>> print(result["cookie_id"])
    """

    def __init__(
        self,
        db_url:   str = "sqlite:///glass_box.db",
        verbose:  bool = True,
    ):
        self.storage  = GlassBoxStorage(db_url=db_url)
        self.observer = MetaCognitiveObserver(self.storage)
        self.verbose  = verbose

        if verbose:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            )
        logger.info("[GlassBox] Pipeline initialised")

    # ─────────────────────────────────────────
    # Primary process method
    # ─────────────────────────────────────────

    def process(
        self,
        query:         str,
        quality_score: float = 0.7,
        user_feedback: Optional[str] = None,
    ) -> dict:
        """
        Run all five phases on a single query.

        Parameters
        ----------
        query         : Natural-language input to reason about.
        quality_score : Ground-truth quality rating [0.0–1.0]
                        (provide after you evaluate the response).
        user_feedback : Optional textual feedback string.

        Returns
        -------
        dict with keys:
            cookie_id, query_type, phase1..5 reports, full_cookie_dict,
            performance_signature, recommendations, total_ms.
        """
        t_pipeline = time.perf_counter()
        logger.info(f"[GlassBox] ─── BEGIN pipeline: '{query[:80]}'")

        # ── Phase 1: Marking & Ingestion ──────────────────────────────
        cookie: SemanticCookie = run_phase1(query)
        self.storage.save_cookie(cookie)

        # ── Phase 2: Path Reconstruction ──────────────────────────────
        reconstruction_report = run_phase2(cookie)
        self.storage.save_cookie(cookie)

        # ── Phase 3: Pattern Mining ────────────────────────────────────
        patterns = run_phase3(
            storage        = self.storage,
            current_cookie = cookie,
        )

        # ── Phase 4: Self-Modification ────────────────────────────────
        phase4_result = run_phase4(
            patterns       = patterns,
            storage        = self.storage,
            current_cookie = cookie,
            quality_score  = quality_score,
        )

        # ── Phase 5: Recursive Enhancement ───────────────────────────
        cookie.finalize(quality_score, user_feedback)
        phase5_result = run_phase5(
            cookie        = cookie,
            storage       = self.storage,
            phase4_result = phase4_result,
            observer      = self.observer,
        )

        # Final save
        self.storage.save_cookie(cookie)

        total_ms = round((time.perf_counter() - t_pipeline) * 1000, 2)
        logger.info(f"[GlassBox] ─── END pipeline — {total_ms}ms")

        return {
            "cookie_id":            cookie.id,
            "query_type":           cookie.query_type.value,
            "query_signature":      cookie.query_signature,
            "phase1": {
                "concepts_painted": len(cookie.touched_concepts),
                "embedding_dim":    len(cookie.context_embedding or []),
            },
            "phase2":               reconstruction_report,
            "phase3": {
                "patterns_found":   len(patterns),
                "pattern_ids":      [p.pattern_id for p in patterns],
            },
            "phase4":               phase4_result,
            "phase5":               phase5_result,
            "avg_confidence":       round(cookie.avg_confidence, 4),
            "novelty_score":        cookie.novelty_score,
            "reusability_index":    cookie.reusability_index,
            "performance_signature": phase5_result.get("performance_signature", {}),
            "recommendations":      phase5_result.get("recommendations", []),
            "resource_usage":       cookie.resource_usage,
            "total_ms":             total_ms,
        }

    # ─────────────────────────────────────────
    # Utility methods
    # ─────────────────────────────────────────

    def get_cookie(self, cookie_id: str) -> Optional[SemanticCookie]:
        """Load a cookie from storage by ID."""
        return self.storage.load_cookie(cookie_id)

    def list_cookies(self, limit: int = 20) -> list[SemanticCookie]:
        """List the most recent cookies."""
        return self.storage.list_cookies(limit=limit)

    def list_patterns(self, limit: int = 20) -> list:
        """List the top patterns by effectiveness."""
        return self.storage.list_patterns(limit=limit)

    def list_heuristics(self, min_weight: float = 0.3) -> list:
        """List active heuristic rules above a weight threshold."""
        return self.storage.list_heuristics(min_weight=min_weight)

    def performance_report(self) -> dict:
        """Return the meta-cognitive observer's current performance signature."""
        return self.observer.compute_performance_signature()

    def finalize_cookie(
        self,
        cookie_id:     str,
        quality_score: float,
        user_feedback: Optional[str] = None,
    ) -> bool:
        """
        Retroactively score a cookie after external evaluation.
        Updates weight adjustments in Phase 4 accordingly.
        """
        cookie = self.storage.load_cookie(cookie_id)
        if not cookie:
            logger.warning(f"[GlassBox] Cookie {cookie_id} not found")
            return False

        cookie.finalize(quality_score, user_feedback)
        self.storage.save_cookie(cookie)

        patterns = self.storage.list_patterns(limit=50)
        run_phase4(
            patterns       = patterns,
            storage        = self.storage,
            current_cookie = cookie,
            quality_score  = quality_score,
        )
        logger.info(f"[GlassBox] Cookie {cookie_id[:8]} finalized at quality={quality_score}")
        return True

    def explain(self, cookie_id: str) -> str:
        """
        Return a human-readable explanation of how the system
        reasoned through the query associated with this cookie.
        """
        cookie = self.storage.load_cookie(cookie_id)
        if not cookie:
            return f"No cookie found with id: {cookie_id}"

        lines = [
            f"═══ Glass Box Explanation ══════════════════════════",
            f"Cookie ID   : {cookie.id}",
            f"Query       : {cookie.origin_query}",
            f"Query Type  : {cookie.query_type.value}",
            f"Signature   : {cookie.query_signature}",
            f"",
            f"── Concepts Activated (top 10) ─────────────────────",
        ]
        for node in cookie.touched_concepts[:10]:
            lines.append(
                f"  [{node.association_type.value:12s}] "
                f"{node.label:25s} conf={node.confidence_score:.2f} "
                f"🟠 painted={node.painted}"
            )

        lines += [
            f"",
            f"── Inference Chain ─────────────────────────────────",
        ]
        for i, step in enumerate(cookie.inference_chain):
            lines.append(
                f"  Step {i:02d}: {step.rule_applied[:60]}  conf={step.confidence:.2f}"
            )

        lines += [
            f"",
            f"── Decision Points ─────────────────────────────────",
        ]
        for dp in cookie.decision_points:
            lines.append(
                f"  ▸ {dp.description[:70]}"
                f"\n    Chosen: {dp.chosen}  (confidence={dp.confidence:.2f})"
            )

        lines += [
            f"",
            f"── Outcome ─────────────────────────────────────────",
            f"  Quality Score  : {cookie.outcome.get('quality_score', 'N/A')}",
            f"  Avg Confidence : {cookie.avg_confidence:.4f}",
            f"  Novelty        : {cookie.novelty_score:.4f}",
            f"  Reusability    : {cookie.reusability_index:.4f}",
            f"═══════════════════════════════════════════════════",
        ]
        return "\n".join(lines)
