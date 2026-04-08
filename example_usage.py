"""
example_usage.py
-----------------
Demonstration of every workflow in Branden-hub's Glass Box Transparency System.

Install before running:
    pip install -r glass_box/requirements.txt
    python -m spacy download en_core_web_sm

Then run:
    python example_usage.py
"""

# ──────────────────────────────────────────────────────
# Standard library
# ──────────────────────────────────────────────────────
import logging
import sys
import os

# ──────────────────────────────────────────────────────
# pip install rich>=13.7.0
# ──────────────────────────────────────────────────────
from rich.console import Console
from rich.rule    import Rule

# ──────────────────────────────────────────────────────
# Glass Box imports
# ──────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from glass_box import GlassBoxPipeline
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

console  = Console()
DB_URL   = "sqlite:///demo_glass_box.db"


def section(title: str) -> None:
    console.print()
    console.print(Rule(f"[bold magenta]{title}[/bold magenta]"))
    console.print()


def main():
    logging.basicConfig(level=logging.WARNING)   # suppress verbose logs for demo

    console.print(Rule("[bold bright_cyan]🟠 Branden-hub's Glass Box Transparency — Demo[/bold bright_cyan]"))

    # ── 1. Single Query Trace ────────────────────────────────────────────
    section("Workflow 1 — Single Query Trace")
    result = workflow_single_query_trace(
        query         = "What fish is gold?",
        quality_score = 0.85,
        db_url        = DB_URL,
    )
    cookie_id_1 = result["cookie_id"]

    # ── 2. Batch Processing ──────────────────────────────────────────────
    section("Workflow 2 — Batch Processing")
    batch = workflow_batch_process(
        queries = [
            "How does a neural network learn?",
            "Why is the sky blue during the day?",
            "What is the theory of relativity?",
            "How do vaccines create immunity?",
        ],
        quality_score = 0.75,
        db_url        = DB_URL,
        progress_cb   = lambda i, n, q: console.print(f"  [{i}/{n}] {q}"),
    )
    console.print(f"Batch summary: {batch['summary']}")

    # ── 3. Cookie Replay ─────────────────────────────────────────────────
    section("Workflow 3 — Cookie Replay (explain)")
    workflow_cookie_replay(cookie_id=cookie_id_1, db_url=DB_URL)

    # ── 4. Pattern Audit ─────────────────────────────────────────────────
    section("Workflow 4 — Pattern Audit")
    workflow_pattern_audit(db_url=DB_URL, limit=10)

    # ── 5. Heuristic Audit ───────────────────────────────────────────────
    section("Workflow 5 — Heuristic Audit")
    workflow_heuristic_audit(db_url=DB_URL, min_weight=0.0)

    # ── 6. Force Prune ───────────────────────────────────────────────────
    section("Workflow 6 — Force Prune Weak Rules")
    workflow_force_prune(db_url=DB_URL, min_weight=0.15, min_precision=0.2)

    # ── 7. Visualise Concept Graph ───────────────────────────────────────
    section("Workflow 7 — Visualise Concept Graph")
    try:
        workflow_visualise_concept_graph(
            cookie_id   = cookie_id_1,
            output_path = "concept_graph_demo.png",
            db_url      = DB_URL,
        )
    except Exception as e:
        console.print(f"[yellow]Graph visualisation skipped: {e}[/yellow]")

    # ── 8. Confidence Timeline ───────────────────────────────────────────
    section("Workflow 8 — Confidence Timeline")
    try:
        workflow_confidence_timeline(
            cookie_id   = cookie_id_1,
            output_path = "confidence_timeline_demo.png",
            db_url      = DB_URL,
        )
    except Exception as e:
        console.print(f"[yellow]Timeline plot skipped: {e}[/yellow]")

    # ── 9. Performance Dashboard ─────────────────────────────────────────
    section("Workflow 9 — Performance Dashboard")
    workflow_performance_dashboard(db_url=DB_URL)

    # ── 10. Similarity Search ────────────────────────────────────────────
    section("Workflow 10 — Similarity Search")
    workflow_similarity_search(
        query  = "deep learning and artificial intelligence",
        top_k  = 3,
        db_url = DB_URL,
    )

    # ── 11. Retroactive Scoring ──────────────────────────────────────────
    section("Workflow 11 — Retroactive Scoring")
    workflow_retroactive_score(
        cookie_id     = cookie_id_1,
        quality_score = 0.92,
        user_feedback = "Excellent disambiguation",
        db_url        = DB_URL,
    )

    # ── 12. Export Cookie ────────────────────────────────────────────────
    section("Workflow 12 — Export Cookie to JSON")
    workflow_export_cookie(
        cookie_id   = cookie_id_1,
        output_path = f"cookie_{cookie_id_1[:8]}_export.json",
        db_url      = DB_URL,
    )

    # ── 13. Storage Stats ────────────────────────────────────────────────
    section("Workflow 13 — Storage Statistics")
    workflow_storage_stats(db_url=DB_URL)

    console.print()
    console.print(Rule("[bold bright_green]✅ Demo complete — all 13 workflows executed.[/bold bright_green]"))


if __name__ == "__main__":
    main()
