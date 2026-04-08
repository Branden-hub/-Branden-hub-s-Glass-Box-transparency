"""
glass_box/workflows.py
------------------------
All named workflows and atomic actions for
Branden-hub's Glass Box Transparency System.

Every workflow is a self-contained, documented function that
can be called independently or composed into larger pipelines.

Install before importing:
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
"""

import logging
from datetime import datetime
from typing import Optional, Callable

# pip install rich>=13.7.0
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

# pip install matplotlib>=3.8.0
import matplotlib
matplotlib.use("Agg")   # non-interactive backend, safe for servers
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# pip install networkx>=3.2.0
import networkx as nx

# pip install numpy>=1.26.0
import numpy as np

from .models import (
    SemanticCookie, PatternRecord, HeuristicRule,
    CookieStatus, QueryType
)
from .storage import GlassBoxStorage
from .pipeline import GlassBoxPipeline
from .phase1_marking           import run_phase1, compute_signature
from .phase2_reconstruction    import run_phase2, build_concept_graph
from .phase3_pattern_mining    import run_phase3, score_novelty, score_reusability
from .phase4_self_modification import run_phase4, prune_weak_rules
from .phase5_recursive_enhancement import run_phase5, MetaCognitiveObserver

console = Console()
logger  = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════
# WORKFLOW 1 — Single Query Trace
# Full five-phase trace on one query, print human-readable report.
# ════════════════════════════════════════════════════════════════

def workflow_single_query_trace(
    query:         str,
    quality_score: float = 0.7,
    db_url:        str   = "sqlite:///glass_box.db",
) -> dict:
    """
    ACTION: Process one query through all five phases and print the
    full glass-box trace to the console.

    Returns: pipeline result dict
    """
    pipeline = GlassBoxPipeline(db_url=db_url, verbose=False)
    result   = pipeline.process(query, quality_score=quality_score)

    console.print(Panel(
        f"[bold cyan]Query:[/bold cyan] {query}\n"
        f"[bold green]Type:[/bold green]  {result['query_type']}\n"
        f"[bold yellow]Cookie:[/bold yellow] {result['cookie_id'][:16]}…",
        title="🟠 Glass Box — Query Trace",
        border_style="bright_magenta",
    ))

    # Phase 1 table
    t1 = Table("Metric", "Value", title="Phase 1 — Marking", box=box.SIMPLE)
    t1.add_row("Concepts painted",  str(result["phase1"]["concepts_painted"]))
    t1.add_row("Embedding dim",     str(result["phase1"]["embedding_dim"]))
    console.print(t1)

    # Phase 2 table
    rec = result["phase2"].get("reconstruction", {})
    t2  = Table("Metric", "Value", title="Phase 2 — Reconstruction", box=box.SIMPLE)
    for k, v in rec.items():
        t2.add_row(k, str(v))
    console.print(t2)

    # Phases 3-5 summary
    console.print(Panel(
        f"Patterns mined:       {result['phase3']['patterns_found']}\n"
        f"Rules created:        {result['phase4']['new_rules']}\n"
        f"Rules pruned:         {result['phase4']['pruned_rules']}\n"
        f"Heuristics injected:  {result['phase5']['enhancements_injected']}\n"
        f"Avg confidence:       {result['avg_confidence']}\n"
        f"Novelty score:        {result['novelty_score']}\n"
        f"Total latency:        {result['total_ms']} ms",
        title="Phases 3-5 Summary",
        border_style="green",
    ))

    for rec_text in result.get("recommendations", []):
        console.print(f"  [yellow]⚡ {rec_text}[/yellow]")

    return result


# ════════════════════════════════════════════════════════════════
# WORKFLOW 2 — Batch Processing
# Process a list of queries and return aggregated analytics.
# ════════════════════════════════════════════════════════════════

def workflow_batch_process(
    queries:       list[str],
    quality_score: float = 0.7,
    db_url:        str   = "sqlite:///glass_box.db",
    progress_cb:   Optional[Callable[[int, int, str], None]] = None,
) -> dict:
    """
    ACTION: Process multiple queries, return aggregated analytics.

    Parameters
    ----------
    queries      : List of natural-language queries.
    quality_score: Default quality score (override per-query if needed).
    progress_cb  : Optional callback(current, total, query_snippet).

    Returns: {results, summary_stats, cookie_ids}
    """
    pipeline = GlassBoxPipeline(db_url=db_url, verbose=False)
    results  = []

    for i, query in enumerate(queries):
        if progress_cb:
            progress_cb(i + 1, len(queries), query[:40])
        logger.info(f"[Workflow:Batch] {i+1}/{len(queries)} — '{query[:60]}'")
        result = pipeline.process(query, quality_score=quality_score)
        results.append(result)

    cookie_ids = [r["cookie_id"] for r in results]
    latencies  = [r["total_ms"] for r in results]
    confs      = [r["avg_confidence"] for r in results]

    summary = {
        "total_queries":       len(queries),
        "cookie_ids":          cookie_ids,
        "avg_latency_ms":      round(float(np.mean(latencies)), 2),
        "avg_confidence":      round(float(np.mean(confs)), 4),
        "total_concepts_painted": sum(r["phase1"]["concepts_painted"] for r in results),
        "total_patterns_mined":   sum(r["phase3"]["patterns_found"] for r in results),
        "total_rules_created":    sum(r["phase4"]["new_rules"] for r in results),
    }
    return {"results": results, "summary": summary, "cookie_ids": cookie_ids}


# ════════════════════════════════════════════════════════════════
# WORKFLOW 3 — Cookie Replay
# Load a past cookie and print its full explanation.
# ════════════════════════════════════════════════════════════════

def workflow_cookie_replay(
    cookie_id: str,
    db_url:    str = "sqlite:///glass_box.db",
) -> str:
    """
    ACTION: Replay and explain a previously processed cookie.
    Prints the full glass-box explanation to the console.

    Returns: explanation string
    """
    pipeline = GlassBoxPipeline(db_url=db_url, verbose=False)
    explanation = pipeline.explain(cookie_id)
    console.print(explanation)
    return explanation


# ════════════════════════════════════════════════════════════════
# WORKFLOW 4 — Pattern Audit
# List all mined patterns with their effectiveness scores.
# ════════════════════════════════════════════════════════════════

def workflow_pattern_audit(
    db_url: str = "sqlite:///glass_box.db",
    limit:  int = 20,
) -> list[PatternRecord]:
    """
    ACTION: Display all mined patterns sorted by effectiveness score.

    Returns: list of PatternRecord
    """
    storage  = GlassBoxStorage(db_url=db_url)
    patterns = storage.list_patterns(limit=limit)

    table = Table(
        "Pattern ID", "Description", "Frequency",
        "Effectiveness", "Query Types",
        title="🧠 Mined Patterns",
        box=box.ROUNDED,
    )
    for p in patterns:
        table.add_row(
            p.pattern_id[:12],
            p.description[:50],
            str(p.frequency),
            f"{p.effectiveness_score:.3f}",
            ", ".join(qt.value for qt in p.query_types[:3]),
        )
    console.print(table)
    return patterns


# ════════════════════════════════════════════════════════════════
# WORKFLOW 5 — Heuristic Audit
# List all heuristic rules and their precision / weight.
# ════════════════════════════════════════════════════════════════

def workflow_heuristic_audit(
    db_url:     str   = "sqlite:///glass_box.db",
    min_weight: float = 0.1,
) -> list[HeuristicRule]:
    """
    ACTION: Display all heuristic rules with precision and weight.

    Returns: list of HeuristicRule
    """
    storage  = GlassBoxStorage(db_url=db_url)
    rules    = storage.list_heuristics(min_weight=min_weight)

    table = Table(
        "Rule ID", "Condition (truncated)", "Action (truncated)",
        "Weight", "Precision", "Uses",
        title="⚙️  Heuristic Rules",
        box=box.ROUNDED,
    )
    for r in rules:
        table.add_row(
            r.rule_id[:12],
            r.condition[:40],
            r.action[:40],
            f"{r.weight:.3f}",
            f"{r.precision:.3f}",
            str(r.usage_count),
        )
    console.print(table)
    return rules


# ════════════════════════════════════════════════════════════════
# WORKFLOW 6 — Force Prune
# Manually trigger pruning of weak heuristics.
# ════════════════════════════════════════════════════════════════

def workflow_force_prune(
    db_url:        str   = "sqlite:///glass_box.db",
    min_weight:    float = 0.15,
    min_precision: float = 0.3,
    min_uses:      int   = 3,
) -> list[str]:
    """
    ACTION: Force-prune all weak or failing heuristic rules.

    Returns: list of pruned rule IDs
    """
    storage    = GlassBoxStorage(db_url=db_url)
    pruned_ids = prune_weak_rules(
        storage,
        min_weight    = min_weight,
        min_precision = min_precision,
        min_uses      = min_uses,
    )
    console.print(f"[red]✂️  Pruned {len(pruned_ids)} rules.[/red]")
    return pruned_ids


# ════════════════════════════════════════════════════════════════
# WORKFLOW 7 — Visualise Concept Graph
# Render the concept activation graph for a cookie as a PNG.
# ════════════════════════════════════════════════════════════════

def workflow_visualise_concept_graph(
    cookie_id:   str,
    output_path: str  = "concept_graph.png",
    db_url:      str  = "sqlite:///glass_box.db",
) -> str:
    """
    ACTION: Render the neon-orange concept graph for a cookie to a PNG file.

    Returns: path to the saved PNG
    """
    storage = GlassBoxStorage(db_url=db_url)
    cookie  = storage.load_cookie(cookie_id)
    if not cookie:
        raise ValueError(f"Cookie {cookie_id} not found in storage")

    G = build_concept_graph(cookie)

    painted   = [n for n, d in G.nodes(data=True) if d.get("painted")]
    unpainted = [n for n, d in G.nodes(data=True) if not d.get("painted")]

    pos = nx.spring_layout(G, seed=42, k=2.0)

    fig, ax = plt.subplots(figsize=(14, 9), facecolor="#0d0d0d")
    ax.set_facecolor("#0d0d0d")

    # Draw edges
    if G.number_of_edges() > 0:
        weights = [G[u][v].get("weight", 0.5) for u, v in G.edges()]
        nx.draw_networkx_edges(
            G, pos,
            width=[w * 2.5 for w in weights],
            edge_color="#555555",
            arrows=True,
            arrowstyle="-|>",
            arrowsize=15,
            ax=ax,
        )

    # Draw painted (neon orange) nodes
    if painted:
        nx.draw_networkx_nodes(
            G, pos, nodelist=painted,
            node_color="#FF6B00",
            node_size=600,
            ax=ax,
        )

    # Draw unpainted nodes
    if unpainted:
        nx.draw_networkx_nodes(
            G, pos, nodelist=unpainted,
            node_color="#334455",
            node_size=400,
            ax=ax,
        )

    # Labels
    labels = {n: d.get("label", n)[:12] for n, d in G.nodes(data=True)}
    nx.draw_networkx_labels(
        G, pos, labels,
        font_color="#EEEEEE",
        font_size=7,
        ax=ax,
    )

    legend_handles = [
        mpatches.Patch(color="#FF6B00", label="🟠 Painted (neon orange)"),
        mpatches.Patch(color="#334455", label="Unpainted"),
    ]
    ax.legend(handles=legend_handles, loc="upper left", facecolor="#1a1a1a",
              labelcolor="white", fontsize=9)
    ax.set_title(
        f"Concept Graph — {cookie.origin_query[:60]}\n"
        f"Cookie: {cookie.id[:16]}",
        color="white", fontsize=11,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close(fig)

    console.print(f"[green]🖼  Concept graph saved → {output_path}[/green]")
    return output_path


# ════════════════════════════════════════════════════════════════
# WORKFLOW 8 — Confidence Timeline Plot
# Plot the confidence trajectory of a cookie as a PNG.
# ════════════════════════════════════════════════════════════════

def workflow_confidence_timeline(
    cookie_id:   str,
    output_path: str = "confidence_timeline.png",
    db_url:      str = "sqlite:///glass_box.db",
) -> str:
    """
    ACTION: Plot the confidence trajectory of a processed cookie.

    Returns: path to the saved PNG
    """
    storage = GlassBoxStorage(db_url=db_url)
    cookie  = storage.load_cookie(cookie_id)
    if not cookie:
        raise ValueError(f"Cookie {cookie_id} not found")

    traj = cookie.confidence_trajectory
    if not traj:
        raise ValueError("No confidence trajectory data in this cookie")

    fig, ax = plt.subplots(figsize=(10, 4), facecolor="#0d0d0d")
    ax.set_facecolor("#111111")

    x = range(len(traj))
    ax.plot(x, traj, color="#FF6B00", linewidth=2.5, marker="o",
            markersize=5, markerfacecolor="#FFB366")
    ax.axhline(y=0.5, color="#666666", linestyle="--", linewidth=1)
    ax.fill_between(x, traj, 0.5, where=[t >= 0.5 for t in traj],
                    alpha=0.25, color="#FF6B00")
    ax.fill_between(x, traj, 0.5, where=[t < 0.5 for t in traj],
                    alpha=0.25, color="#4444FF")

    ax.set_xlabel("Inference Step", color="white")
    ax.set_ylabel("Confidence", color="white")
    ax.set_title(
        f"Confidence Timeline — {cookie.origin_query[:50]}\n"
        f"Cookie: {cookie.id[:16]}",
        color="white",
    )
    ax.tick_params(colors="white")
    ax.spines["bottom"].set_color("#444444")
    ax.spines["left"].set_color("#444444")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="#0d0d0d")
    plt.close(fig)

    console.print(f"[green]📈 Confidence timeline saved → {output_path}[/green]")
    return output_path


# ════════════════════════════════════════════════════════════════
# WORKFLOW 9 — Performance Dashboard
# Print the meta-cognitive observer's performance report.
# ════════════════════════════════════════════════════════════════

def workflow_performance_dashboard(
    db_url: str = "sqlite:///glass_box.db",
) -> dict:
    """
    ACTION: Print a live performance dashboard from the meta-cognitive observer.

    Returns: performance signature dict
    """
    pipeline = GlassBoxPipeline(db_url=db_url, verbose=False)
    sig      = pipeline.performance_report()

    if not sig:
        console.print("[yellow]No performance data yet — run some queries first.[/yellow]")
        return {}

    table = Table("Metric", "Value", title="📊 Performance Dashboard", box=box.ROUNDED)
    for k, v in sig.items():
        if k == "strategy_effectiveness":
            for qt, score in v.items():
                table.add_row(f"  ↳ {qt}", f"{score:.4f}")
        else:
            table.add_row(str(k), str(v))
    console.print(table)
    return sig


# ════════════════════════════════════════════════════════════════
# WORKFLOW 10 — Cross-Cookie Similarity Search
# Find cookies semantically similar to a given query.
# ════════════════════════════════════════════════════════════════

def workflow_similarity_search(
    query:    str,
    top_k:    int  = 5,
    db_url:   str  = "sqlite:///glass_box.db",
) -> list[dict]:
    """
    ACTION: Find the top-K most semantically similar past cookies
    for a given query using cosine similarity on embeddings.

    Returns: list of {cookie_id, similarity, origin_query, query_type}
    """
    # pip install sentence-transformers>=3.0.0  (already required)
    from .phase1_marking import embed_query
    from sklearn.metrics.pairwise import cosine_similarity as cos_sim
    import numpy as np

    storage     = GlassBoxStorage(db_url=db_url)
    all_cookies = storage.list_cookies(limit=500)

    query_vec   = np.array(embed_query(query), dtype=np.float32).reshape(1, -1)
    results     = []

    for c in all_cookies:
        if not c.context_embedding:
            continue
        c_vec = np.array(c.context_embedding, dtype=np.float32).reshape(1, -1)
        sim   = float(cos_sim(query_vec, c_vec)[0][0])
        results.append({
            "cookie_id":    c.id,
            "similarity":   round(sim, 4),
            "origin_query": c.origin_query,
            "query_type":   c.query_type.value,
        })

    results.sort(key=lambda x: x["similarity"], reverse=True)
    top = results[:top_k]

    table = Table(
        "Similarity", "Query Type", "Origin Query", "Cookie ID",
        title=f"🔍 Similar Cookies for: '{query[:40]}'",
        box=box.SIMPLE,
    )
    for r in top:
        table.add_row(
            f"{r['similarity']:.4f}",
            r["query_type"],
            r["origin_query"][:50],
            r["cookie_id"][:16],
        )
    console.print(table)
    return top


# ════════════════════════════════════════════════════════════════
# WORKFLOW 11 — Retroactive Scoring
# Apply quality scores to past cookies to improve learning.
# ════════════════════════════════════════════════════════════════

def workflow_retroactive_score(
    cookie_id:     str,
    quality_score: float,
    user_feedback: Optional[str] = None,
    db_url:        str           = "sqlite:///glass_box.db",
) -> bool:
    """
    ACTION: Retroactively apply a quality score to a previously
    processed cookie, triggering Phase 4 weight updates.

    Returns: True if successful
    """
    pipeline = GlassBoxPipeline(db_url=db_url, verbose=False)
    success  = pipeline.finalize_cookie(cookie_id, quality_score, user_feedback)
    if success:
        console.print(f"[green]✅ Cookie {cookie_id[:16]} scored at {quality_score:.2f}[/green]")
    else:
        console.print(f"[red]❌ Cookie {cookie_id[:16]} not found[/red]")
    return success


# ════════════════════════════════════════════════════════════════
# WORKFLOW 12 — Export Cookie to JSON
# Serialize a full cookie to a JSON file for external use.
# ════════════════════════════════════════════════════════════════

def workflow_export_cookie(
    cookie_id:   str,
    output_path: Optional[str] = None,
    db_url:      str           = "sqlite:///glass_box.db",
) -> str:
    """
    ACTION: Export a SemanticCookie to a portable JSON file.

    Returns: path to exported file
    """
    import json

    storage = GlassBoxStorage(db_url=db_url)
    cookie  = storage.load_cookie(cookie_id)
    if not cookie:
        raise ValueError(f"Cookie {cookie_id} not found")

    output_path = output_path or f"cookie_{cookie_id[:8]}.json"
    data = cookie.model_dump(mode="json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

    console.print(f"[cyan]💾 Cookie exported → {output_path}[/cyan]")
    return output_path


# ════════════════════════════════════════════════════════════════
# WORKFLOW 13 — Storage Stats
# Print database-level statistics.
# ════════════════════════════════════════════════════════════════

def workflow_storage_stats(db_url: str = "sqlite:///glass_box.db") -> dict:
    """
    ACTION: Print statistics about the current Glass Box storage.

    Returns: stats dict
    """
    storage  = GlassBoxStorage(db_url=db_url)
    n_cookies  = storage.cookie_count()
    patterns   = storage.list_patterns(limit=1000)
    heuristics = storage.list_heuristics(min_weight=0.0)

    stats = {
        "total_cookies":    n_cookies,
        "total_patterns":   len(patterns),
        "total_heuristics": len(heuristics),
        "active_heuristics": sum(1 for r in heuristics if r.weight > 0),
        "pruned_heuristics": sum(1 for r in heuristics if r.weight == 0.0),
    }

    table = Table("Metric", "Count", title="🗄  Storage Stats", box=box.SIMPLE)
    for k, v in stats.items():
        table.add_row(k.replace("_", " ").title(), str(v))
    console.print(table)
    return stats
