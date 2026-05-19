# 🟠 Branden-hub's Glass Box Transparency System

A **plug-and-play transparent reasoning engine** that makes AI decision-making fully auditable. Every concept the system touches is stamped with a *Semantic Cookie* — a neon-orange tracking artifact that records the full reasoning trail from raw query to final answer.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Five-Phase Pipeline](#five-phase-pipeline)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Workflows](#workflows)
- [Data Models](#data-models)
- [Storage](#storage)
- [Testing](#testing)
- [Project Structure](#project-structure)

---

## Overview

The Glass Box system answers a fundamental question: *"How did the AI get there?"*

Instead of a black-box response, every query produces a **SemanticCookie** — a rich audit trail containing:

- Every concept activated (each "painted" neon-orange)
- The full inference chain with confidence scores
- Every decision point and the alternatives not taken
- Mined reasoning patterns from past queries
- Self-modifying heuristic rules that improve over time
- Meta-cognitive performance signatures

---

## Architecture

```
Query Input
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                   GlassBoxPipeline                      │
│                                                         │
│  Phase 1: Signal Ingestion & Marking                    │
│    └─ spaCy NLP → ConceptNodes → painted with cookie    │
│    └─ SentenceTransformer embedding                     │
│                                                         │
│  Phase 2: Path Reconstruction                           │
│    └─ NetworkX concept graph                            │
│    └─ Decision point detection                          │
│    └─ Path efficiency metrics                           │
│                                                         │
│  Phase 3: Pattern Mining                                │
│    └─ K-Means clustering on embeddings                  │
│    └─ Strategy extraction per cluster                   │
│    └─ Novelty & reusability scoring                     │
│                                                         │
│  Phase 4: Self-Modification                             │
│    └─ Heuristic rule synthesis from patterns            │
│    └─ Bayesian weight adjustment                        │
│    └─ Weak rule pruning                                 │
│                                                         │
│  Phase 5: Recursive Enhancement                         │
│    └─ Heuristic injection into inference chain          │
│    └─ Counterfactual tracking                           │
│    └─ Uncertainty quantification                        │
│    └─ MetaCognitiveObserver performance signatures      │
└─────────────────────────────────────────────────────────┘
    │
    ▼
SemanticCookie (persisted to SQLite/PostgreSQL)
```

---

## Five-Phase Pipeline

### Phase 1 — Signal Ingestion & Marking (`phase1_marking.py`)

- Classifies the query type (`literal`, `metaphorical`, `riddle`, `biological`, `symbolic`, `analytical`, `creative`)
- Extracts concept nodes via spaCy POS/dependency parsing
- Generates a dense context embedding via `all-MiniLM-L6-v2`
- **Paints** every concept node with the cookie's ID (the "neon-orange" stamp)
- Computes a deterministic xxhash query signature for deduplication

### Phase 2 — Path Reconstruction (`phase2_reconstruction.py`)

- Builds a directed `networkx` concept graph from activation order
- Detects decision points by analysing confidence trajectory drops
- Computes path efficiency metrics (density, longest path, confidence trend)
- Generates a full human-readable + machine-readable reconstruction report

### Phase 3 — Pattern Mining (`phase3_pattern_mining.py`)

- Loads all stored cookies and clusters them by embedding similarity (K-Means)
- Extracts the most common inference rule sequences per cluster
- Identifies failure predictors from low-quality outcomes
- Scores novelty (cosine distance from all past cookies) and reusability
- Saves `PatternRecord` objects to storage

### Phase 4 — Self-Modification (`phase4_self_modification.py`)

- Converts `PatternRecord` objects into `HeuristicRule` objects
- Applies Bayesian-inspired weight updates based on quality feedback
- Prunes rules that are too weak or have poor precision
- Builds an indexed solution map keyed by query type for fast retrieval

### Phase 5 — Recursive Enhancement (`phase5_recursive_enhancement.py`)

- Injects the best matching heuristic rules into the current cookie's inference chain
- Tracks counterfactual paths (roads not taken at each decision point)
- Quantifies uncertainty regions in the confidence trajectory
- Records the run in `MetaCognitiveObserver` for higher-order performance analysis
- Generates optimisation recommendations based on run history

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/Branden-hub/-Branden-hub-s-Glass-Box-transparency.git
cd -Branden-hub-s-Glass-Box-transparency

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Download the spaCy English model
python -m spacy download en_core_web_sm

# 4. (Optional) Install the package in editable mode
pip install -e .
```

### Requirements

| Package | Version | Purpose |
|---|---|---|
| `pydantic` | ≥2.6.0 | Data models & validation |
| `numpy` | ≥1.26.0 | Numerical operations |
| `pandas` | ≥2.2.0 | Data manipulation |
| `scikit-learn` | ≥1.4.0 | K-Means clustering, cosine similarity |
| `sentence-transformers` | ≥3.0.0 | Context embeddings |
| `spacy` | ≥3.7.0 | NLP / concept extraction |
| `sqlalchemy` | ≥2.0.0 | ORM / persistence |
| `networkx` | ≥3.2.0 | Concept graph construction |
| `xxhash` | ≥3.4.0 | Query fingerprinting |
| `rich` | ≥13.7.0 | Console output |
| `matplotlib` | ≥3.8.0 | Visualisations |
| `structlog` | ≥24.1.0 | Structured logging |

---

## Quick Start

```python
from glass_box import GlassBoxPipeline

# Initialise (creates SQLite DB at ./glass_box.db by default)
pipeline = GlassBoxPipeline()

# Process a query through all five phases
result = pipeline.process("What fish is gold?")

print(result["cookie_id"])       # UUID of the SemanticCookie
print(result["query_type"])      # e.g. "literal"
print(result["avg_confidence"])  # e.g. 0.7812
print(result["total_ms"])        # end-to-end latency

# Human-readable explanation of the full reasoning trail
print(pipeline.explain(result["cookie_id"]))
```

### Sample Output

```
═══ Glass Box Explanation ══════════════════════════
Cookie ID   : 3f2a1b4c-...
Query       : What fish is gold?
Query Type  : literal
Signature   : a3f9e2b1c4d5...

── Concepts Activated (top 10) ─────────────────────
  [direct      ] fish                      conf=0.90 🟠 painted=True
  [direct      ] gold                      conf=0.90 🟠 painted=True

── Inference Chain ─────────────────────────────────
  Step 00: signal_ingestion_and_semantic_decomposition  conf=0.90

── Decision Points ─────────────────────────────────
  ▸ Query type classification → literal
    Chosen: literal  (confidence=0.80)

── Outcome ─────────────────────────────────────────
  Quality Score  : 0.7
  Avg Confidence : 0.9000
  Novelty        : 0.5000
  Reusability    : 0.5800
═══════════════════════════════════════════════════
```

---

## Workflows

13 ready-to-use workflow functions are available in `glass_box.workflows`:

| # | Function | Description |
|---|---|---|
| 1 | `workflow_single_query_trace` | Full 5-phase trace on one query, printed to console |
| 2 | `workflow_batch_process` | Process a list of queries, return aggregated analytics |
| 3 | `workflow_cookie_replay` | Load and explain a past cookie |
| 4 | `workflow_pattern_audit` | List all mined patterns sorted by effectiveness |
| 5 | `workflow_heuristic_audit` | List all heuristic rules with precision/weight |
| 6 | `workflow_force_prune` | Manually prune weak/failing heuristic rules |
| 7 | `workflow_visualise_concept_graph` | Render concept graph to PNG |
| 8 | `workflow_confidence_timeline` | Plot confidence trajectory to PNG |
| 9 | `workflow_performance_dashboard` | Print meta-cognitive performance report |
| 10 | `workflow_similarity_search` | Find semantically similar past cookies |
| 11 | `workflow_retroactive_score` | Apply quality score to a past cookie |
| 12 | `workflow_export_cookie` | Export a cookie to a portable JSON file |
| 13 | `workflow_storage_stats` | Print database-level statistics |

```python
from glass_box.workflows import workflow_batch_process

result = workflow_batch_process(
    queries=[
        "How does a neural network learn?",
        "Why is the sky blue?",
        "What is the theory of relativity?",
    ],
    quality_score=0.8,
)
print(result["summary"])
```

---

## Data Models

### `SemanticCookie`
The central tracking artifact. Holds the full reasoning trail for one query.

| Field | Type | Description |
|---|---|---|
| `id` | `str` (UUID) | Unique cookie identifier |
| `origin_query` | `str` | The original query text |
| `query_signature` | `str` | xxhash fingerprint for deduplication |
| `query_type` | `QueryType` | Classified query category |
| `touched_concepts` | `list[ConceptNode]` | All activated concepts (painted) |
| `inference_chain` | `list[InferenceStep]` | Ordered reasoning steps |
| `decision_points` | `list[DecisionPoint]` | Branching moments with alternatives |
| `confidence_trajectory` | `list[float]` | Confidence at each inference step |
| `novelty_score` | `float` | How different from past cookies [0–1] |
| `reusability_index` | `float` | How reusable this reasoning is [0–1] |
| `context_embedding` | `list[float]` | Dense semantic vector |
| `outcome` | `dict` | Quality score and user feedback |

### `ConceptNode`
One activated concept, stamped with the cookie ID.

### `InferenceStep`
One atomic reasoning step with input/output states and confidence.

### `DecisionPoint`
A branching moment with scored alternatives and the chosen path.

### `PatternRecord`
A mined reasoning pattern extracted from a cluster of past cookies.

### `HeuristicRule`
A self-generated reasoning shortcut with Bayesian weight tracking.

---

## Storage

The system uses **SQLAlchemy** with SQLite by default. Switch to PostgreSQL or MySQL by passing a full connection URL:

```python
# SQLite (default)
pipeline = GlassBoxPipeline(db_url="sqlite:///glass_box.db")

# PostgreSQL
pipeline = GlassBoxPipeline(db_url="postgresql://user:pass@localhost/glassbox")

# MySQL
pipeline = GlassBoxPipeline(db_url="mysql+pymysql://user:pass@localhost/glassbox")
```

Four tables are created automatically:

| Table | Model | Description |
|---|---|---|
| `semantic_cookies` | `SemanticCookie` | All processed queries |
| `pattern_records` | `PatternRecord` | Mined reasoning patterns |
| `heuristic_rules` | `HeuristicRule` | Self-generated rules |
| `phase_records` | `PhaseRecord` | Per-phase execution metadata |

---

## Testing

```bash
# Install test dependencies
pip install pytest>=8.0.0 pytest-asyncio>=0.23.0

# Run the full test suite
pytest test_glass_box.py -v

# Run a specific test class
pytest test_glass_box.py::TestPipeline -v

# Run with coverage
pip install pytest-cov
pytest test_glass_box.py --cov=glass_box --cov-report=term-missing
```

The test suite covers:

- **Models** — ConceptNode painting, SemanticCookie lifecycle, HeuristicRule precision
- **Storage** — CRUD for all four tables, signature lookup, cookie count
- **Phase 1** — Signature determinism, query classification, concept extraction, embedding
- **Phase 2** — Graph construction, decision point detection, path efficiency metrics
- **Phase 3** — Novelty/reusability scoring, clustering fallback, pattern persistence
- **Phase 4** — Heuristic synthesis, weight adjustment, rule pruning
- **Phase 5** — Uncertainty quantification, counterfactual tracking, meta-cognitive observer
- **Pipeline** — End-to-end processing, explain, finalize, multi-query pattern building
- **Workflows** — All 13 workflow functions

---

## Project Structure

```
/
├── glass_box/                        # Main Python package
│   ├── __init__.py                   # Public API surface
│   ├── models.py                     # All Pydantic data models
│   ├── storage.py                    # SQLAlchemy persistence layer
│   ├── pipeline.py                   # GlassBoxPipeline orchestrator
│   ├── phase1_marking.py             # Signal ingestion & concept painting
│   ├── phase2_reconstruction.py      # Path reconstruction & graph building
│   ├── phase3_pattern_mining.py      # Clustering & pattern extraction
│   ├── phase4_self_modification.py   # Heuristic synthesis & weight updates
│   ├── phase5_recursive_enhancement.py  # Meta-cognition & enhancement
│   └── workflows.py                  # 13 ready-to-use workflow functions
│
├── test_glass_box.py                 # Full pytest test suite
├── example_usage.py                  # Demo of all 13 workflows
├── requirements.txt                  # Python dependencies
├── pyproject.toml                    # Package metadata & build config
└── README.md                         # This file
```

---

## License

See [LICENSE](LICENSE) for details.

---

*Built with 🟠 by Branden-hub*
