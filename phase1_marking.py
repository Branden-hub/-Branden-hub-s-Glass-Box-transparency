"""
glass_box/phase1_marking.py
----------------------------
Phase 1 — Signal Ingestion & Marking
Every concept the system touches is stamped with a neon-orange cookie reference.

Install before importing:
    pip install sentence-transformers>=3.0.0 spacy>=3.7.0 xxhash>=3.4.0 numpy>=1.26.0
    python -m spacy download en_core_web_sm
"""

# pip install sentence-transformers>=3.0.0
from sentence_transformers import SentenceTransformer

# pip install spacy>=3.7.0  &&  python -m spacy download en_core_web_sm
import spacy

# pip install xxhash>=3.4.0
import xxhash

# pip install numpy>=1.26.0
import numpy as np

import logging
import time
from datetime import datetime
from typing import Optional

from .models import (
    SemanticCookie, ConceptNode, InferenceStep, DecisionPoint,
    AssociationType, QueryType
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Lazy-loaded NLP resources
# ─────────────────────────────────────────────

_nlp_model: Optional[spacy.Language] = None
_embedder:  Optional[SentenceTransformer] = None


def _get_nlp() -> spacy.Language:
    global _nlp_model
    if _nlp_model is None:
        _nlp_model = spacy.load("en_core_web_sm")
    return _nlp_model


def _get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


# ─────────────────────────────────────────────
# Query Signature
# ─────────────────────────────────────────────

def compute_signature(query: str) -> str:
    """Deterministic xxhash fingerprint of the normalized query."""
    normalized = query.strip().lower()
    return xxhash.xxh64(normalized).hexdigest()


# ─────────────────────────────────────────────
# Query Type Classifier
# ─────────────────────────────────────────────

_QUERY_KEYWORDS: dict[QueryType, list[str]] = {
    QueryType.METAPHORICAL : ["like", "as if", "metaphor", "symbol", "represent"],
    QueryType.RIDDLE        : ["what am i", "what is it", "guess", "riddle"],
    QueryType.BIOLOGICAL    : ["species", "organism", "taxonomy", "genus", "biology"],
    QueryType.SYMBOLIC      : ["meaning", "symbolize", "myth", "legend", "folklore"],
    QueryType.ANALYTICAL    : ["analyze", "compare", "evaluate", "assess", "measure"],
    QueryType.CREATIVE      : ["create", "write", "generate", "imagine", "invent"],
}


def classify_query(query: str) -> QueryType:
    lower = query.lower()
    scores: dict[QueryType, int] = {}
    for qt, keywords in _QUERY_KEYWORDS.items():
        scores[qt] = sum(1 for kw in keywords if kw in lower)
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else QueryType.LITERAL


# ─────────────────────────────────────────────
# Association Mapper
# ─────────────────────────────────────────────

def _score_token(token: spacy.tokens.Token) -> float:
    """Heuristic confidence score based on POS tag and dependency role."""
    pos_scores = {"NOUN": 0.9, "PROPN": 0.95, "VERB": 0.7, "ADJ": 0.6, "ADV": 0.5}
    dep_bonus   = 0.1 if token.dep_ in {"nsubj", "dobj", "pobj", "ROOT"} else 0.0
    return min(1.0, pos_scores.get(token.pos_, 0.3) + dep_bonus)


def _determine_assoc_type(token: spacy.tokens.Token, query_type: QueryType) -> AssociationType:
    if query_type == QueryType.METAPHORICAL:
        return AssociationType.METAPHORICAL
    if token.ent_type_ in {"GPE", "ORG", "PERSON", "EVENT"}:
        return AssociationType.HISTORICAL
    if token.dep_ in {"nsubj", "dobj", "ROOT"}:
        return AssociationType.DIRECT
    if token.dep_ in {"prep", "pobj", "amod"}:
        return AssociationType.TANGENTIAL
    return AssociationType.CONTEXTUAL


def extract_concept_nodes(query: str, cookie: SemanticCookie) -> list[ConceptNode]:
    """
    Parse the query with spaCy and create one ConceptNode per meaningful token.
    Each node is immediately painted with the cookie's ID.
    """
    nlp  = _get_nlp()
    doc  = nlp(query)
    qt   = cookie.query_type
    nodes: list[ConceptNode] = []

    for token in doc:
        if token.is_stop or token.is_punct or len(token.text.strip()) < 2:
            continue

        assoc  = _determine_assoc_type(token, qt)
        conf   = _score_token(token)
        depth  = token.i  # use token index as rough abstraction level

        node = ConceptNode(
            label              = token.lemma_.lower(),
            association_type   = assoc,
            confidence_score   = conf,
            abstraction_level  = depth,
            activation_strength = conf,
            metadata           = {
                "pos": token.pos_,
                "dep": token.dep_,
                "ent_type": token.ent_type_,
                "raw_text": token.text,
            },
        )
        cookie.touch_concept(node)
        nodes.append(node)
        logger.debug(f"[Phase1] Painted concept '{node.label}' with cookie {cookie.id[:8]}")

    # Named entities get their own nodes too
    for ent in doc.ents:
        node = ConceptNode(
            label              = ent.text.lower(),
            association_type   = AssociationType.HISTORICAL,
            confidence_score   = 0.85,
            abstraction_level  = 0,
            activation_strength = 0.85,
            metadata           = {"ent_label": ent.label_},
        )
        cookie.touch_concept(node)
        nodes.append(node)

    return nodes


# ─────────────────────────────────────────────
# Embedding Generator
# ─────────────────────────────────────────────

def embed_query(query: str) -> list[float]:
    """Encode the query into a dense vector for similarity retrieval."""
    embedder = _get_embedder()
    vec = embedder.encode(query, normalize_embeddings=True)
    return vec.tolist()


# ─────────────────────────────────────────────
# Inference Step Factory
# ─────────────────────────────────────────────

def build_ingestion_inference(
    query: str,
    nodes: list[ConceptNode],
    query_type: QueryType,
) -> InferenceStep:
    return InferenceStep(
        rule_applied  = "signal_ingestion_and_semantic_decomposition",
        input_state   = {"raw_query": query},
        output_state  = {
            "concept_count": len(nodes),
            "query_type":    query_type.value,
            "top_concepts":  [n.label for n in nodes[:5]],
        },
        confidence    = float(np.mean([n.confidence_score for n in nodes])) if nodes else 0.0,
        alternatives  = [],
        resolution    = "spacy_token_extraction",
        cost_tokens   = len(query.split()),
    )


# ─────────────────────────────────────────────
# Public Entry Point — Phase 1
# ─────────────────────────────────────────────

def run_phase1(query: str) -> SemanticCookie:
    """
    Execute Phase 1: Signal Ingestion & Marking.

    Returns a fully initialised SemanticCookie with:
    - query signature
    - query type classification
    - all extracted concept nodes (each painted neon-orange)
    - context embedding
    - initial inference step logged
    """
    t_start = time.perf_counter()

    cookie = SemanticCookie(
        origin_query    = query,
        query_signature = compute_signature(query),
        query_type      = classify_query(query),
    )

    logger.info(f"[Phase1] Processing query '{query[:60]}...' → cookie {cookie.id[:8]}")
    logger.info(f"[Phase1] Classified as: {cookie.query_type.value}")

    # Extract and paint all concept nodes
    nodes = extract_concept_nodes(query, cookie)

    # Generate context embedding
    cookie.context_embedding = embed_query(query)

    # Record the ingestion as a formal inference step
    step = build_ingestion_inference(query, nodes, cookie.query_type)
    cookie.add_inference(step)

    # Record resource usage
    elapsed = time.perf_counter() - t_start
    cookie.resource_usage.update({
        "phase1_time_ms":   round(elapsed * 1000, 2),
        "concept_count":    len(nodes),
        "embedding_dim":    len(cookie.context_embedding),
        "query_token_count": len(query.split()),
    })

    logger.info(
        f"[Phase1] Complete — {len(nodes)} concepts painted, "
        f"{elapsed*1000:.1f}ms"
    )
    return cookie
