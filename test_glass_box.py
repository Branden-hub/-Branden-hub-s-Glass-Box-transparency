"""
tests/test_glass_box.py
------------------------
Full test suite for Branden-hub's Glass Box Transparency System.

Run with:
    pip install pytest>=8.0.0 pytest-asyncio>=0.23.0
    pytest tests/ -v
"""

# pip install pytest>=8.0.0
import pytest

import os
import sys
import tempfile
import uuid

# Ensure the package is importable from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from glass_box import GlassBoxPipeline, GlassBoxStorage
from glass_box.models import (
    SemanticCookie, ConceptNode, InferenceStep, DecisionPoint,
    PatternRecord, HeuristicRule, PhaseRecord,
    AssociationType, QueryType, CookieStatus, PhaseStatus
)
from glass_box.phase1_marking import (
    run_phase1, compute_signature, classify_query, embed_query
)
from glass_box.phase2_reconstruction import (
    run_phase2, build_concept_graph, compute_path_efficiency
)
from glass_box.phase3_pattern_mining import (
    run_phase3, score_novelty, score_reusability, cluster_cookies
)
from glass_box.phase4_self_modification import (
    run_phase4, synthesize_heuristics_from_pattern, prune_weak_rules
)
from glass_box.phase5_recursive_enhancement import (
    run_phase5, MetaCognitiveObserver, quantify_uncertainty, track_counterfactuals
)
from glass_box.workflows import (
    workflow_single_query_trace,
    workflow_batch_process,
    workflow_pattern_audit,
    workflow_heuristic_audit,
    workflow_storage_stats,
    workflow_export_cookie,
    workflow_similarity_search,
    workflow_retroactive_score,
    workflow_force_prune,
)


# ─────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────

@pytest.fixture
def tmp_db(tmp_path):
    return f"sqlite:///{tmp_path}/test_glass_box.db"


@pytest.fixture
def storage(tmp_db):
    return GlassBoxStorage(db_url=tmp_db)


@pytest.fixture
def pipeline(tmp_db):
    return GlassBoxPipeline(db_url=tmp_db, verbose=False)


@pytest.fixture
def sample_cookie():
    cookie = SemanticCookie(
        origin_query    = "What fish is gold?",
        query_signature = compute_signature("What fish is gold?"),
        query_type      = QueryType.LITERAL,
    )
    node = ConceptNode(
        label              = "goldfish",
        association_type   = AssociationType.DIRECT,
        confidence_score   = 0.9,
        abstraction_level  = 0,
        activation_strength = 0.9,
    )
    cookie.touch_concept(node)
    step = InferenceStep(
        rule_applied  = "literal_color_match",
        input_state   = {"query": "What fish is gold?"},
        output_state  = {"concept": "goldfish"},
        confidence    = 0.9,
    )
    cookie.add_inference(step)
    return cookie


# ─────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────

class TestModels:

    def test_concept_node_paint(self):
        node = ConceptNode(
            label="test", association_type=AssociationType.DIRECT,
            confidence_score=0.8, abstraction_level=0
        )
        assert not node.painted
        node.paint("cookie-abc")
        assert node.painted
        assert "cookie-abc" in node.cookie_ids

    def test_semantic_cookie_touch(self, sample_cookie):
        assert len(sample_cookie.touched_concepts) == 1
        assert sample_cookie.touched_concepts[0].painted
        assert sample_cookie.touched_concepts[0].label == "goldfish"

    def test_cookie_avg_confidence(self, sample_cookie):
        assert sample_cookie.avg_confidence == pytest.approx(0.9, abs=1e-4)

    def test_cookie_finalize(self, sample_cookie):
        sample_cookie.finalize(0.85, "Great answer")
        assert sample_cookie.outcome["quality_score"] == 0.85
        assert sample_cookie.outcome["user_feedback"] == "Great answer"

    def test_heuristic_precision(self):
        rule = HeuristicRule(
            condition="qt==literal", action="use_direct_match",
            source_pattern="pat-1", weight=0.7,
            usage_count=10, success_count=8
        )
        assert rule.precision == pytest.approx(0.8, abs=1e-4)

    def test_phase_record_lifecycle(self):
        pr = PhaseRecord(phase_name="test_phase", cookie_id="cid-1")
        assert pr.status == PhaseStatus.PENDING
        pr.start()
        assert pr.status == PhaseStatus.RUNNING
        pr.complete({"key": "value"})
        assert pr.status == PhaseStatus.COMPLETE
        assert pr.duration_ms is not None

    def test_decision_point(self):
        dp = DecisionPoint(
            description="Test decision",
            alternatives=["a", "b", "c"],
            chosen="a",
            reason="highest_confidence",
            confidence=0.75,
        )
        assert dp.chosen == "a"
        assert len(dp.alternatives) == 3


# ─────────────────────────────────────────────
# Storage
# ─────────────────────────────────────────────

class TestStorage:

    def test_save_and_load_cookie(self, storage, sample_cookie):
        storage.save_cookie(sample_cookie)
        loaded = storage.load_cookie(sample_cookie.id)
        assert loaded is not None
        assert loaded.origin_query == sample_cookie.origin_query
        assert len(loaded.touched_concepts) == 1

    def test_list_cookies(self, storage, sample_cookie):
        storage.save_cookie(sample_cookie)
        cookies = storage.list_cookies(limit=10)
        assert any(c.id == sample_cookie.id for c in cookies)

    def test_find_by_signature(self, storage, sample_cookie):
        storage.save_cookie(sample_cookie)
        results = storage.find_by_signature(sample_cookie.query_signature)
        assert len(results) >= 1
        assert results[0].id == sample_cookie.id

    def test_delete_cookie(self, storage, sample_cookie):
        storage.save_cookie(sample_cookie)
        assert storage.delete_cookie(sample_cookie.id)
        assert storage.load_cookie(sample_cookie.id) is None

    def test_save_and_load_pattern(self, storage):
        pat = PatternRecord(
            description="test pattern",
            frequency=3,
            avg_quality_score=0.75,
            effectiveness_score=0.7,
        )
        storage.save_pattern(pat)
        loaded = storage.load_pattern(pat.pattern_id)
        assert loaded is not None
        assert loaded.description == "test pattern"

    def test_save_and_load_heuristic(self, storage):
        rule = HeuristicRule(
            condition="qt==literal", action="direct_match",
            source_pattern="pat-1", weight=0.8
        )
        storage.save_heuristic(rule)
        rules = storage.list_heuristics(min_weight=0.5)
        assert any(r.rule_id == rule.rule_id for r in rules)

    def test_cookie_count(self, storage, sample_cookie):
        initial = storage.cookie_count()
        storage.save_cookie(sample_cookie)
        assert storage.cookie_count() == initial + 1


# ─────────────────────────────────────────────
# Phase 1 — Marking
# ─────────────────────────────────────────────

class TestPhase1:

    def test_signature_deterministic(self):
        s1 = compute_signature("Hello world")
        s2 = compute_signature("Hello world")
        assert s1 == s2

    def test_signature_different_inputs(self):
        s1 = compute_signature("foo bar")
        s2 = compute_signature("baz qux")
        assert s1 != s2

    def test_classify_query_literal(self):
        assert classify_query("What is a goldfish?") == QueryType.LITERAL

    def test_classify_query_analytical(self):
        qt = classify_query("Please analyze and compare these two species")
        assert qt == QueryType.ANALYTICAL

    def test_run_phase1_returns_cookie(self):
        cookie = run_phase1("What fish is gold?")
        assert isinstance(cookie, SemanticCookie)
        assert cookie.origin_query == "What fish is gold?"
        assert len(cookie.touched_concepts) > 0
        assert all(n.painted for n in cookie.touched_concepts)
        assert cookie.context_embedding is not None
        assert len(cookie.context_embedding) > 0

    def test_run_phase1_all_concepts_painted(self):
        cookie = run_phase1("The golden trout swims in rivers")
        for node in cookie.touched_concepts:
            assert node.painted
            assert cookie.id in node.cookie_ids

    def test_embed_query_produces_vector(self):
        vec = embed_query("Some query text")
        assert isinstance(vec, list)
        assert len(vec) > 0
        assert all(isinstance(v, float) for v in vec)


# ─────────────────────────────────────────────
# Phase 2 — Reconstruction
# ─────────────────────────────────────────────

class TestPhase2:

    def test_run_phase2_returns_report(self):
        cookie = run_phase1("How does the immune system fight viruses?")
        report = run_phase2(cookie)
        assert "reconstruction" in report
        assert "cookie_id" in report
        assert report["cookie_id"] == cookie.id

    def test_concept_graph_has_nodes(self):
        cookie = run_phase1("Machine learning is transforming medicine")
        G = build_concept_graph(cookie)
        assert G.number_of_nodes() == len(cookie.touched_concepts)

    def test_path_efficiency_metrics(self):
        cookie = run_phase1("Why is the sky blue?")
        run_phase2(cookie)
        G = build_concept_graph(cookie)
        metrics = compute_path_efficiency(G, cookie)
        assert "node_count" in metrics
        assert "density" in metrics

    def test_decision_points_added(self):
        cookie = run_phase1("What is the metaphor of a broken clock?")
        run_phase2(cookie)
        assert len(cookie.decision_points) >= 1


# ─────────────────────────────────────────────
# Phase 3 — Pattern Mining
# ─────────────────────────────────────────────

class TestPhase3:

    def test_score_novelty_single_cookie(self, sample_cookie):
        score = score_novelty(sample_cookie, [sample_cookie])
        assert 0.0 <= score <= 1.0

    def test_score_reusability(self, sample_cookie):
        sample_cookie.finalize(0.8)
        score = score_reusability(sample_cookie)
        assert 0.0 <= score <= 1.0

    def test_cluster_cookies_fallback(self):
        cookies = [
            run_phase1(q) for q in [
                "What is Python?",
                "Why is the ocean blue?",
            ]
        ]
        clusters = cluster_cookies(cookies)
        # With < MIN_COOKIES_FOR_CLUSTERING, should still return groups
        assert isinstance(clusters, dict)
        total = sum(len(v) for v in clusters.values())
        assert total == len(cookies)

    def test_run_phase3_with_storage(self, storage):
        # Populate storage
        for q in ["What is AI?", "How do birds fly?", "Why is water wet?"]:
            c = run_phase1(q)
            c.finalize(0.75)
            storage.save_cookie(c)

        patterns = run_phase3(storage)
        assert isinstance(patterns, list)
        # Each pattern should have been saved
        for p in patterns:
            assert storage.load_pattern(p.pattern_id) is not None


# ─────────────────────────────────────────────
# Phase 4 — Self-Modification
# ─────────────────────────────────────────────

class TestPhase4:

    def test_synthesize_heuristics(self):
        pattern = PatternRecord(
            description="test",
            strategy_steps=["step_a", "step_b", "step_c"],
            query_types=[QueryType.LITERAL],
            effectiveness_score=0.7,
        )
        rules = synthesize_heuristics_from_pattern(pattern)
        assert len(rules) >= 3
        for rule in rules:
            assert isinstance(rule, HeuristicRule)
            assert 0.0 <= rule.weight <= 1.0

    def test_run_phase4_creates_rules(self, storage):
        pattern = PatternRecord(
            description="test pattern",
            strategy_steps=["step_one", "step_two"],
            query_types=[QueryType.ANALYTICAL],
            effectiveness_score=0.65,
        )
        result = run_phase4([pattern], storage, quality_score=0.8)
        assert result["new_rules"] > 0
        assert "solution_index" in result

    def test_prune_weak_rules(self, storage):
        weak = HeuristicRule(
            condition="x", action="y",
            source_pattern="p1", weight=0.05,
            usage_count=5, success_count=0,
        )
        storage.save_heuristic(weak)
        pruned = prune_weak_rules(storage, min_weight=0.1)
        assert weak.rule_id in pruned


# ─────────────────────────────────────────────
# Phase 5 — Recursive Enhancement
# ─────────────────────────────────────────────

class TestPhase5:

    def test_quantify_uncertainty(self, sample_cookie):
        sample_cookie.confidence_trajectory = [0.9, 0.3, 0.8, 0.2, 0.7]
        result = quantify_uncertainty(sample_cookie)
        assert "mean_confidence" in result
        assert len(result["high_uncertainty_steps"]) == 2  # 0.3 and 0.2

    def test_track_counterfactuals(self, sample_cookie):
        dp = DecisionPoint(
            description="Choose interpretation",
            alternatives=["literal", "metaphorical", "symbolic"],
            chosen="literal",
            reason="keyword_match",
            confidence=0.85,
        )
        sample_cookie.add_decision(dp)
        cfs = track_counterfactuals(sample_cookie)
        assert len(cfs) == 1
        assert "literal" in cfs[0]["not_taken"] or "metaphorical" in cfs[0]["not_taken"]

    def test_meta_cognitive_observer_records(self, storage):
        observer = MetaCognitiveObserver(storage)
        cookie   = run_phase1("What is consciousness?")
        cookie.finalize(0.7)
        observer.record_run(cookie, {"new_rules": 2, "pruned_rules": 0})
        sig = observer.compute_performance_signature()
        assert sig["run_count"] == 1
        assert "avg_quality" in sig

    def test_recommendations_generated(self, storage):
        observer = MetaCognitiveObserver(storage)
        recs = observer.generate_recommendations()
        assert isinstance(recs, list)
        assert len(recs) >= 1


# ─────────────────────────────────────────────
# Full Pipeline
# ─────────────────────────────────────────────

class TestPipeline:

    def test_process_returns_result(self, pipeline):
        result = pipeline.process("What is quantum entanglement?")
        assert "cookie_id" in result
        assert "query_type" in result
        assert "phase1" in result
        assert "phase2" in result
        assert "phase3" in result
        assert "phase4" in result
        assert "phase5" in result
        assert result["total_ms"] > 0

    def test_explain_returns_string(self, pipeline):
        result = pipeline.process("Why do cats purr?")
        explanation = pipeline.explain(result["cookie_id"])
        assert isinstance(explanation, str)
        assert "Cookie ID" in explanation
        assert "Query" in explanation

    def test_cookie_persists(self, pipeline):
        result  = pipeline.process("How do vaccines work?")
        loaded  = pipeline.get_cookie(result["cookie_id"])
        assert loaded is not None
        assert loaded.origin_query == "How do vaccines work?"

    def test_finalize_cookie(self, pipeline):
        result  = pipeline.process("What is the speed of light?")
        success = pipeline.finalize_cookie(result["cookie_id"], 0.95, "Perfect answer")
        assert success

    def test_multiple_queries_build_patterns(self, pipeline):
        queries = [
            "What is machine learning?",
            "How does neural network work?",
            "What is deep learning?",
        ]
        for q in queries:
            pipeline.process(q, quality_score=0.8)

        patterns = pipeline.list_patterns()
        assert isinstance(patterns, list)


# ─────────────────────────────────────────────
# Workflows
# ─────────────────────────────────────────────

class TestWorkflows:

    def test_workflow_storage_stats(self, tmp_db):
        pipeline = GlassBoxPipeline(db_url=tmp_db, verbose=False)
        pipeline.process("What is DNA?")
        stats = workflow_storage_stats(db_url=tmp_db)
        assert stats["total_cookies"] >= 1

    def test_workflow_batch_process(self, tmp_db):
        queries = ["What is Python?", "Why is the sky blue?"]
        result  = workflow_batch_process(queries, db_url=tmp_db)
        assert result["summary"]["total_queries"] == 2
        assert len(result["cookie_ids"]) == 2

    def test_workflow_export_cookie(self, tmp_db, tmp_path):
        pipeline = GlassBoxPipeline(db_url=tmp_db, verbose=False)
        result   = pipeline.process("What is gravity?")
        out_file = str(tmp_path / "export.json")
        path     = workflow_export_cookie(result["cookie_id"], out_file, db_url=tmp_db)
        assert os.path.exists(path)
        import json
        with open(path) as f:
            data = json.load(f)
        assert data["id"] == result["cookie_id"]

    def test_workflow_retroactive_score(self, tmp_db):
        pipeline = GlassBoxPipeline(db_url=tmp_db, verbose=False)
        result   = pipeline.process("What is entropy?")
        success  = workflow_retroactive_score(
            result["cookie_id"], 0.9, db_url=tmp_db
        )
        assert success

    def test_workflow_similarity_search(self, tmp_db):
        pipeline = GlassBoxPipeline(db_url=tmp_db, verbose=False)
        pipeline.process("What is machine learning?")
        results = workflow_similarity_search(
            "deep learning overview", top_k=3, db_url=tmp_db
        )
        assert isinstance(results, list)

    def test_workflow_force_prune(self, tmp_db):
        pruned = workflow_force_prune(db_url=tmp_db)
        assert isinstance(pruned, list)
