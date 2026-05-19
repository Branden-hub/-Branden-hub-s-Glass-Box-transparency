"""
glass_box/models.py
-------------------
All Pydantic data models for Branden-hub's Glass Box Transparency System.

Install before importing:
    pip install pydantic>=2.6.0 numpy>=1.26.0
"""

# pip install pydantic>=2.6.0
from pydantic import BaseModel, Field, field_validator

# pip install numpy>=1.26.0
import numpy as np

from datetime import datetime
from enum import Enum
from typing import Any, Optional
import uuid


# ─────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────

class QueryType(str, Enum):
    LITERAL       = "literal"
    METAPHORICAL  = "metaphorical"
    RIDDLE        = "riddle"
    BIOLOGICAL    = "biological"
    SYMBOLIC      = "symbolic"
    ANALYTICAL    = "analytical"
    CREATIVE      = "creative"
    UNKNOWN       = "unknown"


class AssociationType(str, Enum):
    DIRECT       = "direct"
    TANGENTIAL   = "tangential"
    METAPHORICAL = "metaphorical"
    HISTORICAL   = "historical"
    CONTEXTUAL   = "contextual"


class CookieStatus(str, Enum):
    ACTIVE    = "active"
    ARCHIVED  = "archived"
    PRUNED    = "pruned"


class PhaseStatus(str, Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    COMPLETE  = "complete"
    FAILED    = "failed"


# ─────────────────────────────────────────────
# Concept Node
# ─────────────────────────────────────────────

class ConceptNode(BaseModel):
    """A single node in the concept activation graph."""
    concept_id:         str            = Field(default_factory=lambda: str(uuid.uuid4()))
    label:              str
    association_type:   AssociationType
    confidence_score:   float          = Field(ge=0.0, le=1.0)
    abstraction_level:  int            = Field(default=0, ge=0)
    activation_strength: float         = Field(ge=0.0, le=1.0, default=1.0)
    timestamp:          datetime       = Field(default_factory=datetime.utcnow)
    painted:            bool           = Field(default=False)           # "neon orange" flag
    cookie_ids:         list[str]      = Field(default_factory=list)
    metadata:           dict[str, Any] = Field(default_factory=dict)

    def paint(self, cookie_id: str) -> None:
        """Mark this node as touched by a specific cookie."""
        self.painted = True
        if cookie_id not in self.cookie_ids:
            self.cookie_ids.append(cookie_id)


# ─────────────────────────────────────────────
# Inference Step
# ─────────────────────────────────────────────

class InferenceStep(BaseModel):
    """One atomic step in a reasoning chain."""
    step_id:       str            = Field(default_factory=lambda: str(uuid.uuid4()))
    rule_applied:  str
    input_state:   dict[str, Any]
    output_state:  dict[str, Any]
    confidence:    float          = Field(ge=0.0, le=1.0)
    timestamp:     datetime       = Field(default_factory=datetime.utcnow)
    alternatives:  list[str]      = Field(default_factory=list)
    resolution:    Optional[str]  = None
    cost_tokens:   int            = Field(default=0)


# ─────────────────────────────────────────────
# Decision Point
# ─────────────────────────────────────────────

class DecisionPoint(BaseModel):
    """A branching decision with scored alternatives."""
    decision_id:      str           = Field(default_factory=lambda: str(uuid.uuid4()))
    description:      str
    alternatives:     list[str]
    chosen:           str
    reason:           str
    confidence:       float         = Field(ge=0.0, le=1.0)
    branch_scores:    dict[str, float] = Field(default_factory=dict)
    timestamp:        datetime      = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Semantic Cookie  (the core propagation object)
# ─────────────────────────────────────────────

class SemanticCookie(BaseModel):
    """
    The central tracking artifact.  Every concept the system touches
    gets 'painted' with a reference to one of these cookies.
    """
    id:                    str              = Field(default_factory=lambda: str(uuid.uuid4()))
    origin_query:          str
    query_signature:       str              = ""           # xxhash of normalized query
    touched_concepts:      list[ConceptNode]   = Field(default_factory=list)
    inference_chain:       list[InferenceStep] = Field(default_factory=list)
    decision_points:       list[DecisionPoint] = Field(default_factory=list)
    confidence_trajectory: list[float]      = Field(default_factory=list)
    resource_usage:        dict[str, Any]   = Field(default_factory=dict)
    outcome:               dict[str, Any]   = Field(default_factory=dict)
    cross_references:      list[str]        = Field(default_factory=list)
    novelty_score:         float            = Field(ge=0.0, le=1.0, default=0.0)
    reusability_index:     float            = Field(ge=0.0, le=1.0, default=0.0)
    status:                CookieStatus     = CookieStatus.ACTIVE
    query_type:            QueryType        = QueryType.UNKNOWN
    discovered_patterns:   list[str]        = Field(default_factory=list)
    context_embedding:     Optional[list[float]] = None
    created_at:            datetime         = Field(default_factory=datetime.utcnow)
    updated_at:            datetime         = Field(default_factory=datetime.utcnow)

    def touch_concept(self, node: ConceptNode) -> None:
        node.paint(self.id)
        self.touched_concepts.append(node)
        self.updated_at = datetime.utcnow()

    def add_inference(self, step: InferenceStep) -> None:
        self.inference_chain.append(step)
        self.confidence_trajectory.append(step.confidence)
        self.updated_at = datetime.utcnow()

    def add_decision(self, point: DecisionPoint) -> None:
        self.decision_points.append(point)
        self.updated_at = datetime.utcnow()

    def finalize(self, quality_score: float, user_feedback: Optional[str] = None) -> None:
        self.outcome = {
            "quality_score":  quality_score,
            "user_feedback":  user_feedback,
            "concept_count":  len(self.touched_concepts),
            "inference_steps": len(self.inference_chain),
        }
        self.updated_at = datetime.utcnow()

    @property
    def avg_confidence(self) -> float:
        if not self.confidence_trajectory:
            return 0.0
        return float(np.mean(self.confidence_trajectory))

    @property
    def concept_density(self) -> int:
        return len(self.touched_concepts)


# ─────────────────────────────────────────────
# Pattern Record
# ─────────────────────────────────────────────

class PatternRecord(BaseModel):
    """A mined reasoning pattern extracted from past cookies."""
    pattern_id:         str            = Field(default_factory=lambda: str(uuid.uuid4()))
    description:        str
    source_cookie_ids:  list[str]      = Field(default_factory=list)
    frequency:          int            = Field(default=1)
    avg_quality_score:  float          = Field(ge=0.0, le=1.0, default=0.0)
    strategy_steps:     list[str]      = Field(default_factory=list)
    query_types:        list[QueryType] = Field(default_factory=list)
    effectiveness_score: float         = Field(ge=0.0, le=1.0, default=0.0)
    failure_predictors: list[str]      = Field(default_factory=list)
    discovered_at:      datetime       = Field(default_factory=datetime.utcnow)
    last_used:          datetime       = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────
# Heuristic Rule  (from Self-Modification phase)
# ─────────────────────────────────────────────

class HeuristicRule(BaseModel):
    """A reasoning shortcut derived from pattern mining."""
    rule_id:        str       = Field(default_factory=lambda: str(uuid.uuid4()))
    condition:      str                       # when to apply
    action:         str                       # what to do
    source_pattern: str                       # pattern_id
    weight:         float     = Field(ge=0.0, le=1.0, default=0.5)
    usage_count:    int       = Field(default=0)
    success_count:  int       = Field(default=0)
    created_at:     datetime  = Field(default_factory=datetime.utcnow)

    @property
    def precision(self) -> float:
        if self.usage_count == 0:
            return 0.0
        return self.success_count / self.usage_count

    def apply(self) -> None:
        self.usage_count += 1

    def record_success(self) -> None:
        self.success_count += 1


# ─────────────────────────────────────────────
# Phase Execution Record
# ─────────────────────────────────────────────

class PhaseRecord(BaseModel):
    """Execution metadata for each pipeline phase."""
    phase_id:    str         = Field(default_factory=lambda: str(uuid.uuid4()))
    phase_name:  str
    cookie_id:   str
    status:      PhaseStatus = PhaseStatus.PENDING
    started_at:  Optional[datetime] = None
    finished_at: Optional[datetime] = None
    output:      dict[str, Any]     = Field(default_factory=dict)
    error:       Optional[str]      = None

    def start(self) -> None:
        self.status     = PhaseStatus.RUNNING
        self.started_at = datetime.utcnow()

    def complete(self, output: dict[str, Any]) -> None:
        self.status      = PhaseStatus.COMPLETE
        self.output      = output
        self.finished_at = datetime.utcnow()

    def fail(self, error: str) -> None:
        self.status      = PhaseStatus.FAILED
        self.error       = error
        self.finished_at = datetime.utcnow()

    @property
    def duration_ms(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds() * 1000
        return None
