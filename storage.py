"""
glass_box/storage.py
--------------------
Persistence layer for the Glass Box system.
Stores cookies, patterns, heuristics, and phase records in SQLite via SQLAlchemy.

Install before importing:
    pip install sqlalchemy>=2.0.0 aiosqlite>=0.20.0
"""

# pip install sqlalchemy>=2.0.0
from sqlalchemy import (
    Column, String, Float, Integer, Boolean, DateTime, Text, JSON,
    create_engine, select, update, func
)
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.exc import IntegrityError

# pip install aiosqlite>=0.20.0   (async driver, imported at runtime)

import json
import logging
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from .models import (
    SemanticCookie, PatternRecord, HeuristicRule, PhaseRecord,
    CookieStatus, QueryType, PhaseStatus
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# ORM Base
# ─────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


# ─────────────────────────────────────────────
# ORM Table Definitions
# ─────────────────────────────────────────────

class CookieRow(Base):
    __tablename__ = "semantic_cookies"

    id                    = Column(String, primary_key=True)
    origin_query          = Column(Text, nullable=False)
    query_signature       = Column(String, index=True)
    touched_concepts      = Column(JSON, default=list)
    inference_chain       = Column(JSON, default=list)
    decision_points       = Column(JSON, default=list)
    confidence_trajectory = Column(JSON, default=list)
    resource_usage        = Column(JSON, default=dict)
    outcome               = Column(JSON, default=dict)
    cross_references      = Column(JSON, default=list)
    novelty_score         = Column(Float, default=0.0)
    reusability_index     = Column(Float, default=0.0)
    status                = Column(String, default=CookieStatus.ACTIVE)
    query_type            = Column(String, default=QueryType.UNKNOWN)
    discovered_patterns   = Column(JSON, default=list)
    context_embedding     = Column(JSON, nullable=True)
    created_at            = Column(DateTime, default=datetime.utcnow)
    updated_at            = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class PatternRow(Base):
    __tablename__ = "pattern_records"

    pattern_id           = Column(String, primary_key=True)
    description          = Column(Text, nullable=False)
    source_cookie_ids    = Column(JSON, default=list)
    frequency            = Column(Integer, default=1)
    avg_quality_score    = Column(Float, default=0.0)
    strategy_steps       = Column(JSON, default=list)
    query_types          = Column(JSON, default=list)
    effectiveness_score  = Column(Float, default=0.0)
    failure_predictors   = Column(JSON, default=list)
    discovered_at        = Column(DateTime, default=datetime.utcnow)
    last_used            = Column(DateTime, default=datetime.utcnow)


class HeuristicRow(Base):
    __tablename__ = "heuristic_rules"

    rule_id        = Column(String, primary_key=True)
    condition      = Column(Text, nullable=False)
    action         = Column(Text, nullable=False)
    source_pattern = Column(String, nullable=False)
    weight         = Column(Float, default=0.5)
    usage_count    = Column(Integer, default=0)
    success_count  = Column(Integer, default=0)
    created_at     = Column(DateTime, default=datetime.utcnow)


class PhaseRow(Base):
    __tablename__ = "phase_records"

    phase_id    = Column(String, primary_key=True)
    phase_name  = Column(String, nullable=False)
    cookie_id   = Column(String, nullable=False, index=True)
    status      = Column(String, default=PhaseStatus.PENDING)
    started_at  = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)
    output      = Column(JSON, default=dict)
    error       = Column(Text, nullable=True)


# ─────────────────────────────────────────────
# Storage Manager
# ─────────────────────────────────────────────

class GlassBoxStorage:
    """
    Plug-and-play storage manager.
    Default path is ./glass_box.db (SQLite).
    Pass a full SQLAlchemy URL to use PostgreSQL, MySQL, etc.
    """

    def __init__(self, db_url: str = "sqlite:///glass_box.db"):
        self._engine = create_engine(db_url, echo=False, future=True)
        Base.metadata.create_all(self._engine)
        logger.info(f"[GlassBox] Storage initialized at: {db_url}")

    @contextmanager
    def _session(self):
        with Session(self._engine) as session:
            try:
                yield session
                session.commit()
            except Exception as exc:
                session.rollback()
                logger.error(f"[GlassBox] DB error: {exc}")
                raise

    # ──────────────────────────────────────────
    # Cookie CRUD
    # ──────────────────────────────────────────

    def save_cookie(self, cookie: SemanticCookie) -> None:
        row = CookieRow(
            id                    = cookie.id,
            origin_query          = cookie.origin_query,
            query_signature       = cookie.query_signature,
            touched_concepts      = [n.model_dump() for n in cookie.touched_concepts],
            inference_chain       = [s.model_dump() for s in cookie.inference_chain],
            decision_points       = [d.model_dump() for d in cookie.decision_points],
            confidence_trajectory = cookie.confidence_trajectory,
            resource_usage        = cookie.resource_usage,
            outcome               = cookie.outcome,
            cross_references      = cookie.cross_references,
            novelty_score         = cookie.novelty_score,
            reusability_index     = cookie.reusability_index,
            status                = cookie.status.value,
            query_type            = cookie.query_type.value,
            discovered_patterns   = cookie.discovered_patterns,
            context_embedding     = cookie.context_embedding,
            created_at            = cookie.created_at,
            updated_at            = cookie.updated_at,
        )
        with self._session() as s:
            s.merge(row)

    def load_cookie(self, cookie_id: str) -> Optional[SemanticCookie]:
        with self._session() as s:
            row = s.get(CookieRow, cookie_id)
            if row is None:
                return None
            return self._row_to_cookie(row)

    def list_cookies(
        self,
        status: Optional[CookieStatus] = None,
        query_type: Optional[QueryType] = None,
        limit: int = 100,
    ) -> list[SemanticCookie]:
        with self._session() as s:
            stmt = select(CookieRow)
            if status:
                stmt = stmt.where(CookieRow.status == status.value)
            if query_type:
                stmt = stmt.where(CookieRow.query_type == query_type.value)
            stmt = stmt.order_by(CookieRow.created_at.desc()).limit(limit)
            return [self._row_to_cookie(r) for r in s.scalars(stmt)]

    def find_by_signature(self, signature: str) -> list[SemanticCookie]:
        with self._session() as s:
            stmt = select(CookieRow).where(CookieRow.query_signature == signature)
            return [self._row_to_cookie(r) for r in s.scalars(stmt)]

    def delete_cookie(self, cookie_id: str) -> bool:
        with self._session() as s:
            row = s.get(CookieRow, cookie_id)
            if row:
                s.delete(row)
                return True
            return False

    def cookie_count(self) -> int:
        with self._session() as s:
            return s.scalar(select(func.count()).select_from(CookieRow)) or 0

    # ──────────────────────────────────────────
    # Pattern CRUD
    # ──────────────────────────────────────────

    def save_pattern(self, pattern: PatternRecord) -> None:
        row = PatternRow(
            pattern_id          = pattern.pattern_id,
            description         = pattern.description,
            source_cookie_ids   = pattern.source_cookie_ids,
            frequency           = pattern.frequency,
            avg_quality_score   = pattern.avg_quality_score,
            strategy_steps      = pattern.strategy_steps,
            query_types         = [qt.value for qt in pattern.query_types],
            effectiveness_score = pattern.effectiveness_score,
            failure_predictors  = pattern.failure_predictors,
            discovered_at       = pattern.discovered_at,
            last_used           = pattern.last_used,
        )
        with self._session() as s:
            s.merge(row)

    def load_pattern(self, pattern_id: str) -> Optional[PatternRecord]:
        with self._session() as s:
            row = s.get(PatternRow, pattern_id)
            if row is None:
                return None
            return self._row_to_pattern(row)

    def list_patterns(self, limit: int = 50) -> list[PatternRecord]:
        with self._session() as s:
            stmt = (select(PatternRow)
                    .order_by(PatternRow.effectiveness_score.desc())
                    .limit(limit))
            return [self._row_to_pattern(r) for r in s.scalars(stmt)]

    # ──────────────────────────────────────────
    # Heuristic CRUD
    # ──────────────────────────────────────────

    def save_heuristic(self, rule: HeuristicRule) -> None:
        row = HeuristicRow(
            rule_id        = rule.rule_id,
            condition      = rule.condition,
            action         = rule.action,
            source_pattern = rule.source_pattern,
            weight         = rule.weight,
            usage_count    = rule.usage_count,
            success_count  = rule.success_count,
            created_at     = rule.created_at,
        )
        with self._session() as s:
            s.merge(row)

    def list_heuristics(self, min_weight: float = 0.0) -> list[HeuristicRule]:
        with self._session() as s:
            stmt = (select(HeuristicRow)
                    .where(HeuristicRow.weight >= min_weight)
                    .order_by(HeuristicRow.weight.desc()))
            return [self._row_to_heuristic(r) for r in s.scalars(stmt)]

    # ──────────────────────────────────────────
    # Phase CRUD
    # ──────────────────────────────────────────

    def save_phase(self, phase: PhaseRecord) -> None:
        row = PhaseRow(
            phase_id    = phase.phase_id,
            phase_name  = phase.phase_name,
            cookie_id   = phase.cookie_id,
            status      = phase.status.value,
            started_at  = phase.started_at,
            finished_at = phase.finished_at,
            output      = phase.output,
            error       = phase.error,
        )
        with self._session() as s:
            s.merge(row)

    def phases_for_cookie(self, cookie_id: str) -> list[PhaseRecord]:
        with self._session() as s:
            stmt = select(PhaseRow).where(PhaseRow.cookie_id == cookie_id)
            return [self._row_to_phase(r) for r in s.scalars(stmt)]

    # ──────────────────────────────────────────
    # Internal converters
    # ──────────────────────────────────────────

    @staticmethod
    def _row_to_cookie(row: CookieRow) -> SemanticCookie:
        from .models import ConceptNode, InferenceStep, DecisionPoint
        return SemanticCookie(
            id                    = row.id,
            origin_query          = row.origin_query,
            query_signature       = row.query_signature or "",
            touched_concepts      = [ConceptNode(**n) for n in (row.touched_concepts or [])],
            inference_chain       = [InferenceStep(**s) for s in (row.inference_chain or [])],
            decision_points       = [DecisionPoint(**d) for d in (row.decision_points or [])],
            confidence_trajectory = row.confidence_trajectory or [],
            resource_usage        = row.resource_usage or {},
            outcome               = row.outcome or {},
            cross_references      = row.cross_references or [],
            novelty_score         = row.novelty_score or 0.0,
            reusability_index     = row.reusability_index or 0.0,
            status                = CookieStatus(row.status),
            query_type            = QueryType(row.query_type),
            discovered_patterns   = row.discovered_patterns or [],
            context_embedding     = row.context_embedding,
            created_at            = row.created_at,
            updated_at            = row.updated_at,
        )

    @staticmethod
    def _row_to_pattern(row: PatternRow) -> PatternRecord:
        return PatternRecord(
            pattern_id          = row.pattern_id,
            description         = row.description,
            source_cookie_ids   = row.source_cookie_ids or [],
            frequency           = row.frequency,
            avg_quality_score   = row.avg_quality_score,
            strategy_steps      = row.strategy_steps or [],
            query_types         = [QueryType(qt) for qt in (row.query_types or [])],
            effectiveness_score = row.effectiveness_score,
            failure_predictors  = row.failure_predictors or [],
            discovered_at       = row.discovered_at,
            last_used           = row.last_used,
        )

    @staticmethod
    def _row_to_heuristic(row: HeuristicRow) -> HeuristicRule:
        return HeuristicRule(
            rule_id        = row.rule_id,
            condition      = row.condition,
            action         = row.action,
            source_pattern = row.source_pattern,
            weight         = row.weight,
            usage_count    = row.usage_count,
            success_count  = row.success_count,
            created_at     = row.created_at,
        )

    @staticmethod
    def _row_to_phase(row: PhaseRow) -> PhaseRecord:
        return PhaseRecord(
            phase_id    = row.phase_id,
            phase_name  = row.phase_name,
            cookie_id   = row.cookie_id,
            status      = PhaseStatus(row.status),
            started_at  = row.started_at,
            finished_at = row.finished_at,
            output      = row.output or {},
            error       = row.error,
        )
