"""Strict Pydantic v2 schemas for Modulas (AI Infrastructure Incident Response & Simulation Agent)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FixAttempt(BaseModel):
    """A single remediation action attempted during an incident."""

    action: str = Field(..., min_length=1, description="Human-readable remediation action taken.")
    outcome: Literal["worked", "failed", "regressed"] = Field(
        ..., description="Observed remediation outcome."
    )
    reason: str = Field(..., min_length=1, description="Why the fix worked, failed, or regressed.")
    time_to_apply_sec: float = Field(
        default=120.0, ge=0.0, description="Seconds required to execute and observe the fix."
    )
    context_metrics: dict[str, float] = Field(
        default_factory=dict,
        description="System load/metrics snapshot at the time this fix was attempted.",
    )
    timestamp: datetime = Field(default_factory=_utc_now)


class Incident(BaseModel):
    """Structured production incident stored in Modulas hindsight memory."""

    id: str = Field(..., min_length=1)
    service: str = Field(..., min_length=1)
    alert_signature: str = Field(..., min_length=1)
    metrics: dict[str, float] = Field(default_factory=dict)
    synthetic_logs: list[str] = Field(default_factory=list)
    root_cause: str = Field(default="Unknown / under investigation")
    timestamp: datetime = Field(default_factory=_utc_now)
    fix_attempts: list[FixAttempt] = Field(default_factory=list)
    archetype: str | None = Field(default=None, description="Optional canonical AI failure archetype.")

    @field_validator("metrics", mode="before")
    @classmethod
    def _coerce_numeric_metrics(cls, value: Any) -> dict[str, float]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError("metrics must be a dict mapping metric names to numeric values")
        coerced: dict[str, float] = {}
        for k, v in value.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                coerced[str(k)] = float(v)
        return coerced


class Alert(BaseModel):
    """Incoming production alert passed to triage() or simulate()."""

    id: str = Field(..., min_length=1)
    service: str = Field(..., min_length=1)
    alert_signature: str = Field(..., min_length=1)
    metrics: dict[str, float] = Field(default_factory=dict)
    synthetic_logs: list[str] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=_utc_now)
    candidate_actions: list[str] | None = Field(
        default=None,
        description="Optional explicit candidate actions to rank alongside historical fixes.",
    )

    @field_validator("metrics", mode="before")
    @classmethod
    def _coerce_numeric_metrics(cls, value: Any) -> dict[str, float]:
        return Incident._coerce_numeric_metrics(value)


class FailureWarning(BaseModel):
    """Structured warning explaining why a candidate fix previously failed or regressed."""

    fix_action: str
    previous_outcome: Literal["failed", "regressed"]
    reason: str
    failed_under_context: dict[str, float] = Field(default_factory=dict)
    context_similarity: float = Field(..., ge=0.0, le=1.0)
    occurrences: int = Field(..., ge=1)
    incident_ids: list[str] = Field(default_factory=list)


class RankedFix(BaseModel):
    """Candidate remediation action with full inspectable FixScore breakdown."""

    action: str
    fix_score: float
    similarity: float = Field(..., ge=0.0, le=1.0)
    success_rate: float = Field(..., ge=0.0, le=1.0)
    failure_penalty: float = Field(..., ge=0.0, le=1.0)
    context_match: float = Field(..., ge=0.0, le=1.0)
    source_incident_ids: list[str] = Field(default_factory=list)
    estimated_time_to_apply_sec: float | None = Field(default=None, ge=0.0)
    demoted: bool = False
    failure_warning: FailureWarning | None = None
    rationale: str = ""


class SimulatedFixOutcome(BaseModel):
    """Simulated execution outcome for a candidate remediation under current/surge load."""

    action: str
    fix_score: float
    regression_risk: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    predicted_p99_ms: float = Field(..., ge=0.0)
    predicted_error_rate: float = Field(..., ge=0.0, le=1.0)
    estimated_recovery_sec: float = Field(..., ge=0.0)
    stress_1_5x_safe: bool
    summary: str


class ActionableSolution(BaseModel):
    """Step-by-step simulated solution recommended for the user to perform."""

    recommended_action: str
    confidence_pct: float = Field(..., ge=0.0, le=100.0)
    estimated_recovery_sec: float = Field(..., ge=0.0)
    traffic_multiplier: float = Field(default=1.0, ge=0.1)
    prechecks: list[str] = Field(default_factory=list)
    execution_steps: list[str] = Field(default_factory=list)
    verification_checks: list[str] = Field(default_factory=list)
    do_not_run: list[str] = Field(default_factory=list)
    rollback_plan: str = ""
    simulations: list[SimulatedFixOutcome] = Field(default_factory=list)


class TriageResult(BaseModel):
    """Output returned by ModulasAgent.triage()."""

    alert_id: str
    service: str
    memory_enabled: bool
    matched_incident_ids: list[str] = Field(default_factory=list)
    recommended_fixes: list[RankedFix] = Field(default_factory=list)
    failure_warnings: list[FailureWarning] = Field(default_factory=list)
    baseline_steps: list[str] = Field(default_factory=list)
    suspected_root_cause: str | None = None
    summary: str = ""
    solution: ActionableSolution | None = None


class RunbookPatch(BaseModel):
    """Synthesized runbook update generated by ModulasAgent.reflect()."""

    patch_id: str
    service_or_pattern: str
    incident_count: int = Field(..., ge=1)
    supporting_incident_ids: list[str] = Field(default_factory=list)
    added_prechecks: list[str] = Field(default_factory=list)
    recommended_fix_order: list[str] = Field(default_factory=list)
    avoid_actions: list[str] = Field(default_factory=list)
    rationale: str
    approval_status: Literal["pending_approval", "approved", "rejected"] = "pending_approval"
    diff_text: str = ""


class FleetStepMetric(BaseModel):
    """Per-incident comparison metric produced by the AI fleet simulation."""

    incident_index: int = Field(..., ge=1)
    incident_id: str
    archetype: str
    service: str
    winning_fix: str
    rank_baseline: int = Field(..., ge=1)
    rank_modulas: int = Field(..., ge=1)
    traps_avoided_baseline: int = Field(..., ge=0)
    traps_avoided_modulas: int = Field(..., ge=0)
    mttr_baseline_sec: float = Field(..., ge=0.0)
    mttr_modulas_sec: float = Field(..., ge=0.0)
    score_baseline: float = Field(..., ge=0.0, le=100.0)
    score_modulas: float = Field(..., ge=0.0, le=100.0)


class FleetSimulationReport(BaseModel):
    """Summary of an end-to-end AI infrastructure fleet simulation."""

    num_incidents: int
    steps: list[FleetStepMetric]
    avg_rank_baseline: float
    avg_rank_modulas: float
    total_traps_avoided_baseline: int
    total_traps_avoided_modulas: int
    avg_mttr_baseline_sec: float
    avg_mttr_modulas_sec: float
    mttr_reduction_pct: float
    avg_score_baseline: float
    avg_score_modulas: float
    synthesized_patches: list[RunbookPatch] = Field(default_factory=list)
