"""FastAPI backend for Modulas (AI Infrastructure Incident Response & Simulation Agent)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from hindsight_agent import (
    Alert,
    FleetSimulationReport,
    Incident,
    ModulasAgent,
    RunbookPatch,
    TriageResult,
    incident_tags,
    list_fault_profiles,
    run_fleet_simulation,
)

STATIC_DIR = Path(__file__).parent / "static"


class AlertInput(BaseModel):
    """Alert payload where id and timestamp are optional for convenience."""

    id: str | None = Field(
        default=None,
        description="Alert or ticket ID (auto-generated if omitted).",
    )
    service: str = Field(..., min_length=1, description="Affected AI service, model router, or worker.")
    alert_signature: str = Field(..., min_length=1, description="Alert title or observed symptom.")
    metrics: dict[str, float] = Field(
        default_factory=dict,
        description="Numeric telemetry (e.g. p99_latency_ms, ttft_ms, kv_cache_usage_pct, rps, error_rate).",
    )
    synthetic_logs: list[str] = Field(
        default_factory=list,
        description="Recent error log lines or stack traces.",
    )
    timestamp: datetime | None = Field(
        default=None,
        description="Alert timestamp (defaults to current UTC time).",
    )
    candidate_actions: list[str] | None = Field(
        default=None,
        description="Optional custom candidate actions to evaluate alongside historical fixes.",
    )


class IncidentInput(BaseModel):
    """Incident payload where id and timestamp are optional for convenience."""

    id: str | None = Field(
        default=None,
        description="Incident ID (auto-generated if omitted; reusing an ID updates the record).",
    )
    service: str = Field(..., min_length=1, description="Affected AI service or component name.")
    alert_signature: str = Field(..., min_length=1, description="Alert title or observed symptom.")
    metrics: dict[str, float] = Field(default_factory=dict)
    synthetic_logs: list[str] = Field(default_factory=list)
    root_cause: str = Field(default="Unknown / under investigation")
    timestamp: datetime | None = None
    fix_attempts: list[dict[str, Any]] = Field(default_factory=list)
    archetype: str | None = None


class TriageRequest(BaseModel):
    alert: AlertInput
    memory_enabled: bool = Field(
        default=True,
        description="When true, Modulas uses Hindsight memory and failure penalties; when false, returns generic baseline steps.",
    )
    compare: bool = Field(
        default=False,
        description="When true, also returns a baseline (memory_enabled=false) result for comparison.",
    )
    traffic_multiplier: float = Field(
        default=1.0,
        ge=0.1,
        le=5.0,
        description="Traffic/load multiplier used when running forward remediation simulations (default 1.0).",
    )


class TriageComparisonResponse(BaseModel):
    memory_on: TriageResult
    memory_off: TriageResult | None = None


class FleetSimulationRequest(BaseModel):
    num_incidents: int = Field(
        default=15,
        ge=5,
        le=40,
        description="Number of AI infrastructure incidents to simulate (5-40).",
    )
    seed: int = Field(
        default=42,
        description="Deterministic random seed for reproducible simulation runs.",
    )


class OutcomeRequest(BaseModel):
    alert_id: str = Field(..., min_length=1, description="ID of the triaged alert or stored incident.")
    fix_action: str = Field(..., min_length=1, description="Remediation action that was attempted.")
    outcome: Literal["worked", "failed", "regressed"] = Field(
        ...,
        description="'worked' resolved the issue, 'failed' did not help, 'regressed' made it worse.",
    )
    reason: str = Field(..., min_length=1, description="Short explanation of why the fix worked or failed.")
    time_to_apply_sec: float = Field(
        default=120.0,
        ge=0.0,
        description="Time spent applying and verifying the fix (seconds).",
    )


class ReflectRequest(BaseModel):
    service_or_pattern: str = Field(
        default="*",
        description="Service name, keyword pattern, or '*' to scan all services.",
    )


def create_app(agent: ModulasAgent | None = None) -> FastAPI:
    """Create a configured FastAPI application for Modulas."""
    app = FastAPI(
        title="Modulas — AI Infrastructure Incident & Simulation Agent",
        version="2.0.0",
        description=(
            "Modulas simulates remediation outcomes, protects AI infrastructure from repeated failures "
            "using Hindsight memory, and provides step-by-step solutions to perform."
        ),
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    active_agent = agent if agent is not None else ModulasAgent.from_env()

    @app.get("/", response_class=HTMLResponse, summary="Serve Modulas Web UI")
    def serve_ui() -> HTMLResponse:
        html_path = STATIC_DIR / "index.html"
        if not html_path.exists():
            return HTMLResponse("<h1>Modulas Web UI not found.</h1>", status_code=404)
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health", summary="Check Modulas memory bank and LLM status")
    def health() -> dict[str, Any]:
        return {"status": "ok", **active_agent.backend_info()}

    @app.get("/api/incidents", summary="List stored incidents")
    def list_incidents(
        service: str | None = Query(default=None, description="Optional exact service filter."),
        q: str | None = Query(default=None, description="Optional text search across service, alert, root cause, and fixes."),
    ) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        q_lower = q.strip().lower() if q else None
        svc_lower = service.strip().lower() if service else None

        for inc in active_agent.incidents:
            if svc_lower and inc.service.lower() != svc_lower:
                continue
            if q_lower:
                haystack = " ".join(
                    [
                        inc.id,
                        inc.service,
                        inc.alert_signature,
                        inc.root_cause,
                        *[a.action + " " + a.reason for a in inc.fix_attempts],
                    ]
                ).lower()
                if q_lower not in haystack:
                    continue
            results.append(
                {
                    "incident": inc.model_dump(mode="json"),
                    "tags": incident_tags(inc),
                }
            )
        return results

    @app.post("/api/incidents", response_model=Incident, summary="Store or update an incident")
    def ingest_incident(payload: IncidentInput) -> Incident:
        data = payload.model_dump()
        if not data.get("id"):
            data["id"] = f"INC-{uuid.uuid4().hex[:8].upper()}"
        if not data.get("timestamp"):
            data["timestamp"] = datetime.now(timezone.utc)
        return active_agent.ingest_incident(data)

    @app.delete("/api/incidents/{incident_id}", summary="Delete a stored incident")
    def delete_incident(incident_id: str) -> dict[str, Any]:
        deleted = active_agent.delete_incident(incident_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
        return {"deleted": True, "incident_id": incident_id, "backend_info": active_agent.backend_info()}

    @app.post("/api/memory/reset", summary="Clear all stored incidents and patches")
    def reset_memory() -> dict[str, Any]:
        active_agent.reset_memory()
        return {"reset": True, "backend_info": active_agent.backend_info()}

    def _build_alert(alert_input: AlertInput) -> Alert:
        alert_data = alert_input.model_dump()
        if not alert_data.get("id"):
            alert_data["id"] = f"ALT-{uuid.uuid4().hex[:8].upper()}"
        if not alert_data.get("timestamp"):
            alert_data["timestamp"] = datetime.now(timezone.utc)
        return Alert.model_validate(alert_data)

    @app.post("/api/triage", response_model=TriageComparisonResponse, summary="Triage an alert and generate a solution")
    def triage_alert(req: TriageRequest) -> TriageComparisonResponse:
        alert = _build_alert(req.alert)
        primary = active_agent.triage(
            alert,
            memory_enabled=req.memory_enabled,
            traffic_multiplier=req.traffic_multiplier,
        )
        baseline = (
            active_agent.triage(
                alert,
                memory_enabled=False,
                traffic_multiplier=req.traffic_multiplier,
            )
            if (req.compare and req.memory_enabled)
            else None
        )
        return TriageComparisonResponse(memory_on=primary, memory_off=baseline)

    @app.get("/api/simulations/profiles", summary="List AI infrastructure fault simulation profiles")
    def get_simulation_profiles() -> list[dict[str, Any]]:
        return list_fault_profiles()

    @app.post("/api/simulations/alert", response_model=TriageComparisonResponse, summary="Run a stress simulation on an alert and return a solution to perform")
    def simulate_alert(req: TriageRequest) -> TriageComparisonResponse:
        alert = _build_alert(req.alert)
        primary = active_agent.simulate(
            alert,
            memory_enabled=req.memory_enabled,
            traffic_multiplier=req.traffic_multiplier,
        )
        baseline = (
            active_agent.simulate(
                alert,
                memory_enabled=False,
                traffic_multiplier=req.traffic_multiplier,
            )
            if (req.compare and req.memory_enabled)
            else None
        )
        return TriageComparisonResponse(memory_on=primary, memory_off=baseline)

    @app.post("/api/simulations/fleet", response_model=FleetSimulationReport, summary="Run an AI infrastructure fleet learning simulation")
    def simulate_fleet(req: FleetSimulationRequest) -> FleetSimulationReport:
        return run_fleet_simulation(num_incidents=req.num_incidents, seed=req.seed)

    @app.post("/api/outcomes", response_model=Incident, summary="Record fix outcome for an alert")
    def record_outcome(req: OutcomeRequest) -> Incident:
        try:
            return active_agent.record_outcome(
                alert_id=req.alert_id,
                fix_action=req.fix_action,
                outcome=req.outcome,
                reason=req.reason,
                time_to_apply_sec=req.time_to_apply_sec,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/runbooks", response_model=list[RunbookPatch], summary="List generated runbook updates")
    def list_runbooks() -> list[RunbookPatch]:
        return active_agent.runbook_patches

    @app.post("/api/reflect", summary="Generate runbook updates from recurring incidents")
    def reflect(req: ReflectRequest) -> dict[str, Any]:
        pattern = req.service_or_pattern.strip() or "*"
        if pattern in ("*", "all", "ALL"):
            patches = active_agent.reflect_all()
            return {"patches": [p.model_dump(mode="json") for p in patches]}
        patch = active_agent.reflect(pattern)
        return {"patches": [patch.model_dump(mode="json")] if patch else []}

    @app.post("/api/runbooks/{patch_id}/approve", response_model=RunbookPatch, summary="Approve a runbook update")
    def approve_patch(patch_id: str) -> RunbookPatch:
        try:
            return active_agent.approve_runbook_patch(patch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/runbooks/{patch_id}/reject", response_model=RunbookPatch, summary="Reject a runbook update")
    def reject_patch(patch_id: str) -> RunbookPatch:
        try:
            return active_agent.reject_runbook_patch(patch_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app


app = create_app()
