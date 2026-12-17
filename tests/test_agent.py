"""Unit and integration tests for Modulas (AI Infrastructure Incident Response & Simulation Agent)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from hindsight_agent import (
    Alert,
    FixAttempt,
    GroqLLMClient,
    Incident,
    LocalHindsightBackend,
    ModulasAgent,
    NullLLMClient,
    extract_or_repair_json,
    run_fleet_simulation,
)


def _make_vllm_incident(inc_id: str = "INC-1", rps: float = 420.0) -> Incident:
    return Incident(
        id=inc_id,
        service="vllm-inference-worker",
        alert_signature="vllm-inference-worker p99 TTFT spike - GPU KV-cache saturated",
        metrics={
            "p99_latency_ms": 3400.0,
            "rps": rps,
            "error_rate": 0.17,
            "kv_cache_usage_pct": 0.96,
        },
        synthetic_logs=[
            "ts=2026-12-10T14:00:00Z level=ERROR svc=vllm-inference-worker err=KV_CACHE_EXHAUSTED gpu_mem_pct=0.96",
            "ts=2026-12-10T14:00:02Z level=ERROR svc=vllm-inference-worker err=CUDAOutOfMemoryError",
        ],
        root_cause="Unbounded 32k-context prompts exhausted paged KV-cache blocks on GPU workers.",
        timestamp=datetime(2026, 12, 10, 14, 0, 0, tzinfo=timezone.utc),
        archetype="vllm_kv_cache_saturation",
        fix_attempts=[
            FixAttempt(
                action="Increase max batch size / request retry limits",
                outcome="regressed",
                reason="Larger batch size triggered CUDA out-of-memory errors across GPU workers.",
                time_to_apply_sec=105.0,
                context_metrics={"p99_latency_ms": 3400.0, "rps": rps, "kv_cache_usage_pct": 0.96},
            ),
            FixAttempt(
                action="Enable prefix caching, cap max_num_seqs & shed long-context batch queue",
                outcome="worked",
                reason="Freed 42% KV-cache blocks and restored TTFT < 350ms.",
                time_to_apply_sec=145.0,
                context_metrics={"p99_latency_ms": 3400.0, "rps": rps, "kv_cache_usage_pct": 0.96},
            ),
        ],
    )


def test_memory_off_returns_ai_baseline_with_solution_plan() -> None:
    agent = ModulasAgent(llm_client=NullLLMClient())
    agent.ingest_incident(_make_vllm_incident())

    alert = Alert(
        id="ALT-1",
        service="vllm-inference-worker",
        alert_signature="vllm p99 TTFT spike",
        metrics={"p99_latency_ms": 3500.0, "rps": 440.0, "kv_cache_usage_pct": 0.97},
        synthetic_logs=["level=ERROR svc=vllm-inference-worker err=KV_CACHE_EXHAUSTED"],
    )

    result = agent.triage(alert, memory_enabled=False)
    assert result.memory_enabled is False
    assert result.matched_incident_ids == []
    assert result.failure_warnings == []
    assert result.solution is not None
    assert result.solution.recommended_action == "Restart GPU inference pods / workers"
    assert all(rf.failure_penalty == 0.0 and not rf.demoted for rf in result.recommended_fixes)


def test_memory_on_ranks_winning_fix_first_simulates_and_demotes_trap() -> None:
    agent = ModulasAgent(llm_client=NullLLMClient())
    agent.ingest_incident(_make_vllm_incident())

    alert = Alert(
        id="ALT-2",
        service="vllm-inference-worker",
        alert_signature="vllm-inference-worker p99 TTFT spike",
        metrics={"p99_latency_ms": 3450.0, "rps": 430.0, "error_rate": 0.16, "kv_cache_usage_pct": 0.95},
        synthetic_logs=["level=ERROR svc=vllm-inference-worker err=KV_CACHE_EXHAUSTED"],
    )

    result = agent.simulate(alert, memory_enabled=True, traffic_multiplier=1.5)
    assert result.memory_enabled is True
    assert "INC-1" in result.matched_incident_ids
    assert result.recommended_fixes[0].action == (
        "Enable prefix caching, cap max_num_seqs & shed long-context batch queue"
    )
    top = result.recommended_fixes[0]
    expected_score = (
        0.45 * top.similarity
        + 0.35 * top.success_rate
        - 0.40 * top.failure_penalty
        + 0.20 * top.context_match
    )
    assert top.fix_score == pytest.approx(expected_score, abs=1e-5)

    assert result.solution is not None
    assert result.solution.recommended_action == top.action
    assert result.solution.traffic_multiplier == 1.5
    assert len(result.solution.execution_steps) >= 3
    assert any("Increase max batch size" in bad for bad in result.solution.do_not_run)

    demoted = [rf for rf in result.recommended_fixes if rf.action == "Increase max batch size / request retry limits"][0]
    assert demoted.demoted is True
    assert demoted.failure_penalty > 0.5
    assert demoted.failure_warning is not None
    assert demoted.failure_warning.previous_outcome == "regressed"


def test_record_outcome_drops_rank_immediately_on_next_alert() -> None:
    agent = ModulasAgent(llm_client=NullLLMClient())
    agent.ingest_incident(
        Incident(
            id="INC-RTR-1",
            service="agent-llm-router",
            alert_signature="agent-llm-router latency spike",
            metrics={"p99_latency_ms": 950.0, "rps": 300.0},
            synthetic_logs=["level=WARN svc=agent-llm-router err=WorkerQueueBuildup"],
            root_cause="Transient router worker stall.",
            fix_attempts=[
                FixAttempt(
                    action="Restart router pods",
                    outcome="worked",
                    reason="Cleared stuck SSE threads at low load.",
                    time_to_apply_sec=60.0,
                    context_metrics={"p99_latency_ms": 950.0, "rps": 300.0},
                ),
                FixAttempt(
                    action="Enable fallback model pool & token rate limiter",
                    outcome="worked",
                    reason="Balanced token throughput across providers.",
                    time_to_apply_sec=120.0,
                    context_metrics={"p99_latency_ms": 950.0, "rps": 300.0},
                ),
            ],
        )
    )

    alert1 = Alert(
        id="ALT-RTR-1",
        service="agent-llm-router",
        alert_signature="agent-llm-router latency spike",
        metrics={"p99_latency_ms": 2600.0, "rps": 1400.0},
        synthetic_logs=["level=ERROR svc=agent-llm-router err=WorkerQueueBuildup status=429"],
    )
    before = agent.triage(alert1, memory_enabled=True)
    rank_before = next(
        idx for idx, rf in enumerate(before.recommended_fixes, start=1) if rf.action == "Restart router pods"
    )
    score_before = next(rf.fix_score for rf in before.recommended_fixes if rf.action == "Restart router pods")

    agent.record_outcome(
        alert_id="ALT-RTR-1",
        fix_action="Restart router pods",
        outcome="failed",
        reason="Cold restart dropped SSE streams and worsened 429 retry amplification under 1400 RPS.",
    )

    alert2 = Alert(
        id="ALT-RTR-2",
        service="agent-llm-router",
        alert_signature="agent-llm-router latency spike",
        metrics={"p99_latency_ms": 2650.0, "rps": 1420.0},
        synthetic_logs=["level=ERROR svc=agent-llm-router err=WorkerQueueBuildup status=429"],
    )
    after = agent.triage(alert2, memory_enabled=True)
    rank_after = next(
        idx for idx, rf in enumerate(after.recommended_fixes, start=1) if rf.action == "Restart router pods"
    )
    after_fix = next(rf for rf in after.recommended_fixes if rf.action == "Restart router pods")

    assert rank_after > rank_before
    assert after_fix.fix_score < score_before
    assert after_fix.failure_warning is not None
    assert "1400 RPS" in after_fix.failure_warning.reason


def test_reflect_generates_runbook_patch_when_k_ge_2() -> None:
    agent = ModulasAgent(llm_client=NullLLMClient())
    agent.ingest_incident(_make_vllm_incident("INC-V1", rps=410.0))
    assert agent.reflect("vllm-inference-worker") is None

    agent.ingest_incident(_make_vllm_incident("INC-V2", rps=450.0))
    patch = agent.reflect("vllm-inference-worker")

    assert patch is not None
    assert patch.incident_count == 2
    assert patch.approval_status == "pending_approval"
    assert any("kv_cache_usage_pct" in pre for pre in patch.added_prechecks)
    assert patch.recommended_fix_order[0] == (
        "Enable prefix caching, cap max_num_seqs & shed long-context batch queue"
    )
    assert any("Increase max batch size" in item for item in patch.avoid_actions)


def test_local_hindsight_backend_persists_upserts_and_deletes(tmp_path) -> None:
    store_file = tmp_path / "modulas_bank.json"
    backend1 = LocalHindsightBackend(bank_id="modulas-test", persist_path=store_file)
    agent1 = ModulasAgent(llm_client=NullLLMClient(), memory_backend=backend1)
    agent1.ingest_incident(_make_vllm_incident("INC-PERSIST-1"))
    agent1.record_outcome(
        alert_id="INC-PERSIST-1",
        fix_action="Restart GPU inference pods / workers",
        outcome="failed",
        reason="Reloaded 70B weights slowly and re-saturated VRAM.",
    )

    backend2 = LocalHindsightBackend(bank_id="modulas-test", persist_path=store_file)
    agent2 = ModulasAgent(llm_client=NullLLMClient(), memory_backend=backend2)
    assert len(agent2.incidents) == 1
    assert len(agent2.incidents[0].fix_attempts) == 3
    assert len(backend2.recall("vllm kv cache", tags=["service:vllm-inference-worker"])) == 1
    assert agent2.delete_incident("INC-PERSIST-1") is True
    assert len(agent2.incidents) == 0


def test_groq_llm_client_json_retry_and_repair() -> None:
    repaired = extract_or_repair_json(
        'Here is the JSON:\n```json\n{"summary": "Enabled prefix cache", "confidence": 0.92,}\n```'
    )
    assert repaired == {"summary": "Enabled prefix cache", "confidence": 0.92}

    client = GroqLLMClient(api_key="test-key", max_retries=2)
    responses = iter(
        [
            "not valid json at all",
            '```json\n{"rationale": "Prefix caching stabilized TTFT.",}\n```',
        ]
    )
    client._call_chat = lambda model, messages: next(responses, None)  # type: ignore[method-assign]
    parsed = client.synthesize_structured("summarize", required_keys=("rationale",))
    assert parsed == {"rationale": "Prefix caching stabilized TTFT."}


def test_ai_fleet_simulation_improves_rank_and_mttr() -> None:
    report = run_fleet_simulation(num_incidents=15, seed=42)
    assert report.num_incidents == 15
    assert len(report.steps) == 15
    assert report.avg_rank_modulas < report.avg_rank_baseline
    assert report.total_traps_avoided_modulas > report.total_traps_avoided_baseline
    assert report.avg_mttr_modulas_sec < report.avg_mttr_baseline_sec
    assert report.avg_score_modulas > report.avg_score_baseline
    assert len(report.synthesized_patches) >= 5


def test_fastapi_modulas_api_and_simulations_end_to_end() -> None:
    from fastapi.testclient import TestClient

    from api.server import create_app

    agent = ModulasAgent(llm_client=NullLLMClient())
    client = TestClient(create_app(agent=agent))

    home = client.get("/")
    assert home.status_code == 200
    assert "Modulas" in home.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["agent_name"] == "Modulas"

    # Ingest two AI infrastructure incidents
    for rps in (410.0, 445.0):
        resp = client.post(
            "/api/incidents",
            json={
                "service": "vllm-inference-worker",
                "alert_signature": "vllm p99 TTFT spike - KV-cache saturated",
                "root_cause": "Unbounded context lengths filled KV-cache.",
                "metrics": {"p99_latency_ms": 3400.0, "rps": rps, "kv_cache_usage_pct": 0.96, "error_rate": 0.17},
                "synthetic_logs": ["level=ERROR svc=vllm-inference-worker err=KV_CACHE_EXHAUSTED"],
                "fix_attempts": [
                    {
                        "action": "Increase max batch size / request retry limits",
                        "outcome": "regressed",
                        "reason": "Triggered CUDA OOM.",
                        "time_to_apply_sec": 100.0,
                    },
                    {
                        "action": "Enable prefix caching, cap max_num_seqs & shed long-context batch queue",
                        "outcome": "worked",
                        "reason": "Freed KV-cache blocks.",
                        "time_to_apply_sec": 145.0,
                    },
                ],
            },
        )
        assert resp.status_code == 200

    # Fault profiles endpoint
    profiles = client.get("/api/simulations/profiles")
    assert profiles.status_code == 200
    assert len(profiles.json()) == 5

    # Single-alert simulation endpoint returns ActionableSolution
    sim_resp = client.post(
        "/api/simulations/alert",
        json={
            "alert": {
                "service": "vllm-inference-worker",
                "alert_signature": "vllm p99 TTFT spike - KV-cache saturated",
                "metrics": {"p99_latency_ms": 3500.0, "rps": 430.0, "kv_cache_usage_pct": 0.97, "error_rate": 0.18},
                "synthetic_logs": ["level=ERROR svc=vllm-inference-worker err=KV_CACHE_EXHAUSTED"],
            },
            "memory_enabled": True,
            "compare": True,
            "traffic_multiplier": 1.5,
        },
    )
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert sim_data["memory_on"]["solution"]["recommended_action"] == (
        "Enable prefix caching, cap max_num_seqs & shed long-context batch queue"
    )
    assert sim_data["memory_off"]["solution"]["recommended_action"] == "Restart GPU inference pods / workers"

    # Fleet simulation endpoint
    fleet_resp = client.post("/api/simulations/fleet", json={"num_incidents": 15, "seed": 42})
    assert fleet_resp.status_code == 200
    assert fleet_resp.json()["avg_score_modulas"] > fleet_resp.json()["avg_score_baseline"]

    # Reflect & approve
    reflect_resp = client.post("/api/reflect", json={"service_or_pattern": "vllm-inference-worker"})
    assert reflect_resp.status_code == 200
    patch_id = reflect_resp.json()["patches"][0]["patch_id"]
    approve_resp = client.post(f"/api/runbooks/{patch_id}/approve")
    assert approve_resp.status_code == 200
    assert approve_resp.json()["approval_status"] == "approved"


def test_modulas_cli_workflow(tmp_path) -> None:
    from main import main

    store_path = str(tmp_path / "modulas_cli.json")
    main(
        [
            "--store-path",
            store_path,
            "ingest",
            "--id",
            "INC-AI-1",
            "--service",
            "rag-retrieval-api",
            "--signature",
            "vector index timeout spike",
            "--root-cause",
            "Hot semantic key stampede",
            "--action",
            "Enable singleflight embedding coalescing",
            "--outcome",
            "worked",
            "--reason",
            "Cut HNSW shard QPS by 81%.",
        ]
    )
    main(["--store-path", store_path, "status"])
    main(
        [
            "--store-path",
            store_path,
            "simulate",
            "--service",
            "rag-retrieval-api",
            "--signature",
            "vector index timeout spike",
            "--traffic-multiplier",
            "1.5",
        ]
    )
    main(["--store-path", store_path, "simulate", "--fleet", "10"])
