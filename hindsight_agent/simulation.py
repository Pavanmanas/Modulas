"""AI-company-centric simulation engine and actionable solution synthesizer for Modulas."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

from .models import (
    ActionableSolution,
    Alert,
    FixAttempt,
    FleetSimulationReport,
    FleetStepMetric,
    Incident,
    RankedFix,
    SimulatedFixOutcome,
    TriageResult,
)
from .similarity import extract_log_patterns

if TYPE_CHECKING:
    from .agent import ModulasAgent


@dataclass(frozen=True)
class AIFaultProfile:
    """Canonical AI infrastructure outage archetype used for stress simulations."""

    id: str
    title: str
    description: str
    service: str
    signature_variants: tuple[str, ...]
    root_cause: str
    winning_fix: str
    winning_reason: str
    winning_time_sec: float
    misleading_fixes: tuple[tuple[str, str, str, float], ...]
    log_templates: tuple[str, ...]
    base_p99_ms: float
    base_rps: float
    base_error_rate: float
    extra_metric_name: str
    extra_metric_range: tuple[float, float]


AI_FAULT_PROFILES: tuple[AIFaultProfile, ...] = (
    AIFaultProfile(
        id="vllm_kv_cache_saturation",
        title="vLLM GPU KV-Cache & VRAM Saturation",
        description="Long-context inference requests exhaust GPU KV-cache blocks, spiking TTFT and queuing requests.",
        service="vllm-inference-worker",
        signature_variants=(
            "vllm-inference-worker p99 TTFT spike - GPU KV-cache saturated",
            "vllm-inference-worker GPU VRAM OOM and generation queue saturation",
        ),
        root_cause="Unbounded 32k-context prompts exhausted paged KV-cache blocks on H100 inference pods.",
        winning_fix="Enable prefix caching, cap max_num_seqs & shed long-context batch queue",
        winning_reason="Prefix caching and admission capping freed 42% KV-cache blocks and restored TTFT < 350ms.",
        winning_time_sec=145.0,
        misleading_fixes=(
            (
                "Increase max batch size / request retry limits",
                "regressed",
                "Larger batch size triggered CUDA out-of-memory errors across GPU workers.",
                105.0,
            ),
            (
                "Restart GPU inference pods / workers",
                "failed",
                "Cold-restarted pods spent 90s reloading 70B weights from object storage and re-saturated immediately.",
                120.0,
            ),
        ),
        log_templates=(
            "ts={ts} level=ERROR svc={svc} pod={pod} err=KV_CACHE_EXHAUSTED gpu_mem_pct={extra} p99_ms={p99}",
            "ts={ts} level=ERROR svc={svc} pod={pod} err=CUDAOutOfMemoryError pending_reqs={pending} rps={rps}",
            "ts={ts} level=WARN svc={svc} pod={pod} err=HTTP_503 ttft_ms={p99} model=llama3-70b-instruct",
        ),
        base_p99_ms=3400.0,
        base_rps=420.0,
        base_error_rate=0.17,
        extra_metric_name="kv_cache_usage_pct",
        extra_metric_range=(0.94, 0.99),
    ),
    AIFaultProfile(
        id="llm_429_retry_storm",
        title="LLM Gateway 429 Token-Rate-Limit Storm",
        description="Upstream LLM API rate limits trigger synchronous agent retries, amplifying token burn and 429s.",
        service="agent-llm-router",
        signature_variants=(
            "agent-llm-router HTTP 429 token quota storm and p99 latency spike",
            "agent-llm-router cascading upstream LLM retry amplification",
        ),
        root_cause="Multi-step agent loops retried upstream 429 TPM limit errors synchronously without backoff or model fallback.",
        winning_fix="Apply token rate-limiting, jittered backoff & failover to secondary LLM pool",
        winning_reason="Rerouting non-critical prompts to fallback pool and capping retries stopped 429 amplification.",
        winning_time_sec=130.0,
        misleading_fixes=(
            (
                "Increase max batch size / request retry limits",
                "regressed",
                "Increasing retry attempts multiplied token consumption 4x and tripped org-wide TPM hard cap.",
                90.0,
            ),
            (
                "Restart GPU inference pods / workers",
                "failed",
                "Router pod restarts dropped active streaming SSE connections and caused clients to immediately re-invoke agents.",
                85.0,
            ),
        ),
        log_templates=(
            "ts={ts} level=ERROR svc={svc} pod={pod} err=RATE_LIMIT_429_STORM retry_ratio={extra} p99_ms={p99}",
            "ts={ts} level=ERROR svc={svc} pod={pod} err=TokenQuotaExceeded status=429 rps={rps}",
            "ts={ts} level=WARN svc={svc} pod={pod} err=AGENT_STREAM_ABORTED queue_depth={pending} latency_ms={p99}",
        ),
        base_p99_ms=2650.0,
        base_rps=1350.0,
        base_error_rate=0.26,
        extra_metric_name="retry_amplification",
        extra_metric_range=(3.4, 4.9),
    ),
    AIFaultProfile(
        id="rag_vector_stampede",
        title="RAG Vector Index Stampede & Cache Miss",
        description="Expired semantic cache entries flood the vector database with duplicate HNSW k-NN queries.",
        service="rag-retrieval-api",
        signature_variants=(
            "rag-retrieval-api vector index p99 latency spike after semantic cache miss",
            "rag-retrieval-api HNSW CPU saturation from duplicate embedding lookups",
        ),
        root_cause="TTL expiry on shared system-prompt embeddings flooded Qdrant/pgvector shards with identical k-NN scans.",
        winning_fix="Enable singleflight embedding coalescing & serve stale semantic cache",
        winning_reason="Coalescing duplicate vector queries cut HNSW shard QPS by 81% and restored p99 < 140ms.",
        winning_time_sec=155.0,
        misleading_fixes=(
            (
                "Flush prompt / semantic embedding cache",
                "regressed",
                "Flushing semantic Redis wiped warm embeddings and sent 100% of RAG traffic to vector DB shards.",
                75.0,
            ),
            (
                "Scale out inference replicas horizontally",
                "failed",
                "Extra stateless API pods issued more un-coalesced vector queries against the already saturated HNSW index.",
                135.0,
            ),
        ),
        log_templates=(
            "ts={ts} level=ERROR svc={svc} pod={pod} err=VECTOR_INDEX_TIMEOUT hit_ratio={extra} p99_ms={p99}",
            "ts={ts} level=ERROR svc={svc} pod={pod} err=HNSWSearchTimeout collection=prod_kb_v3 rps={rps} pending={pending}",
            "ts={ts} level=WARN svc={svc} pod={pod} err=SEMANTIC_CACHE_STAMPEDE status=504 latency_ms={p99}",
        ),
        base_p99_ms=1780.0,
        base_rps=1850.0,
        base_error_rate=0.13,
        extra_metric_name="cache_hit_ratio",
        extra_metric_range=(0.10, 0.24),
    ),
    AIFaultProfile(
        id="bad_model_canary_rollout",
        title="Bad Model / Prompt Canary Regression",
        description="Canary deployment of updated weights or system prompt causes schema failures, refusals, or 500s.",
        service="safety-guardrail-api",
        signature_variants=(
            "safety-guardrail-api canary rollout JSON schema failure and 500 spike",
            "safety-guardrail-api prompt/model canary regression increasing p99 and errors",
        ),
        root_cause="Canary model revision v4.8-rc2 introduced broken tool-call JSON formatting and latency regression.",
        winning_fix="Rollback latest model weights or prompt canary",
        winning_reason="Rolling back canary revision restored 99.98% valid tool calls and normal p99 latency.",
        winning_time_sec=125.0,
        misleading_fixes=(
            (
                "Scale out inference replicas horizontally",
                "regressed",
                "Scaling replicas routed more production agent traffic onto the broken canary model artifact.",
                115.0,
            ),
            (
                "Restart GPU inference pods / workers",
                "failed",
                "Pods restarted with the same broken canary weights and prompt template.",
                95.0,
            ),
        ),
        log_templates=(
            "ts={ts} level=ERROR svc={svc} pod={pod} err=TOOL_SCHEMA_INVALID canary_err={extra} status=500 p99_ms={p99}",
            "ts={ts} level=ERROR svc={svc} pod={pod} err=GuardrailParseException build=v4.8-rc2 rps={rps}",
            "ts={ts} level=WARN svc={svc} pod={pod} err=CANARY_SLO_BREACH pending={pending} latency_ms={p99}",
        ),
        base_p99_ms=1490.0,
        base_rps=880.0,
        base_error_rate=0.21,
        extra_metric_name="canary_error_ratio",
        extra_metric_range=(0.25, 0.44),
    ),
    AIFaultProfile(
        id="embedding_pipeline_lag",
        title="Async Document Embedding & Indexing Lag",
        description="Unbatched single-doc embedding writes cause Kafka consumer poll timeouts and rebalance storms.",
        service="embedding-indexer-worker",
        signature_variants=(
            "embedding-indexer-worker Kafka lag spike and consumer rebalance storm",
            "embedding-indexer-worker document ingestion backlog and commit timeouts",
        ),
        root_cause="Single-document embedding calls stalled consumer poll loops past max.poll.interval.ms.",
        winning_fix="Pause rebalance, batch GPU embedding inference & async vector upserts",
        winning_reason="Micro-batching 64 chunks per GPU forward pass drained backlog 12x faster and stopped rebalances.",
        winning_time_sec=170.0,
        misleading_fixes=(
            (
                "Restart GPU inference pods / workers",
                "regressed",
                "Rolling worker restarts triggered continuous Kafka consumer group rebalances and halted ingestion.",
                100.0,
            ),
            (
                "Increase max batch size / request retry limits",
                "failed",
                "Raising poll/retry timeouts without micro-batching masked slow single-doc GPU roundtrips.",
                110.0,
            ),
        ),
        log_templates=(
            "ts={ts} level=ERROR svc={svc} pod={pod} err=EMBEDDING_LAG_CRITICAL lag={extra} p99_ms={p99}",
            "ts={ts} level=ERROR svc={svc} pod={pod} err=CommitFailedException reason=REBALANCE_IN_PROGRESS rps={rps}",
            "ts={ts} level=WARN svc={svc} pod={pod} err=POLL_INTERVAL_EXCEEDED pending={pending} latency_ms={p99}",
        ),
        base_p99_ms=2100.0,
        base_rps=760.0,
        base_error_rate=0.10,
        extra_metric_name="kafka_lag",
        extra_metric_range=(38000.0, 92000.0),
    ),
)


def list_fault_profiles() -> list[dict[str, Any]]:
    """Return user-friendly descriptions of built-in AI infrastructure simulation profiles."""
    return [
        {
            "id": p.id,
            "title": p.title,
            "description": p.description,
            "service": p.service,
            "default_signature": p.signature_variants[0],
            "default_metrics": {
                "p99_latency_ms": p.base_p99_ms,
                "rps": p.base_rps,
                "error_rate": p.base_error_rate,
                p.extra_metric_name: round((p.extra_metric_range[0] + p.extra_metric_range[1]) / 2, 3),
            },
            "default_logs": [
                tpl.format(
                    ts=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    svc=p.service,
                    pod=f"{p.service}-01",
                    pending=180,
                    p99=int(p.base_p99_ms),
                    rps=int(p.base_rps),
                    extra=round((p.extra_metric_range[0] + p.extra_metric_range[1]) / 2, 3),
                )
                for tpl in p.log_templates
            ],
        }
        for p in AI_FAULT_PROFILES
    ]


def _classify_risk(rf: RankedFix, stress_multiplier: float) -> str:
    if rf.failure_warning and rf.failure_warning.previous_outcome == "regressed":
        return "CRITICAL"
    if rf.demoted or rf.failure_penalty >= 0.45:
        return "HIGH"
    if rf.failure_penalty > 0.0 or (rf.success_rate == 0.0 and stress_multiplier >= 1.3):
        return "MEDIUM"
    return "LOW"


def build_actionable_solution(
    alert: Alert,
    ranked_fixes: list[RankedFix],
    suspected_root_cause: str | None,
    memory_enabled: bool,
    traffic_multiplier: float = 1.0,
) -> ActionableSolution:
    """Run forward simulations across ranked candidates and synthesize a concrete Solution to Perform."""
    base_p99 = float(alert.metrics.get("p99_latency_ms", 1500.0)) * max(traffic_multiplier, 0.5)
    base_err = min(0.99, float(alert.metrics.get("error_rate", 0.12)) * max(traffic_multiplier, 0.5))

    simulations: list[SimulatedFixOutcome] = []
    for rf in ranked_fixes[:6]:
        risk = _classify_risk(rf, traffic_multiplier)
        est_sec = rf.estimated_time_to_apply_sec or 120.0

        if risk == "CRITICAL":
            pred_p99 = round(base_p99 * 1.45, 1)
            pred_err = round(min(0.99, max(base_err * 1.6, base_err + 0.12)), 4)
            surge_safe = False
            sim_summary = "Simulated regression: likely worsens saturation/error cascade under load."
        elif risk == "HIGH":
            pred_p99 = round(base_p99 * 1.05, 1)
            pred_err = round(min(0.99, base_err * 1.05), 4)
            surge_safe = False
            sim_summary = "Simulated failure: unlikely to stabilize service; matches prior failure context."
        elif rf.success_rate >= 0.65 and rf.failure_penalty < 0.2:
            # Proven mitigation restores latency & error rate proportionally to FixScore
            recovery_factor = max(0.12, 0.35 - (0.20 * rf.context_match))
            pred_p99 = round(max(65.0, base_p99 * recovery_factor), 1)
            pred_err = round(max(0.001, base_err * 0.08), 4)
            surge_safe = rf.fix_score >= 0.55 and traffic_multiplier <= 2.0
            sim_summary = (
                f"Simulated recovery in ~{int(est_sec)}s: p99 drops from {base_p99:.0f}ms to {pred_p99:.0f}ms; "
                f"1.5x traffic surge safe={'yes' if surge_safe else 'monitor closely'}."
            )
        else:
            # Untested baseline / exploratory step
            pred_p99 = round(base_p99 * 0.72, 1)
            pred_err = round(base_err * 0.55, 4)
            surge_safe = False
            sim_summary = "Unverified baseline step (no matching historical outcome in this load context)."

        simulations.append(
            SimulatedFixOutcome(
                action=rf.action,
                fix_score=rf.fix_score,
                regression_risk=risk,  # type: ignore[arg-type]
                predicted_p99_ms=pred_p99,
                predicted_error_rate=pred_err,
                estimated_recovery_sec=round(est_sec, 1),
                stress_1_5x_safe=surge_safe,
                summary=sim_summary,
            )
        )

    best_fix = ranked_fixes[0] if ranked_fixes else None
    best_sim = simulations[0] if simulations else None

    if best_fix is None:
        return ActionableSolution(
            recommended_action="Escalate to service owner for manual inspection",
            confidence_pct=15.0,
            estimated_recovery_sec=300.0,
            traffic_multiplier=traffic_multiplier,
            prechecks=[f"Inspect logs and telemetry for {alert.service}."],
            execution_steps=["Collect thread/GPU dumps and inspect upstream dependency health."],
            verification_checks=["Confirm p99 latency and 5xx/429 rates stabilize."],
            do_not_run=[],
            rollback_plan="Route traffic away from degraded cluster/region if error rate continues rising.",
            simulations=[],
        )

    # Confidence based on FixScore, evidence, and absence of failure penalties
    if not memory_enabled or not best_fix.source_incident_ids:
        confidence = 38.0
    else:
        raw_conf = 55.0 + (best_fix.fix_score * 42.0) - (best_fix.failure_penalty * 30.0)
        confidence = round(max(10.0, min(99.0, raw_conf)), 1)

    prechecks: list[str] = [
        f"Confirm active scope on `{alert.service}` ({alert.alert_signature})."
    ]
    if alert.metrics:
        metric_str = ", ".join(f"{k}={v}" for k, v in list(alert.metrics.items())[:4])
        prechecks.append(f"Snapshot baseline telemetry ({metric_str}) at {traffic_multiplier:.1f}x load.")
    log_sigs = sorted(extract_log_patterns(alert.synthetic_logs))
    if log_sigs:
        prechecks.append(f"Verify error pattern in logs: {', '.join(log_sigs[:4])}.")
    if suspected_root_cause:
        prechecks.append(f"Validate likely root cause: {suspected_root_cause}")

    do_not_run = [
        f"{rf.action} — AVOID ({rf.failure_warning.previous_outcome.upper()}: {rf.failure_warning.reason})"
        for rf in ranked_fixes
        if rf.failure_warning is not None
    ]

    est_rec = best_sim.estimated_recovery_sec if best_sim else 120.0
    pred_p99_txt = f"{best_sim.predicted_p99_ms:.0f}ms" if best_sim else "baseline"
    pred_err_txt = f"{best_sim.predicted_error_rate * 100:.2f}%" if best_sim else "normal"

    execution_steps = [
        f"Perform pre-checks above before mutating {alert.service}.",
        f"Execute primary solution: {best_fix.action} (expected apply window ~{int(est_rec)}s).",
        f"Monitor simulation targets: p99 latency trending toward ~{pred_p99_txt} and error rate toward ~{pred_err_txt}.",
        f"After recovery, log the real outcome on alert `{alert.id}` so Modulas keeps learning.",
    ]

    verification_checks = [
        f"Confirm `p99_latency_ms` drops cleanly below {max(200.0, base_p99 * 0.4):.0f}ms for 3 consecutive minutes.",
        "Confirm 5xx/429 error rate and request queue depth return to SLO.",
        "Check downstream model/vector/DB saturation metrics remain stable.",
    ]

    rollback_plan = (
        f"If `{best_fix.action}` fails to reduce error rate within {int(est_rec + 60)}s, "
        "revert the config change immediately, enable graceful load shedding / fallback model routing, and escalate."
    )

    return ActionableSolution(
        recommended_action=best_fix.action,
        confidence_pct=confidence,
        estimated_recovery_sec=est_rec,
        traffic_multiplier=traffic_multiplier,
        prechecks=prechecks,
        execution_steps=execution_steps,
        verification_checks=verification_checks,
        do_not_run=do_not_run,
        rollback_plan=rollback_plan,
        simulations=simulations,
    )


def generate_ai_incident(
    index: int,
    profile_id: str | None = None,
    seed: int = 42,
    rng: random.Random | None = None,
) -> tuple[Incident, AIFaultProfile]:
    """Generate a single AI infrastructure incident for fleet simulation."""
    local_rng = rng or random.Random(seed + index)
    if profile_id is None:
        tpl = AI_FAULT_PROFILES[(index - 1) % len(AI_FAULT_PROFILES)]
    else:
        matches = [p for p in AI_FAULT_PROFILES if p.id == profile_id]
        if not matches:
            raise ValueError(f"Unknown AI fault profile '{profile_id}'")
        tpl = matches[0]

    ts = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc) + timedelta(hours=(index - 1) * 6)
    ts_str = ts.strftime("%Y-%m-%dT%H:%M:%SZ")

    p99 = round(tpl.base_p99_ms * local_rng.uniform(0.88, 1.18), 1)
    rps = round(tpl.base_rps * local_rng.uniform(0.90, 1.15), 1)
    err_rate = round(min(0.95, tpl.base_error_rate * local_rng.uniform(0.85, 1.22)), 4)
    extra_val = round(local_rng.uniform(*tpl.extra_metric_range), 3)
    pending = local_rng.randint(85, 420)
    pod = f"{tpl.service}-{local_rng.randint(10, 99)}{chr(local_rng.randint(97, 122))}"

    metrics: dict[str, float] = {
        "p99_latency_ms": p99,
        "rps": rps,
        "error_rate": err_rate,
        tpl.extra_metric_name: extra_val,
    }
    signature = tpl.signature_variants[(index - 1) % len(tpl.signature_variants)]
    logs = [
        line.format(
            ts=ts_str,
            svc=tpl.service,
            pod=pod,
            pending=pending,
            p99=int(p99),
            rps=int(rps),
            extra=extra_val,
        )
        for line in tpl.log_templates
    ]

    attempts: list[FixAttempt] = []
    for action, outcome, reason, sec in tpl.misleading_fixes:
        attempts.append(
            FixAttempt(
                action=action,
                outcome=outcome,  # type: ignore[arg-type]
                reason=reason,
                time_to_apply_sec=sec,
                context_metrics=dict(metrics),
                timestamp=ts + timedelta(seconds=int(sec)),
            )
        )
    attempts.append(
        FixAttempt(
            action=tpl.winning_fix,
            outcome="worked",
            reason=tpl.winning_reason,
            time_to_apply_sec=tpl.winning_time_sec,
            context_metrics=dict(metrics),
            timestamp=ts + timedelta(seconds=int(tpl.winning_time_sec) + 90),
        )
    )

    inc = Incident(
        id=f"SIM-{index:03d}",
        service=tpl.service,
        alert_signature=signature,
        metrics=metrics,
        synthetic_logs=logs,
        root_cause=tpl.root_cause,
        timestamp=ts,
        fix_attempts=attempts,
        archetype=tpl.id,
    )
    return inc, tpl


def _score_triage_step(tpl: AIFaultProfile, result: TriageResult) -> tuple[int, int, float, float]:
    misleading = {action for action, _, _, _ in tpl.misleading_fixes}
    rank = len(result.recommended_fixes) + 1
    for idx, rf in enumerate(result.recommended_fixes, start=1):
        if rf.action == tpl.winning_fix:
            rank = idx
            break

    preceding = result.recommended_fixes[: rank - 1]
    traps_hit = sum(1 for rf in preceding if rf.action in misleading and not rf.demoted)
    avoided = max(0, len(misleading) - traps_hit)

    inv_sec = 45.0 if result.matched_incident_ids else 120.0
    wasted = 0.0
    for rf in preceding:
        if rf.demoted:
            continue
        wasted += rf.estimated_time_to_apply_sec or 100.0
        if rf.action in misleading:
            wasted += 120.0
    esc_sec = 240.0 if rank > len(result.recommended_fixes) else 0.0
    mttr = round(inv_sec + wasted + esc_sec + tpl.winning_time_sec, 1)

    rank_pts = max(0.0, 45.0 - (rank - 1) * 7.5)
    avoid_pts = 30.0 * (avoided / max(len(misleading), 1))
    mttr_pts = 15.0 * max(0.0, min(1.0, (1600.0 - mttr) / 1400.0))
    warn_pts = 5.0 if ({fw.fix_action for fw in result.failure_warnings} & misleading) else 0.0
    rc_pts = 5.0 if result.suspected_root_cause else 0.0
    score = round(min(100.0, max(0.0, rank_pts + avoid_pts + mttr_pts + warn_pts + rc_pts)), 1)
    return rank, avoided, mttr, score


def run_fleet_simulation(
    num_incidents: int = 15,
    seed: int = 42,
) -> FleetSimulationReport:
    """Simulate an AI infrastructure outage stream comparing Baseline vs. Modulas Hindsight Memory."""
    from .agent import ModulasAgent
    from .llm import NullLLMClient

    rng = random.Random(seed)
    names = [p.id for p in AI_FAULT_PROFILES]
    order: list[str] = []
    while len(order) < num_incidents:
        cycle = list(names)
        rng.shuffle(cycle)
        order.extend(cycle)
    order = order[:num_incidents]

    scenarios = [
        generate_ai_incident(index=i + 1, profile_id=pid, rng=rng)
        for i, pid in enumerate(order)
    ]

    agent_off = ModulasAgent(llm_client=NullLLMClient())
    agent_on = ModulasAgent(llm_client=NullLLMClient())

    steps: list[FleetStepMetric] = []
    for idx, (inc, tpl) in enumerate(scenarios, start=1):
        alert = Alert(
            id=inc.id,
            service=inc.service,
            alert_signature=inc.alert_signature,
            metrics=dict(inc.metrics),
            synthetic_logs=list(inc.synthetic_logs),
            timestamp=inc.timestamp,
        )
        res_off = agent_off.triage(alert, memory_enabled=False)
        res_on = agent_on.triage(alert, memory_enabled=True)

        r_off, av_off, mttr_off, sc_off = _score_triage_step(tpl, res_off)
        r_on, av_on, mttr_on, sc_on = _score_triage_step(tpl, res_on)

        agent_on.ingest_incident(inc)

        steps.append(
            FleetStepMetric(
                incident_index=idx,
                incident_id=inc.id,
                archetype=tpl.id,
                service=inc.service,
                winning_fix=tpl.winning_fix,
                rank_baseline=r_off,
                rank_modulas=r_on,
                traps_avoided_baseline=av_off,
                traps_avoided_modulas=av_on,
                mttr_baseline_sec=mttr_off,
                mttr_modulas_sec=mttr_on,
                score_baseline=sc_off,
                score_modulas=sc_on,
            )
        )

    n = max(len(steps), 1)
    avg_mttr_off = sum(s.mttr_baseline_sec for s in steps) / n
    avg_mttr_on = sum(s.mttr_modulas_sec for s in steps) / n
    reduction = ((avg_mttr_off - avg_mttr_on) / avg_mttr_off * 100.0) if avg_mttr_off else 0.0

    return FleetSimulationReport(
        num_incidents=num_incidents,
        steps=steps,
        avg_rank_baseline=round(sum(s.rank_baseline for s in steps) / n, 2),
        avg_rank_modulas=round(sum(s.rank_modulas for s in steps) / n, 2),
        total_traps_avoided_baseline=sum(s.traps_avoided_baseline for s in steps),
        total_traps_avoided_modulas=sum(s.traps_avoided_modulas for s in steps),
        avg_mttr_baseline_sec=round(avg_mttr_off, 1),
        avg_mttr_modulas_sec=round(avg_mttr_on, 1),
        mttr_reduction_pct=round(reduction, 1),
        avg_score_baseline=round(sum(s.score_baseline for s in steps) / n, 1),
        avg_score_modulas=round(sum(s.score_modulas for s in steps) / n, 1),
        synthesized_patches=agent_on.reflect_all(),
    )
