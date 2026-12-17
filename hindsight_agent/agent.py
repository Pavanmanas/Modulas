"""Core Modulas AI Infrastructure Incident Response & Simulation Agent implementation."""

from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from .llm import LLMClient, build_llm_client
from .memory import LocalHindsightBackend, MemoryBackend, build_memory_backend, incident_tags
from .models import (
    Alert,
    FailureWarning,
    FixAttempt,
    Incident,
    RankedFix,
    RunbookPatch,
    TriageResult,
)
from .similarity import (
    TfidfCorpusScorer,
    build_incident_tokens,
    compute_hybrid_similarity,
    extract_log_patterns,
    metric_similarity,
    normalize_tokens,
)
from .simulation import build_actionable_solution

# Explicit scoring coefficients:
# FixScore = 0.45*Similarity + 0.35*SuccessRate - 0.40*FailurePenalty + 0.20*ContextMatch
W_SIMILARITY = 0.45
W_SUCCESS_RATE = 0.35
W_FAILURE_PENALTY = 0.40
W_CONTEXT_MATCH = 0.20

BASELINE_TROUBLESHOOTING_STEPS: list[str] = [
    "Restart GPU inference pods / workers",
    "Scale out inference replicas horizontally",
    "Increase max batch size / request retry limits",
    "Flush prompt / semantic embedding cache",
    "Rollback latest model weights or prompt canary",
    "Apply token rate-limiting, jittered backoff & circuit breaker",
]


def _coerce_alert(alert: Alert | dict[str, Any]) -> Alert:
    if isinstance(alert, Alert):
        return alert
    return Alert.model_validate(alert)


def _coerce_incident(incident: Incident | dict[str, Any]) -> Incident:
    if isinstance(incident, Incident):
        return incident
    return Incident.model_validate(incident)


class ModulasAgent:
    """Modulas: AI-company incident response, simulation, and hindsight memory agent."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        memory_backend: MemoryBackend | None = None,
        min_similarity: float = 0.22,
        top_k_incidents: int = 8,
    ) -> None:
        self._memory: MemoryBackend = (
            memory_backend if memory_backend is not None else LocalHindsightBackend(bank_id="modulas-ai-prod")
        )
        self._seen_alerts: dict[str, Alert] = {}
        self._runbook_patches: dict[str, RunbookPatch] = {}
        self._min_similarity = min_similarity
        self._top_k_incidents = top_k_incidents
        self._llm_client: LLMClient = llm_client if llm_client is not None else build_llm_client()

    @classmethod
    def from_env(
        cls,
        bank_id: str | None = None,
        persist_path: str | None = "data/modulas_memory.json",
    ) -> "ModulasAgent":
        """Create a ModulasAgent wired to Vectorize Hindsight (if configured) + Groq/Gemini LLM."""
        return cls(
            llm_client=build_llm_client(),
            memory_backend=build_memory_backend(bank_id=bank_id, persist_path=persist_path),
        )

    @property
    def incidents(self) -> list[Incident]:
        """Return stored incidents in insertion order."""
        return self._memory.list_incidents()

    @property
    def runbook_patches(self) -> list[RunbookPatch]:
        """Return synthesized runbook patches."""
        return list(self._runbook_patches.values())

    def backend_info(self) -> dict[str, Any]:
        """Return active Modulas Hindsight memory bank and LLM provider diagnostics."""
        return {
            "agent_name": "Modulas",
            "memory_backend": self._memory.backend_name,
            "bank_id": self._memory.bank_id,
            "llm_provider": self._llm_client.provider_name,
            "llm_available": self._llm_client.is_available,
            "incident_count": len(self.incidents),
            "runbook_patch_count": len(self._runbook_patches),
        }

    def get_incident_tags(self, incident_id: str) -> list[str]:
        """Return structured Hindsight tags for an ingested incident."""
        inc = self._memory.get_incident(incident_id)
        return incident_tags(inc) if inc is not None else []

    def approve_runbook_patch(self, patch_id: str) -> RunbookPatch:
        """Mark a synthesized RunbookPatch as approved."""
        patch = self._runbook_patches.get(patch_id)
        if patch is None:
            raise KeyError(f"Unknown patch_id '{patch_id}'")
        updated = patch.model_copy(update={"approval_status": "approved"})
        self._runbook_patches[patch_id] = updated
        return updated

    def reject_runbook_patch(self, patch_id: str) -> RunbookPatch:
        """Mark a synthesized RunbookPatch as rejected."""
        patch = self._runbook_patches.get(patch_id)
        if patch is None:
            raise KeyError(f"Unknown patch_id '{patch_id}'")
        updated = patch.model_copy(update={"approval_status": "rejected"})
        self._runbook_patches[patch_id] = updated
        return updated

    def delete_incident(self, incident_id: str) -> bool:
        """Delete a retained incident by ID from hindsight memory."""
        self._seen_alerts.pop(incident_id, None)
        return self._memory.delete(incident_id)

    def reset_memory(self) -> None:
        """Clear retained incidents, seen alerts, and generated patches."""
        self._memory.clear()
        self._seen_alerts.clear()
        self._runbook_patches.clear()

    def ingest_incident(self, incident: Incident | dict[str, Any]) -> Incident:
        """Store a structured incident and its linked FixAttempt records in hindsight memory."""
        parsed = _coerce_incident(incident)
        # Ensure each fix attempt carries context_metrics if not explicitly populated.
        normalized_attempts: list[FixAttempt] = []
        for attempt in parsed.fix_attempts:
            if not attempt.context_metrics and parsed.metrics:
                normalized_attempts.append(
                    attempt.model_copy(update={"context_metrics": dict(parsed.metrics)})
                )
            else:
                normalized_attempts.append(attempt)
        parsed = parsed.model_copy(update={"fix_attempts": normalized_attempts})

        self._memory.retain(parsed)
        return parsed

    def triage(
        self,
        alert: Alert | dict[str, Any],
        memory_enabled: bool = True,
        traffic_multiplier: float = 1.0,
    ) -> TriageResult:
        """Triage an incoming alert, run remediation simulations, and return a Solution to Perform."""
        parsed_alert = _coerce_alert(alert)
        self._seen_alerts[parsed_alert.id] = parsed_alert

        if not memory_enabled:
            return self._baseline_triage(parsed_alert, traffic_multiplier=traffic_multiplier)

        return self._memory_triage(parsed_alert, traffic_multiplier=traffic_multiplier)

    def simulate(
        self,
        alert: Alert | dict[str, Any],
        memory_enabled: bool = True,
        traffic_multiplier: float = 1.0,
    ) -> TriageResult:
        """Run a stress simulation for an alert under the given traffic multiplier."""
        return self.triage(
            alert=alert,
            memory_enabled=memory_enabled,
            traffic_multiplier=traffic_multiplier,
        )

    def _baseline_triage(
        self,
        alert: Alert,
        traffic_multiplier: float = 1.0,
    ) -> TriageResult:
        """Generic AI-infra troubleshooting order with zero historical lookup or failure penalties."""
        candidates = list(alert.candidate_actions or BASELINE_TROUBLESHOOTING_STEPS)
        ranked: list[RankedFix] = []
        total = max(len(candidates), 1)
        for idx, action in enumerate(candidates):
            naive_prior = round(max(0.05, 0.50 - (idx * (0.40 / total))), 4)
            ranked.append(
                RankedFix(
                    action=action,
                    fix_score=naive_prior,
                    similarity=0.0,
                    success_rate=0.0,
                    failure_penalty=0.0,
                    context_match=0.0,
                    source_incident_ids=[],
                    estimated_time_to_apply_sec=90.0 + (idx * 30.0),
                    demoted=False,
                    failure_warning=None,
                    rationale="Generic baseline troubleshooting step (memory disabled).",
                )
            )

        solution = build_actionable_solution(
            alert=alert,
            ranked_fixes=ranked,
            suspected_root_cause=None,
            memory_enabled=False,
            traffic_multiplier=traffic_multiplier,
        )

        return TriageResult(
            alert_id=alert.id,
            service=alert.service,
            memory_enabled=False,
            matched_incident_ids=[],
            recommended_fixes=ranked,
            failure_warnings=[],
            baseline_steps=list(candidates),
            suspected_root_cause=None,
            summary=(
                f"Baseline triage for {alert.service} ({alert.alert_signature}): "
                f"returning {len(ranked)} generic AI-infra SRE steps without historical memory."
            ),
            solution=solution,
        )

    def _retrieve_similar_incidents(self, alert: Alert) -> list[tuple[Incident, float]]:
        """Retrieve and score historical incidents using hybrid lexical + TF-IDF similarity."""
        stored = self.incidents
        if not stored:
            return []

        # Also query Hindsight recall() for tag/bank-aware memory retrieval
        _ = self._memory.recall(
            query=f"{alert.service} {alert.alert_signature}",
            tags=[f"service:{alert.service}"],
            limit=self._top_k_incidents,
        )

        corpus_docs = [
            build_incident_tokens(inc.service, inc.alert_signature, inc.synthetic_logs)
            for inc in stored
        ]
        corpus_docs.append(
            build_incident_tokens(alert.service, alert.alert_signature, alert.synthetic_logs)
        )
        scorer = TfidfCorpusScorer(corpus_docs)

        scored: list[tuple[Incident, float]] = []
        for inc in stored:
            sim = compute_hybrid_similarity(
                query_service=alert.service,
                query_signature=alert.alert_signature,
                query_logs=alert.synthetic_logs,
                doc_service=inc.service,
                doc_signature=inc.alert_signature,
                doc_logs=inc.synthetic_logs,
                scorer=scorer,
            )
            if sim >= self._min_similarity:
                scored.append((inc, sim))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[: self._top_k_incidents]

    def _memory_triage(
        self,
        alert: Alert,
        traffic_multiplier: float = 1.0,
    ) -> TriageResult:
        """Retrieve similar incidents, compute FixScore, simulate outcomes, and return solution."""
        matches = self._retrieve_similar_incidents(alert)
        if not matches:
            baseline = self._baseline_triage(alert, traffic_multiplier=traffic_multiplier)
            return baseline.model_copy(
                update={
                    "memory_enabled": True,
                    "summary": (
                        f"Modulas triage for {alert.service} ({alert.alert_signature}): "
                        "no matching prior incidents found yet (cold start); using simulated baseline steps."
                    ),
                }
            )

        # Gather all historical fix attempts grouped by canonical action name
        attempts_by_action: dict[str, list[tuple[Incident, float, FixAttempt]]] = defaultdict(list)
        for inc, sim in matches:
            for attempt in inc.fix_attempts:
                attempts_by_action[attempt.action].append((inc, sim, attempt))

        # Include any explicit candidate_actions not yet seen in history
        if alert.candidate_actions:
            for action in alert.candidate_actions:
                attempts_by_action.setdefault(action, [])

        ranked_fixes: list[RankedFix] = []
        warnings: list[FailureWarning] = []

        for action, evidence in attempts_by_action.items():
            ranked = self._score_candidate_action(alert, action, evidence, matches)
            ranked_fixes.append(ranked)
            if ranked.failure_warning is not None:
                warnings.append(ranked.failure_warning)

        # Optionally include unseen baseline steps below historical evidence if not already present
        existing_actions = {rf.action for rf in ranked_fixes}
        for idx, step in enumerate(BASELINE_TROUBLESHOOTING_STEPS):
            if step not in existing_actions:
                ranked_fixes.append(
                    RankedFix(
                        action=step,
                        fix_score=round(0.18 - idx * 0.02, 6),
                        similarity=0.0,
                        success_rate=0.0,
                        failure_penalty=0.0,
                        context_match=0.0,
                        source_incident_ids=[],
                        estimated_time_to_apply_sec=90.0 + idx * 30.0,
                        demoted=False,
                        failure_warning=None,
                        rationale="Untested baseline fallback action.",
                    )
                )

        ranked_fixes.sort(
            key=lambda rf: (rf.fix_score, rf.success_rate, -rf.failure_penalty),
            reverse=True,
        )
        warnings.sort(key=lambda w: (w.previous_outcome == "regressed", w.context_similarity), reverse=True)

        top_inc, top_sim = matches[0]
        matched_ids = [inc.id for inc, _ in matches]
        top_fix = ranked_fixes[0] if ranked_fixes else None

        summary = (
            f"Memory-enabled triage for {alert.service} ({alert.alert_signature}): "
            f"matched {len(matches)} incident(s) (top={top_inc.id}, sim={top_sim:.2f}). "
        )
        if top_fix:
            summary += f"Top fix: '{top_fix.action}' (FixScore={top_fix.fix_score:.3f}). "
        if warnings:
            summary += f"Demoted {len(warnings)} risky/failed fix(es) with failure warnings."

        solution = build_actionable_solution(
            alert=alert,
            ranked_fixes=ranked_fixes,
            suspected_root_cause=top_inc.root_cause,
            memory_enabled=True,
            traffic_multiplier=traffic_multiplier,
        )

        return TriageResult(
            alert_id=alert.id,
            service=alert.service,
            memory_enabled=True,
            matched_incident_ids=matched_ids,
            recommended_fixes=ranked_fixes,
            failure_warnings=warnings,
            baseline_steps=list(BASELINE_TROUBLESHOOTING_STEPS),
            suspected_root_cause=top_inc.root_cause,
            summary=summary.strip(),
            solution=solution,
        )

    def _score_candidate_action(
        self,
        alert: Alert,
        action: str,
        evidence: list[tuple[Incident, float, FixAttempt]],
        matches: list[tuple[Incident, float]],
    ) -> RankedFix:
        """Compute FixScore = 0.45*Sim + 0.35*SuccessRate - 0.40*FailurePenalty + 0.20*ContextMatch."""
        if not evidence:
            # Explicit candidate action with zero prior attempts in matching incidents
            top_sim = matches[0][1] if matches else 0.0
            base_sim = round(0.35 * top_sim, 6)
            score = round(W_SIMILARITY * base_sim, 6)
            return RankedFix(
                action=action,
                fix_score=score,
                similarity=base_sim,
                success_rate=0.0,
                failure_penalty=0.0,
                context_match=0.0,
                source_incident_ids=[],
                estimated_time_to_apply_sec=120.0,
                demoted=False,
                failure_warning=None,
                rationale="Candidate action without historical attempt outcomes.",
            )

        sim_values = [sim for _, sim, _ in evidence]
        action_similarity = max(sim_values)

        worked_items: list[tuple[Incident, float, FixAttempt, float]] = []
        failed_items: list[tuple[Incident, float, FixAttempt, float]] = []
        total_weight = 0.0
        worked_weight = 0.0

        for inc, sim, attempt in evidence:
            ctx_metrics = attempt.context_metrics or inc.metrics
            ctx_sim = metric_similarity(alert.metrics, ctx_metrics)
            weight = max(sim, 0.05)
            total_weight += weight
            if attempt.outcome == "worked":
                worked_weight += weight
                worked_items.append((inc, sim, attempt, ctx_sim))
            else:
                failed_items.append((inc, sim, attempt, ctx_sim))

        success_rate = (worked_weight / total_weight) if total_weight > 0.0 else 0.0
        context_match = max((ctx_sim for _, _, _, ctx_sim in worked_items), default=0.0)

        failure_penalty = 0.0
        failure_warning: FailureWarning | None = None
        demoted = False

        if failed_items:
            fail_ratio = len(failed_items) / len(evidence)
            worst_penalty = 0.0
            best_warning_item: tuple[Incident, float, FixAttempt, float] | None = None
            best_warning_rank = -1.0

            for inc, sim, attempt, ctx_sim in failed_items:
                severity = 1.25 if attempt.outcome == "regressed" else 1.0
                # Amplify penalty when current alert metrics resemble the failure context
                candidate_pen = severity * (0.50 + 0.50 * ctx_sim) * (0.65 + 0.35 * fail_ratio)
                if candidate_pen > worst_penalty:
                    worst_penalty = candidate_pen
                warning_rank = ctx_sim + (0.25 if attempt.outcome == "regressed" else 0.0)
                if warning_rank > best_warning_rank:
                    best_warning_rank = warning_rank
                    best_warning_item = (inc, sim, attempt, ctx_sim)

            failure_penalty = min(1.0, worst_penalty)
            demoted = failure_penalty >= 0.35

            assert best_warning_item is not None
            w_inc, _, w_attempt, w_ctx_sim = best_warning_item
            has_regression = any(att.outcome == "regressed" for _, _, att, _ in failed_items)
            failure_warning = FailureWarning(
                fix_action=action,
                previous_outcome="regressed" if has_regression else "failed",
                reason=w_attempt.reason,
                failed_under_context=dict(w_attempt.context_metrics or w_inc.metrics),
                context_similarity=round(w_ctx_sim, 4),
                occurrences=len(failed_items),
                incident_ids=sorted({inc.id for inc, _, _, _ in failed_items}),
            )

        fix_score = (
            (W_SIMILARITY * action_similarity)
            + (W_SUCCESS_RATE * success_rate)
            - (W_FAILURE_PENALTY * failure_penalty)
            + (W_CONTEXT_MATCH * context_match)
        )

        avg_apply_sec = sum(att.time_to_apply_sec for _, _, att in evidence) / len(evidence)
        source_ids = sorted({inc.id for inc, _, _ in evidence})

        rationale_parts = [
            f"Matched {len(evidence)} historical attempt(s) across {', '.join(source_ids)}",
            f"worked={len(worked_items)}, failed/regressed={len(failed_items)}",
        ]
        if failure_warning is not None:
            rationale_parts.append(f"DEMOTED ({failure_warning.previous_outcome}): {failure_warning.reason}")

        return RankedFix(
            action=action,
            fix_score=round(fix_score, 6),
            similarity=round(action_similarity, 6),
            success_rate=round(success_rate, 6),
            failure_penalty=round(failure_penalty, 6),
            context_match=round(context_match, 6),
            source_incident_ids=source_ids,
            estimated_time_to_apply_sec=round(avg_apply_sec, 1),
            demoted=demoted,
            failure_warning=failure_warning,
            rationale="; ".join(rationale_parts),
        )

    def record_outcome(
        self,
        alert_id: str,
        fix_action: str,
        outcome: str,
        reason: str,
        time_to_apply_sec: float = 120.0,
    ) -> Incident:
        """Update hindsight memory in real time so subsequent triage() calls react immediately."""
        if outcome not in ("worked", "failed", "regressed"):
            raise ValueError(f"Invalid outcome '{outcome}'. Expected 'worked', 'failed', or 'regressed'.")

        existing = self._memory.get_incident(alert_id)
        if existing is None:
            seen_alert = self._seen_alerts.get(alert_id)
            if seen_alert is None:
                raise KeyError(
                    f"Unknown alert_id '{alert_id}'. Call triage() or ingest_incident() first."
                )
            existing = Incident(
                id=seen_alert.id,
                service=seen_alert.service,
                alert_signature=seen_alert.alert_signature,
                metrics=dict(seen_alert.metrics),
                synthetic_logs=list(seen_alert.synthetic_logs),
                root_cause=reason if outcome == "worked" else "Under investigation",
                timestamp=seen_alert.timestamp,
                fix_attempts=[],
            )
            self.ingest_incident(existing)

        attempt = FixAttempt(
            action=fix_action,
            outcome=outcome,  # type: ignore[arg-type]
            reason=reason,
            time_to_apply_sec=time_to_apply_sec,
            context_metrics=dict(existing.metrics),
            timestamp=datetime.now(timezone.utc),
        )
        updated_attempts = [*existing.fix_attempts, attempt]
        updated_root_cause = existing.root_cause
        if outcome == "worked" and existing.root_cause in ("Unknown / under investigation", "Under investigation"):
            updated_root_cause = f"Resolved via {fix_action}: {reason}"

        updated = existing.model_copy(
            update={
                "fix_attempts": updated_attempts,
                "root_cause": updated_root_cause,
            }
        )
        # Re-retain using document_id=alert_id so Hindsight replaces instead of duplicating
        self._memory.retain(updated)
        return updated

    def reflect(self, service_or_pattern: str = "*") -> RunbookPatch | None:
        """Scan accumulated incidents; when k >= 2 similar incidents or repeated failures occur,
        synthesize a structured RunbookPatch ready for approval.
        """
        matching = self._select_incidents_for_reflection(service_or_pattern)
        if not matching:
            return None

        # Aggregate fix outcomes and incident clusters
        clusters = self._cluster_incidents(matching)
        # Pick the primary cluster matching the trigger criteria (k >= 2 or repeated fix failure)
        target_cluster: list[Incident] | None = None
        for cluster in sorted(clusters, key=len, reverse=True):
            if len(cluster) >= 2 or self._has_repeated_failure(cluster):
                target_cluster = cluster
                break

        if target_cluster is None:
            # Also check across all matching incidents combined for repeated failures
            if self._has_repeated_failure(matching) or len(matching) >= 2:
                target_cluster = matching
            else:
                return None

        return self._build_runbook_patch(service_or_pattern, target_cluster)

    def reflect_all(self) -> list[RunbookPatch]:
        """Generate RunbookPatches across all recurring incident clusters in memory."""
        stored = self.incidents
        if not stored:
            return []
        clusters = self._cluster_incidents(stored)
        patches: list[RunbookPatch] = []
        for cluster in clusters:
            if len(cluster) >= 2 or self._has_repeated_failure(cluster):
                label = f"{cluster[0].service}::{cluster[0].alert_signature}"
                patches.append(self._build_runbook_patch(label, cluster))
        return patches

    def _select_incidents_for_reflection(self, service_or_pattern: str) -> list[Incident]:
        query = service_or_pattern.strip()
        if query in ("", "*", "all", "ALL"):
            return self.incidents

        q_lower = query.lower()
        q_tokens = set(normalize_tokens(query))
        selected: list[Incident] = []
        for inc in self.incidents:
            haystack = " ".join(
                [inc.service, inc.alert_signature, inc.root_cause, inc.archetype or ""]
            ).lower()
            if q_lower in haystack:
                selected.append(inc)
                continue
            inc_tokens = set(normalize_tokens(haystack))
            if q_tokens and (len(q_tokens & inc_tokens) / len(q_tokens)) >= 0.5:
                selected.append(inc)
        return selected

    def _cluster_incidents(self, incidents: list[Incident]) -> list[list[Incident]]:
        """Group incidents into coherent clusters using archetype/similarity."""
        if not incidents:
            return []
        corpus = [
            build_incident_tokens(inc.service, inc.alert_signature, inc.synthetic_logs)
            for inc in incidents
        ]
        scorer = TfidfCorpusScorer(corpus)
        clusters: list[list[Incident]] = []
        for inc in incidents:
            placed = False
            for cluster in clusters:
                rep = cluster[0]
                if inc.archetype and rep.archetype and inc.archetype == rep.archetype:
                    cluster.append(inc)
                    placed = True
                    break
                sim = compute_hybrid_similarity(
                    query_service=inc.service,
                    query_signature=inc.alert_signature,
                    query_logs=inc.synthetic_logs,
                    doc_service=rep.service,
                    doc_signature=rep.alert_signature,
                    doc_logs=rep.synthetic_logs,
                    scorer=scorer,
                )
                if sim >= 0.45:
                    cluster.append(inc)
                    placed = True
                    break
            if not placed:
                clusters.append([inc])
        return clusters

    @staticmethod
    def _has_repeated_failure(incidents: list[Incident]) -> bool:
        fail_counts: dict[str, int] = defaultdict(int)
        for inc in incidents:
            for att in inc.fix_attempts:
                if att.outcome in ("failed", "regressed"):
                    fail_counts[att.action] += 1
        return any(count >= 2 for count in fail_counts.values())

    def _build_runbook_patch(
        self,
        service_or_pattern: str,
        cluster: list[Incident],
    ) -> RunbookPatch:
        action_stats: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "worked": 0,
                "failed": 0,
                "regressed": 0,
                "reasons": [],
                "apply_times": [],
                "contexts": [],
            }
        )
        metric_peaks: dict[str, list[float]] = defaultdict(list)
        all_log_patterns: set[str] = set()
        root_causes: list[str] = []

        for inc in cluster:
            for k, v in inc.metrics.items():
                metric_peaks[k].append(v)
            all_log_patterns.update(extract_log_patterns(inc.synthetic_logs))
            if inc.root_cause and inc.root_cause not in root_causes:
                root_causes.append(inc.root_cause)
            for att in inc.fix_attempts:
                st = action_stats[att.action]
                st[att.outcome] += 1
                st["reasons"].append(att.reason)
                st["apply_times"].append(att.time_to_apply_sec)
                if att.context_metrics:
                    st["contexts"].append(att.context_metrics)

        # Build added_prechecks from recurring metrics & log patterns
        added_prechecks: list[str] = []
        services_str = ", ".join(sorted({inc.service for inc in cluster}))
        if "kv_cache_usage_pct" in metric_peaks or "gpu_vram_utilization" in metric_peaks:
            key = "kv_cache_usage_pct" if "kv_cache_usage_pct" in metric_peaks else "gpu_vram_utilization"
            avg_gpu = sum(metric_peaks[key]) / len(metric_peaks[key])
            added_prechecks.append(
                f"Inspect GPU VRAM / KV-cache saturation ({key} avg: {avg_gpu:.2f}) on {services_str} before scaling batch sizes."
            )
        if "retry_amplification" in metric_peaks:
            avg_amp = sum(metric_peaks["retry_amplification"]) / len(metric_peaks["retry_amplification"])
            added_prechecks.append(
                f"Check upstream LLM retry amplification ratio (avg: {avg_amp:.2f}x) and org TPM quota headroom."
            )
        if "db_pool_utilization" in metric_peaks:
            avg_pool = sum(metric_peaks["db_pool_utilization"]) / len(metric_peaks["db_pool_utilization"])
            added_prechecks.append(
                f"Check DB connection pool utilization on {services_str} "
                f"(historical incident avg: {avg_pool:.2f}) before altering pool limits."
            )
        if "p99_latency_ms" in metric_peaks:
            avg_p99 = sum(metric_peaks["p99_latency_ms"]) / len(metric_peaks["p99_latency_ms"])
            added_prechecks.append(
                f"Verify p99 latency baseline vs spike (observed avg {avg_p99:.0f} ms) and correlate with RPS/error rate."
            )
        if "kafka_lag" in metric_peaks:
            avg_lag = sum(metric_peaks["kafka_lag"]) / len(metric_peaks["kafka_lag"])
            added_prechecks.append(
                f"Inspect consumer group lag per partition (observed avg {avg_lag:.0f} msgs) before triggering rebalances."
            )
        if "cache_hit_ratio" in metric_peaks:
            avg_hit = sum(metric_peaks["cache_hit_ratio"]) / len(metric_peaks["cache_hit_ratio"])
            added_prechecks.append(
                f"Confirm cache hit ratio degradation (observed avg {avg_hit:.2f}) and hot-key lock contention."
            )
        if all_log_patterns:
            # Prefer high-signal error codes / exception markers (e.g. containing '_' or 'error'/'exception'/'timeout')
            high_signal = sorted(
                (p for p in all_log_patterns if "_" in p or any(k in p for k in ("error", "exception", "timeout", "lag", "exhausted", "storm", "stampede", "regression", "503", "500", "504"))),
            )
            sample_patterns = ", ".join((high_signal or sorted(all_log_patterns))[:5])
            added_prechecks.append(
                f"Grep service logs for recurring error signatures: {sample_patterns}."
            )
        if not added_prechecks:
            added_prechecks.append(
                f"Verify active load metrics and error logs across {services_str} prior to remediation."
            )

        # Recommended fix order: actions with net positive success, sorted by success rate & speed
        viable_actions: list[tuple[float, float, str]] = []
        avoid_actions: list[str] = []

        for action, st in action_stats.items():
            worked = st["worked"]
            failed = st["failed"]
            regressed = st["regressed"]
            total = worked + failed + regressed
            bad = failed + regressed
            avg_time = sum(st["apply_times"]) / len(st["apply_times"]) if st["apply_times"] else 120.0

            if worked > 0 and regressed == 0 and worked >= bad:
                win_rate = worked / total
                viable_actions.append((win_rate, -avg_time, action))
            elif bad > 0:
                latest_reason = st["reasons"][-1]
                tag = "REGRESSED" if regressed > 0 else "FAILED"
                avoid_actions.append(
                    f"{action} [{tag} {bad}x/{total}x] — {latest_reason}"
                )

        viable_actions.sort(reverse=True)
        recommended_fix_order = [action for _, _, action in viable_actions]

        # Deterministic rationale with optional LLM enrichment
        supporting_ids = [inc.id for inc in cluster]
        deterministic_rationale = (
            f"Synthesized from k={len(cluster)} similar incidents ({', '.join(supporting_ids)}) "
            f"on {services_str}. Root causes observed: {'; '.join(root_causes[:3])}. "
            f"Promoted {len(recommended_fix_order)} proven remediation(s) and flagged "
            f"{len(avoid_actions)} repeatedly failing/regressing action(s) to avoid."
        )

        rationale = deterministic_rationale
        bank_reflection = self._memory.reflect(
            query=f"Summarize recurring failures and winning fixes for {service_or_pattern}",
            mission=(
                "Form engineering observations on which incident remediations worked, "
                "which fixes failed or regressed under load, and what prechecks to add."
            ),
        )
        if bank_reflection:
            rationale = f"{deterministic_rationale} [Hindsight Bank Insight: {bank_reflection}]"
        elif self._llm_client.is_available:
            prompt = (
                "Summarize a concise 2-sentence engineering postmortem rationale for a runbook update.\n"
                f"Pattern: {service_or_pattern}\n"
                f"Incidents ({len(cluster)}): {', '.join(supporting_ids)}\n"
                f"Root causes: {'; '.join(root_causes)}\n"
                f"Recommended fixes: {recommended_fix_order}\n"
                f"Avoid actions: {avoid_actions}\n"
            )
            llm_text = self._llm_client.synthesize(prompt)
            if llm_text:
                rationale = llm_text

        diff_lines = [
            f"--- runbooks/{services_str.replace(', ', '_')}.md (current)",
            f"+++ runbooks/{services_str.replace(', ', '_')}.md (proposed patch)",
            "@@ -1,6 +1,18 @@",
            "+## Prechecks (Added via Hindsight Reflection)",
        ]
        for chk in added_prechecks:
            diff_lines.append(f"+ - [ ] {chk}")
        diff_lines.append("+## Recommended Fix Order")
        for idx, fix in enumerate(recommended_fix_order, start=1):
            diff_lines.append(f"+ {idx}. {fix}")
        if avoid_actions:
            diff_lines.append("+## Actions to Avoid (Failed / Regressed)")
            for avoid in avoid_actions:
                diff_lines.append(f"+ - [AVOID] {avoid}")
        diff_lines.append(f"+## Rationale: {rationale}")

        patch_id = f"patch-{uuid.uuid4().hex[:8]}"
        patch = RunbookPatch(
            patch_id=patch_id,
            service_or_pattern=service_or_pattern,
            incident_count=len(cluster),
            supporting_incident_ids=supporting_ids,
            added_prechecks=added_prechecks,
            recommended_fix_order=recommended_fix_order,
            avoid_actions=avoid_actions,
            rationale=rationale,
            approval_status="pending_approval",
            diff_text="\n".join(diff_lines),
        )
        self._runbook_patches[patch_id] = patch
        return patch


# Backward-compatible alias
IncidentResponseAgent = ModulasAgent
