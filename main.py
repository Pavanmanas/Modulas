"""Production CLI for Modulas — AI Infrastructure Incident Response & Simulation Agent."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import uvicorn

from hindsight_agent import (
    Alert,
    FixAttempt,
    Incident,
    ModulasAgent,
    TriageResult,
    run_fleet_simulation,
)


def _parse_metrics(items: list[str] | None) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if not items:
        return metrics
    for raw in items:
        for pair in raw.split(","):
            if "=" not in pair:
                continue
            key, val = pair.split("=", 1)
            key = key.strip()
            try:
                metrics[key] = float(val.strip())
            except ValueError:
                raise SystemExit(f"Invalid metric '{pair}'. Expected numeric key=value format.")
    return metrics


def _print_triage_and_solution(result: TriageResult) -> None:
    print(f"Alert ID : {result.alert_id}")
    print(f"Service  : {result.service}")
    print(f"Memory   : {'ON (Modulas Hindsight)' if result.memory_enabled else 'OFF (generic baseline)'}")
    if result.matched_incident_ids:
        print(f"Matched  : {', '.join(result.matched_incident_ids)}")
    if result.suspected_root_cause:
        print(f"Suspected Root Cause: {result.suspected_root_cause}")

    if result.solution:
        sol = result.solution
        print("\n=== MODULAS RECOMMENDED SOLUTION TO PERFORM ===")
        print(f"Action     : {sol.recommended_action}")
        print(
            f"Confidence : {sol.confidence_pct}% | Est. Recovery: {sol.estimated_recovery_sec}s | "
            f"Simulated Load: {sol.traffic_multiplier}x"
        )
        print("Pre-checks:")
        for chk in sol.prechecks:
            print(f"  - {chk}")
        print("Execution Steps:")
        for idx, step in enumerate(sol.execution_steps, start=1):
            print(f"  {idx}. {step}")
        if sol.do_not_run:
            print("Do Not Run (Regression Traps):")
            for bad in sol.do_not_run:
                print(f"  [AVOID] {bad}")
        print(f"Rollback Plan: {sol.rollback_plan}")

    print("\nCandidate Simulation & Rankings:")
    for idx, rf in enumerate(result.recommended_fixes, start=1):
        flag = " [DEMOTED]" if rf.demoted else ""
        print(
            f"  {idx}. {rf.action}{flag} "
            f"(Score={rf.fix_score:+.3f} | Sim={rf.similarity:.2f}, "
            f"Success={rf.success_rate:.2f}, FailureRisk={rf.failure_penalty:.2f}, LoadMatch={rf.context_match:.2f})"
        )
        if rf.failure_warning:
            fw = rf.failure_warning
            print(f"     WARNING [{fw.previous_outcome.upper()} {fw.occurrences}x]: {fw.reason}")


def _cmd_serve(args: argparse.Namespace) -> None:
    print(f"Starting Modulas Web UI & API on http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    uvicorn.run("api.server:app", host=args.host, port=args.port, reload=args.reload)


def _cmd_status(agent: ModulasAgent) -> None:
    info = agent.backend_info()
    print("Modulas Agent Status")
    print(f"  Agent              : {info['agent_name']}")
    print(f"  Memory Backend     : {info['memory_backend']}")
    print(f"  Memory Bank ID     : {info['bank_id']}")
    print(f"  LLM Provider       : {info['llm_provider']} (active={info['llm_available']})")
    print(f"  Stored Incidents   : {info['incident_count']}")
    print(f"  Runbook Patches    : {info['runbook_patch_count']}")


def _cmd_ingest(agent: ModulasAgent, args: argparse.Namespace) -> None:
    if args.json_file:
        payload = json.loads(Path(args.json_file).read_text(encoding="utf-8"))
        items = payload if isinstance(payload, list) else [payload]
        for item in items:
            inc = agent.ingest_incident(item)
            print(f"Saved incident {inc.id} ({inc.service}: {inc.alert_signature})")
        return

    if not (args.service and args.signature and args.root_cause and args.action and args.outcome and args.reason):
        raise SystemExit(
            "Provide either --json-file or all required flags: "
            "--service, --signature, --root-cause, --action, --outcome, --reason."
        )

    inc_id = args.id or f"INC-{uuid.uuid4().hex[:8].upper()}"
    incident = Incident(
        id=inc_id,
        service=args.service,
        alert_signature=args.signature,
        root_cause=args.root_cause,
        metrics=_parse_metrics(args.metrics),
        synthetic_logs=args.log or [],
        timestamp=datetime.now(timezone.utc),
        fix_attempts=[
            FixAttempt(
                action=args.action,
                outcome=args.outcome,
                reason=args.reason,
                time_to_apply_sec=args.apply_sec,
            )
        ],
    )
    saved = agent.ingest_incident(incident)
    print(f"Saved incident {saved.id} to Modulas bank '{agent.backend_info()['bank_id']}'.")


def _cmd_triage(agent: ModulasAgent, args: argparse.Namespace) -> None:
    alert_id = args.id or f"ALT-{uuid.uuid4().hex[:8].upper()}"
    alert = Alert(
        id=alert_id,
        service=args.service,
        alert_signature=args.signature,
        metrics=_parse_metrics(args.metrics),
        synthetic_logs=args.log or [],
        candidate_actions=args.candidate or None,
        timestamp=datetime.now(timezone.utc),
    )
    result = agent.triage(
        alert,
        memory_enabled=not args.no_memory,
        traffic_multiplier=args.traffic_multiplier,
    )
    _print_triage_and_solution(result)


def _cmd_simulate(agent: ModulasAgent, args: argparse.Namespace) -> None:
    if args.fleet:
        report = run_fleet_simulation(num_incidents=args.fleet, seed=args.seed)
        print(f"=== MODULAS AI FLEET SIMULATION ({report.num_incidents} incidents) ===")
        print(f"  Avg Winning Fix Rank : Baseline={report.avg_rank_baseline} -> Modulas={report.avg_rank_modulas}")
        print(
            f"  Traps Avoided        : Baseline={report.total_traps_avoided_baseline} -> "
            f"Modulas={report.total_traps_avoided_modulas}"
        )
        print(
            f"  Avg Simulated MTTR   : Baseline={report.avg_mttr_baseline_sec}s -> "
            f"Modulas={report.avg_mttr_modulas_sec}s ({report.mttr_reduction_pct}% faster)"
        )
        print(f"  Avg Rubric Score     : Baseline={report.avg_score_baseline} -> Modulas={report.avg_score_modulas}")
        return

    if not (args.service and args.signature):
        raise SystemExit("Provide --fleet N, or both --service and --signature for single-alert simulation.")

    alert = Alert(
        id=args.id or f"SIM-{uuid.uuid4().hex[:8].upper()}",
        service=args.service,
        alert_signature=args.signature,
        metrics=_parse_metrics(args.metrics),
        synthetic_logs=args.log or [],
        candidate_actions=args.candidate or None,
        timestamp=datetime.now(timezone.utc),
    )
    result = agent.simulate(
        alert,
        memory_enabled=not args.no_memory,
        traffic_multiplier=args.traffic_multiplier,
    )
    _print_triage_and_solution(result)


def _cmd_outcome(agent: ModulasAgent, args: argparse.Namespace) -> None:
    updated = agent.record_outcome(
        alert_id=args.alert_id,
        fix_action=args.action,
        outcome=args.outcome,
        reason=args.reason,
        time_to_apply_sec=args.apply_sec,
    )
    print(f"Recorded '{args.outcome}' for '{args.action}' on incident {updated.id}.")


def _cmd_reflect(agent: ModulasAgent, args: argparse.Namespace) -> None:
    if args.pattern in ("*", "all", "ALL"):
        patches = agent.reflect_all()
    else:
        patch = agent.reflect(args.pattern)
        patches = [patch] if patch else []

    if not patches:
        print("No runbook updates generated yet (requires at least 2 similar incidents or repeated fix failures).")
        return

    for p in patches:
        print(f"\n[{p.patch_id}] {p.service_or_pattern} (k={p.incident_count}, status={p.approval_status})")
        print(p.diff_text)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modulas",
        description=(
            "Modulas — AI Infrastructure Incident Response & Simulation Agent. "
            "Simulates fixes under load, blocks prior regressions with Hindsight memory, "
            "and provides a step-by-step solution to perform."
        ),
    )
    parser.add_argument(
        "--bank-id",
        default=None,
        help="Optional Hindsight memory bank ID (defaults to HINDSIGHT_BANK_ID or 'modulas-ai-prod').",
    )
    parser.add_argument(
        "--store-path",
        default="data/modulas_memory.json",
        help="Local JSON persistence file path when using local storage (default: data/modulas_memory.json).",
    )

    sub = parser.add_subparsers(dest="command", title="Commands")

    p_serve = sub.add_parser("serve", help="Start the Modulas Web UI and REST API server.")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host address (default: 127.0.0.1).")
    p_serve.add_argument("--port", type=int, default=8090, help="Port to listen on (default: 8090).")
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development.")

    sub.add_parser("status", help="Show active Modulas memory bank, LLM provider, and stored incident count.")

    p_triage = sub.add_parser("triage", help="Analyze an active alert, run simulations, and print the solution to perform.")
    p_triage.add_argument("--id", default=None, help="Optional alert/ticket ID (auto-generated if omitted).")
    p_triage.add_argument("--service", required=True, help="Affected AI service or worker name.")
    p_triage.add_argument("--signature", required=True, help="Short alert title or symptom description.")
    p_triage.add_argument(
        "--metrics",
        action="append",
        help="Telemetry metrics as key=value (e.g. p99_latency_ms=2600,kv_cache_usage_pct=0.96,rps=450).",
    )
    p_triage.add_argument("--log", action="append", help="Recent error log line (repeatable).")
    p_triage.add_argument("--candidate", action="append", help="Custom fix action to simulate and rank (repeatable).")
    p_triage.add_argument(
        "--traffic-multiplier",
        type=float,
        default=1.0,
        help="Traffic load multiplier for simulation (default: 1.0).",
    )
    p_triage.add_argument(
        "--no-memory",
        action="store_true",
        help="Ignore past incidents and return generic AI-infra baseline troubleshooting steps only.",
    )

    p_sim = sub.add_parser("simulate", help="Run single-alert stress simulations or an AI fleet learning simulation.")
    p_sim.add_argument("--fleet", type=int, default=None, help="Simulate N AI infrastructure incidents (e.g. 15) comparing Baseline vs Modulas.")
    p_sim.add_argument("--seed", type=int, default=42, help="Random seed for fleet simulation (default: 42).")
    p_sim.add_argument("--id", default=None, help="Optional alert ID for single-alert simulation.")
    p_sim.add_argument("--service", default=None, help="AI service name for single-alert simulation.")
    p_sim.add_argument("--signature", default=None, help="Alert symptom for single-alert simulation.")
    p_sim.add_argument("--metrics", action="append", help="Simulated metrics as key=value.")
    p_sim.add_argument("--log", action="append", help="Simulated error log line (repeatable).")
    p_sim.add_argument("--candidate", action="append", help="Candidate fix to simulate (repeatable).")
    p_sim.add_argument("--traffic-multiplier", type=float, default=1.5, help="Stress load multiplier (default: 1.5).")
    p_sim.add_argument("--no-memory", action="store_true", help="Disable Hindsight memory during simulation.")

    p_ingest = sub.add_parser("ingest", help="Record a resolved past incident or import a JSON postmortem.")
    p_ingest.add_argument("--json-file", default=None, help="Path to a JSON incident object or list of incidents.")
    p_ingest.add_argument("--id", default=None, help="Incident ID (auto-generated if omitted; reuses existing ID to update).")
    p_ingest.add_argument("--service", help="Affected AI service name.")
    p_ingest.add_argument("--signature", help="Alert summary or symptom.")
    p_ingest.add_argument("--root-cause", help="Confirmed root cause of the incident.")
    p_ingest.add_argument("--action", help="Remediation action that was attempted.")
    p_ingest.add_argument(
        "--outcome",
        choices=["worked", "failed", "regressed"],
        help="Result of the fix: 'worked', 'failed', or 'regressed'.",
    )
    p_ingest.add_argument("--reason", help="Why the fix worked, failed, or regressed.")
    p_ingest.add_argument("--apply-sec", type=float, default=120.0, help="Seconds spent applying the fix (default: 120).")
    p_ingest.add_argument("--metrics", action="append", help="Metrics observed during the incident (key=value).")
    p_ingest.add_argument("--log", action="append", help="Representative error log line (repeatable).")

    p_out = sub.add_parser("outcome", help="Record whether a fix worked, failed, or regressed for a past alert/incident.")
    p_out.add_argument("--alert-id", required=True, help="ID of the incident or alert.")
    p_out.add_argument("--action", required=True, help="Exact remediation action attempted.")
    p_out.add_argument(
        "--outcome",
        required=True,
        choices=["worked", "failed", "regressed"],
        help="'worked' boosts the fix; 'failed' or 'regressed' demotes it on future alerts.",
    )
    p_out.add_argument("--reason", required=True, help="Short explanation of what happened.")
    p_out.add_argument("--apply-sec", type=float, default=120.0, help="Seconds taken to apply (default: 120).")

    p_ref = sub.add_parser("reflect", help="Generate runbook update proposals from recurring incidents.")
    p_ref.add_argument(
        "--pattern",
        default="*",
        help="Service name or keyword to reflect on, or '*' to scan all services (default: '*').",
    )

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        print("\nQuick Start:")
        print("  1. Launch Modulas Web UI :  python main.py serve")
        print("  2. Open in browser       :  http://127.0.0.1:8090")
        return

    if args.command == "serve":
        _cmd_serve(args)
        return

    agent = ModulasAgent.from_env(bank_id=args.bank_id, persist_path=args.store_path)

    if args.command == "status":
        _cmd_status(agent)
    elif args.command == "ingest":
        _cmd_ingest(agent, args)
    elif args.command == "triage":
        _cmd_triage(agent, args)
    elif args.command == "simulate":
        _cmd_simulate(agent, args)
    elif args.command == "outcome":
        _cmd_outcome(agent, args)
    elif args.command == "reflect":
        _cmd_reflect(agent, args)


if __name__ == "__main__":
    main(sys.argv[1:])
