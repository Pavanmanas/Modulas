# Modulas Documentation — AI Infrastructure Incident Response & Simulation Agent

## 1. End-User Guide: Every Option Explained

### Web UI Workflows (`http://127.0.0.1:8090`)

#### Tab 1: 1. Triage & Solution
| Field / Option | Purpose |
|---|---|
| **AI Service / Component Name \*** | Exact service, model server, router, or worker experiencing degradation (e.g. `vllm-inference-worker`, `agent-llm-router`, `rag-retrieval-api`). |
| **Alert / Incident Ticket ID (Optional)** | PagerDuty, Opsgenie, or Jira ID. Leave blank to auto-generate one for outcome tracking. |
| **Alert Summary / Symptom \*** | Short description of the issue (such as high TTFT, CUDA OOM, 429 token storm, vector search timeout). |
| **Telemetry Metrics (Optional)** | Comma-separated `key=value` numbers (e.g. `p99_latency_ms=3400, kv_cache_usage_pct=0.96, rps=420, error_rate=0.17`). Used for load-context matching and stress simulations. |
| **Custom Candidate Actions (Optional)** | Comma-separated fixes you want Modulas to simulate and rank alongside learned remedies. |
| **Recent Error Logs (Optional)** | Paste log lines (one per line). Error codes like `KV_CACHE_EXHAUSTED`, `RATE_LIMIT_429_STORM`, or `TOOL_SCHEMA_INVALID` improve matching. |
| **Traffic Stress Multiplier** | Scales load (`0.5x`–`5.0x`) when simulating candidate fixes before execution. |
| **Use Modulas Hindsight Memory** | **Checked (default):** Ranks remedies using past incident outcomes and warns against failed fixes. **Unchecked:** Shows generic AI-infra baseline steps only. |
| **Compare Against Generic Baseline** | Displays generic baseline output side-by-side next to Modulas's memory-backed solution. |

**Output — Recommended Solution to Perform:**
Every triage and simulation returns an `ActionableSolution` card containing:
- **Recommended Action**, **Confidence %**, and **Estimated Recovery Time (s)**
- **Pre-Checks** (metrics and log checks to verify first)
- **Step-by-Step Solution** (ordered execution instructions)
- **Verify Recovery** (post-fix SLO checks)
- **Do Not Run** (fixes flagged as `FAILED` or `REGRESSED` under similar load)
- **Rollback Plan** + **Pre-Execution Simulation Matrix** (`Risk`, `Pred. p99`, `Pred. Err`, `1.5x Burst` safety).

#### Tab 2: 2. Run Simulation
- **Part A — Single-Incident Stress Simulation**: Load one of 5 built-in AI infrastructure fault profiles (*vLLM GPU KV-Cache & VRAM Saturation*, *LLM Gateway 429 Token-Rate-Limit Storm*, *RAG Vector Index Stampede & Cache Miss*, *Bad Model / Prompt Canary Regression*, *Async Document Embedding & Indexing Lag*) or customize any fields, set a traffic multiplier (e.g. `1.5x`), and inspect the simulated metrics + Solution to Perform.
- **Part B — AI Fleet Learning Simulation**: Simulate 5–40 sequential AI outages comparing Generic Baseline vs. Modulas Hindsight Memory ON (`Rank`, `Traps Avoided`, `MTTR`, `Rubric Score`, and inline SVG learning curve).

#### Tab 3: 3. Log Incident
Record real resolved incidents, root causes, and multiple fix attempts (`Worked`, `Failed`, `Regressed`). Reusing an existing `Incident ID` updates that record in place (`document_id` upsert).

#### Tab 4: 4. Memory Bank
Search stored incidents by service, alert, root cause, or fix action; delete individual entries or clear memory.

#### Tab 5: 5. Runbook Updates
Synthesize `RunbookPatch` proposals (`added_prechecks`, `recommended_fix_order`, `avoid_actions`, `rationale`, unified diff) whenever $k \ge 2$ similar incidents occur or a fix fails repeatedly, and **Approve** or **Reject** each patch.

---

### CLI Commands (`python main.py`)

| Command | Purpose & Options |
|---|---|
| `python main.py serve` | Starts the Modulas Web UI and REST API (`--host`, `--port` default `8090`, `--reload`). |
| `python main.py status` | Shows active agent (`Modulas`), memory backend, bank ID, LLM provider, incident count, and patch count. |
| `python main.py triage` | Triages an alert and prints the simulated Solution to Perform (`--service`, `--signature`, `--metrics`, `--log`, `--candidate`, `--traffic-multiplier`, `--no-memory`). |
| `python main.py simulate` | Runs a single-alert stress simulation (`--service`, `--signature`, `--traffic-multiplier`) or an AI fleet simulation (`--fleet 15 --seed 42`). |
| `python main.py ingest` | Stores a resolved incident (`--service`, `--signature`, `--root-cause`, `--action`, `--outcome`, `--reason`, or `--json-file`). |
| `python main.py outcome` | Records `worked \| failed \| regressed` for an `--alert-id` and `--action`. |
| `python main.py reflect` | Synthesizes runbook updates (`--pattern`, default `*`). |

---

## 2. REST API Reference (`api/server.py`)

| Method & Endpoint | Description |
|---|---|
| `GET /` | Serves the Modulas Web UI. |
| `GET /api/health` | Returns `agent_name: "Modulas"`, `memory_backend`, `bank_id`, `llm_provider`, `incident_count`, `runbook_patch_count`. |
| `GET /api/incidents` | Lists stored incidents (`?service=`, `?q=`). |
| `POST /api/incidents` | Stores or updates an incident. |
| `DELETE /api/incidents/{incident_id}` | Deletes a stored incident. |
| `POST /api/memory/reset` | Clears stored incidents and patches. |
| `POST /api/triage` | Triages an alert and returns ranked fixes + `ActionableSolution`. |
| `GET /api/simulations/profiles` | Lists built-in AI infrastructure fault profiles. |
| `POST /api/simulations/alert` | Stress-simulates an alert at `traffic_multiplier` and returns `ActionableSolution`. |
| `POST /api/simulations/fleet` | Runs an AI fleet simulation (`num_incidents`, `seed`). |
| `POST /api/outcomes` | Records a fix outcome (`worked \| failed \| regressed`) and updates memory. |
| `GET /api/runbooks` | Lists synthesized `RunbookPatch` objects. |
| `POST /api/reflect` | Generates runbook patches via `reflect()`. |
| `POST /api/runbooks/{patch_id}/approve` | Approves a runbook patch. |
| `POST /api/runbooks/{patch_id}/reject` | Rejects a runbook patch. |

---

## 3. Scoring & Simulation Logic

$$\text{FixScore} = (0.45 \times \text{Similarity}) + (0.35 \times \text{SuccessRate}) - (0.40 \times \text{FailurePenalty}) + (0.20 \times \text{ContextMatch})$$

Simulations compute per-candidate `regression_risk` (`LOW | MEDIUM | HIGH | CRITICAL`), `predicted_p99_ms`, `predicted_error_rate`, `estimated_recovery_sec`, and `stress_1_5x_safe`, ensuring the user sees both the predicted impact and exact steps to perform before mutating production AI infrastructure.
