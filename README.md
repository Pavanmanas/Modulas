<<<<<<< HEAD
# Modulas — AI Infrastructure Incident Response & Simulation Agent

**Modulas** is an AI-company-centric incident triage, pre-execution simulation, and runbook-learning agent backed by **Hindsight** persistent memory (`retain`, `recall`, `reflect`). Built for LLM inference clusters, agent routers, RAG vector indices, model/prompt canaries, and async embedding pipelines, Modulas simulates candidate fixes under load before you act and outputs a concrete, step-by-step **Solution to Perform**.

---

## Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### 1. Launch the Modulas Web UI
```bash
python main.py serve
```
Open **`http://127.0.0.1:8090`** in your browser:
1. **1. Triage & Solution** — Enter an AI service alert, metrics (`p99_latency_ms`, `kv_cache_usage_pct`, `rps`, `error_rate`), and error logs. Modulas runs forward simulations and produces a step-by-step **Solution to Perform** (pre-checks, execution steps, verification checks, regression traps to avoid, and rollback plan).
2. **2. Run Simulation** — Stress-test individual AI infrastructure fault profiles under `1.0x–5.0x` load multipliers or run a multi-incident AI fleet learning simulation comparing Baseline vs. Modulas Hindsight Memory.
3. **3. Log Incident** — Record resolved AI outages and fix outcomes (`Worked`, `Failed`, `Regressed`).
4. **4. Memory Bank** — Search, inspect, or delete stored incidents.
5. **5. Runbook Updates** — Generate and approve/reject runbook diffs synthesized via `reflect()`.

### 2. Command-Line Interface (`modulas`)
```bash
# View all commands and options
python main.py --help

# Triage an alert and get a simulated Solution to Perform
python main.py triage --service vllm-inference-worker --signature "vllm p99 TTFT spike" --metrics p99_latency_ms=3400,kv_cache_usage_pct=0.96

# Run a 15-incident AI infrastructure fleet simulation
python main.py simulate --fleet 15
```

### 3. Docker Compose (With Vectorize Hindsight Server)
Copy `.env.example` to `.env`, set any optional keys, and run:
```bash
docker compose up --build
```

---

## Configuration (`.env`)

| Variable | What It Does | Default |
|---|---|---|
| `HINDSIGHT_API_URL` | Vectorize Hindsight Docker or Cloud URL. Leave blank for local persistent JSON storage. | *(blank = local storage)* |
| `HINDSIGHT_API_KEY` | API key for Hindsight Cloud or secured instance. | *(blank)* |
| `HINDSIGHT_BANK_ID` | Isolated memory bank identifier for your AI platform team. | `modulas-ai-prod` |
| `GROQ_API_KEY` | Optional Groq key for natural-language runbook rationales (`openai/gpt-oss-120b`). | *(blank = deterministic text)* |
| `GEMINI_API_KEY` | Optional Google Gemini key used if `GROQ_API_KEY` is not set. | *(blank = deterministic text)* |

For full API, simulation, and option documentation, see [DOCS.md](DOCS.md).
=======
# Modulas
An Incidence Response Agent with interactive UI.
>>>>>>> fe097155f51b59c63ce6072f510b1bd5c50da8d7
