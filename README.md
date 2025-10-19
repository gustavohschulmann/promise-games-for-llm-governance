# Promise Games

Promise Games implements repeated interactions between AI agents that make promises about task completion. An LLM-as-Judge classifies outcomes as kept or breach. The system logs append-only events, computes payoffs and reputation, and serves runs/metrics via a FastAPI service.

## Requirements
- Python 3.11+
- [uv (Astral)](https://docs.astral.sh/uv/) for dependency management and running
- OpenAI API key in environment

## Quickstart

```bash
# Setup
uv sync
cp .env.example .env
# Put your real key in .env

# Run API (dev server)
uv run uvicorn --app-dir src api.main:app --reload --host 127.0.0.1 --port 8000

# Run a local simulation
uv run python scripts/run_simulation.py \
  --run-name smoke \
  --rounds 20 \
  --agents heuristic,llm \
  --task-types docqa,jsonqa \
  --seed 42
```

## Building metrics for a run
```bash
uv run python scripts/build_metrics.py --run-id <folder name from runs/>
```

Metrics returned by `/runs/{run_id}/metrics` (per-round):
- `kept_rate`: fraction of kept labels in the round
- `breach_rate`: 1 - kept_rate
- `avg_payoff`: mean net payoff across agents in the round
- `median_payoff`: median net payoff across agents in the round
- `avg_reputation`: mean reputation after the round
- `gini_income`: Gini computed on cumulative balances up to each round
- `kept_rate_rolling5`: 5-round rolling kept rate
- `breach_rate_rolling5`: 5-round rolling breach rate

## Environment
Copy `.env.example` to `.env` and set:
```bash
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4o-mini
PG_SEED=42
# Where runs are written (defaults to `runs` if not set)
PG_RUNS_ROOT=runs
```

## API
Run the server, then use `client.http` for example calls.

- GET `/health` → `{status: "ok"}`
- POST `/runs` → start a run
- GET `/runs/{run_id}/events` → JSONL events (supports `?last_n=N`)
- GET `/runs/{run_id}/metrics` → compute/return metrics
- GET `/agents/state?run_id=...` → aggregate latest per-agent state
- POST `/experiments/sweep` → start a parameter sweep (see schema in `src/api/schemas.py`)
- GET `/experiments/{experiment_id}/summary` → summary metadata for the sweep
- GET `/experiments/{experiment_id}/summary.csv` → CSV of sweep summary

Tips:
- Start two runs with different strictness values (e.g., 0.6 vs 0.9), then compare `/runs/{run_id}/metrics` to see effects on kept/breach rolling rates and `gini_income`.
- Use the sweep endpoints to grid-search judge strictness, agent/task mixes, or seeds; the summary CSV is saved under your `PG_RUNS_ROOT`.

Judge path visibility:
- Each event includes `judge.path` set to `deterministic` (or `llm` if enabled) so you can differentiate evaluations.

Heuristic agent breach configuration:
- The heuristic agent supports `breach_prob` and a seeded RNG for reproducible wrong answers. To adjust globally, set in your simulation call or config where agents are constructed.
- GET `/agents/state?run_id=...` → aggregate agent state

## License
MIT

