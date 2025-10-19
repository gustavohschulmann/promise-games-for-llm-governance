from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse, JSONResponse

from config import load_config
from engine.metrics import build_round_metrics
from engine.simulation import run_simulation
from pg_types import AgentState
from util import jsonl_iter
from api.schemas import HealthResponse, StartRunRequest, StartRunResponse, StartSweepRequest, StartSweepResponse, SweepSummaryResponse
from engine.experiments import run_sweep, SweepSpec

app = FastAPI(title="Promise Games")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@app.post("/runs", response_model=StartRunResponse)
async def start_run(req: StartRunRequest) -> StartRunResponse:
    try:
        ctx = run_simulation(
            run_name=req.run_name,
            rounds=req.rounds,
            agents=req.agents,
            task_types=req.task_types,
            strictness=req.judge_strictness,
            econ_cfg=req.economics,
            seed=req.seed,
            log_to_sqlite=False,
            offline_judge=bool(req.no_llm),
            judge_options=req.judge_options,
            llm_agent_options=req.llm_agent_options,
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return StartRunResponse(run_id=ctx.run_id, logs_path=ctx.events_path)
    
@app.post("/experiments/sweep", response_model=StartSweepResponse)
async def start_sweep(req: StartSweepRequest) -> StartSweepResponse:
    cfg = load_config()
    base_dict = req.base.model_dump()
    if "economics" in base_dict and not isinstance(base_dict["economics"], dict):
        base_dict["economics"] = base_dict["economics"]
    grid = {p.name: p.values for p in req.sweep_params}
    spec = SweepSpec(name=req.experiment_name, base=base_dict, grid=grid, runs_per_setting=req.runs_per_setting)
    out = run_sweep(spec, runs_root=cfg.runs_root)
    return StartSweepResponse(experiment_id=str(out["experiment_id"]), run_ids=list(out["run_ids"]))


@app.get("/experiments/{experiment_id}/summary", response_model=SweepSummaryResponse)
async def get_sweep_summary(experiment_id: str) -> SweepSummaryResponse:
    cfg = load_config()
    p = Path(cfg.runs_root) / experiment_id / "summary.csv"
    if not p.exists():
        return SweepSummaryResponse(experiment_id=experiment_id, settings_count=0, total_runs=0, metrics_path=None)
    import pandas as _pd
    df = _pd.read_csv(p)
    return SweepSummaryResponse(experiment_id=experiment_id, settings_count=df.shape[0], total_runs=df.shape[0], metrics_path=str(p))


@app.get("/experiments/{experiment_id}/summary.csv", response_class=PlainTextResponse)
async def get_sweep_summary_csv(experiment_id: str) -> str:
    cfg = load_config()
    p = Path(cfg.runs_root) / experiment_id / "summary.csv"
    if not p.exists():
        raise HTTPException(status_code=404, detail="summary not found")
    return p.read_text(encoding="utf-8")


@app.get("/runs/{run_id}/events", response_class=PlainTextResponse)
async def get_events(run_id: str, last_n: Optional[int] = Query(default=None, ge=1)) -> str:
    cfg = load_config()
    events_path = Path(cfg.runs_root) / run_id / "events.jsonl"
    if not events_path.exists():
        raise HTTPException(status_code=404, detail="run not found")
    lines = list(jsonl_iter(events_path))
    if last_n is not None:
        lines = lines[-last_n:]
    return "\n".join(json.dumps(x) for x in lines)


@app.get("/runs/{run_id}/metrics")
async def get_metrics(run_id: str):
    from pathlib import Path
    import json as _json
    import pandas as _pd
    from config import load_config as _load

    cfg = _load()
    path = Path(cfg.runs_root) / run_id / "events.jsonl"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run not found")

    rows = []
    with path.open() as f:
        for line in f:
            rows.append(_json.loads(line))
    if not rows:
        return []

    df = _pd.DataFrame(rows)
    
    df = df.rename(columns={
        "round_id": "round_id",
        "agent_id": "agent_id",
        "payoff": "payoff",
        "judge": "judge",
    })
    df["payoff_net"] = df["payoff"].apply(lambda x: float(x["net"]))
    df["rep_after"] = df["state_after"].apply(lambda x: float(x["reputation"]))
    df["judge_label"] = df["judge"].apply(lambda x: x["label"])
    metrics_df = build_round_metrics(df)
    return JSONResponse(content=_json.loads(metrics_df.to_json(orient="records")))


@app.get("/agents/state")
async def get_agent_state(run_id: str):
    cfg = load_config()
    events_path = Path(cfg.runs_root) / run_id / "events.jsonl"
    if not events_path.exists():
        raise HTTPException(status_code=404, detail="run not found")
    latest: dict[str, AgentState] = {}
    for row in jsonl_iter(events_path):
        after = row.get("state_after", {})
        agent_id = after.get("agent_id")
        if agent_id:
            latest[agent_id] = after
    return latest


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

