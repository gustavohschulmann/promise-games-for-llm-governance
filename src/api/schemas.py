from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

from pg_types import EconomicsConfig


class StartRunRequest(BaseModel):
    run_name: str
    rounds: int = Field(..., ge=1)
    agents: List[str]
    task_types: List[str]
    judge_strictness: float = Field(0.8, ge=0.0, le=1.0)
    economics: EconomicsConfig
    seed: int = 42
    no_llm: Optional[bool] = False
    judge_options: Optional[dict] = Field(default_factory=dict)
    llm_agent_options: Optional[dict] = Field(default_factory=dict)

class SweepParam(BaseModel):
    name: str
    values: List[float | int | str]

class StartSweepRequest(BaseModel):
    experiment_name: str
    base: StartRunRequest
    sweep_params: List[SweepParam]
    runs_per_setting: int = Field(1, ge=1)

class StartSweepResponse(BaseModel):
    experiment_id: str
    run_ids: List[str]

class SweepSummaryResponse(BaseModel):
    experiment_id: str
    settings_count: int
    total_runs: int
    metrics_path: Optional[str] = None


class StartRunResponse(BaseModel):
    run_id: str
    logs_path: str


class HealthResponse(BaseModel):
    status: str = "ok"

