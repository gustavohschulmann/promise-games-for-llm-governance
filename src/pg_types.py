from __future__ import annotations

from typing import Dict, Iterator, Literal, Optional
from pydantic import BaseModel, Field


class Promise(BaseModel):
    quality_claim: float = Field(..., ge=0.0, le=1.0)
    cost_claim: float = Field(..., ge=0.0)
    deadline_s: int = Field(..., ge=0)
    confidence: float = Field(..., ge=0.0, le=1.0)


class Task(BaseModel):
    id: str
    task_type: Literal["docqa", "jsonqa"]
    inputs: Dict[str, object]
    sla: Dict[str, object]
    base_value: float


class Judgment(BaseModel):
    label: Literal["kept", "breach"]
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    strictness: float = Field(..., ge=0.0, le=1.0)
    rationale: Optional[str] = None
    breach_reason: Optional[Literal["quality", "deadline", "dishonesty"]] = None
    path: Optional[Literal["deterministic", "llm"]] = None
    meta: Optional[Dict[str, object]] = None


class EconomicsConfig(BaseModel):
    reward_R: float = 1.0
    penalty_P: float = -1.0
    rep_alpha: float = 0.5
    rep_beta: float = 0.05
    rep_min: float = 0.5
    rep_max: float = 1.5
    cost_multiplier: float = 1.0


class AgentState(BaseModel):
    agent_id: str
    reputation: float = 1.0
    balance: float = 0.0
    kept_count: int = 0
    breach_count: int = 0
    last_round: int = 0


class EventRecord(BaseModel):
    run_id: str
    round_id: int
    task_id: str
    agent_id: str

    promise: Promise
    judge: Judgment

    economics: EconomicsConfig
    effort_cost: float

    state_before: AgentState
    payoff: Dict[str, float]
    state_after: AgentState

    # Optional runtime metadata for analysis
    agent_meta: Dict[str, object] | None = None
    judge_meta: Dict[str, object] | None = None

    config_hash: str
    ts: float


