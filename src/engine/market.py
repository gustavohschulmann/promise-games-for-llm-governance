from __future__ import annotations

from pathlib import Path
from typing import Dict

from rich.console import Console

from events import append_event
from engine.payoff import compute_payoff
from engine.reputation import update_reputation
from pg_types import AgentState, EconomicsConfig, EventRecord, Task
from util import utc_ts

console = Console()


def settle_once(
    run_ctx: Dict[str, object],
    round_id: int,
    task: Task,
    agent,
    judge,
    econ: EconomicsConfig,
    state: Dict[str, AgentState],
) -> EventRecord:
    # 1) snapshot before
    agent_id = agent.agent_id

    before = state.get(agent_id) or AgentState(agent_id=agent_id)

    # 2) agent makes promise
    promise = agent.make_promise(task)

    # 3) agent delivers output
    import time as _t
    t0 = _t.perf_counter()
    output = agent.act(task, promise, promise.deadline_s)
    agent_meta = {"latency_ms": round((_t.perf_counter()-t0)*1000, 2)}

    # 4) judge evaluates -> Judgment
    t1 = _t.perf_counter()
    judgment = judge.judge(task, promise, output)
    judge_meta = getattr(judgment, "meta", None) or {}
    if isinstance(judge_meta, dict) and "latency_ms" not in judge_meta:
        judge_meta = dict(judge_meta)
        judge_meta["latency_ms"] = round((_t.perf_counter()-t1)*1000, 2)
    if getattr(judgment, "path", None) is None:
        # default to deterministic if not provided
        judgment.path = "deterministic"

    # 5) compute payoff (with economics knobs)
    effort = float(promise.cost_claim) * float(getattr(econ, "cost_multiplier", 1.0))
    raw, rep_scaled, net = compute_payoff(
        label=judgment.label,
        reputation=before.reputation,
        effort_cost=effort,
        R=econ.reward_R,
        P=econ.penalty_P,
        alpha=econ.rep_alpha,
    )

    # 6) update reputation + balance
    after_rep = update_reputation(
        r=before.reputation,
        kept=(judgment.label == "kept"),
        beta=float(getattr(econ, "rep_beta", 0.05)),
        rmin=float(getattr(econ, "rep_min", 0.5)),
        rmax=float(getattr(econ, "rep_max", 1.5)),
    )
    after_balance = before.balance + net
    after = AgentState(
        agent_id=agent_id,
        reputation=after_rep,
        balance=after_balance,
        kept_count=before.kept_count + (1 if judgment.label == "kept" else 0),
        breach_count=before.breach_count + (1 if judgment.label == "breach" else 0),
        last_round=round_id,
    )
    state[agent_id] = after

    # 7) append JSONL event
    event = EventRecord(
        run_id=str(run_ctx["run_id"]),
        round_id=round_id,
        task_id=task.id,
        agent_id=agent_id,
        promise=promise,
        judge=judgment,
        economics=econ,
        effort_cost=promise.cost_claim,
        state_before=before,
        payoff={"raw": raw, "rep_scaled": rep_scaled, "net": net},
        state_after=after,
        agent_meta=agent_meta,
        judge_meta=judge_meta,
        config_hash=str(run_ctx["config_hash"]),
        ts=utc_ts(),
    )
    events_path = Path(str(run_ctx["events_path"]))
    append_event(events_path, event)

    # Telemetry for breaches: show normalized/canonical snippets when available
    if judgment.label == "breach":
        meta = getattr(judgment, "meta", None)
        meta_snip = None
        if isinstance(meta, dict):
            meta_snip = {k: (v[:120] + "\u2026") if isinstance(v, str) and len(v) > 120 else v for k, v in meta.items()}
        console.log(
            f"round={round_id} agent={agent_id} task={task.id} label={judgment.label} net={net:.3f} rep={after_rep:.3f} meta={meta_snip}"
        )
    else:
        console.log(
            f"round={round_id} agent={agent_id} task={task.id} label={judgment.label} net={net:.3f} rep={after_rep:.3f}"
        )

    return event

