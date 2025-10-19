from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from rich.console import Console

from agents.heuristic_agent import HeuristicAgent
from agents.llm_agent import LLMAgent
from config import load_config
from judge import LLMJudge
from tasks.generators import yield_docqa_tasks, yield_jsonqa_tasks
from pg_types import AgentState, EconomicsConfig, Task
from util import ensure_run_folder, set_seed, sha256_of_dict
from engine.market import settle_once

console = Console()


@dataclass
class RunContext:
    run_id: str
    runs_root: str
    events_path: str
    config_hash: str


def _make_agents(names: Sequence[str], seed: int, heuristic_options: Dict[str, object] | None = None, llm_options: Dict[str, object] | None = None) -> List[object]:
    cfg = load_config()
    agents: List[object] = []
    # Seeded RNG for deterministic heuristic behavior
    import random
    rng = random.Random(seed)
    for name in names:
        if name == "heuristic":
            hp = heuristic_options or {}
            # Raise default breach probability to 0.3 to increase variability across settings
            breach_prob = float(hp.get("breach_prob", 0.3))
            agents.append(HeuristicAgent(agent_id="heuristic", breach_prob=breach_prob, rng=rng))
        elif name == "llm":
            lp = llm_options or {}
            model = str(lp.get("model", cfg.openai_model))
            enable_guardrails = bool(lp.get("enable_guardrails", True))
            agents.append(LLMAgent(agent_id="llm", model=model, enable_guardrails=enable_guardrails))
        else:
            raise ValueError(f"Unknown agent: {name}")
    return agents


def _make_tasks(types: Sequence[str], rounds: int) -> List[Task]:
    tasks: List[Task] = []
    task_idx = 0
    per = max(1, rounds // max(1, len(types)))
    for t in types:
        if t == "docqa":
            gen = list(yield_docqa_tasks(per, start_index=task_idx, prefix="docqa"))
        elif t == "jsonqa":
            gen = list(yield_jsonqa_tasks(per, start_index=task_idx, prefix="jsonqa"))
        else:
            raise ValueError(f"Unknown task type: {t}")
        tasks.extend(gen)
        task_idx += len(gen)
        
    while len(tasks) < rounds:
        extra = list(yield_jsonqa_tasks(1, start_index=task_idx, prefix="jsonqa"))
        tasks.extend(extra)
        task_idx += len(extra)
    return tasks[:rounds]


def run_simulation(
    run_name: str,
    rounds: int,
    agents: Sequence[str],
    task_types: Sequence[str],
    strictness: float,
    econ_cfg: EconomicsConfig,
    seed: int,
    log_to_sqlite: bool = False,
    offline_judge: bool = False,
    judge_options: Dict[str, object] | None = None,
    llm_agent_options: Dict[str, object] | None = None,
) -> RunContext:
    cfg = load_config()
    set_seed(seed)

    run_id = f"{run_name}-{uuid.uuid4().hex[:8]}"
    run_path = ensure_run_folder(cfg.runs_root, run_id)
    events_path = run_path / "events.jsonl"

    # config snapshot
    config_snapshot = {
        "run_name": run_name,
        "rounds": rounds,
        "agents": list(agents),
        "task_types": list(task_types),
        "judge_strictness": strictness,
        "economics": econ_cfg.model_dump(),
        "seed": seed,
        "openai_model": cfg.openai_model,
        "judge_options": judge_options or {},
        "llm_agent_options": llm_agent_options or {},
    }
    config_hash = sha256_of_dict(config_snapshot)
    with open(run_path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config_snapshot, f, indent=2)

    # build objects
    agent_objs = _make_agents(agents, seed=seed, heuristic_options=(judge_options or {}).get("heuristic_agent_options"), llm_options=llm_agent_options)
    tasks = _make_tasks(task_types, rounds)
    judge = LLMJudge(model=cfg.openai_model, strictness=strictness, use_llm=not offline_judge)

    # state
    state: Dict[str, AgentState] = {}

    run_ctx = RunContext(
        run_id=run_id,
        runs_root=cfg.runs_root,
        events_path=str(events_path),
        config_hash=config_hash,
    ).__dict__

    # start rounds
    for i in range(rounds):
        # alternate between agents and tasks
        agent = agent_objs[i % len(agent_objs)]
        task = tasks[i % len(tasks)]
        
        settle_once(
            run_ctx=run_ctx,
            round_id=i,
            task=task,
            agent=agent,
            judge=judge,
            econ=econ_cfg,
            state=state,
        )

    console.log(f"Run complete: {run_id} -> {events_path}")

    return RunContext(
        run_id=run_id, runs_root=cfg.runs_root, events_path=str(events_path), config_hash=config_hash
    )

