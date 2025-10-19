from __future__ import annotations

import argparse

from promise_games.engine.simulation import run_simulation
from promise_games.types import EconomicsConfig

# To run locally
def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--agents", required=True, help="comma-separated: heuristic,llm")
    p.add_argument("--task-types", required=True, help="comma-separated: docqa,jsonqa")
    p.add_argument("--judge-strictness", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-llm", action="store_true")
    args = p.parse_args()

    agents = [s.strip() for s in args.agents.split(",") if s.strip()]
    task_types = [s.strip() for s in args.task_types.split(",") if s.strip()]

    econ = EconomicsConfig()

    ctx = run_simulation(
        run_name=args.run_name,
        rounds=args.rounds,
        agents=agents,
        task_types=task_types,
        strictness=args.judge_strictness,
        econ_cfg=econ,
        seed=args.seed,
        log_to_sqlite=False,
        offline_judge=bool(args.no_llm),
    )
    print(ctx)


if __name__ == "__main__":
    main()

