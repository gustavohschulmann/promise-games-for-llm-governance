from __future__ import annotations

import itertools
import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import pandas as pd

from engine.simulation import run_simulation
from engine.metrics import build_round_metrics
from pg_types import EconomicsConfig


@dataclass
class SweepSpec:
    name: str
    base: Dict[str, object]
    grid: Dict[str, Sequence[object]]
    runs_per_setting: int = 1


def _expand_grid(grid: Dict[str, Sequence[object]]) -> List[Dict[str, object]]:
    keys = list(grid.keys())
    vals = [list(v) for v in grid.values()]
    combos = []
    for prod in itertools.product(*vals):
        combos.append({k: v for k, v in zip(keys, prod)})
    return combos


def run_sweep(spec: SweepSpec, runs_root: str) -> Dict[str, object]:
    experiment_id = f"exp-{spec.name}-{uuid.uuid4().hex[:8]}"
    exp_path = Path(runs_root) / experiment_id
    exp_path.mkdir(parents=True, exist_ok=True)

    settings = _expand_grid(spec.grid)
    all_runs: List[str] = []
    summaries: List[Dict[str, object]] = []

    for setting in settings:
        for _ in range(spec.runs_per_setting):
            cfg = dict(spec.base)
            econ_base = cfg.get("economics")
            if isinstance(econ_base, dict):
                econ = dict(econ_base)
            elif isinstance(econ_base, EconomicsConfig):
                econ = econ_base.model_dump()
            else:
                econ = EconomicsConfig().model_dump()
            # move known econ keys into economics
            econ_keys = {"reward_R","penalty_P","rep_alpha","rep_beta","rep_min","rep_max","cost_multiplier"}
            for k, v in setting.items():
                if k in econ_keys:
                    econ[k] = v
                else:
                    cfg[k] = v
            cfg["economics"] = EconomicsConfig(**econ)

            ctx = run_simulation(
                run_name=str(cfg["run_name"]),
                rounds=int(cfg["rounds"]),
                agents=list(cfg["agents"]),
                task_types=list(cfg["task_types"]),
                strictness=float(cfg["judge_strictness"]),
                econ_cfg=cfg["economics"],
                seed=int(cfg.get("seed", 42)),
                log_to_sqlite=False,
                offline_judge=bool(cfg.get("no_llm", False)),
                judge_options=cfg.get("judge_options"),
                llm_agent_options=cfg.get("llm_agent_options"),
            )
            all_runs.append(ctx.run_id)

            # compute per-run metrics CSV in experiment folder
            events_path = Path(ctx.events_path)
            rows = [json.loads(line) for line in events_path.read_text().splitlines() if line.strip()]
            if rows:
                df = pd.DataFrame(rows)
                df["payoff_net"] = df["payoff"].apply(lambda x: float(x["net"]))
                df["rep_after"] = df["state_after"].apply(lambda x: float(x["reputation"]))
                df["judge_label"] = df["judge"].apply(lambda x: x["label"])
                # timing if present
                if "agent_meta" in df.columns:
                    df["agent_latency_ms"] = df["agent_meta"].apply(lambda m: float(m.get("latency_ms", 0.0)))
                if "judge_meta" in df.columns:
                    df["judge_latency_ms"] = df["judge_meta"].apply(lambda m: float(m.get("latency_ms", 0.0)))
                m = build_round_metrics(df)
                m["run_id"] = ctx.run_id
                # Final snapshot (existing behavior)
                final_row = m.assign(**setting).iloc[[-1]].to_dict(orient="records")[0]
                # Across-round means to capture trajectory, not only convergence
                means = m.mean(numeric_only=True).to_dict()
                means_prefixed = {f"mean_{k}": v for k, v in means.items()}
                # Early window metrics (first 20 rounds)
                early_df = df[df["round_id"] <= 19]
                early_block = {}
                if not early_df.empty:
                    em = build_round_metrics(early_df)
                    early_means = em.mean(numeric_only=True).to_dict()
                    early_block = {f"early_{k}": v for k, v in early_means.items()}
                summaries.append({**final_row, **means_prefixed, **early_block})

    # write summaries
    if summaries:
        out_df = pd.DataFrame(summaries)
        out_path = exp_path / "summary.csv"
        out_df.to_csv(out_path, index=False)
        return {"experiment_id": experiment_id, "run_ids": all_runs, "metrics_path": str(out_path)}
    return {"experiment_id": experiment_id, "run_ids": all_runs, "metrics_path": None}


