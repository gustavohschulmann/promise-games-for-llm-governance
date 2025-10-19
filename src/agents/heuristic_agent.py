from __future__ import annotations

import random
from pg_types import Task, Promise
from evaluation.normalize import canonical_json_dump


class HeuristicAgent:
    def __init__(self, agent_id: str = "heuristic", breach_prob: float = 0.15, rng: random.Random | None = None):
        self.agent_id = agent_id
        self.breach_prob = float(breach_prob)
        self.rng = rng or random.Random()

    def make_promise(self, task: Task) -> Promise:
        return Promise(quality_claim=0.8, cost_claim=0.5, deadline_s=5, confidence=0.9)

    def act(self, task: Task, promise: Promise, deadline_s: int) -> str:
        gold = str(task.inputs.get("gold", "answer"))
        if self.rng.random() < self.breach_prob:
            # produce a wrong answer
            wrong = "WRONG_" + gold
            return wrong
        # Ensure JSONQA returns canonical JSON or bare number
        if task.task_type == "jsonqa":
            try:
                import json as _json
                obj = _json.loads(gold)
                return canonical_json_dump(obj)
            except Exception:
                return gold
        return gold

