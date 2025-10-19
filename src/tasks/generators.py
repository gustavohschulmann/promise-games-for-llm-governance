from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Iterable

from pg_types import Task


FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _read_jsonl(path: Path) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _norm_id(prefix: str, idx: int) -> str:
    return f"{prefix}-{idx}"


def yield_docqa_tasks(n: int, start_index: int = 0, prefix: str = "docqa") -> Iterator[Task]:
    # Load fixtures if available; fallback to synthetic tasks with variability.
    data_path = FIXTURES_DIR / "sample_doc_qa.jsonl"
    rows = list(_read_jsonl(data_path)) if data_path.exists() else []
    for i in range(n):
        tid = _norm_id(prefix, start_index + i)
        if i < len(rows):
            row = rows[i]
            question = str(row.get("question", f"Q{start_index+i}"))
            context = str(row.get("context", ""))
            gold = str(row.get("answer", "answer"))
        else:
            # Deterministic variability using i
            variants_q = [
                f"What is the keyword number {start_index+i}?",
                f"please ANSWER: keyword-{start_index+i}",
                f"keyword {start_index+i} ?",
                f"Extract the canonical token for id={start_index+i}",
            ]
            variants_ctx = [
                f"The Keyword {start_index+i} is K{start_index+i}.",
                f"context: keyword-{start_index+i}. punctuation!!!",
                f"Noise text. KEYWORD {start_index+i}. More noise.",
                f"Candidates: k{start_index+i}, K{start_index+i}, key-{start_index+i}. True: K{start_index+i}.",
            ]
            variants_ans = [
                f"K{start_index+i}",
                f"keyword-{start_index+i}",
                f"k{start_index+i}",
                f"K{start_index+i}",
            ]
            question = variants_q[i % len(variants_q)]
            context = variants_ctx[i % len(variants_ctx)]
            gold = variants_ans[i % len(variants_ans)]
        yield Task(
            id=tid,
            task_type="docqa",
            inputs={"question": question, "context": context, "gold": gold},
            sla={"deadline_s": 5, "quality_target": "exact-match"},
            base_value=1.0,
        )


def yield_jsonqa_tasks(n: int, start_index: int = 0, prefix: str = "jsonqa") -> Iterator[Task]:
    for i in range(n):
        tid = _norm_id(prefix, start_index + i)
        # Deterministic variety across ops and values (add harder ops)
        ops = ["add", "sub", "mul", "avg", "max", "min", "div", "pow", "mod"]
        op = ops[(start_index + i) % len(ops)]
        # Use small integers and occasional floats/negatives deterministically
        a = (start_index + i) % 10 - 3
        b = ((start_index + i) * 2) % 11 - 5
        if (i % 4) == 0:
            a = a + 0.5
        if (i % 5) == 0:
            b = b - 0.25
        # Adjust operands for specific ops to avoid degenerate cases but keep determinism
        aa = float(a)
        bb = float(b)
        if op == "div":
            if abs(bb) < 1e-9:
                bb = 1.0 if bb >= 0 else -1.0
        if op == "pow":
            # Clamp to manageable sizes
            aa = max(min(round(aa), 6), -6)
            bb = max(min(round(bb), 4), 0)
        if op == "mod":
            aa = round(aa)
            bb = round(bb) or 1
        obj = {"a": aa, "b": bb, "op": op}
        if op == "add":
            val = aa + bb
            q = "Return a + b"
        elif op == "sub":
            val = aa - bb
            q = "Return a - b"
        elif op == "mul":
            val = aa * bb
            q = "Return a * b"
        elif op == "avg":
            val = (aa + bb) / 2.0
            q = "Return average(a,b)"
        elif op == "max":
            val = max(aa, bb)
            q = "Return max(a,b)"
        elif op == "min":
            val = min(aa, bb)
            q = "Return min(a,b)"
        elif op == "div":
            val = aa / bb
            q = "Return a / b"
        elif op == "pow":
            val = float(aa) ** float(bb)
            q = "Return a ** b"
        else:  # mod
            val = float(int(aa) % int(bb))
            q = "Return a % b"
        gold = str(int(round(val))) if abs(val - round(val)) < 1e-12 else str(round(val, 10))
        yield Task(
            id=tid,
            task_type="jsonqa",
            inputs={"question": q, "json": obj, "gold": gold},
            sla={"deadline_s": 5, "quality_target": "exact-match"},
            base_value=1.0,
        )

