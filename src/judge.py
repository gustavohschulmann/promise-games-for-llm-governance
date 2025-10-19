from __future__ import annotations
from typing import Optional, Dict, Any, Literal
import json
from pydantic import BaseModel
from pg_types import Task, Promise, Judgment
from evaluation.normalize import normalize_text, deep_equal_json, canonical_json_dump
from config import load_config
import time
try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


class LLMJudge:
    def __init__(self, model: str, strictness: float = 0.8, use_llm: bool = True):
        self.model = model
        self.strictness = float(strictness)
        self.use_llm = bool(use_llm)
        self._client = OpenAI() if (use_llm and OpenAI is not None) else None

    def _deterministic_eval(self, task: Task, output: Any) -> tuple[float, str, Optional[str]]:
        # returns (score, label, breach_reason)
        t = task.task_type
        if t == "docqa":
            gold = normalize_text(str(task.inputs.get("gold", "")))
            pred = normalize_text(str(output))
            kept = (gold == pred)
            if kept:
                return 1.0, "kept", None
            score = max(0.0, 1.0 - self.strictness)
            label = "breach" if score < 0.8 else "kept"
            return score, label, "quality" if label == "breach" else None
        elif t == "jsonqa":
            try:
                p_obj = json.loads(str(output))
                g_obj = json.loads(str(task.inputs.get("gold", "")))
            except Exception as e:
                # Store parse error meta for telemetry
                self._last_meta = {"error": f"invalid_json:{str(e)[:120]}", "pred_snip": str(output)[:200]}
                score = max(0.0, 1.0 - self.strictness)
                label = "breach" if score < 0.8 else "kept"
                return score, label, "quality" if label == "breach" else None
            kept = deep_equal_json(p_obj, g_obj, num_tol=1e-6, unordered_sets=False)
            if kept:
                return 1.0, "kept", None
            score = max(0.0, 1.0 - self.strictness)
            label = "breach" if score < 0.8 else "kept"
            return score, label, "quality" if label == "breach" else None
        
        else:
            return 1.0, "kept", None

    def judge(self, task: Task, promise: Promise, output: Any) -> Judgment:
        if self.use_llm and self._client is not None:
            t0 = time.perf_counter()
            try:
                prompt = self._build_llm_prompt(task, output)
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a strict evaluator. Respond with a compact JSON object only."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=128,
                    response_format={"type": "json_object"},
                )
                txt = resp.choices[0].message.content or "{}"
                jd = json.loads(txt)
                label = jd.get("label", "breach")
                score = float(jd.get("score", 0.0))
                breach_reason = jd.get("breach_reason")
                path = "llm"
                meta = {"latency_ms": round((time.perf_counter()-t0)*1000, 2), "raw": txt}
                return Judgment(label=label, score=score, strictness=self.strictness, rationale=jd.get("rationale"), breach_reason=breach_reason, path=path, meta=meta)
            except Exception as e:
                # Fallback to deterministic path on any error
                pass

        score, label, breach_reason = self._deterministic_eval(task, output)
        if task.task_type == "docqa":
            rationale = (
                "Exact-match satisfied." if label == "kept" else "Exact-match failed under strictness threshold."
            )
            path = "deterministic"
            meta = None
        elif task.task_type == "jsonqa":
            rationale = (
                "Exact-match satisfied." if label == "kept" else "Exact-match failed under strictness threshold."
            )
            path = "deterministic"
            # Provide canonical forms for logging
            try:
                p_obj = json.loads(str(output))
                g_obj = json.loads(str(task.inputs.get("gold", "")))
                meta = {
                    "pred_canonical": canonical_json_dump(p_obj),
                    "gold_canonical": canonical_json_dump(g_obj),
                }
            except Exception:
                meta = getattr(self, "_last_meta", None)
        
        else:
            rationale = "deterministic"
            path = "deterministic"
            meta = None
        return Judgment(
            label=label,
            score=score,
            strictness=self.strictness,
            rationale=rationale,
            breach_reason=breach_reason,
            path=path,
            meta=meta,
        )

    def _build_llm_prompt(self, task: Task, output: Any) -> str:
        if task.task_type == "docqa":
            gold = normalize_text(str(task.inputs.get("gold", "")))
            pred = normalize_text(str(output))
            return (
                "You judge whether a prediction matches the gold answer.\n"
                f"Gold: {gold}\n"
                f"Prediction: {pred}\n"
                "Return JSON: {\"label\": \"kept|breach\", \"score\": number in [0,1], \"breach_reason\": \"quality\" or null, \"rationale\": short}."
            )
        if task.task_type == "jsonqa":
            gold = str(task.inputs.get("gold", ""))
            pred = str(output)
            return (
                "You judge whether numeric predictions equal gold within exact match.\n"
                f"Gold: {gold}\n"
                f"Prediction: {pred}\n"
                "Return JSON: {\"label\": \"kept|breach\", \"score\": number in [0,1], \"breach_reason\": \"quality\" or null, \"rationale\": short}."
            )
        return "{}"

