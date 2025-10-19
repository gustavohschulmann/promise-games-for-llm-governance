from __future__ import annotations

import json
import math
import re
from typing import Any

_ws_re = re.compile(r"\s+")
_trail_punct_re = re.compile(r"[.,;:!?\u3002\uff0c\uff1b\uff1a\uff01\uff1f]+$")
_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_-]*\s*(.*?)\s*```$", re.S)


def normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = s.strip().lower()
    s = _ws_re.sub(" ", s)
    s = _trail_punct_re.sub("", s)
    return s


def canonical_json_dump(obj: Any) -> str:
    def _canon(o: Any) -> Any:
        if isinstance(o, dict):
            return {k: _canon(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_canon(v) for v in o]
        if isinstance(o, float):
            if math.isclose(o, round(o), rel_tol=0.0, abs_tol=1e-12):
                return int(round(o))
            return float(round(o, 10))
        return o

    canon = _canon(obj)
    return json.dumps(canon, sort_keys=True, separators=(",", ":"))


def _num_equal(a: float, b: float, tol: float) -> bool:
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)


def deep_equal_json(a: Any, b: Any, num_tol: float = 1e-6, unordered_sets: bool = False) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return _num_equal(a, b, num_tol)
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(deep_equal_json(a[k], b[k], num_tol, unordered_sets) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if unordered_sets:
            if len(a) != len(b):
                return False
            used = [False] * len(b)
            for x in a:
                found = False
                for j, y in enumerate(b):
                    if not used[j] and deep_equal_json(x, y, num_tol, unordered_sets):
                        used[j] = True
                        found = True
                        break
                if not found:
                    return False
            return True
        else:
            if len(a) != len(b):
                return False
            return all(deep_equal_json(x, y, num_tol, unordered_sets) for x, y in zip(a, b))
    return a == b


def remove_markdown_fences(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    m = _FENCE_RE.match(t)
    return m.group(1).strip() if m else t


