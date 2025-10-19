from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
from rich.console import Console


console = Console()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def utc_ts() -> float:
    return time.time()


def sha256_of_dict(d: Dict[str, Any]) -> str:
    # Stable hash of a dict by sorting keys and encoding to JSON
    payload = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def ensure_run_folder(root: str, run_id: str) -> Path:
    run_path = Path(root) / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    return run_path


def jsonl_append(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def jsonl_iter(path: Path) -> Iterable[Dict[str, Any]]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)

