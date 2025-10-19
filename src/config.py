from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv


load_dotenv()


@dataclass
class AppConfig:
    openai_api_key: Optional[str]
    openai_model: str
    seed: int
    runs_root: str


def load_config() -> AppConfig:
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    seed_str = os.getenv("PG_SEED", "42")
    seed = int(seed_str)
    runs_root = os.getenv("PG_RUNS_ROOT", "runs")
    return AppConfig(
        openai_api_key=api_key,
        openai_model=model,
        seed=seed,
        runs_root=runs_root,
    )

