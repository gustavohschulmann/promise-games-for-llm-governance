from __future__ import annotations

from pathlib import Path
import json
from typing import Generator, Iterable, Optional

from rich.console import Console

from pg_types import EventRecord
from util import jsonl_append, jsonl_iter

console = Console()


def append_event(path: Path, event: EventRecord) -> None:
    jsonl_append(path, event.model_dump())


def iter_events(path: Path) -> Generator[EventRecord, None, None]:
    for rec in jsonl_iter(path):
        yield EventRecord.model_validate(rec)

