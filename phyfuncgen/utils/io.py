"""Small filesystem helpers.

Every process boundary in this pipeline is a file, so these are used everywhere.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


def read_json(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def append_jsonl(path: str | Path, row: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, default=str) + "\n")


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_jsonl_index(path: str | Path, key: str) -> dict[str, dict[str, Any]]:
    """Index a JSONL table by one field, for per-object lookups.

    Used for the static per-object simulation parameters and for the reference
    mesh table.  Both are read once per run and then queried by object id.
    """
    if not path or not Path(path).exists():
        return {}
    return {str(row[key]): row for row in iter_jsonl(path) if key in row}


def emit(event: str, **fields: Any) -> None:
    """One structured log line.

    Analysis tooling parses these, so the shape is part of the interface: a
    single JSON object per line with an ``event`` key.
    """
    print(json.dumps({"event": event, **fields}, default=str), flush=True)
