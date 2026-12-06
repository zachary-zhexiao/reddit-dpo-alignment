"""Read, write and index evaluation records."""

import json
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number} is not valid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} must be a JSON object")
            rows.append(row)
    return rows

def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def response_index(path: str | Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        post_id = row.get("post_id")
        response = row.get("response")
        if not isinstance(post_id, str) or not post_id:
            raise ValueError(f"{path}: every row needs a non-empty string post_id")
        if not isinstance(response, str) or not response.strip():
            raise ValueError(f"{path}: post_id={post_id!r} needs a non-empty string response")
        if post_id in indexed:
            raise ValueError(f"{path}: duplicate post_id={post_id!r}")
        indexed[post_id] = row
    return indexed
