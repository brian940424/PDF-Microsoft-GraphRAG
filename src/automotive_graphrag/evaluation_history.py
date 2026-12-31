"""Keep one file per answering run and per evaluation of a question set.

``runs/automatic-evaluation-<id>.json`` and the question set hold only the latest run, so rerunning
a question set with another answer model used to erase the earlier scores and answers. Every run is
also written to ``runs/evaluation-history/<question set id>/<time>-<kind>-<model>.json`` with the
answers it covers. Retrieved passages are left out (several MB per run); ``query_id`` finds them in
``runs/queries.jsonl``.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HISTORY_DIRECTORY = "evaluation-history"
ANSWER_FIELDS = (
    "question_id", "question", "reference_answer", "answer", "status", "error", "query_id",
    "answer_model", "answer_reasoning_effort", "routed_method", "duration_seconds", "completed_at",
    "search_count", "llm_call_count", "total_tokens",
)
_RETRIEVAL_ITEM_EXCLUDED = ("question", "gold_evidence", "retrieved_evidence")


def answer_model_summary(questions: Iterable[Any]) -> str:
    """The models that wrote the saved answers, such as "gpt-6-luna（medium）"; "" when not recorded."""
    labels: dict[str, None] = {}
    for item in questions:
        model = getattr(item, "answer_model", "")
        if model:
            effort = getattr(item, "answer_reasoning_effort", "")
            labels.setdefault(f"{model}（{effort}）" if effort else model, None)
    return "、".join(labels)


def history_directory(project_path: Path, question_set_id: str) -> Path:
    return project_path / "runs" / HISTORY_DIRECTORY / question_set_id


def save_run(project_path: Path, question_set: Any, kind: str, **sections: Any) -> str:
    """Write one run (``kind`` is "answers" or "evaluation") to a new file and return its name.

    ``sections`` are extra parts of the record, such as ``evaluation`` or ``retrieval``."""
    now = datetime.now(timezone.utc)
    model = answer_model_summary(question_set.questions)
    slug = re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")[:60] or "unknown-model"
    name = f"{now:%Y%m%dT%H%M%S%fZ}-{kind}-{slug}.json"
    value: dict[str, Any] = {
        "kind": kind,
        "saved_at": now.isoformat(),
        "question_set_id": question_set.question_set_id,
        "question_set_name": question_set.name,
        "method": question_set.method,
        "response_type": question_set.response_type,
        "answer_model": model,
        "answers": [{key: getattr(item, key) for key in ANSWER_FIELDS} for item in question_set.questions],
    }
    value.update(sections)
    directory = history_directory(project_path, question_set.question_set_id)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_json(directory / name, value)
    return name


def update_run(project_path: Path, question_set_id: str, name: str, **sections: Any) -> None:
    """Replace sections of a saved run, such as the evaluation after a manual score edit."""
    path = history_directory(project_path, question_set_id) / name
    if not name or not path.is_file():
        return
    value = json.loads(path.read_text(encoding="utf-8"))
    value.update(sections)
    _atomic_json(path, value)


def retrieval_section(result: Any) -> dict[str, Any]:
    """Retrieval metrics without the passages."""
    value = dict(result) if isinstance(result, Mapping) else asdict(result)
    value["items"] = [
        {key: field for key, field in item.items() if key not in _RETRIEVAL_ITEM_EXCLUDED}
        for item in value.get("items", [])
    ]
    return value


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
