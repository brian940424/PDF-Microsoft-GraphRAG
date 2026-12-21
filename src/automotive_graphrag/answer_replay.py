"""Re-answer recorded Basic queries on their recorded sources and judge the answers (F-43 experiment).

Retrieval is held fixed: the sources a past Basic query put into the answer prompt are read
from ``runs/queries.jsonl`` and the answer call is rebuilt the way the query worker builds it
(GraphRAG's Basic system prompt with the same ``id|text`` context table, the two-stage
extraction for comparison questions, the question as the user message). Only the answer step
changes between variants, so score differences come from the answer step and judge noise.

Variants:
- ``baseline``: the current answer prompt, as in production.
- ``revise``: baseline, then the qualifier revision call of ``answer_revision`` (off in production).

``--prompt-file`` replaces the Basic system prompt (it must keep ``{context_data}`` and
``{response_type}``) to try answer-requirement wording; ``--label`` names the run in the output.

Nothing is written into the project. Each answer is judged with the question set's reference
answer by the given judges (``evaluate_manual_answer``) and one JSON line per answer is
appended to ``--output``.

    python -m automotive_graphrag.answer_replay SM3E-1L33U3-v2 700d096b4dc44f97a46972d52d70db8b \\
        Q0009 Q0013 Q0019 Q0023 --variant baseline --repeat 3 --output f43-replay.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .answer_extraction import context_with_extraction, extract_source_sentences, needs_two_stage
from .answer_revision import revise_answer
from .automatic_evaluation import AutomaticEvaluationService
from .connections import ConnectionSettings
from .projects import ProjectError, ProjectStore
from .question_sets import QuestionSetService

VARIANTS = ("baseline", "revise")
DEFAULT_JUDGES = ("claude-haiku-5-5", "gpt-6-luna", "grok-4.3", "gemini-3.5-flash")


def recorded_basic_queries(queries_path: Path, questions: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Latest completed Basic record with sources for each question id, matched by question text."""
    by_text = {text: question_id for question_id, text in questions.items()}
    found: dict[str, dict[str, Any]] = {}
    with queries_path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            question_id = by_text.get(record.get("question"))
            if question_id is None or record.get("method") != "basic" or record.get("status") != "COMPLETED":
                continue
            sources = (record.get("context") or {}).get("sources")
            if not sources:
                continue
            found[question_id] = record  # later lines are newer
    return found


def context_table(sources: list[dict[str, Any]]) -> str:
    """The ``id|text`` table GraphRAG and the context transforms put into the Basic prompt."""
    frame = pd.DataFrame([{"id": str(row["id"]), "text": str(row["text"])} for row in sources])
    return frame.to_csv(index=False, escapechar="\\", sep="|")


def answer_model(graph_root: Path) -> tuple[Any, dict[str, Any], str]:
    """Basic completion model, its call args and system prompt from the project's GraphRAG settings."""
    from graphrag.config.load_config import load_config
    from graphrag_llm.completion import create_completion

    cwd = os.getcwd()
    try:
        config = load_config(root_dir=graph_root)  # changes the working directory
    finally:
        os.chdir(cwd)
    settings = config.get_completion_model_config(config.basic_search.completion_model_id)
    prompt_path = Path(config.basic_search.prompt)
    if not prompt_path.is_absolute():
        prompt_path = graph_root / prompt_path
    return create_completion(settings), dict(settings.call_args), prompt_path.read_text(encoding="utf-8")


async def replay_answer(
    model: Any, params: dict[str, Any], system_prompt: str, question: str,
    record: dict[str, Any], variant: str,
) -> dict[str, Any]:
    sources = record["context"]["sources"]
    chunks: str = context_table(sources)
    started = time.perf_counter()
    report: dict[str, Any] = {"two_stage": needs_two_stage(question), "llm_calls": 1}
    if report["two_stage"]:
        extraction = await extract_source_sentences(model, question, chunks, params)
        chunks = context_with_extraction(chunks, extraction)
        report["llm_calls"] += 1
    messages = [
        {"role": "system", "content": system_prompt.format(
            context_data=chunks, response_type=record.get("response_type") or "multiple paragraphs",
        )},
        {"role": "user", "content": question},
    ]
    response = await model.completion_async(messages=messages, stream=False, **params)
    answer = str(getattr(response, "content", "") or "").strip()
    report["draft_seconds"] = round(time.perf_counter() - started, 3)
    if variant == "revise":
        records = {"sources": pd.DataFrame([{"id": str(r["id"]), "text": str(r["text"])} for r in sources])}
        revised_at = time.perf_counter()
        answer, revision = await revise_answer(model, question, answer, records, params)
        report["revision"] = revision
        report["revision_seconds"] = round(time.perf_counter() - revised_at, 3)
        report["llm_calls"] += 0 if revision.get("status") == "skipped" else 1
    report["answer_seconds"] = round(time.perf_counter() - started, 3)
    return {"answer": answer, **report}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="固定取回段落、重新作答並評分（F-43 離線實驗）")
    parser.add_argument("project_id")
    parser.add_argument("question_set_id", help="提供題目與參考答案的題目集 ID")
    parser.add_argument("question_ids", nargs="+")
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--prompt-file", type=Path, help="取代 Basic system prompt 的檔案（試 prompt 措辭）")
    parser.add_argument("--label", help="這次實驗的名稱，寫進輸出；預設為 variant")
    parser.add_argument("--judges", default=",".join(DEFAULT_JUDGES))
    parser.add_argument("--reasoning-effort", default="medium", help="評審的 reasoning effort")
    parser.add_argument("--output", type=Path, required=True, help="逐筆結果 JSONL（附加寫入）")
    parser.add_argument("--projects-root", default=os.environ.get("PROJECTS_ROOT", "projects"))
    args = parser.parse_args(argv)

    store = ProjectStore(args.projects_root)
    connections = ConnectionSettings(store.root)
    question_sets = QuestionSetService(store)
    evaluation = AutomaticEvaluationService(store, question_sets, connections)
    output = args.output.resolve()
    try:
        connections.apply_to_environment(args.project_id)
        project_root = store.path_for(args.project_id).resolve()
        question_set = question_sets.get(args.project_id, args.question_set_id)
        cases = {q.question_id: q for q in question_set.questions if q.question_id in set(args.question_ids)}
        missing = [qid for qid in args.question_ids if qid not in cases]
        if missing:
            raise ProjectError(f"題目集沒有這些題號：{', '.join(missing)}")
        records = recorded_basic_queries(
            project_root / "runs" / "queries.jsonl", {qid: case.question for qid, case in cases.items()},
        )
        missing = [qid for qid in args.question_ids if qid not in records]
        if missing:
            raise ProjectError(f"查詢紀錄沒有這些題目的 Basic 段落：{', '.join(missing)}")
        model, params, system_prompt = answer_model(project_root / "graphrag")
        if args.prompt_file:
            system_prompt = args.prompt_file.read_text(encoding="utf-8")
            if "{context_data}" not in system_prompt or "{response_type}" not in system_prompt:
                raise ProjectError("--prompt-file 必須含有 {context_data} 與 {response_type}")
        label = args.label or args.variant
        judges = [name.strip() for name in args.judges.split(",") if name.strip()]
    except ProjectError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    rows: list[dict[str, Any]] = []
    for question_id in args.question_ids:
        case, record = cases[question_id], records[question_id]
        for attempt in range(1, args.repeat + 1):
            result = asyncio.run(replay_answer(model, params, system_prompt, case.question, record, args.variant))
            item = evaluation.evaluate_manual_answer(
                args.project_id, case.question, case.reference_answer, result["answer"], judges,
                reasoning_effort=args.reasoning_effort,
            )
            row = {
                "recorded_at": datetime.now(timezone.utc).isoformat(),
                "question_set_id": args.question_set_id,
                "question_id": question_id,
                "source_query_id": record["query_id"],
                "variant": args.variant,
                "label": label,
                "prompt_file": str(args.prompt_file) if args.prompt_file else None,
                "attempt": attempt,
                **result,
                "score": item.average_score,
                "judges": [
                    {"model": j.model, "score": j.score, "extra_content_error": j.extra_content_error,
                     "reason": j.reason, "error": j.error}
                    for j in item.judges
                ],
            }
            rows.append(row)
            with output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            extra = sum(bool(j.extra_content_error) for j in item.judges)
            status = (result.get("revision") or {}).get("status", "")
            print(f"{question_id} #{attempt} {label:<10} 分數 {item.average_score:.2f}"
                  f"｜多答 {extra}/{len(item.judges)}｜作答 {result['answer_seconds']:.1f}s"
                  f"｜{len(result['answer'])} 字 {status}", flush=True)

    print(f"\n{'題號':<6}{'平均':>6}{'最低':>6}{'最高':>6}{'作答秒數':>10}")
    for question_id in args.question_ids:
        scores = [r["score"] for r in rows if r["question_id"] == question_id and r["score"] is not None]
        seconds = [r["answer_seconds"] for r in rows if r["question_id"] == question_id]
        if scores:
            print(f"{question_id:<6}{statistics.mean(scores):>6.2f}{min(scores):>6.2f}{max(scores):>6.2f}"
                  f"{statistics.mean(seconds):>10.1f}")
    all_scores = [r["score"] for r in rows if r["score"] is not None]
    if all_scores:
        print(f"全部 {len(all_scores)} 筆平均 {statistics.mean(all_scores):.3f}"
              f"，平均作答 {statistics.mean(r['answer_seconds'] for r in rows):.1f} 秒")
    print(f"逐筆結果：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
