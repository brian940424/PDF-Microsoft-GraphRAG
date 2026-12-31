"""Score answers from an outside AI product (ChatGPT, NotebookLM, ...) with the project's own judges.

The outside product receives the question file (``number`` + ``question`` only) and the source
PDFs, and returns::

    {"questions": [{"number": 1, "answer": "...",
                    "answer_sources": [{"document_name": "ACC.pdf", "pages": [5]}]}]}

``number`` is the 1-based position of the question in the base question set. The answers are
written into a copy of that question set; each cited PDF page becomes a retrieved text unit the
answer cites, so judging, source scoring and the result files are exactly those of a GraphRAG run.

    python -m automotive_graphrag.external_answers SM3E-1L33U3 <question_set_id> answers.json --label ChatGPT
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .automatic_evaluation import AutomaticEvaluationService
from .connections import ConnectionSettings
from .evidence import Evidence
from .projects import ProjectError, ProjectStore
from .question_sets import BatchQuestion, QuestionSet, QuestionSetService

NOT_FOUND = "NOT_FOUND"
MISSING_ANSWER = "（外部 AI 未回答此題）"


def parse_external_answers(text: str) -> dict[int, dict[str, object]]:
    """Answers by question number. Accepts a ```json fenced block and a bare list of questions."""
    stripped = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.DOTALL)
    if fenced:
        stripped = fenced.group(1).strip()
    try:
        value = json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise ProjectError(f"外部答案不是有效 JSON：{exc}") from exc
    rows = value.get("questions") if isinstance(value, dict) else value
    if not isinstance(rows, list) or not rows:
        raise ProjectError("外部答案必須有非空的 questions 陣列")
    answers: dict[int, dict[str, object]] = {}
    errors: list[str] = []
    for index, row in enumerate(rows):
        location = f"questions[{index}]"
        if not isinstance(row, dict):
            errors.append(f"{location}：必須是 object")
            continue
        number = row.get("number")
        if isinstance(number, str) and number.strip().isdigit():
            number = int(number.strip())
        if type(number) is not int or number < 1:
            errors.append(f"{location}.number：必須是正整數")
            continue
        if number in answers:
            errors.append(f"{location}.number：重複題號 {number}")
            continue
        answer = row.get("answer")
        if not isinstance(answer, str) or not answer.strip():
            errors.append(f"{location}.answer：必須是非空白字串（找不到答案請填 {NOT_FOUND}）")
            continue
        sources = row.get("answer_sources", [])
        if not isinstance(sources, list):
            errors.append(f"{location}.answer_sources：必須是陣列")
            continue
        answers[number] = {"answer": answer.strip(), "answer_sources": sources}
    if errors:
        raise ProjectError("外部答案格式錯誤：\n- " + "\n- ".join(errors))
    return answers


def normalize_sources(
    sources: list[object], documents: list[str], warnings: list[str], location: str,
) -> list[tuple[str, int]]:
    """(document, page) pairs, document names matched to the project's source files."""
    by_key = {name.casefold(): name for name in documents}
    by_key.update({Path(name).stem.casefold(): name for name in documents})
    pairs: list[tuple[str, int]] = []
    for item in sources:
        if not isinstance(item, dict):
            warnings.append(f"{location}：來源不是 object，略過")
            continue
        raw_name = str(item.get("document_name") or item.get("document") or "").strip()
        document = by_key.get(raw_name.casefold()) or by_key.get(Path(raw_name).stem.casefold())
        if document is None:
            warnings.append(f"{location}：未知文件 {raw_name!r}，略過")
            continue
        pages = item.get("pages", [])
        if not isinstance(pages, list):
            pages = [pages]
        for page in pages:
            if isinstance(page, str) and page.strip().isdigit():
                page = int(page.strip())
            if type(page) is not int or page < 1:
                warnings.append(f"{location}：{document} 的頁碼 {page!r} 不是 PDF 頁碼，略過")
                continue
            if (document, page) not in pairs:
                pairs.append((document, page))
    return pairs


def answered_question(
    base: BatchQuestion, answer: str, pairs: list[tuple[str, int]], completed_at: str,
    answer_model: str = "",
) -> BatchQuestion:
    """The base question with the outside answer; each cited page is a retrieved, cited text unit.

    With no cited page an uncited placeholder unit is kept, so the source score is 0 (as for a
    GraphRAG answer that cites nothing) rather than "not applicable".
    """
    evidence = [
        Evidence(
            evidence_id=f"E{rank}", rank=rank, context_id=str(rank), text_unit_id=f"external-{rank}",
            chunk_id="", section_id="", section_name="", document_id=document, page=page,
            block_id="", text="", pages=(page,),
        )
        for rank, (document, page) in enumerate(pairs, start=1)
    ]
    if evidence:
        answer = f"{answer} [Data: Sources ({', '.join(item.context_id for item in evidence)})]"
    else:
        evidence = [Evidence(
            evidence_id="E0", rank=0, context_id="0", text_unit_id="external-none", chunk_id="",
            section_id="", section_name="", document_id="", page=None, block_id="", text="",
        )]
    return replace(
        base.reset(), status="COMPLETED", answer=answer, completed_at=completed_at,
        retrieved_evidence=tuple(evidence), answer_model=answer_model,
    )


def build_external_question_set(
    question_sets: QuestionSetService,
    project_id: str,
    base: QuestionSet,
    answers: dict[int, dict[str, object]],
    label: str,
    documents: list[str],
    allow_missing: bool = False,
) -> tuple[QuestionSet, list[str]]:
    count = len(base.questions)
    unknown = sorted(number for number in answers if number > count)
    if unknown:
        raise ProjectError(f"外部答案有題目集沒有的題號：{unknown}（題目集共 {count} 題）")
    missing = [number for number in range(1, count + 1) if number not in answers]
    if missing and not allow_missing:
        raise ProjectError(f"外部答案缺少題號：{missing}；加上 --allow-missing 會把缺題當成答錯")
    warnings: list[str] = []
    if missing:
        warnings.append(f"缺少題號 {missing}，以未作答評分")
    now = datetime.now(timezone.utc).isoformat()
    questions: list[BatchQuestion] = []
    for number, base_question in enumerate(base.questions, start=1):
        row = answers.get(number)
        if row is None:
            questions.append(answered_question(base_question, MISSING_ANSWER, [], now, label))
            continue
        pairs = normalize_sources(row["answer_sources"], documents, warnings, f"第 {number} 題")
        questions.append(answered_question(base_question, str(row["answer"]), pairs, now, label))
    created = question_sets.create_with_questions(
        project_id,
        f"{base.name}｜外部AI：{label}",
        questions,
        description=f"外部 AI（{label}）的答案，題目與正解複製自題目集 {base.question_set_id}",
        method=base.method,
    )
    return created, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用專案的評審模型評分外部 AI 的答案")
    parser.add_argument("project_id")
    parser.add_argument("question_set_id", help="出題用的基準題目集 ID")
    parser.add_argument("answers", type=Path, help="外部 AI 輸出的 JSON 檔")
    parser.add_argument("--label", required=True, help="外部 AI 名稱，例如 ChatGPT")
    parser.add_argument("--models", help="評審模型，逗號分隔；預設沿用基準題目集上次評測的模型")
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--source-weight", type=float, help="預設沿用基準題目集上次評測的權重")
    parser.add_argument("--allow-missing", action="store_true", help="缺題以未作答（答錯）評分")
    parser.add_argument("--projects-root", default=os.environ.get("PROJECTS_ROOT", "projects"))
    args = parser.parse_args(argv)

    store = ProjectStore(args.projects_root)
    question_sets = QuestionSetService(store)
    evaluation = AutomaticEvaluationService(store, question_sets, ConnectionSettings(store.root))
    try:
        base = question_sets.get(args.project_id, args.question_set_id)
        previous = evaluation.last_result(args.project_id, args.question_set_id)
        models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else (
            list(previous.models) if previous and previous.models else None
        )
        if not models:
            raise ProjectError("基準題目集沒有評測紀錄，請用 --models 指定評審模型")
        source_weight = args.source_weight if args.source_weight is not None else (
            previous.source_weight if previous else 0.1
        )
        source_dir = store.path_for(args.project_id) / "source"
        documents = sorted(path.name for path in source_dir.iterdir() if path.is_file())
        answers = parse_external_answers(args.answers.read_text(encoding="utf-8"))
        created, warnings = build_external_question_set(
            question_sets, args.project_id, base, answers, args.label, documents, args.allow_missing,
        )
        for warning in warnings:
            print(f"⚠ {warning}", file=sys.stderr)
        print(f"已建立題目集 {created.question_set_id}（{created.name}），評審：{', '.join(models)}")

        def progress(done: int, total: int) -> None:
            print(f"\r評測中 {done}/{total}", end="", file=sys.stderr, flush=True)

        result = evaluation.evaluate(
            args.project_id, created.question_set_id, model=models, concurrency=args.concurrency,
            progress_callback=progress, reasoning_effort=args.reasoning_effort, source_weight=source_weight,
        )
        print(file=sys.stderr)
    except ProjectError as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1

    def line(name: str, value) -> str:
        if value is None:
            return f"{name:<14}—"
        return (f"{name:<14}{value.correct_count}/{value.question_count} 正確｜平均 {value.average_score}"
                f"｜來源 {round(value.average_source_score or 0, 4)}｜綜合 {value.average_combined_score}")

    print(line(args.label, result))
    print(line("GraphRAG（上次）", previous))
    if result.judge_error:
        print(f"⚠ {result.judge_error}", file=sys.stderr)
    print(f"逐題結果：{evaluation._path(args.project_id, created.question_set_id)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
