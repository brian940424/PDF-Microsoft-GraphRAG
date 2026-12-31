"""End-to-end question generation, answering, judging, and retrieval evaluation."""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Callable

from .cancellation import JobStopped, raise_if_stopped
from .automatic_evaluation import AutomaticEvaluationResult, AutomaticEvaluationService
from .evaluation_history import retrieval_section, save_run, update_run
from .projects import ProjectError, ProjectStore
from .question_generation import QuestionGenerationService, normalize_question
from .question_sets import DESIGN_STRATEGIES, DESIGN_STRATEGY_LABELS, BatchQuestion, QuestionSet, QuestionSetService, infer_answer_scope
from .querying import QueryResult, QueryService
from .retrieval_evaluation import RetrievalEvaluationResult, RetrievalEvaluationService
from .source_sampling import SourceSamplingService
from .strategy_questions import StrategyQuestionGenerator


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class AutomaticQAReport:
    question_set: QuestionSet
    generation_model: str
    answer_model: str
    judge_model: str
    generation_errors: tuple[str, ...]
    answers: tuple[QueryResult, ...]
    judge: AutomaticEvaluationResult | None
    judge_error: str | None
    retrieval: RetrievalEvaluationResult | None
    retrieval_error: str | None
    stopped: bool = False


class AutomaticQATestService:
    def __init__(
        self,
        projects: ProjectStore,
        sampling: SourceSamplingService,
        generation: QuestionGenerationService,
        querying: QueryService,
        question_sets: QuestionSetService,
        judging: AutomaticEvaluationService,
        retrieval: RetrievalEvaluationService,
        strategy_generator: StrategyQuestionGenerator | None = None,
    ) -> None:
        self.projects = projects
        self.sampling = sampling
        self.generation = generation
        self.querying = querying
        self.question_sets = question_sets
        self.judging = judging
        self.retrieval = retrieval
        self._strategy_generator = strategy_generator

    @property
    def strategy_generator(self) -> StrategyQuestionGenerator:
        """Built on first use from the generation service's connections and client (tests may fake both)."""
        if self._strategy_generator is None:
            self._strategy_generator = StrategyQuestionGenerator(
                self.projects, self.generation.connections, self.generation.client,
            )
        return self._strategy_generator

    def generate_question_set(
        self,
        project_id: str,
        questions_per_pdf: int,
        parallel_pdf_generation: bool,
        generation_model: str,
        method: str = "local",
        reasoning_effort: str = "medium",
        progress_callback: Callable[[float, str], None] | None = None,
        stop_event: threading.Event | None = None,
        strategy_mix: Mapping[str, float] | None = None,
    ) -> QuestionSet:
        """Generate and save a question set.

        With `strategy_mix` (strategy → share), `questions_per_pdf` × PDF count questions are split
        across Basic／Local／DRIFT／Global by `StrategyQuestionGenerator`; without it, each PDF gets
        single-page Basic questions.
        Setting `stop_event` sends no further generation requests (requests already sent finish)
        and saves the questions generated so far; with none, JobStopped is raised and nothing is saved.
        """
        if questions_per_pdf < 1:
            raise ProjectError("每份 PDF 題數必須是正整數")
        project = self.projects.get(project_id)
        if project.status != "INDEXED":
            raise ProjectError(f"專案狀態 {project.status} 尚未完成建圖")

        documents = self.projects.path_for(project_id) / "source"
        pdf_ids = sorted(
            (path.name for path in documents.iterdir() if path.is_file() and path.suffix.lower() == ".pdf"),
            key=str.casefold,
        )
        if not pdf_ids:
            raise ProjectError("此專案尚未匯入 PDF")
        samples = self.sampling.scan(project_id, minimum_characters=1)
        if strategy_mix is not None:
            return self._generate_by_strategy(
                project_id, samples, questions_per_pdf * len(pdf_ids), strategy_mix, parallel_pdf_generation,
                generation_model, method, reasoning_effort, progress_callback, stop_event,
            )
        accepted: dict[str, list] = {document_id: [] for document_id in pdf_ids}
        seen: set[str] = set()
        errors: list[str] = []
        if progress_callback:
            progress_callback(0, f"準備為 {len(pdf_ids)} 份 PDF 生成題目")
        # Each wave submits at most one request for any PDF. Waves only advance
        # after all previous requests finish, so retries can safely see all results.
        stopped = False
        for _attempt in range(3):
            pending = [item for item in pdf_ids if len(accepted[item]) < questions_per_pdf]
            if not pending or stopped:
                break
            excluded = [question.question for questions in accepted.values() for question in questions]
            def generate_one(document_id: str):
                raise_if_stopped(stop_event)
                needed = questions_per_pdf - len(accepted[document_id])
                return self.generation.generate_for_document(
                    project_id,
                    document_id,
                    samples,
                    needed,
                    generation_model,
                    excluded_questions=excluded,
                    reasoning_effort=reasoning_effort,
                )
            if parallel_pdf_generation:
                with ThreadPoolExecutor(max_workers=min(3, len(pending))) as pool:
                    futures = {pool.submit(generate_one, item): item for item in pending}
                    generated = {}
                    finished = 0
                    for future in as_completed(futures):
                        doc = futures[future]
                        finished += 1
                        try:
                            generated[doc] = future.result()
                        except JobStopped:
                            pass
                        except Exception as exc:
                            errors.append(f"{doc}：{exc}")
                        if stop_event is not None and stop_event.is_set() and not stopped:
                            stopped = True
                            # Queued tasks check the stop flag before any request; cancelling them
                            # instead would leave as_completed waiting forever.
                        if progress_callback:
                            fraction = min(0.95, ((_attempt * len(pdf_ids)) + finished) / (3 * len(pdf_ids)))
                            progress_callback(fraction, f"第 {_attempt + 1} 輪：已完成 {finished}/{len(pending)} 份 PDF")
            else:
                generated = {}
                for position, doc in enumerate(pending, start=1):
                    if stop_event is not None and stop_event.is_set():
                        stopped = True
                        break
                    if progress_callback:
                        progress_callback(0, f"第 {_attempt + 1} 輪：正在生成 {position}/{len(pending)} — {doc}")
                    try:
                        generated[doc] = generate_one(doc)
                    except Exception as exc:
                        errors.append(f"{doc}：{exc}")
                    if progress_callback:
                        fraction = min(0.95, ((_attempt * len(pdf_ids)) + position) / (3 * len(pdf_ids)))
                        progress_callback(fraction, f"第 {_attempt + 1} 輪：已完成 {position}/{len(pending)} 份 PDF")
            for doc in pending:
                for question in generated.get(doc, ()):
                    normalized = normalize_question(question.question)
                    if not normalized or normalized in seen:
                        continue
                    seen.add(normalized)
                    accepted[doc].append(question)

        stopped = stopped or bool(stop_event is not None and stop_event.is_set())
        if progress_callback:
            progress_callback(1, "已停止，正在儲存已生成的題目" if stopped else "題目生成完成，正在儲存題目集")

        batch_questions: list[BatchQuestion] = []
        for questions in accepted.values():
            for question in questions:
                batch_questions.append(
                    BatchQuestion(
                        question_id=f"Q{len(batch_questions) + 1:04d}",
                        question=question.question,
                        reference_answer=question.reference_answer,
                        gold_evidence=question.gold_evidence,
                        question_source_evidence=question.question_source_evidence,
                        answer_source_evidence=question.answer_source_evidence or question.gold_evidence,
                        # One sampled page per question: a single-page Basic lookup.
                        design_strategy="basic",
                        answer_scope=infer_answer_scope(question.answer_source_evidence or question.gold_evidence),
                        answer_scope_inferred=True,
                    )
                )
        if not batch_questions and stopped:
            raise JobStopped("已停止，尚未生成任何題目")
        if not batch_questions:
            detail = "；".join(errors[:4])
            raise ProjectError("所有 PDF 均未能生成有效題目" + (f"：{detail}" if detail else ""))
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        question_set = self.question_sets.create_with_questions(
            project_id,
            f"自動問答測試-{stamp}",
            batch_questions,
            description=(
                ("已停止，部分題目。" if stopped else "")
                + f"每份 PDF 目標 {questions_per_pdf} 題；生題模型 {generation_model}。"
                + ("未完成項目：" + "；".join(errors) if errors else "")
            ),
            method=method,
        )
        return question_set

    def _generate_by_strategy(
        self, project_id, samples, total, strategy_mix, parallel, generation_model, method,
        reasoning_effort, progress_callback, stop_event,
    ) -> QuestionSet:
        if progress_callback:
            progress_callback(0, "正在依策略尋找相關原文")
        result = self.strategy_generator.generate(
            project_id, samples, total, strategy_mix, generation_model,
            reasoning_effort=reasoning_effort, parallel=parallel,
            progress_callback=progress_callback, stop_event=stop_event,
        )
        stopped = bool(stop_event is not None and stop_event.is_set())
        if not result.questions:
            if stopped:
                raise JobStopped("已停止，尚未生成任何題目")
            detail = "；".join((*result.notes, *result.errors)[:4])
            raise ProjectError("未能生成任何有效題目" + (f"：{detail}" if detail else ""))
        if progress_callback:
            progress_callback(1, "已停止，正在儲存已生成的題目" if stopped else "題目生成完成，正在儲存題目集")
        batch_questions = [
            BatchQuestion(
                question_id=f"Q{index:04d}",
                question=item.question,
                reference_answer=item.reference_answer,
                gold_evidence=item.answer_source_evidence,
                question_source_evidence=item.question_source_evidence,
                answer_source_evidence=item.answer_source_evidence,
                design_strategy=item.design_strategy,
                answer_scope=item.answer_scope,
                answer_scope_inferred=True,
            )
            for index, item in enumerate(result.questions, start=1)
        ]
        counts = {strategy: 0 for strategy in DESIGN_STRATEGIES}
        for item in result.questions:
            counts[item.design_strategy] += 1
        description = (
            ("已停止，部分題目。" if stopped else "")
            + f"依策略出題（目標 {total} 題）："
            + "、".join(f"{DESIGN_STRATEGY_LABELS[key]} {value}" for key, value in counts.items() if value)
            + f"；生題模型 {generation_model}。"
            + ("Global 題的標準答案只涵蓋抽到的頁面，需人工審核。" if counts["global"] else "")
            + ("".join(f"{note}。" for note in result.notes))
            + (f"未完成項目 {len(result.errors)} 筆，詳見出題紀錄。" if result.errors else "")
        )
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        question_set = self.question_sets.create_with_questions(
            project_id, f"自動問答測試-{stamp}", batch_questions, description=description, method=method,
        )
        self._write_design_log(project_id, question_set, result, strategy_mix, generation_model)
        return question_set

    def _write_design_log(self, project_id, question_set, result, strategy_mix, generation_model) -> None:
        """Record why each question was built from its pages (DRIFT reasoning chains, Local entities)."""
        payload = {
            "question_set_id": question_set.question_set_id,
            "generation_model": generation_model,
            "strategy_mix": dict(strategy_mix),
            "quotas": result.quotas,
            "notes": result.notes,
            "errors": result.errors,
            "skipped_bundles": result.skipped,
            "questions": [
                {
                    "question_id": batch.question_id,
                    **{key: value for key, value in asdict(item).items()
                       if key in {"design_strategy", "answer_scope", "bundle_id", "hint", "reasoning_chain", "entities"}},
                }
                for batch, item in zip(question_set.questions, result.questions)
            ],
        }
        path = self.projects.path_for(project_id) / "runs" / f"question-design-{question_set.question_set_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        QuestionSetService._atomic_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")

    def question_design_log(self, project_id: str, question_set_id: str) -> dict | None:
        """The strategy generation record of a question set, or None for sets made otherwise."""
        if not question_set_id.isalnum():
            return None
        path = self.projects.path_for(project_id) / "runs" / f"question-design-{question_set_id}.json"
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def generate_and_run(
        self,
        project_id: str,
        questions_per_pdf: int,
        parallel_pdf_generation: bool,
        generation_model: str,
        answer_model: str,
        judge_model: str,
        method: str,
        answer_concurrency: int,
        top_k: int = 5,
    ) -> AutomaticQAReport:
        question_set = self.generate_question_set(
            project_id, questions_per_pdf, parallel_pdf_generation, generation_model, method
        )
        return self._run_existing(
            question_set, generation_model, answer_model, judge_model,
            method, answer_concurrency, top_k, (),
        )
    def run_existing(
        self,
        project_id: str,
        question_set_id: str,
        answer_model: str,
        judge_model: str,
        method: str,
        answer_concurrency: int,
        top_k: int = 5,
    ) -> AutomaticQAReport:
        question_set = self.question_sets.get(project_id, question_set_id)
        return self._run_existing(
            question_set,
            "—",
            answer_model,
            judge_model,
            method,
            answer_concurrency,
            top_k,
            (),
        )

    def answer_existing(
        self,
        project_id: str,
        question_set_id: str,
        answer_model: str,
        method: str,
        answer_concurrency: int,
        response_type: str = "Single Paragraph",
        progress_callback: Callable[[int, int], None] | None = None,
        reasoning_effort: str = "medium",
        stop_event: threading.Event | None = None,
        bypass_cache: bool = False,
    ) -> AutomaticQAReport:
        """Generate and persist answers only; judging is a separate user action."""
        self.judging.preserve_result(project_id, question_set_id)
        report = self._run_existing(
            self.question_sets.get(project_id, question_set_id),
            "—",
            answer_model,
            "—",
            method,
            answer_concurrency,
            5,
            (),
            evaluate=False,
            response_type=response_type,
            progress_callback=progress_callback,
            reasoning_effort=reasoning_effort,
            stop_event=stop_event,
            bypass_cache=bypass_cache,
        )
        self.judging.clear_result(project_id, question_set_id)
        if any(item.status == "COMPLETED" for item in report.question_set.questions):
            try:
                save_run(self.projects.path_for(project_id), report.question_set, "answers")
            except OSError as exc:  # the answers are already saved in the question set
                logger.warning("無法保存作答歷史：%s", exc)
        return report

    def _save_retrieval_history(self, project_id, question_set_id, judge, retrieval) -> None:
        """Add the retrieval metrics to the evaluation's own history file."""
        if judge is None or not judge.history_file:
            return
        try:
            update_run(
                self.projects.path_for(project_id), question_set_id, judge.history_file,
                retrieval=retrieval_section(retrieval),
            )
        except (OSError, ValueError) as exc:
            logger.warning("無法保存檢索指標歷史：%s", exc)

    def evaluate_existing(
        self,
        project_id: str,
        question_set_id: str,
        answer_model: str,
        judge_model: str,
        method: str,
        top_k: int = 5,
        concurrency: int = 3,
        response_type: str = "Single Paragraph",
        progress_callback: Callable[[int, int], None] | None = None,
        reasoning_effort: str = "medium",
        enable_llm_judge: bool = True,
        enable_classic_metrics: bool = False,
        stop_event: threading.Event | None = None,
    ) -> AutomaticQAReport:
        """Judge saved answers; a stop keeps the scores finished so far and skips the retrieval metrics."""
        if not enable_llm_judge and not enable_classic_metrics:
            raise ProjectError("至少啟用一種評測方式")
        question_set = self.question_sets.get(project_id, question_set_id)
        if question_set.response_type != response_type:
            raise ProjectError("回答格式與已生成答案不同；請先使用目前格式重新生成回答")
        if not question_set.questions or not all(
            item.status == "COMPLETED" and item.answer.strip()
            for item in question_set.questions
        ):
            raise ProjectError("請先按「檢索並生成回答」完成所有題目的系統回答")
        judge = None
        judge_error = None
        try:
            judge = self.judging.evaluate(
                project_id, question_set_id, model=judge_model, concurrency=concurrency,
                progress_callback=progress_callback,
                reasoning_effort=reasoning_effort,
                enable_llm_judge=enable_llm_judge,
                enable_classic_metrics=enable_classic_metrics,
                stop_event=stop_event,
            )
            judge_error = judge.judge_error
        except ProjectError as exc:
            judge_error = str(exc)
        stopped = bool(judge and judge.stopped)
        retrieval = None
        retrieval_error = None
        if stopped:
            return AutomaticQAReport(
                question_set=question_set, generation_model="—", answer_model=answer_model,
                judge_model=judge_model, generation_errors=(), answers=(), judge=judge,
                judge_error=judge_error, retrieval=None, retrieval_error=None, stopped=True,
            )
        try:
            # Score the evidence of the strategy that produced the saved answers; the page's
            # method selector may have been reset (e.g. to Local) since answers were generated.
            retrieval = self.retrieval.evaluate(
                project_id, question_set_id, top_k=top_k, method=question_set.method or method
            )
            self._save_retrieval_history(project_id, question_set_id, judge, retrieval)
        except ProjectError as exc:
            retrieval_error = str(exc)
        return AutomaticQAReport(
            question_set=question_set,
            generation_model="—",
            answer_model=answer_model,
            judge_model=judge_model,
            generation_errors=(),
            answers=(),
            judge=judge,
            judge_error=judge_error,
            retrieval=retrieval,
            retrieval_error=retrieval_error,
        )

    def _run_existing(
        self,
        question_set: QuestionSet,
        generation_model: str,
        answer_model: str,
        judge_model: str,
        method: str,
        concurrency: int,
        top_k: int,
        generation_errors: tuple[str, ...],
        evaluate: bool = True,
        response_type: str = "Single Paragraph",
        progress_callback: Callable[[int, int], None] | None = None,
        reasoning_effort: str = "medium",
        stop_event: threading.Event | None = None,
        bypass_cache: bool = False,
    ) -> AutomaticQAReport:
        """Answer every question. Setting `stop_event` sends no new questions and terminates the
        running query workers; answered questions are saved and the rest go back to PENDING."""
        if concurrency < 1 or concurrency > 32:
            raise ProjectError("回答並行數必須介於 1 到 32")
        pending = [item for item in question_set.questions]
        results: dict[str, QueryResult] = {}
        def answer(item: BatchQuestion) -> QueryResult:
            raise_if_stopped(stop_event)
            kwargs = {"stop_event": stop_event} if stop_event is not None else {}
            if bypass_cache:
                kwargs["bypass_cache"] = True
            return self.querying.ask(
                question_set.project_id, item.question, method,
                chat_model=answer_model, response_type=response_type, source="automatic_qa",
                reasoning_effort=reasoning_effort, **kwargs,
            )
        if progress_callback:
            progress_callback(0, len(pending))
        stopped = False
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(answer, item): item for item in pending}
            for future in as_completed(futures):
                item = futures[future]
                if stop_event is not None and stop_event.is_set() and not stopped:
                    stopped = True
                    # Queued tasks check the stop flag before any request; cancelling them
                    # instead would leave as_completed waiting forever.
                try:
                    results[item.question_id] = future.result()
                except JobStopped:
                    continue
                except Exception as exc:
                    # QueryService normally converts GraphRAG process failures to QueryResult;
                    # unexpected setup errors remain visible through the report.
                    results[item.question_id] = QueryResult(
                        query_id="", project_id=question_set.project_id, question=item.question,
                        method=method, status="FAILED", answer="", error=str(exc), started_at="",
                        completed_at="", duration_seconds=0,
                    )
                if progress_callback:
                    progress_callback(len(results), len(pending))
        unfinished = [item.question_id for item in pending if item.question_id not in results] if stopped else []
        updated = self.question_sets.update_answers(
            question_set.project_id, question_set.question_set_id, results, method,
            response_type=response_type, reset_question_ids=unfinished,
        )
        if not evaluate or stopped:
            return AutomaticQAReport(
                question_set=updated,
                generation_model=generation_model,
                answer_model=answer_model,
                judge_model=judge_model,
                generation_errors=generation_errors,
                answers=tuple(results[item.question_id] for item in updated.questions if item.question_id in results),
                judge=None,
                judge_error=None,
                retrieval=None,
                retrieval_error=None,
                stopped=stopped,
            )
        judge = None
        judge_error = None
        try:
            judge = self.judging.evaluate(
                updated.project_id, updated.question_set_id, model=judge_model,
                reasoning_effort=reasoning_effort,
            )
        except ProjectError as exc:
            judge_error = str(exc)
        retrieval = None
        retrieval_error = None
        try:
            retrieval = self.retrieval.evaluate(
                updated.project_id, updated.question_set_id, top_k=top_k, method=method
            )
            self._save_retrieval_history(updated.project_id, updated.question_set_id, judge, retrieval)
        except ProjectError as exc:
            retrieval_error = str(exc)
        return AutomaticQAReport(
            question_set=updated,
            generation_model=generation_model,
            answer_model=answer_model,
            judge_model=judge_model,
            generation_errors=generation_errors,
            answers=tuple(results[item.question_id] for item in updated.questions),
            judge=judge,
            judge_error=judge_error,
            retrieval=retrieval,
            retrieval_error=retrieval_error,
        )
