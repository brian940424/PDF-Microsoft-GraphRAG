"""Persistent, cancellable comparisons of Microsoft GraphRAG query strategies."""

from __future__ import annotations

import json
import hashlib
import inspect
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import yaml

from .adjacent_passages import ADJACENT_PASSAGES_VERSION
from .manual_scope import MANUAL_SCOPE_VERSION
from .agentic_search import AgenticSearch
from .automatic_evaluation import (
    AutomaticEvaluationService,
    JudgeScore,
    average_judge_score,
    combined_judge_reason,
    extra_error_share,
    judge_panel_summary,
    judge_scores_from_dicts,
    project_document_only_score,
)
from .connections import (
    DEFAULT_REASONING_EFFORT,
    REASONING_EFFORT_OPTIONS,
    ConnectionSettings,
    MAX_JUDGE_MODELS,
    configure_completion_model,
    configure_embedding_model,
    format_judge_models,
    parse_judge_models,
)
from .evidence import Evidence, EvidenceService
from .evaluation.classic_metrics import answer_term_scores, exact_match_score, f1_score, metric_max_over_ground_truths
from .duplicate_passages import PageEquivalence, with_duplicate_citations
from .entity_citations import with_entity_citations
from .evaluation.source_scoring import DEFAULT_SOURCE_WEIGHT, combined_score, partial_hit_floor, source_score
from .projects import ProjectError, ProjectStore
from .question_sets import (
    ANSWER_SCOPE_LABELS, ANSWER_SCOPES, DESIGN_STRATEGIES, DESIGN_STRATEGY_LABELS, UNCLASSIFIED_LABEL,
    BatchQuestion, QuestionSet, QuestionSetService,
)
from .retrieval_evaluation import compute_source_metrics
from .querying import QueryExecution
from .query_cache import QueryResultCache, index_signature, normalize_query
from .semantic_query_cache import (
    candidate as semantic_candidate, proxy_embedding, read_project_mode,
    scope_hash as semantic_scope_hash, semantic_config,
)
from .answer_prompts import ANSWER_PROMPT_VERSION, install_answer_prompts
from .global_prefilter import DEFAULT_GLOBAL_REPORT_TOP_N, GLOBAL_REPORT_PREFILTER_VERSION
from .global_rewrite import GLOBAL_SOURCE_REWRITE_VERSION
from .local_ranking import LOCAL_RANKING_VERSION
from .llm_usage import ANSWER_CHECK_STAGE, SEARCH_STAGE, aggregate_cost, query_cost_summary, tag_calls, usage_metadata
from .strategy_routing import (
    SearchOutcome, StrategyRouter, context_source_count, evidence_page_records, question_identifiers,
    search_with_fallback,
)


EXPERIMENT_METHODS = ("local", "global", "drift", "basic")
EXPERIMENT_AUTO_METHOD = "auto"
EXPERIMENT_AGENTIC_METHOD = "agentic"
EXPERIMENT_GROUP_METHODS = (*EXPERIMENT_METHODS, EXPERIMENT_AGENTIC_METHOD, EXPERIMENT_AUTO_METHOD)
EVIDENCE_METHODS = frozenset({"local", "basic", "drift"})
DEFAULT_EXPERIMENT_RESPONSE_TYPE = "Single Paragraph"
EXPERIMENT_RESPONSE_TYPE_OPTIONS = (
    ("單句", "Single Sentence"),
    ("3–7 點條列", "List of 3-7 Points"),
    ("單段回答", "Single Paragraph"),
    ("多頁報告", "Multi-Page Report"),
    ("2–3 句精簡回答", "2-3 concise sentences"),
    ("精簡段落；流程題以編號列必要步驟", "A concise paragraph; use numbered steps only for procedures"),
    ("簡短回答，不要前言", "A short answer with no preamble"),
)
EXPERIMENT_RESPONSE_TYPES = tuple(value for _, value in EXPERIMENT_RESPONSE_TYPE_OPTIONS)
EXPERIMENT_REASONING_EFFORT_OPTIONS = (("低", "low"), ("中", "medium"), ("高", "high"))
EXPERIMENT_STRATEGY_PARAMETER_SPECS = {
    "local": (
        ("community_level", "Community 層級", "int", 2, 0, 10),
        ("text_unit_prop", "原文片段比例", "float", 0.5, 0, 1),
        ("community_prop", "社群報告比例", "float", 0.15, 0, 1),
        ("conversation_history_max_turns", "對話歷史輪數", "int", 5, 0, 50),
        ("top_k_entities", "相關實體數", "int", 10, 1, 100),
        ("top_k_relationships", "相關關係數", "int", 10, 1, 100),
        ("max_context_tokens", "最大上下文 Token", "int", 12000, 100, 100000),
    ),
    "global": (
        ("community_level", "Community 層級", "int", 2, 0, 10),
        ("dynamic_community_selection", "啟用動態社群選擇", "bool", False, None, None),
        ("global_report_top_n", "預篩社群報告數（0 為不預篩）", "int", DEFAULT_GLOBAL_REPORT_TOP_N, 0, 5000),
        ("global_source_rewrite", "以原文段落二次作答", "bool", True, None, None),
        ("max_context_tokens", "最大上下文 Token", "int", 12000, 100, 100000),
        ("data_max_tokens", "Map 階段資料 Token 上限", "int", 12000, 100, 100000),
        ("map_max_length", "Map 回答長度上限（字）", "int", 1000, 100, 10000),
        ("reduce_max_length", "Reduce 回答長度上限（字）", "int", 2000, 100, 10000),
        ("dynamic_search_threshold", "動態選擇相關門檻", "int", 1, 0, 100),
        ("dynamic_search_keep_parent", "保留父層社群", "bool", False, None, None),
        ("dynamic_search_num_repeats", "社群評估重複次數", "int", 1, 1, 10),
        ("dynamic_search_use_summary", "使用社群摘要", "bool", False, None, None),
        ("dynamic_search_max_level", "動態搜尋最高層級", "int", 2, 0, 10),
    ),
    "drift": (
        ("community_level", "Community 層級", "int", 2, 0, 10),
        ("n_depth", "探索深度（輪數）", "int", 3, 1, 10),
        ("drift_k_followups", "每輪 Follow-up 上限", "int", 20, 1, 100),
        ("primer_folds", "Primer 報告分組數", "int", 5, 1, 50),
        ("local_search_text_unit_prop", "原文片段比例", "float", 0.9, 0, 1),
        ("local_search_community_prop", "社群報告比例", "float", 0.1, 0, 1),
        ("local_search_top_k_mapped_entities", "局部搜尋實體數", "int", 10, 1, 100),
        ("local_search_top_k_relationships", "局部搜尋關係數", "int", 10, 1, 100),
        ("local_search_max_data_tokens", "每輪最大上下文 Token", "int", 12000, 100, 100000),
        ("local_search_temperature", "每輪回答 Temperature", "float", 0.0, 0, 2),
        ("local_search_top_p", "每輪回答 Top P", "float", 1.0, 0, 1),
        ("local_search_n", "每輪候選回答數", "int", 1, 1, 10),
    ),
    "basic": (
        ("k", "取回文字片段數（k）", "int", 10, 1, 100),
        ("max_context_tokens", "最大上下文 Token", "int", 12000, 100, 100000),
    ),
}
EXPERIMENT_STRATEGY_CONFIG_KEYS = {
    "local": {
        "text_unit_prop", "community_prop", "conversation_history_max_turns",
        "top_k_entities", "top_k_relationships", "max_context_tokens",
    },
    "global": {
        "max_context_tokens", "data_max_tokens", "map_max_length", "reduce_max_length",
        "dynamic_search_threshold", "dynamic_search_keep_parent", "dynamic_search_num_repeats",
        "dynamic_search_use_summary", "dynamic_search_max_level",
    },
    "drift": {
        "n_depth", "drift_k_followups", "primer_folds", "local_search_text_unit_prop",
        "local_search_community_prop", "local_search_top_k_mapped_entities",
        "local_search_top_k_relationships", "local_search_max_data_tokens", "local_search_n",
        "local_search_temperature", "local_search_top_p",
    },
    "basic": {"k", "max_context_tokens"},
}
# Context key that carries the query worker's LLM call records back to `_generate_case`.
LLM_CALLS_CONTEXT_KEY = "_llm_calls"
UNSUPPORTED_RETRIEVAL_METRICS = "暫不可計算：Global 社群報告尚未可靠映射至原始文件"


def default_strategy_parameters() -> dict[str, dict[str, object]]:
    return {
        method: {name: default for name, _label, _kind, default, _minimum, _maximum in specs}
        for method, specs in EXPERIMENT_STRATEGY_PARAMETER_SPECS.items()
    }


@dataclass(frozen=True, slots=True)
class ExperimentGroup:
    group_id: str
    name: str
    answer_model: str
    method: str
    response_type: str = DEFAULT_EXPERIMENT_RESPONSE_TYPE
    answer_reasoning_effort: str = DEFAULT_REASONING_EFFORT
    strategy_parameters: dict[str, dict[str, object]] = field(default_factory=default_strategy_parameters)


LEGACY_QUALITY_KEYS = ("answer_point_coverage_percent", "unsupported_claim_count", "refusal_correctness")


@dataclass(frozen=True, slots=True)
class ExperimentQuestionResult:
    group_id: str
    group_name: str
    answer_model: str
    judge_model: str
    method: str
    question_id: str
    question: str
    source_documents: tuple[str, ...]
    correct_answer: str
    actual_answer: str
    evaluation_result: int | str
    evaluation_reason: str
    answer_source_rank: int | None
    retrieval_metrics_status: str
    status: str
    error: str | None = None
    response_type: str = DEFAULT_EXPERIMENT_RESPONSE_TYPE
    retrieved_evidence: tuple[Evidence, ...] = ()
    dataset_id: str = ""
    dataset_name: str = ""
    answer_reasoning_effort: str = DEFAULT_REASONING_EFFORT
    routed_method: str = ""
    routing_reason: str = ""
    execution_trace: dict[str, object] = field(default_factory=dict)
    duration_seconds: float | None = None
    answer_em: float | None = None
    answer_f1: float | None = None
    judge_scores: tuple[JudgeScore, ...] = ()
    manual_override: bool = False
    answer_term_hit: float | None = None
    answer_term_coverage: float | None = None
    source_score: float | None = None
    # F-66 design metadata copied from the question; "" means unclassified.
    design_strategy: str = ""
    answer_scope: str = ""

    @property
    def effective_method(self) -> str:
        """The strategy GraphRAG actually ran; differs from ``method`` only for auto groups."""
        return self.routed_method or self.method


@dataclass(frozen=True, slots=True)
class ExperimentGroupSummary:
    group_id: str
    group_name: str
    answer_model: str
    judge_model: str
    method: str
    question_count: int
    completed_count: int
    correct_count: int
    partial_correct_count: int
    incorrect_count: int
    accuracy: float | None
    score_accuracy: float | None
    evidence_hit_rate: float | None
    evidence_precision: float | None
    document_hit_rate: float | None
    no_evidence_question_count: int
    retrieval_metrics_status: str
    response_type: str = DEFAULT_EXPERIMENT_RESPONSE_TYPE
    answer_reasoning_effort: str = DEFAULT_REASONING_EFFORT
    strategy_parameters: dict[str, object] = field(default_factory=dict)
    average_latency_seconds: float | None = None
    p95_latency_seconds: float | None = None
    average_search_steps: float | None = None
    average_agent_model_calls: float | None = None
    estimated_cost_usd: float | None = None
    cost_status: str = "此適配器未提供 Token 用量，成本未知"
    average_answer_em: float | None = None
    average_answer_f1: float | None = None
    judge_average_scores: dict[str, float] = field(default_factory=dict)
    judge_disagreement_count: int = 0
    average_answer_term_hit: float | None = None
    average_answer_term_coverage: float | None = None
    average_source_score: float | None = None
    combined_score_accuracy: float | None = None
    average_llm_calls: float | None = None
    average_total_tokens: float | None = None
    first_choice_hit_rate: float | None = None


@dataclass(frozen=True, slots=True)
class RetrievalExperimentRun:
    project_id: str
    project_name: str
    question_set_id: str
    question_set_name: str
    status: str
    max_concurrency: int
    question_count: int
    started_at: str
    completed_at: str | None
    groups: tuple[ExperimentGroupSummary, ...]
    results: tuple[ExperimentQuestionResult, ...]
    question_set_ids: tuple[str, ...] = ()
    question_set_names: tuple[str, ...] = ()
    enable_llm_judge: bool = True
    enable_classic_metrics: bool = False
    source_weight: float = DEFAULT_SOURCE_WEIGHT


QueryFunction = Callable[..., tuple[str, dict[str, object]]]
UpdateFunction = Callable[[RetrievalExperimentRun], None]


class RetrievalExperimentService:
    def __init__(
        self,
        projects: ProjectStore,
        question_sets: QuestionSetService,
        connections: ConnectionSettings,
        judging: AutomaticEvaluationService,
        query_function: QueryFunction | None = None,
        router: StrategyRouter | None = None,
        agentic_search: AgenticSearch | None = None,
    ) -> None:
        self.projects = projects
        self.question_sets = question_sets
        self.connections = connections
        self.judging = judging
        self.query_function = query_function or self._graphrag_query
        self.router = router or StrategyRouter()
        self.agentic_search = agentic_search or AgenticSearch()
        self._lock = threading.RLock()

    def _supports_judge_model(self, model: object) -> bool:
        supports = getattr(self.judging, "supports_judge_model", None)
        return supports(model) if callable(supports) else model in self.connections.available_chat_models()

    def _supports_judge_reasoning(self, model: object) -> bool:
        """True when any model of the judge panel accepts reasoning_effort."""
        supports = getattr(self.judging, "supports_judge_reasoning", None)
        return any(
            supports(item) if callable(supports) else self.connections.supports_reasoning(item)
            for item in parse_judge_models(model)
        )

    def _validate_judge_models(self, value: object) -> str:
        """Validate a judge panel and return its saved comma-joined form."""
        models = parse_judge_models(value)
        if not models:
            raise ProjectError("請至少選擇一個評測模型")
        if len(models) > MAX_JUDGE_MODELS:
            raise ProjectError(f"評測模型最多選擇 {MAX_JUDGE_MODELS} 個")
        if not all(self._supports_judge_model(item) for item in models):
            raise ProjectError("全域評測模型不支援")
        return format_judge_models(models)

    @classmethod
    def _grade_counts(cls, values) -> tuple[int, int, int, float]:
        """Full (2), partial (between 0 and 2) and incorrect (0) counts plus the score sum."""
        grades = [grade for grade in (cls._parse_grade(value) for value in values) if grade is not None]
        full = sum(grade == 2 for grade in grades)
        incorrect = sum(grade == 0 for grade in grades)
        return full, len(grades) - full - incorrect, incorrect, float(sum(grades))

    @classmethod
    def _source_stats(
        cls, items, total: int, weight: float = DEFAULT_SOURCE_WEIGHT,
    ) -> tuple[float | None, float | None]:
        """Average cited-source score and the combined (judge 0–2 → 0–1, plus source bonus) accuracy.

        ``items`` are result dicts or ``ExperimentQuestionResult`` objects; questions without a
        judge grade contribute 0 to the combined accuracy, like ``score_accuracy``.
        """
        def value(item, key):
            return item.get(key) if isinstance(item, dict) else getattr(item, key, None)

        sources = [value(item, "source_score") for item in items]
        combined_sum = 0.0
        for item in items:
            grade = cls._parse_grade(value(item, "evaluation_result"))
            if grade is not None:
                bonus_share = 0.0 if value(item, "manual_override") else extra_error_share(
                    judge_scores_from_dicts(value(item, "judge_scores"))
                )
                combined_sum += combined_score(grade / 2, value(item, "source_score"), weight, bonus_share)
        average_source = cls._mean_present(sources)
        return (
            round(average_source, 4) if average_source is not None else None,
            round(combined_sum / total, 4) if total else None,
        )

    def load(self, project_id: str) -> dict[str, object]:
        self.projects.get(project_id)
        try:
            value = json.loads(self._path(project_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"groups": [], "question_set_id": "", "question_set_ids": [], "max_concurrency": 5,
                    "judge_model": self.connections.get_chat_model(), "evaluation_mode": "strict",
                    "enable_llm_judge": True, "enable_classic_metrics": False, "run": None}
        except (OSError, json.JSONDecodeError) as exc:
            raise ProjectError("檢索實驗保存資料無法讀取") from exc
        value.setdefault("groups", [])
        value.setdefault("question_set_id", "")
        value["question_set_ids"] = self._normalize_question_set_ids(
            value.get("question_set_ids") or value.get("question_set_id")
        )
        value.setdefault("max_concurrency", 5)
        value.setdefault("evaluation_mode", "strict")
        value.setdefault("enable_llm_judge", True)
        value.setdefault("enable_classic_metrics", False)
        if value["evaluation_mode"] not in {"strict", "lenient"}:
            value["evaluation_mode"] = "strict"
        value.setdefault("run", None)
        legacy_groups = value.get("groups", [])
        legacy_judge = next((
            item.get("judge_model") for item in legacy_groups
            if isinstance(item, dict) and item.get("judge_model")
        ), None)
        value.setdefault("judge_model", legacy_judge or self.connections.get_chat_model())
        value["groups"] = [
            {key: field for key, field in item.items() if key != "judge_model"}
            for item in legacy_groups if isinstance(item, dict)
        ]
        migrated = False
        for group in value["groups"]:
            saved = group.get("strategy_parameters")
            if not isinstance(saved, dict):
                saved = {}
                migrated = True
            defaults = default_strategy_parameters()
            normalized = {}
            for method, params in defaults.items():
                current_params = saved.get(method)
                if not isinstance(current_params, dict):
                    current_params = {}
                    migrated = migrated or method not in saved
                normalized[method] = {**params, **current_params}
            if normalized != saved:
                migrated = True
            group["strategy_parameters"] = normalized
        run = value.get("run")
        if isinstance(run, dict):
            document_only_score = (
                project_document_only_score(self.projects, project_id) if run.get("results") else 0.0
            )
            for item in run.get("results", []):
                # Partial page hits saved before F-73 scored below the document-only credit.
                source = item.get("source_score")
                if isinstance(source, (int, float)) and partial_hit_floor(source, document_only_score) != source:
                    item["source_score"] = partial_hit_floor(source, document_only_score)
                    migrated = True
                old = item.get("evaluation_result")
                grade = self._parse_grade(old)
                if grade is not None and old != grade:
                    item["evaluation_result"] = grade
                    migrated = True
            for group in run.get("groups", []):
                group_results = [item for item in run.get("results", []) if item.get("group_id") == group.get("group_id")]
                full, partial, incorrect, score_sum = self._grade_counts(
                    item.get("evaluation_result") for item in group_results
                )
                total = int(group.get("question_count", len(group_results)))
                judge_enabled = bool(run.get("enable_llm_judge", True))
                average_source, combined_accuracy = self._source_stats(
                    group_results, total, float(run.get("source_weight", DEFAULT_SOURCE_WEIGHT)),
                )
                updated = {
                    "correct_count": full, "partial_correct_count": partial,
                    "incorrect_count": incorrect,
                    "accuracy": full / total if total and judge_enabled else None,
                    "score_accuracy": score_sum / (2 * total) if total and judge_enabled else None,
                    "average_answer_em": self._mean_present(item.get("answer_em") for item in group_results),
                    "average_answer_f1": self._mean_present(item.get("answer_f1") for item in group_results),
                    "average_answer_term_hit": self._mean_present(item.get("answer_term_hit") for item in group_results),
                    "average_answer_term_coverage": self._mean_present(item.get("answer_term_coverage") for item in group_results),
                    "average_source_score": average_source,
                    "combined_score_accuracy": combined_accuracy if judge_enabled else None,
                }
                if any(group.get(key) != field for key, field in updated.items()):
                    group.update(updated)
                    migrated = True
        if migrated:
            self._write(project_id, value)
        return value

    def save_configuration(
        self,
        project_id: str,
        groups: Sequence[ExperimentGroup],
        question_set_id: str | Sequence[str],
        max_concurrency: int,
        judge_model: str | None = None,
        enable_llm_judge: bool | None = None,
        enable_classic_metrics: bool | None = None,
    ) -> None:
        if not 1 <= max_concurrency <= 32:
            raise ProjectError("最大並行請求數必須介於 1 到 32")
        self._validate_groups(groups)
        current = self.load(project_id)
        current["groups"] = [asdict(group) for group in groups]
        if judge_model is not None:
            current["judge_model"] = self._validate_judge_models(judge_model)
        question_set_ids = self._normalize_question_set_ids(question_set_id)
        current["question_set_ids"] = question_set_ids
        current["question_set_id"] = question_set_ids[0] if question_set_ids else ""
        current["max_concurrency"] = max_concurrency
        if enable_llm_judge is not None:
            current["enable_llm_judge"] = bool(enable_llm_judge)
        if enable_classic_metrics is not None:
            current["enable_classic_metrics"] = bool(enable_classic_metrics)
        self._write(project_id, current)

    def set_evaluation_mode(self, project_id: str, evaluation_mode: str) -> dict[str, object]:
        if evaluation_mode not in {"strict", "lenient"}:
            raise ProjectError("不支援的評分方式")
        current = self.load(project_id)
        current["evaluation_mode"] = evaluation_mode
        self._write(project_id, current)
        return current

    def import_question_set(self, project_id: str, filepath: str | Path) -> object:
        return self.import_question_sets(project_id, [filepath])[0]

    def import_question_sets(self, project_id: str, filepaths: Sequence[str | Path]) -> list[object]:
        imported, errors = self.import_question_sets_with_errors(project_id, filepaths)
        if errors:
            raise ProjectError("題目集未匯入，實驗題目集維持原狀：\n- " + "\n- ".join(errors))
        return imported

    def import_question_sets_with_errors(
        self, project_id: str, filepaths: Sequence[str | Path]
    ) -> tuple[list[object], list[str]]:
        """Import JSON or CSV files and add them to the experiment's question sets; nothing is deleted."""
        if not filepaths:
            raise ProjectError("請至少選擇一份 JSON 或 CSV 題目集")
        current = self.load(project_id)
        old_ids = self._normalize_question_set_ids(
            current.get("question_set_ids") or current.get("question_set_id")
        )
        imported = []
        errors = []
        for filepath in filepaths:
            try:
                imported.append(self.question_sets.import_file(project_id, filepath))
            except (ProjectError, OSError, ValueError) as exc:
                errors.append(f"{Path(filepath).name}：{exc}")
        if errors or not imported:
            # A multi-file import is all or nothing: the files saved before a malformed
            # one are removed again, and the experiment keeps its question sets.
            for item in imported:
                try:
                    self.question_sets.delete(project_id, item.question_set_id)
                except (ProjectError, OSError):
                    pass
            return [], errors or ["沒有可匯入的題目集"]
        self.set_question_sets(project_id, [*old_ids, *(item.question_set_id for item in imported)])
        return imported, errors

    def set_question_sets(self, project_id: str, question_set_ids: Sequence[str]) -> dict[str, object]:
        """Use these saved question sets; a changed selection clears the saved run."""
        ids = list(dict.fromkeys(str(item) for item in question_set_ids if item))
        for question_set_id in ids:
            self.question_sets.get(project_id, question_set_id)
        current = self.load(project_id)
        old_ids = self._normalize_question_set_ids(
            current.get("question_set_ids", current.get("question_set_id", ""))
        )
        if ids == old_ids:
            return current
        current["question_set_ids"] = ids
        current["question_set_id"] = ids[0] if ids else ""
        current["run"] = None
        self._write(project_id, current)
        return current

    def uses_question_set(self, project_id: str, question_set_id: str) -> bool:
        state = self.load(project_id)
        return question_set_id in self._normalize_question_set_ids(
            state.get("question_set_ids", state.get("question_set_id", ""))
        )

    def remove_question_set(self, project_id: str, question_set_id: str) -> dict[str, object]:
        """Stop using a question set in the experiment; its file is kept."""
        current = self.load(project_id)
        old_ids = self._normalize_question_set_ids(
            current.get("question_set_ids", current.get("question_set_id", ""))
        )
        if question_set_id not in old_ids:
            raise ProjectError(f"題目集不在檢索實驗清單中：{question_set_id}")
        return self.set_question_sets(project_id, [item for item in old_ids if item != question_set_id])

    @staticmethod
    def _normalize_question_set_ids(value: str | Sequence[str] | object) -> list[str]:
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return list(dict.fromkeys(str(item).strip() for item in value if str(item).strip()))
        return []

    def add_group(self, project_id: str) -> dict[str, object]:
        current = self.load(project_id)
        raw_groups = current["groups"]
        used = {str(group.get("group_id", "")) for group in raw_groups if isinstance(group, dict)}
        index = max((int(group_id[1:]) for group_id in used
                     if group_id.startswith("G") and group_id[1:].isdigit()), default=0) + 1
        while f"G{index:02d}" in used:
            index += 1
        default_model = self.connections.get_chat_model()
        group = ExperimentGroup(f"G{index:02d}", f"實驗組{index}", default_model, "local")
        current["groups"] = [*raw_groups, asdict(group)]
        self._write(project_id, current)
        return current

    def update_group_fields(self, project_id: str, rows: object) -> dict[str, object]:
        """Merge non-empty cell edits; missing/blank rows never delete saved groups."""
        current = self.load(project_id)
        groups = [dict(group) for group in current["groups"] if isinstance(group, dict)]
        by_id = {str(group.get("group_id", "")): group for group in groups}
        if rows is None:
            return current
        for row in rows:
            if isinstance(row, (str, bytes)) or not hasattr(row, "__len__") or len(row) < 4:
                continue
            group = by_id.get(str(row[0] or ""))
            if group is None:
                continue
            for index, field_name in enumerate(("name", "answer_model"), start=1):
                raw_value = row[index]
                if raw_value is None or (isinstance(raw_value, float) and math.isnan(raw_value)):
                    continue
                value = str(raw_value).strip()
                if value:
                    if field_name == "answer_model" and value not in self.connections.available_chat_models():
                        raise ProjectError(f"{group.get('group_id')} 的回答模型不支援")
                    group[field_name] = value
            if len(row) >= 4:
                method = str(row[3] or "").strip()
                if method in EXPERIMENT_GROUP_METHODS:
                    group["method"] = method
                elif method:
                    raise ProjectError(f"{group.get('group_id')} 的 GraphRAG 策略不支援")
        current["groups"] = groups
        self._write(project_id, current)
        return current

    def set_group_method(self, project_id: str, group_id: str, method: str) -> dict[str, object]:
        if method not in EXPERIMENT_GROUP_METHODS:
            raise ProjectError("不支援的 GraphRAG 檢索策略")
        current = self.load(project_id)
        matched = False
        for group in current["groups"]:
            if group.get("group_id") == group_id:
                group["method"] = method
                matched = True
        if matched:
            self._write(project_id, current)
        return current

    def set_group_strategy_parameter(
        self, project_id: str, group_id: str, method: str, name: str, value: object
    ) -> dict[str, object]:
        specs = {item[0]: item for item in EXPERIMENT_STRATEGY_PARAMETER_SPECS.get(method, ())}
        spec = specs.get(name)
        if spec is None:
            raise ProjectError("此策略沒有該設定參數")
        _name, label, kind, _default, minimum, maximum = spec
        if kind == "bool":
            if not isinstance(value, bool):
                raise ProjectError(f"{label}必須為開啟或關閉")
            normalized: object = value
        elif kind == "int":
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or int(value) != float(value):
                raise ProjectError(f"{label}必須是整數")
            normalized = int(value)
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ProjectError(f"{label}必須是有限數值")
            normalized = float(value)
        if minimum is not None and normalized < minimum or maximum is not None and normalized > maximum:
            raise ProjectError(f"{label}必須介於 {minimum} 與 {maximum} 之間")
        current = self.load(project_id)
        matched = False
        for group in current["groups"]:
            if group.get("group_id") != group_id:
                continue
            params = group.setdefault("strategy_parameters", default_strategy_parameters())
            params.setdefault(method, {})[name] = normalized
            matched = True
        if matched:
            self._write(project_id, current)
        return current

    def set_group_answer_model(self, project_id: str, group_id: str, answer_model: str) -> dict[str, object]:
        if answer_model not in self.connections.available_chat_models():
            raise ProjectError("不支援的回答模型")
        current = self.load(project_id)
        matched = False
        for group in current["groups"]:
            if group.get("group_id") == group_id:
                group["answer_model"] = answer_model
                matched = True
        if matched:
            self._write(project_id, current)
        return current

    def set_group_response_type(self, project_id: str, group_id: str, response_type: str) -> dict[str, object]:
        if response_type not in EXPERIMENT_RESPONSE_TYPES:
            raise ProjectError("不支援的 GraphRAG 回答格式")
        current = self.load(project_id)
        matched = False
        for group in current["groups"]:
            if group.get("group_id") == group_id:
                group["response_type"] = response_type
                matched = True
        if matched:
            self._write(project_id, current)
        return current

    def set_group_reasoning_effort(
        self, project_id: str, group_id: str, reasoning_effort: str
    ) -> dict[str, object]:
        if reasoning_effort not in REASONING_EFFORT_OPTIONS:
            raise ProjectError("不支援的推理深度")
        current = self.load(project_id)
        matched = False
        for group in current["groups"]:
            if group.get("group_id") == group_id:
                if not self.connections.supports_reasoning(group.get("answer_model")):
                    raise ProjectError("此回答模型不支援推理深度")
                group["answer_reasoning_effort"] = reasoning_effort
                matched = True
        if matched:
            self._write(project_id, current)
        return current

    def remove_group(self, project_id: str, group_id: str) -> dict[str, object]:
        current = self.load(project_id)
        current["groups"] = [g for g in current["groups"] if g.get("group_id") != group_id]
        self._write(project_id, current)
        return current

    def run(
        self,
        project_id: str,
        question_set_id: str | Sequence[str],
        groups: Sequence[ExperimentGroup],
        max_concurrency: int = 5,
        update_callback: UpdateFunction | None = None,
        judge_model: str | None = None,
        evaluate: bool = True,
        stop_event: threading.Event | None = None,
        bypass_cache: bool = True,
    ) -> RetrievalExperimentRun:
        """Setting `stop_event` sends no new requests; requests already sent finish and are saved."""
        if not groups:
            raise ProjectError("請先新增至少一個實驗組")
        if not 1 <= max_concurrency <= 32:
            raise ProjectError("最大並行請求數必須介於 1 到 32")
        self._validate_groups(groups)
        state = self.load(project_id)
        judge_model = self._validate_judge_models(
            judge_model or str(state.get("judge_model", self.connections.get_chat_model()))
        )
        project = self.projects.get(project_id)
        question_set_ids = self._normalize_question_set_ids(question_set_id)
        if not question_set_ids:
            raise ProjectError("此專案尚未匯入題目集，請先匯入 JSON 或 CSV 題目集")
        question_sets = [self.question_sets.get(project_id, item) for item in question_set_ids]
        if project.status != "INDEXED":
            raise ProjectError("專案尚未完成 GraphRAG 建圖")
        if not any(question_set.questions for question_set in question_sets):
            raise ProjectError("匯入題目集沒有題目")
        missing_answers = [
            f"{question_set.name}/{item.question_id}"
            for question_set in question_sets for item in question_set.questions
            if not item.reference_answer.strip()
        ]
        if missing_answers:
            raise ProjectError("以下題目缺少正確答案，無法評測：" + ", ".join(missing_answers))
        question_count = sum(len(item.questions) for item in question_sets)
        stop_event = stop_event or threading.Event()

        start = datetime.now(timezone.utc).isoformat()
        results: dict[tuple[str, str, str], ExperimentQuestionResult] = {}
        run_status = "running"
        initial_status = "generating_answers" if not evaluate else run_status
        self._persist_run(project_id, question_set_ids, groups, judge_model, max_concurrency, start, initial_status, results)
        work = [
            (group, question_set, question)
            for group in groups for question_set in question_sets for question in question_set.questions
        ]
        executor = ThreadPoolExecutor(max_workers=max_concurrency)
        work_iter = iter(work)
        futures: dict[Future[ExperimentQuestionResult], tuple[ExperimentGroup, object, BatchQuestion]] = {}

        def fill_available_workers() -> None:
            while not stop_event.is_set() and len(futures) < max_concurrency:
                try:
                    group, question_set, question = next(work_iter)
                except StopIteration:
                    return
                worker = self._run_case if evaluate else self._generate_case
                futures[executor.submit(
                    worker, project_id, group, question, judge_model,
                    question_set.question_set_id, question_set.name, bypass_cache,
                )] = (group, question_set, question)

        fill_available_workers()
        try:
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    group, question_set, question = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:  # Preserve an individual failure instead of losing the run.
                        result = self._failed_result(
                            group, question, judge_model, str(exc), question_set.question_set_id, question_set.name
                        )
                    results[(group.group_id, question_set.question_set_id, question.question_id)] = result
                    run_status = "stopping" if stop_event.is_set() else (
                        "evaluating" if evaluate else "generating_answers"
                    )
                    run = self._persist_run(
                        project_id, question_set_ids, groups, judge_model, max_concurrency, start, run_status, results
                    )
                    if update_callback:
                        update_callback(run)
                fill_available_workers()
            executor.shutdown(wait=True, cancel_futures=True)
        except BaseException:
            stop_event.set()
            executor.shutdown(wait=True, cancel_futures=True)
            self._persist_run(project_id, question_set_ids, groups, judge_model, max_concurrency, start, "stopped", results)
            raise

        if stop_event.is_set():
            run_status = "stopped"
        elif evaluate:
            run_status = "completed"
        else:
            expected_count = len(groups) * question_count
            run_status = "answers_completed" if len(results) == expected_count and all(
                item.status == "answered" and item.actual_answer.strip()
                for item in results.values()
            ) else "answers_partial"
        completed_at = datetime.now(timezone.utc).isoformat()
        return self._persist_run(
            project_id, question_set_ids, groups, judge_model, max_concurrency, start, run_status, results, completed_at
        )

    def generate_answers(
        self,
        project_id: str,
        question_set_id: str | Sequence[str],
        groups: Sequence[ExperimentGroup],
        max_concurrency: int = 5,
        update_callback: UpdateFunction | None = None,
        judge_model: str | None = None,
        stop_event: threading.Event | None = None,
        bypass_cache: bool = True,
    ) -> RetrievalExperimentRun:
        """Run retrieval and answer generation only; judging is a separate action."""
        return self.run(
            project_id,
            question_set_id,
            groups,
            max_concurrency,
            update_callback,
            judge_model,
            evaluate=False,
            stop_event=stop_event,
            bypass_cache=bypass_cache,
        )

    def evaluate_answers(
        self,
        project_id: str,
        question_set_id: str | Sequence[str],
        judge_model: str | None = None,
        max_concurrency: int | None = None,
        update_callback: UpdateFunction | None = None,
        evaluation_mode: str | None = None,
        judge_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        enable_llm_judge: bool = True,
        enable_classic_metrics: bool = False,
        stop_event: threading.Event | None = None,
    ) -> RetrievalExperimentRun:
        """Evaluate previously saved answers without repeating GraphRAG retrieval.

        Setting `stop_event` sends no new judge requests; finished evaluations are saved."""
        if not enable_llm_judge and not enable_classic_metrics:
            raise ProjectError("至少啟用一種評測方式")
        state = self.load(project_id)
        evaluation_mode = evaluation_mode or str(state.get("evaluation_mode", "strict"))
        if evaluation_mode not in {"strict", "lenient"}:
            raise ProjectError("不支援的評分方式")
        run_state = state.get("run")
        question_set_ids = self._normalize_question_set_ids(question_set_id)
        run_question_set_ids = self._normalize_question_set_ids(
            run_state.get("question_set_ids", run_state.get("question_set_id", ""))
            if isinstance(run_state, dict) else ""
        )
        if not isinstance(run_state, dict) or run_question_set_ids != question_set_ids:
            raise ProjectError("請先執行「檢索並生成答案」")
        groups = [ExperimentGroup(**item) for item in state.get("groups", [])]
        if not groups:
            raise ProjectError("請先新增至少一個實驗組")
        judge_model = judge_model or str(state.get("judge_model", self.connections.get_chat_model()))
        judge_model = (
            self._validate_judge_models(judge_model) if enable_llm_judge else format_judge_models(judge_model)
        )
        concurrency = int(max_concurrency or state.get("max_concurrency", 5))
        if not 1 <= concurrency <= 32:
            raise ProjectError("最大並行請求數必須介於 1 到 32")
        state["evaluation_mode"] = evaluation_mode
        state["enable_llm_judge"] = enable_llm_judge
        state["enable_classic_metrics"] = enable_classic_metrics
        self._write(project_id, state)
        question_sets = [self.question_sets.get(project_id, item) for item in question_set_ids]
        dataset_by_id = {item.question_set_id: item for item in question_sets}
        results: dict[tuple[str, str, str], ExperimentQuestionResult] = {}
        for item in run_state.get("results", []):
            result = self._result_from_dict(item)
            dataset_id = result.dataset_id or question_set_ids[0]
            results[(result.group_id, dataset_id, result.question_id)] = result
        work: list[tuple[ExperimentGroup, object, BatchQuestion, ExperimentQuestionResult]] = []
        for group in groups:
            for question_set in question_sets:
                for question in question_set.questions:
                    result = results.get((group.group_id, question_set.question_set_id, question.question_id))
                    if result is None or not result.actual_answer.strip():
                        raise ProjectError(
                            f"{group.name}／{question_set.name} 的題目 {question.question_id} 尚未完成回答；請先生成所有答案"
                        )
                    if (
                        result.answer_model != group.answer_model
                        or result.method != group.method
                        or result.response_type != group.response_type
                        or result.answer_reasoning_effort != group.answer_reasoning_effort
                    ):
                        raise ProjectError(f"{group.name} 的模型、推理深度、檢索策略或回答格式已變更；請重新生成答案")
                    if result.question != question.question or result.correct_answer != question.reference_answer:
                        raise ProjectError(f"{question_set.name} 的題目 {question.question_id} 已變更；請重新生成答案")
                    work.append((group, question_set, question, result))

        stop_event = stop_event or threading.Event()
        started_at = str(run_state.get("started_at") or datetime.now(timezone.utc).isoformat())
        self._persist_run(
            project_id, question_set_ids, groups, judge_model, concurrency,
            started_at, "evaluating", results, evaluation_mode=evaluation_mode,
            enable_llm_judge=enable_llm_judge, enable_classic_metrics=enable_classic_metrics,
        )
        futures: dict[Future[ExperimentQuestionResult], tuple[ExperimentGroup, object, BatchQuestion]] = {}
        work_iter = iter(work)
        executor = ThreadPoolExecutor(max_workers=concurrency)

        def fill_available_workers() -> None:
            while not stop_event.is_set() and len(futures) < concurrency:
                try:
                    group, question_set, question, result = next(work_iter)
                except StopIteration:
                    return
                future = executor.submit(
                    self._evaluate_case, project_id, group, question, judge_model, result, evaluation_mode,
                    judge_reasoning_effort, enable_llm_judge, enable_classic_metrics,
                )
                futures[future] = (group, question_set, question)

        fill_available_workers()
        try:
            while futures:
                done, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done:
                    group, question_set, question = futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = self._failed_result(
                            group, question, judge_model, str(exc), question_set.question_set_id, question_set.name
                        )
                    results[(group.group_id, question_set.question_set_id, question.question_id)] = result
                    status = "stopping" if stop_event.is_set() else "evaluating"
                    updated = self._persist_run(
                        project_id, question_set_ids, groups, judge_model, concurrency,
                        started_at, status, results, evaluation_mode=evaluation_mode,
                        enable_llm_judge=enable_llm_judge, enable_classic_metrics=enable_classic_metrics,
                    )
                    if update_callback:
                        update_callback(updated)
                fill_available_workers()
            executor.shutdown(wait=True, cancel_futures=True)
        except BaseException:
            stop_event.set()
            executor.shutdown(wait=True, cancel_futures=True)
            self._persist_run(
                project_id, question_set_ids, groups, judge_model, concurrency,
                started_at, "stopped", results, evaluation_mode=evaluation_mode,
                enable_llm_judge=enable_llm_judge, enable_classic_metrics=enable_classic_metrics,
            )
            raise

        run_status = "stopped" if stop_event.is_set() else "completed"
        return self._persist_run(
            project_id, question_set_ids, groups, judge_model, concurrency,
            started_at, run_status, results, datetime.now(timezone.utc).isoformat(),
            evaluation_mode=evaluation_mode,
            enable_llm_judge=enable_llm_judge, enable_classic_metrics=enable_classic_metrics,
        )

    def update_manual_judgments(
        self, project_id: str, judgments: Sequence[tuple[str, ...]]
    ) -> dict[str, object]:
        """Persist user-edited 0/1/2 grades and refresh per-group statistics."""
        state = self.load(project_id)
        run = state.get("run")
        if not isinstance(run, dict):
            raise ProjectError("目前沒有可修改的檢索實驗結果")
        results = run.get("results", [])
        changed = False
        for judgment in judgments:
            if len(judgment) == 4:
                group_name, dataset_id, question_id, raw_correct = judgment
            elif len(judgment) == 3:
                group_name, question_id, raw_correct = judgment
                dataset_id = ""
            else:
                continue
            score = self._parse_grade(raw_correct)
            if score is None:
                continue
            for item in results:
                if (
                    item.get("group_name") != group_name or item.get("question_id") != question_id
                    or (dataset_id and item.get("dataset_id") != dataset_id)
                ):
                    continue
                next_result = score
                if item.get("evaluation_result") == "評判失敗":
                    continue
                current = self._parse_grade(item.get("evaluation_result"))
                # Fractional averages are shown with two decimals; an untouched cell is not an edit.
                if current is None or abs(current - next_result) >= 0.005:
                    item["evaluation_result"] = next_result
                    if item.get("judge_scores"):
                        # Keep each judge's own score and reason; only the question score is overridden.
                        item["manual_override"] = True
                    else:
                        item["evaluation_reason"] = ""
                    item["error"] = None
                    item["status"] = "completed"
                    changed = True
        if changed:
            for group in run.get("groups", []):
                group_results = [item for item in results if item.get("group_id") == group.get("group_id")]
                full, partial, incorrect, score_sum = self._grade_counts(
                    item.get("evaluation_result") for item in group_results
                )
                total = int(group.get("question_count", len(group_results)))
                average_source, combined_accuracy = self._source_stats(
                    group_results, total, float(run.get("source_weight", DEFAULT_SOURCE_WEIGHT)),
                )
                group.update(correct_count=full, partial_correct_count=partial, incorrect_count=incorrect,
                             accuracy=full / total if total else None,
                             score_accuracy=score_sum / (2 * total) if total else None,
                             average_source_score=average_source,
                             combined_score_accuracy=combined_accuracy)
            self._write(project_id, state)
        return run

    def export(self, project_id: str) -> tuple[Path, Path]:
        state = self.load(project_id)
        if state.get("run") is None:
            raise ProjectError("目前沒有可匯出的檢索實驗結果")
        export_dir = self.projects.path_for(project_id) / "exports"
        summary_path = export_dir / "retrieval-experiment-summary.json"
        details_path = export_dir / "retrieval-experiment-details.json"
        run = state["run"]
        run_groups = run.get("groups", [])
        run_results = run.get("results", [])
        group_rows = []
        evaluated_count = full_count = partial_count = incorrect_count = 0
        score_total = 0.0
        for summary in run_groups:
            group_results = [item for item in run_results if item.get("group_id") == summary.get("group_id")]
            group_correct, group_partial, group_incorrect, group_score = self._grade_counts(
                item.get("evaluation_result") for item in group_results
            )
            group_evaluated = group_correct + group_partial + group_incorrect
            evaluated_count += group_evaluated
            full_count += group_correct
            partial_count += group_partial
            incorrect_count += group_incorrect
            score_total += group_score
            group_total = int(summary.get("question_count", len(group_results)))
            group_rows.append({
                "name": summary.get("group_name"),
                "parameters": {
                    "answer_model": summary.get("answer_model"),
                    "retrieval_mode": self._retrieval_mode_label(summary.get("method")),
                    "response_type": summary.get("response_type", DEFAULT_EXPERIMENT_RESPONSE_TYPE),
                    "answer_reasoning_effort": (
                        summary.get("answer_reasoning_effort", DEFAULT_REASONING_EFFORT)
                        if self.connections.supports_reasoning(summary.get("answer_model"))
                        else None
                    ),
                    "strategy_parameters": summary.get("strategy_parameters", {}),
                },
                "summary": {
                    "answer_model": summary.get("answer_model"),
                    "judge_model": summary.get("judge_model"),
                    "question_count": summary.get("question_count", 0),
                    "fully_correct_count": group_correct,
                    "correct_count": group_correct,
                    "partial_correct_count": group_partial,
                    "incorrect_count": group_incorrect,
                    "fully_correct_total": f"{group_correct} / {group_total}",
                    "accuracy": group_correct / group_total if group_total else None,
                    "score_accuracy": group_score / (2 * group_total) if group_total else None,
                    "average_source_score": summary.get("average_source_score"),
                    "combined_score_accuracy": summary.get("combined_score_accuracy"),
                    "judge_average_scores": summary.get("judge_average_scores", {}),
                    "judge_disagreement_count": summary.get("judge_disagreement_count", 0),
                    "evidence_hit_rate": summary.get("evidence_hit_rate"),
                    "evidence_precision": summary.get("evidence_precision"),
                    "document_hit_rate": summary.get("document_hit_rate"),
                    "no_evidence_question_count": summary.get("no_evidence_question_count", 0),
                    "average_latency_seconds": summary.get("average_latency_seconds"),
                    "p95_latency_seconds": summary.get("p95_latency_seconds"),
                    "average_search_steps": summary.get("average_search_steps"),
                    "average_agent_model_calls": summary.get("average_agent_model_calls"),
                    "average_llm_calls": summary.get("average_llm_calls"),
                    "average_total_tokens": summary.get("average_total_tokens"),
                    "first_choice_hit_rate": summary.get("first_choice_hit_rate"),
                    "average_answer_em": summary.get("average_answer_em"),
                    "average_answer_f1": summary.get("average_answer_f1"),
                    "average_answer_term_hit": summary.get("average_answer_term_hit"),
                    "average_answer_term_coverage": summary.get("average_answer_term_coverage"),
                },
            })
        expected_count = sum(int(item.get("question_count", 0)) for item in run_groups)
        question_sets = self._run_question_sets(project_id, run)
        category_rows = self.category_breakdown(run, question_sets)
        design_lookup = self._design_lookup(run, question_sets)
        payload = {
            "schema_version": 1,
            "format": "manual-graphrag-experiment-summary",
            "project": {"project_id": project_id, "name": self.projects.get(project_id).display_name},
            "max_concurrent_requests": state.get("max_concurrency", 5),
            "evaluation": {
                "judge_model": state.get("judge_model", ""),
                "judge_models": list(parse_judge_models(state.get("judge_model", ""))),
                "enable_llm_judge": run.get("enable_llm_judge", state.get("enable_llm_judge", True)),
                "enable_classic_metrics": run.get("enable_classic_metrics", state.get("enable_classic_metrics", False)),
                "mode": run.get("evaluation_mode", state.get("evaluation_mode", "strict")),
                "source_weight": run.get("source_weight", DEFAULT_SOURCE_WEIGHT),
                "judge_reasoning_effort": (
                    DEFAULT_REASONING_EFFORT
                    if self._supports_judge_reasoning(state.get("judge_model"))
                    else None
                ),
            },
            "summary": {
                "question_count": expected_count,
                "evaluated_count": evaluated_count,
                "classic_evaluated_count": sum(
                    isinstance(item.get("answer_em"), (int, float))
                    and isinstance(item.get("answer_f1"), (int, float))
                    for item in run_results
                ),
                "fully_correct_count": full_count,
                "correct_count": full_count,
                "partial_correct_count": partial_count,
                "incorrect_count": incorrect_count,
                "fully_correct_total": f"{full_count} / {expected_count}",
                "accuracy": full_count / expected_count if expected_count else None,
                "score_accuracy": score_total / (2 * expected_count) if expected_count else None,
                "average_source_score": self._average_metric(run_results, "source_score"),
                "combined_score_accuracy": self._source_stats(
                    run_results, expected_count, float(run.get("source_weight", DEFAULT_SOURCE_WEIGHT)),
                )[1],
                "average_answer_em": self._average_metric(run_results, "answer_em"),
                "average_answer_f1": self._average_metric(run_results, "answer_f1"),
                "average_answer_term_hit": self._average_metric(run_results, "answer_term_hit"),
                "average_answer_term_coverage": self._average_metric(run_results, "answer_term_coverage"),
                "evidence_hit_rate": self._average_metric(run_groups, "evidence_hit_rate"),
                "evidence_precision": self._average_metric(run_groups, "evidence_precision"),
                "document_hit_rate": self._average_metric(run_groups, "document_hit_rate"),
                "average_latency_seconds": self._average_metric(run_groups, "average_latency_seconds"),
            },
            "groups": group_rows,
            "category_breakdown": category_rows,
            "datasets": [
                {"question_set_id": item, "name": name}
                for item, name in zip(
                    run.get("question_set_ids", [run.get("question_set_id", "")]),
                    run.get("question_set_names", [run.get("question_set_name", "")]),
                )
            ],
        }
        details_payload = {
            "schema_version": 1,
            "format": "manual-graphrag-experiment-question-results",
            "project": payload["project"],
            "execution_status": run.get("status"),
            "evaluation_mode": run.get("evaluation_mode", state.get("evaluation_mode", "strict")),
            "enable_llm_judge": run.get("enable_llm_judge", state.get("enable_llm_judge", True)),
            "enable_classic_metrics": run.get("enable_classic_metrics", state.get("enable_classic_metrics", False)),
            "question_set_id": state.get("question_set_id", ""),
            "question_set_ids": run.get("question_set_ids", [run.get("question_set_id", "")]),
            "datasets": payload["datasets"],
            "summary": payload["summary"],
            "question_set_name": run.get("question_set_name", ""),
            "question_count": expected_count,
            "groups": [
                {
                    "name": group.get("name"),
                    "answer_model": group.get("parameters", {}).get("answer_model"),
                    "retrieval_mode": group.get("parameters", {}).get("retrieval_mode"),
                    "response_type": group.get("parameters", {}).get("response_type"),
                    "strategy_parameters": group.get("parameters", {}).get("strategy_parameters", {}),
                    "judge_model": group.get("summary", {}).get("judge_model"),
                }
                for group in group_rows
            ],
            "category_breakdown": category_rows,
            "question_results": [
                {
                    **{key: value for key, value in item.items() if key not in LEGACY_QUALITY_KEYS},
                    **dict(zip(("design_strategy", "answer_scope"), design_lookup(item))),
                }
                for item in run_results
            ],
        }
        self._atomic_write(summary_path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        self._atomic_write(details_path, json.dumps(details_payload, ensure_ascii=False, indent=2) + "\n")
        return summary_path, details_path

    def _run_question_sets(self, project_id: str, run: dict[str, object]) -> list[QuestionSet]:
        """The run's question sets that still exist; deleted sets are skipped."""
        result = []
        for question_set_id in self._normalize_question_set_ids(
            run.get("question_set_ids", run.get("question_set_id", ""))
        ):
            try:
                result.append(self.question_sets.get(project_id, question_set_id))
            except ProjectError:
                continue
        return result

    @staticmethod
    def _design_lookup(run: dict[str, object], question_sets: Sequence[QuestionSet]):
        """Return item -> (design_strategy, answer_scope); runs saved before F-66 fall back to the question set."""
        run_ids = list(run.get("question_set_ids", []) or [run.get("question_set_id", "")])
        default_dataset = run_ids[0] if len(run_ids) == 1 else ""
        by_key = {
            (question_set.question_set_id, question.question_id): question
            for question_set in question_sets for question in question_set.questions
        }

        def lookup(item: dict[str, object]) -> tuple[str, str]:
            if "design_strategy" in item or "answer_scope" in item:
                return str(item.get("design_strategy") or ""), str(item.get("answer_scope") or "")
            question = by_key.get((str(item.get("dataset_id") or default_dataset), str(item.get("question_id"))))
            return (question.design_strategy, question.answer_scope) if question else ("", "")

        return lookup

    @classmethod
    def category_breakdown(
        cls, run: dict[str, object], question_sets: Sequence[QuestionSet],
    ) -> list[dict[str, object]]:
        """Per experiment group, results grouped by the questions' design strategy and by answer scope (F-66).

        Empty when no question in the run is classified. Source metrics follow the same rules as the
        group summary: only text-unit evidence from Local／Basic／DRIFT answers is scored.
        """
        results = [item for item in run.get("results", []) if isinstance(item, dict)]
        lookup = cls._design_lookup(run, question_sets)
        designs = [lookup(item) for item in results]
        if not any(strategy or scope for strategy, scope in designs):
            return []
        run_ids = list(run.get("question_set_ids", []) or [run.get("question_set_id", "")])
        default_dataset = run_ids[0] if len(run_ids) == 1 else ""
        gold_by_key = {
            (question_set.question_set_id, question.question_id): question.gold_evidence or question.answer_source_evidence
            for question_set in question_sets for question in question_set.questions
        }
        dimensions = (
            ("design_strategy", "設計策略", DESIGN_STRATEGIES, DESIGN_STRATEGY_LABELS, 0),
            ("answer_scope", "答案範圍", ANSWER_SCOPES, ANSWER_SCOPE_LABELS, 1),
        )
        rows: list[dict[str, object]] = []
        for group in run.get("groups", []):
            group_id = group.get("group_id")
            method = str(group.get("method") or "")
            group_items = [
                (item, design) for item, design in zip(results, designs) if item.get("group_id") == group_id
            ]
            for dimension, dimension_label, values, labels, position in dimensions:
                for value in (*values, ""):
                    selected = [item for item, design in group_items if design[position] == value]
                    if not selected:
                        continue
                    full, partial, incorrect, score_sum = cls._grade_counts(
                        item.get("evaluation_result") for item in selected
                    )
                    samples = []
                    for item in selected:
                        gold = gold_by_key.get((str(item.get("dataset_id") or default_dataset), str(item.get("question_id"))))
                        if gold and cls._scores_sources(item, method):
                            samples.append((cls._result_from_dict(item).retrieved_evidence, gold))
                    hit_rate, precision, document_hit_rate, _ = (
                        compute_source_metrics(tuple(samples)) if samples else (None, None, None, 0)
                    )
                    count = len(selected)
                    average_source = cls._mean_present(item.get("source_score") for item in selected)
                    rows.append({
                        "group_id": group_id,
                        "group_name": group.get("group_name"),
                        "method": method,
                        "dimension": dimension,
                        "dimension_label": dimension_label,
                        "category": value,
                        "category_label": labels.get(value, UNCLASSIFIED_LABEL),
                        "question_count": count,
                        "answered_count": sum(bool(str(item.get("actual_answer") or "").strip()) for item in selected),
                        "evaluated_count": full + partial + incorrect,
                        "correct_count": full,
                        "partial_correct_count": partial,
                        "incorrect_count": incorrect,
                        "score_accuracy": round(score_sum / (2 * count), 4) if full + partial + incorrect else None,
                        "average_source_score": round(average_source, 4) if average_source is not None else None,
                        "evidence_hit_rate": hit_rate,
                        "evidence_precision": precision,
                        "document_hit_rate": document_hit_rate,
                    })
        return rows

    @staticmethod
    def _scores_sources(item: dict[str, object], method: str) -> bool:
        """True when a result's retrieved evidence counts toward source metrics (see ``_persist_run``)."""
        if item.get("status") == "failed" or str(item.get("retrieval_metrics_status") or "").startswith("不可計算："):
            return False
        if method == EXPERIMENT_AUTO_METHOD:
            return (item.get("routed_method") or item.get("method")) in EVIDENCE_METHODS
        if method == EXPERIMENT_AGENTIC_METHOD:
            return any(
                isinstance(evidence, dict) and evidence.get("source_type", "text_unit") == "text_unit"
                or getattr(evidence, "source_type", None) == "text_unit"
                for evidence in item.get("retrieved_evidence", []) or []
            )
        return method in EVIDENCE_METHODS

    @staticmethod
    def _retrieval_mode_label(method: str | None) -> str | None:
        return {
            "local": "Microsoft GraphRAG Local",
            "global": "Microsoft GraphRAG Global",
            "drift": "Microsoft GraphRAG DRIFT",
            "basic": "Microsoft GraphRAG Basic",
            "agentic": "Agentic Search（實驗）",
            "auto": "自動（回答模型逐題選擇 Microsoft GraphRAG 策略）",
        }.get(method)

    @staticmethod
    def _average_metric(groups: Sequence[dict[str, object]], field: str) -> float | None:
        values = [
            float(group[field]) for group in groups
            if isinstance(group.get(field), (int, float)) and math.isfinite(float(group[field]))
        ]
        return sum(values) / len(values) if values else None

    @staticmethod
    def _mean_present(values) -> float | None:
        numbers = [float(value) for value in values if isinstance(value, (int, float)) and math.isfinite(float(value))]
        return sum(numbers) / len(numbers) if numbers else None

    @staticmethod
    def _parse_grade(value: object) -> int | float | None:
        """Question grade on the 0–2 scale; a judge-panel average may be fractional."""
        if isinstance(value, bool):
            return 2 if value else 0
        if isinstance(value, (int, float)):
            if not math.isfinite(value) or not 0 <= value <= 2:
                return None
            return int(value) if float(value).is_integer() else round(float(value), 4)
        text = str(value or "").strip()
        legacy = {"正確": 2, "全對": 2, "錯誤": 0, "部分對": 1}
        if text in legacy:
            return legacy[text]
        for prefix, score in (("0 ", 0), ("1 ", 1), ("2 ", 2)):
            if text.startswith(prefix):
                return score
        if "%" in text:
            # Percent display of the 0–2 grade, e.g. "83.3%" or "100%（全對）".
            try:
                number = float(text.split("%", 1)[0]) / 50
            except ValueError:
                return None
            if not math.isfinite(number) or not 0 <= number <= 2:
                return None
            return int(number) if number.is_integer() else round(number, 4)
        try:
            number = float(text)
        except ValueError:
            return None
        if not math.isfinite(number) or not 0 <= number <= 2:
            return None
        return int(number) if number.is_integer() else round(number, 4)

    def _run_case(
        self, project_id: str, group: ExperimentGroup, question: BatchQuestion, judge_model: str,
        dataset_id: str = "", dataset_name: str = "", bypass_cache: bool = True,
    ) -> ExperimentQuestionResult:
        generated = self._generate_case(
            project_id, group, question, judge_model, dataset_id, dataset_name, bypass_cache,
        )
        if generated.status != "answered":
            return generated
        return self._evaluate_case(project_id, group, question, judge_model, generated)

    def _generate_case(
        self, project_id: str, group: ExperimentGroup, question: BatchQuestion, judge_model: str,
        dataset_id: str = "", dataset_name: str = "", bypass_cache: bool = True,
    ) -> ExperimentQuestionResult:
        started_clock = time.monotonic()
        routed_method = routing_reason = ""
        method = group.method
        execution_trace: dict[str, object] = {}
        llm_calls: list[dict[str, object]] = []

        def take_search_calls(strategy: str, context_value: object) -> object:
            """Move the worker's LLM call records out of the context into this case's call list."""
            if isinstance(context_value, dict) and LLM_CALLS_CONTEXT_KEY in context_value:
                context_value = dict(context_value)
                calls = context_value.pop(LLM_CALLS_CONTEXT_KEY)
                llm_calls.extend(tag_calls(calls if isinstance(calls, list) else [], SEARCH_STAGE, strategy))
            return context_value

        try:
            def run_strategy(strategy: str) -> tuple[str, dict[str, object]]:
                query_arguments = (
                    project_id, question.question, strategy, group.answer_model, group.response_type,
                    group.answer_reasoning_effort,
                )
                parameters = inspect.signature(self.query_function).parameters.values()
                accepts_strategy_parameters = any(
                    item.kind == inspect.Parameter.VAR_POSITIONAL for item in parameters
                ) or len(inspect.signature(self.query_function).parameters) >= 7
                if accepts_strategy_parameters:
                    kwargs = {"bypass_cache": bypass_cache} if "bypass_cache" in inspect.signature(self.query_function).parameters else {}
                    answer_value, context_value = self.query_function(
                        *query_arguments, group.strategy_parameters.get(strategy, {}), **kwargs
                    )
                else:
                    kwargs = {"bypass_cache": bypass_cache} if "bypass_cache" in inspect.signature(self.query_function).parameters else {}
                    answer_value, context_value = self.query_function(*query_arguments, **kwargs)
                return answer_value, take_search_calls(strategy, context_value)

            if group.method == EXPERIMENT_AUTO_METHOD:
                api_base = self.connections.get_api_base_url()
                api_key = self.connections.get_api_key(project_id)
                effort = self.connections.reasoning_effort_for(group.answer_model, group.answer_reasoning_effort)

                def search(strategy: str) -> SearchOutcome:
                    try:
                        answer_value, context_value = run_strategy(strategy)
                    except Exception as exc:
                        return SearchOutcome("", str(exc))
                    try:
                        pages = evidence_page_records(self._resolved_evidence(project_id, context_value)) if isinstance(context_value, dict) else ()
                    except (ProjectError, OSError, ValueError, TypeError):
                        pages = ()
                    return SearchOutcome(
                        str(answer_value), None, context_value, context_source_count(context_value),
                        evidence_pages=pages,
                    )

                searched: list[str] = []

                def search_and_track(strategy: str) -> SearchOutcome:
                    searched.append(strategy)
                    return search(strategy)

                def check(candidate: str):
                    verdict = self.router.check_answer(
                        question.question, candidate, group.answer_model, api_base, api_key, effort,
                    )
                    llm_calls.extend(tag_calls(
                        getattr(verdict, "llm_calls", ()), ANSWER_CHECK_STAGE, searched[-1] if searched else None,
                    ))
                    return verdict

                decision = self.router.route(question.question, group.answer_model, api_base, api_key, effort)
                llm_calls.extend(getattr(decision, "llm_calls", ()))
                fallback = search_with_fallback(
                    decision, search_and_track, check, named_terms=question_identifiers(question.question),
                )
                method = routed_method = fallback.method
                routing_reason = fallback.reason
                execution_trace = {"strategy_attempts": list(fallback.attempts)}
                if fallback.partial:
                    execution_trace["partial_answer"] = True
                if fallback.outcome.error:
                    raise ProjectError(fallback.outcome.error)
                answer, context = fallback.outcome.answer, fallback.outcome.payload or {}
            elif group.method == EXPERIMENT_AGENTIC_METHOD:
                api_base = self.connections.get_api_base_url()
                api_key = self.connections.get_api_key(project_id)

                def execute_search(search_method: str, search_question: str, timeout_seconds: float | None = None):
                    arguments = (
                        project_id, search_question, search_method, group.answer_model,
                        group.response_type, group.answer_reasoning_effort,
                    )
                    signature = inspect.signature(self.query_function)
                    accepts_parameters = any(
                        item.kind == inspect.Parameter.VAR_POSITIONAL
                        for item in signature.parameters.values()
                    ) or len(signature.parameters) >= 7
                    kwargs = {}
                    if "timeout_seconds" in signature.parameters:
                        kwargs["timeout_seconds"] = timeout_seconds
                    if "bypass_cache" in signature.parameters:
                        kwargs["bypass_cache"] = bypass_cache
                    if accepts_parameters:
                        answer_value, context_value = self.query_function(
                            *arguments, group.strategy_parameters.get(search_method, {}), **kwargs
                        )
                    else:
                        answer_value, context_value = self.query_function(*arguments, **kwargs)
                    return QueryExecution(0, str(answer_value), "", take_search_calls(search_method, context_value))

                decision = self.agentic_search.run(
                    question.question, group.answer_model, api_base, api_key,
                    execute_search,
                    self.connections.reasoning_effort_for(group.answer_model, group.answer_reasoning_effort),
                )
                method = EXPERIMENT_AGENTIC_METHOD
                answer = decision.answer
                context = dict(decision.context)
                agentic_metadata = context.get("agentic_metadata")
                if isinstance(agentic_metadata, dict):
                    llm_calls[:0] = agentic_metadata.get("planner_llm_calls", [])
                    context["search_step_count"] = agentic_metadata.get("search_step_count")
                context.update(usage_metadata(llm_calls))
                execution_trace = context
                if decision.returncode != 0 and not answer.strip():
                    failed = self._failed_result(
                        group, question, judge_model,
                        decision.error or decision.stop_reason, dataset_id, dataset_name,
                    )
                    return replace(
                        failed,
                        routing_reason=decision.stop_reason,
                        execution_trace=execution_trace,
                        duration_seconds=round(time.monotonic() - started_clock, 3),
                    )
                routing_reason = decision.stop_reason
                step_contexts = [
                    step.get("context", {}) for step in context.get("agentic_steps", [])
                    if isinstance(step, dict) and isinstance(step.get("context"), dict)
                ]
                context["sources"] = [
                    source for step_context in step_contexts
                    for source in (step_context.get("sources") if isinstance(step_context.get("sources"), list) else [])
                ]
                context["reports"] = [
                    report for step_context in step_contexts
                    for report in (step_context.get("reports") if isinstance(step_context.get("reports"), list) else [])
                ]
                execution_trace = context
            else:
                answer, context = run_strategy(method)
                execution_trace = {"requested_method": method}
            if group.method != EXPERIMENT_AGENTIC_METHOD:
                execution_trace.update(usage_metadata(llm_calls))
        except Exception as exc:
            return replace(
                self._failed_result(group, question, judge_model, str(exc), dataset_id, dataset_name),
                routed_method=routed_method, routing_reason=routing_reason, execution_trace=execution_trace,
            )
        try:
            retrieved_evidence: tuple[Evidence, ...] = ()
            mapping_error = None
            if method in EVIDENCE_METHODS or method == EXPERIMENT_AGENTIC_METHOD:
                try:
                    text_units = None
                    entities = None
                    if os.environ.get("GRAPHRAG_ENABLE_INDEX_CACHE", "true").strip().lower() not in {"0", "false", "no", "off"}:
                        try:
                            from .graph_index_cache import GraphIndexManager

                            dataframes, _, _ = GraphIndexManager.instance().get(
                                project_id, self.projects.path_for(project_id),
                            )
                            text_units = dataframes.get("text_units")
                            entities = dataframes.get("entities")
                        except Exception:
                            text_units = None
                            entities = None
                    retrieved_evidence = self._resolved_evidence(project_id, context, text_units)
                    if answer and retrieved_evidence:
                        retrieved_evidence, _ = with_entity_citations(
                            self.projects, project_id, answer, retrieved_evidence, context,
                            entities=entities, text_units=text_units,
                        )
                        retrieved_evidence, _ = with_duplicate_citations(
                            self.projects, project_id, answer, retrieved_evidence, context,
                            text_units=text_units,
                        )
                    raw_sources = EvidenceService.source_records(context)
                    if raw_sources and not retrieved_evidence:
                        mapping_error = "GraphRAG 回傳了來源，但無法映射至原始文件"
                except (ProjectError, OSError, ValueError, TypeError) as exc:
                    mapping_error = f"來源映射失敗：{exc}"
            source_evidence = tuple(dict.fromkeys((
                *question.question_source_evidence,
                *question.answer_source_evidence,
                *question.gold_evidence,
            )))
            source_docs = tuple(dict.fromkeys(
                [item.document_name or item.document_id for item in source_evidence]
                + [item.document_id for item in retrieved_evidence]
                + list(question.source_documents)
            ))
            retrieval_status = (
                f"不可計算：{mapping_error}" if mapping_error else
                "已映射至原始文件／頁碼；不使用 context 順序作排名"
                if method in EVIDENCE_METHODS or (
                    method == EXPERIMENT_AGENTIC_METHOD
                    and any(getattr(item, "source_type", "text_unit") == "text_unit" for item in retrieved_evidence)
                )
                else UNSUPPORTED_RETRIEVAL_METRICS
            )
            return ExperimentQuestionResult(
                group.group_id, group.name, group.answer_model, judge_model, group.method,
                question.question_id, question.question, source_docs, question.reference_answer,
                answer, "待評測", "", None, retrieval_status, "answered",
                response_type=group.response_type,
                answer_reasoning_effort=group.answer_reasoning_effort,
                retrieved_evidence=tuple(retrieved_evidence),
                dataset_id=dataset_id,
                dataset_name=dataset_name,
                routed_method=routed_method,
                routing_reason=routing_reason,
                execution_trace=execution_trace,
                duration_seconds=round(time.monotonic() - started_clock, 3),
                design_strategy=question.design_strategy,
                answer_scope=question.answer_scope,
            )
        except Exception as exc:
            return replace(
                self._failed_result(group, question, judge_model, str(exc), dataset_id, dataset_name),
                routed_method=routed_method, routing_reason=routing_reason,
            )

    def _evaluate_case(
        self,
        project_id: str,
        group: ExperimentGroup,
        question: BatchQuestion,
        judge_model: str,
        generated: ExperimentQuestionResult,
        evaluation_mode: str = "strict",
        judge_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        enable_llm_judge: bool = True,
        enable_classic_metrics: bool = False,
    ) -> ExperimentQuestionResult:
        result = replace(
            generated,
            answer_em=None if not enable_classic_metrics else generated.answer_em,
            answer_f1=None if not enable_classic_metrics else generated.answer_f1,
            answer_term_hit=None if not enable_classic_metrics else generated.answer_term_hit,
            answer_term_coverage=None if not enable_classic_metrics else generated.answer_term_coverage,
            source_score=source_score(
                generated.actual_answer, generated.retrieved_evidence,
                question.answer_source_evidence or question.gold_evidence,
                project_document_only_score(self.projects, project_id),
                PageEquivalence(self.projects.path_for(project_id)),
            ),
        )
        if enable_llm_judge:
            # Every judge gets the identical grading prompt. Judges run at the same time so the
            # case takes as long as the slowest judge, while the case still occupies a single
            # slot of the experiment's concurrency limit (that limit counts questions).
            def judge_with(model: str) -> JudgeScore:
                try:
                    judged = self.judging.evaluate_single_answer_grade(
                        project_id, question.question_id, question.question,
                        question.reference_answer, generated.actual_answer, model,
                        evaluation_mode=evaluation_mode,
                        reasoning_effort=judge_reasoning_effort,
                    )
                    return JudgeScore(
                        model, float(judged.score), judged.judge_reason,
                        extra_content_error=judged.extra_content_error,
                    )
                except Exception as exc:
                    return JudgeScore(model, None, "", str(exc))

            judge_models = parse_judge_models(judge_model)
            if len(judge_models) > 1:
                with ThreadPoolExecutor(max_workers=len(judge_models)) as judge_pool:
                    judges = list(judge_pool.map(judge_with, judge_models))
            else:
                judges = [judge_with(model) for model in judge_models]
            average = average_judge_score(judges)
            if average is None:
                error = "；".join(
                    (f"{item.model}: " if len(judges) > 1 else "") + str(item.error) for item in judges
                )
                result = replace(
                    result,
                    judge_model=judge_model,
                    evaluation_result="評判失敗",
                    evaluation_reason=error,
                    status="evaluation_failed",
                    error=error,
                    judge_scores=tuple(judges),
                    manual_override=False,
                )
            else:
                result = replace(
                    result,
                    judge_model=judge_model,
                    evaluation_result=self._parse_grade(average),
                    evaluation_reason=combined_judge_reason(judges),
                    status="completed",
                    error=None,
                    judge_scores=tuple(judges),
                    manual_override=False,
                )
        else:
            result = replace(
                result,
                judge_model="—",
                evaluation_result="未啟用",
                evaluation_reason="",
                status="completed",
                error=None,
            )

        if enable_classic_metrics:
            ground_truths = [question.reference_answer, *question.answer_aliases]
            result = replace(
                result,
                answer_em=metric_max_over_ground_truths(
                    exact_match_score, generated.actual_answer, ground_truths
                ),
                answer_f1=metric_max_over_ground_truths(
                    f1_score, generated.actual_answer, ground_truths
                ),
                answer_term_hit=metric_max_over_ground_truths(
                    lambda prediction, truth: answer_term_scores(prediction, truth)[0],
                    generated.actual_answer, ground_truths,
                ),
                answer_term_coverage=metric_max_over_ground_truths(
                    lambda prediction, truth: answer_term_scores(prediction, truth)[1],
                    generated.actual_answer, ground_truths,
                ),
            )
        return result

    def _failed_result(
        self, group: ExperimentGroup, question: BatchQuestion, judge_model: str, error: str,
        dataset_id: str = "", dataset_name: str = "",
    ) -> ExperimentQuestionResult:
        source_docs = tuple(dict.fromkeys(
            item.document_name or item.document_id
            for item in (
                *question.question_source_evidence,
                *question.answer_source_evidence,
                *question.gold_evidence,
            )
        ))
        return ExperimentQuestionResult(
            group.group_id, group.name, group.answer_model, judge_model, group.method,
            question.question_id, question.question, source_docs, question.reference_answer,
            "", "未評判", error, None,
            (
                UNSUPPORTED_RETRIEVAL_METRICS if group.method == "global"
                else "不可計算：查詢失敗，未取得檢索證據"
            ),
            "failed", error,
            response_type=group.response_type,
            answer_reasoning_effort=group.answer_reasoning_effort,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            design_strategy=question.design_strategy,
            answer_scope=question.answer_scope,
        )

    def _persist_run(
        self,
        project_id: str,
        question_set_id: str | Sequence[str],
        groups: Sequence[ExperimentGroup],
        judge_model: str,
        max_concurrency: int,
        started_at: str,
        status: str,
        results: dict[tuple[str, ...], ExperimentQuestionResult],
        completed_at: str | None = None,
        evaluation_mode: str | None = None,
        enable_llm_judge: bool | None = None,
        enable_classic_metrics: bool | None = None,
    ) -> RetrievalExperimentRun:
        question_set_ids = self._normalize_question_set_ids(question_set_id)
        question_sets = [self.question_sets.get(project_id, item) for item in question_set_ids]
        dataset_by_id = {item.question_set_id: item for item in question_sets}
        project = self.projects.get(project_id)
        state = self.load(project_id)
        enable_llm_judge = state.get("enable_llm_judge", True) if enable_llm_judge is None else enable_llm_judge
        enable_classic_metrics = state.get("enable_classic_metrics", False) if enable_classic_metrics is None else enable_classic_metrics
        summaries = []
        result_items = tuple(results.values())
        for group in groups:
            group_items = [item for item in result_items if item.group_id == group.group_id]
            correct, partial, incorrect, score_sum = self._grade_counts(item.evaluation_result for item in group_items)
            judge_averages, disagreements = judge_panel_summary(group_items, lambda item: item.judge_scores)
            total = sum(len(question_set.questions) for question_set in question_sets)
            answered = sum(bool(item.actual_answer.strip()) for item in group_items)
            if group.method in EVIDENCE_METHODS or group.method in {EXPERIMENT_AUTO_METHOD, EXPERIMENT_AGENTIC_METHOD}:
                # Auto groups only score questions that were routed to an evidence-mapping strategy.
                metric_results = [
                    item for item in group_items
                    if item.status != "failed"
                    and (
                        item.effective_method in EVIDENCE_METHODS
                        if group.method == EXPERIMENT_AUTO_METHOD
                        else group.method != EXPERIMENT_AGENTIC_METHOD or any(
                            getattr(evidence, "source_type", "text_unit") == "text_unit"
                            for evidence in item.retrieved_evidence
                        )
                    )
                    and not item.retrieval_metrics_status.startswith("不可計算：")
                ]
                metric_samples = []
                for item in metric_results:
                    dataset = dataset_by_id.get(item.dataset_id) or (question_sets[0] if question_sets else None)
                    if dataset is not None:
                        metric_samples.append((
                            item.retrieved_evidence, self._gold_evidence_for(dataset, item.question_id)
                        ))
                metric_values = compute_source_metrics(tuple(metric_samples))
                evidence_hit_rate, evidence_precision, document_hit_rate, no_evidence_count = metric_values
                metrics_status = (
                    "尚無成功完成來源解析的題目"
                    if not metric_results else "已計算：依文件 ID／頁碼比對 Gold Evidence；逐題 precision 平均（無標註頁碼者排除），不使用排名"
                )
                if metric_results and group.method == EXPERIMENT_AUTO_METHOD:
                    metrics_status += "；自動選擇 Global 的題目不計入"
                elif group.method == EXPERIMENT_AGENTIC_METHOD and not metric_results:
                    metrics_status = "不可計算：本組未取得可映射頁碼的 Text Unit Evidence；Community Report 不計入 Gold Evidence 指標"
            else:
                evidence_hit_rate = evidence_precision = document_hit_rate = None
                no_evidence_count = 0
                metrics_status = UNSUPPORTED_RETRIEVAL_METRICS
            durations = [item.duration_seconds for item in group_items if item.duration_seconds is not None]
            sorted_durations = sorted(durations)
            p95_latency = (
                sorted_durations[max(0, math.ceil(0.95 * len(sorted_durations)) - 1)]
                if sorted_durations else None
            )
            agentic_results = [item for item in group_items if item.execution_trace]
            step_counts = [
                float(item.execution_trace.get("agentic_metadata", {}).get("search_step_count", 0))
                for item in agentic_results
                if isinstance(item.execution_trace.get("agentic_metadata"), dict)
            ]
            model_calls = [
                float(item.execution_trace.get("agentic_metadata", {}).get("model_call_count", 0))
                for item in agentic_results
                if isinstance(item.execution_trace.get("agentic_metadata"), dict)
            ]
            answer_em = self._mean_present(item.answer_em for item in group_items)
            answer_f1 = self._mean_present(item.answer_f1 for item in group_items)
            answer_term_hit = self._mean_present(item.answer_term_hit for item in group_items)
            answer_term_coverage = self._mean_present(item.answer_term_coverage for item in group_items)
            average_source, combined_accuracy = self._source_stats(group_items, total)
            cost = aggregate_cost(
                query_cost_summary(item.execution_trace) for item in group_items if item.execution_trace
            )
            summaries.append(ExperimentGroupSummary(
                group.group_id, group.name, group.answer_model, judge_model, group.method,
                total, answered, correct, partial, incorrect,
                correct / total if total and enable_llm_judge else None,
                score_sum / (2 * total) if total and enable_llm_judge else None,
                evidence_hit_rate, evidence_precision, document_hit_rate,
                no_evidence_count, metrics_status, group.response_type, group.answer_reasoning_effort,
                (
                    {method: dict(params) for method, params in group.strategy_parameters.items()}
                    if group.method == EXPERIMENT_AUTO_METHOD
                    else dict(group.strategy_parameters.get(group.method, {}))
                ),
                sum(durations) / len(durations) if durations else None,
                p95_latency,
                (
                    cost["average_search_count"] if cost["average_search_count"] is not None
                    else sum(step_counts) / len(step_counts) if step_counts else None
                ),
                sum(model_calls) / len(model_calls) if model_calls else None,
                None,
                "GraphRAG／Chat adapter 未提供 Token 用量；成本未知",
                average_answer_em=answer_em,
                average_answer_f1=answer_f1,
                judge_average_scores=judge_averages,
                judge_disagreement_count=disagreements,
                average_answer_term_hit=answer_term_hit,
                average_answer_term_coverage=answer_term_coverage,
                average_source_score=average_source,
                combined_score_accuracy=combined_accuracy if enable_llm_judge else None,
                average_llm_calls=cost["average_llm_call_count"],
                average_total_tokens=cost["average_total_tokens"],
                first_choice_hit_rate=cost["first_choice_hit_rate"],
            ))
        question_set_name = "、".join(item.name for item in question_sets)
        run = RetrievalExperimentRun(
            project_id, project.display_name,
            question_set_ids[0] if question_set_ids else "", question_set_name, status,
            max_concurrency, sum(len(item.questions) for item in question_sets), started_at, completed_at,
            tuple(summaries), result_items, tuple(question_set_ids),
            tuple(item.name for item in question_sets),
            bool(enable_llm_judge), bool(enable_classic_metrics),
        )
        state["question_set_ids"] = question_set_ids
        state["question_set_id"] = question_set_ids[0] if question_set_ids else ""
        state["judge_model"] = judge_model
        run_value = asdict(run)
        if evaluation_mode is not None:
            run_value["evaluation_mode"] = evaluation_mode
        run_value["enable_llm_judge"] = bool(enable_llm_judge)
        run_value["enable_classic_metrics"] = bool(enable_classic_metrics)
        state["run"] = run_value
        self._write(project_id, state)
        return run

    def _resolved_evidence(
        self, project_id: str, context: dict[str, object], text_units=None,
    ) -> tuple[Evidence, ...]:
        raw = context.get("sources")
        if not isinstance(raw, list) or not raw:
            return ()
        evidence = EvidenceService(self.projects).from_context(project_id, context, text_units=text_units)
        return tuple(evidence)

    def _resolved_sources(self, project_id: str, context: dict[str, object]) -> tuple[str, ...]:
        service = EvidenceService(self.projects)
        evidence = service.from_context(project_id, context)
        document_by_unit = {
            item.text_unit_id: item.document_id for item in service.metadata.load(project_id)
        }
        return tuple(dict.fromkeys(
            document_by_unit.get(item.text_unit_id, item.document_id) for item in evidence
        ))

    @staticmethod
    def _gold_evidence_for(question_set: object, question_id: str):
        question = next((item for item in question_set.questions if item.question_id == question_id), None)
        if question is None:
            return ()
        return question.gold_evidence or question.answer_source_evidence

    @staticmethod
    def _result_from_dict(value: dict[str, object]) -> ExperimentQuestionResult:
        data = dict(value)
        # Manual quality annotations were removed (F-51); older saved runs may still carry them.
        for key in LEGACY_QUALITY_KEYS:
            data.pop(key, None)
        data.setdefault("retrieved_evidence", [])
        data["judge_scores"] = judge_scores_from_dicts(data.get("judge_scores"))
        data["retrieved_evidence"] = tuple(
            item if isinstance(item, Evidence) else Evidence(**item)
            for item in data["retrieved_evidence"]
        )
        return ExperimentQuestionResult(**data)

    def _graphrag_query(
        self,
        project_id: str,
        question: str,
        method: str,
        model: str,
        response_type: str = DEFAULT_EXPERIMENT_RESPONSE_TYPE,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        strategy_parameters: dict[str, object] | None = None,
        timeout_seconds: float | None = None,
        bypass_cache: bool = False,
    ) -> tuple[str, dict[str, object]]:
        query_started = time.monotonic()
        if method not in EXPERIMENT_METHODS:
            raise ProjectError("不支援的 GraphRAG 檢索策略")
        if response_type not in EXPERIMENT_RESPONSE_TYPES:
            raise ProjectError("不支援的 GraphRAG 回答格式")
        if reasoning_effort not in REASONING_EFFORT_OPTIONS:
            raise ProjectError("不支援的推理深度")
        defaults = default_strategy_parameters()[method]
        selected_parameters = {**defaults, **(strategy_parameters or {})}
        allowed_names = {item[0] for item in EXPERIMENT_STRATEGY_PARAMETER_SPECS[method]}
        if set(selected_parameters) - allowed_names:
            raise ProjectError("策略參數包含不支援的欄位")
        project_path = self.projects.path_for(project_id) / "graphrag"
        settings_path = project_path / "settings.yaml"
        try:
            settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ProjectError("無法讀取 GraphRAG 設定") from exc
        for section in ("completion_models", "embedding_models"):
            for config in settings.get(section, {}).values():
                config["api_base"] = self.connections.get_api_base_url()
        for config in settings.get("completion_models", {}).values():
            configure_completion_model(
                config, model, self.connections.reasoning_effort_for(model, reasoning_effort)
            )
        for config in settings.get("embedding_models", {}).values():
            configure_embedding_model(config)
        settings_section = {"local": "local_search", "global": "global_search", "drift": "drift_search", "basic": "basic_search"}[method]
        section = settings.setdefault(settings_section, {})
        for key in EXPERIMENT_STRATEGY_CONFIG_KEYS[method]:
            if key in selected_parameters:
                section[key] = selected_parameters[key]
        cache_enabled = os.environ.get("GRAPHRAG_ENABLE_QUERY_CACHE", "true").strip().lower() not in {"0", "false", "no", "off"}
        cache = QueryResultCache(self.projects.path_for(project_id)) if cache_enabled else None
        cache_key = QueryResultCache.make_key({
            "project_id": project_id,
            "index_signature": index_signature(self.projects.path_for(project_id)),
            "strategy": method,
            "chat_model": model,
            "embedding_model": self.connections.get_embedding_model(),
            "strategy_params": {
                **selected_parameters,
                **({"global_report_prefilter_version": GLOBAL_REPORT_PREFILTER_VERSION, "global_source_rewrite_version": GLOBAL_SOURCE_REWRITE_VERSION} if method == "global" else {}),
                "response_type": response_type,
                "reasoning_effort": self.connections.reasoning_effort_for(model, reasoning_effort),
                "answer_prompt_version": ANSWER_PROMPT_VERSION,
                "local_ranking_version": LOCAL_RANKING_VERSION,
                "adjacent_passages_version": ADJACENT_PASSAGES_VERSION,
                "manual_scope_version": MANUAL_SCOPE_VERSION,
                "settings_sha256": hashlib.sha256(
                    json.dumps(settings, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest(),
            },
            "normalized_query": normalize_query(question),
        })
        if cache is not None and not bypass_cache:
            try:
                cached = cache.get(cache_key)
            except Exception:  # Cache corruption or SQLite I/O failure falls through to GraphRAG.
                cached = None
            if isinstance(cached, dict):
                context = cached.get("context", {})
                if isinstance(context, dict):
                    context = dict(context)
                    context["query_cache_hit"] = True
                    context["query_cache_type"] = "exact"
                    context["original_latency_sec"] = cached.get("original_latency_sec")
                    context["index_cache_hit"] = False
                    context["index_load_sec"] = None
                return str(cached.get("answer", "")), context if isinstance(context, dict) else {}
        semantic_scope = None
        semantic_match = None
        semantic_vector = None
        semantic_stats: dict[str, object] = {}
        semantic_mode = read_project_mode(self.projects.path_for(project_id))
        semantic_options = semantic_config()
        if (
            cache is not None and not bypass_cache and semantic_mode in {"shadow", "serving"}
            and semantic_options is not None and (semantic_mode == "shadow" or semantic_options["calibrated"])
        ):
            semantic_scope = {
                "project_id": project_id, "index_signature": index_signature(self.projects.path_for(project_id)),
                "requested_strategy": method, "chat_model": model, "embedding_model": self.connections.get_embedding_model(),
                "embedding_version": "semantic-query-embedding-v1", "normalization": "l2-v1",
                "response_type": response_type,
                "reasoning_effort": self.connections.reasoning_effort_for(model, reasoning_effort),
                "settings_sha256": hashlib.sha256(json.dumps(settings, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest(),
                "answer_prompt_version": ANSWER_PROMPT_VERSION,
                "local_ranking_version": LOCAL_RANKING_VERSION,
                "adjacent_passages_version": ADJACENT_PASSAGES_VERSION,
                "manual_scope_version": MANUAL_SCOPE_VERSION,
                "strategy_params": {
                    **selected_parameters,
                    **({"global_report_prefilter_version": GLOBAL_REPORT_PREFILTER_VERSION, "global_source_rewrite_version": GLOBAL_SOURCE_REWRITE_VERSION} if method == "global" else {}),
                },
                "portal_defaults": self.projects.get_portal_defaults(project_id), "safety_filter_version": 1,
            }
            embed = lambda text, selected_model, pid: proxy_embedding(text, selected_model, pid, self.connections)
            semantic_match, semantic_stats = semantic_candidate(
                cache, question, semantic_scope, self.connections.get_embedding_model(), embed, semantic_options["top_k"],
            )
            semantic_vector = semantic_stats.pop("_query_vector", None)
            if semantic_match and semantic_mode == "serving":
                context = semantic_match["value"].get("context", {})
                context = dict(context) if isinstance(context, dict) else {}
                context.update({
                    "semantic_cache_hit": True, "semantic_cache_score": semantic_stats.get("semantic_cache_score"),
                    "semantic_cache_candidate_id": semantic_match["item_id"],
                    "semantic_embedding_calls": 1, "semantic_embedding_latency_ms": semantic_stats.get("semantic_embedding_latency_ms"),
                    "query_cache_hit": False, "query_cache_type": "semantic",
                    "index_cache_hit": False, "index_load_sec": None,
                })
                return str(semantic_match["value"].get("answer", "")), context
        api_key = self.connections.apply_to_environment(project_id)
        del api_key  # GraphRAG reads the standard API key environment variable.

        with tempfile.TemporaryDirectory(prefix="graphrag-experiment-") as temporary:
            root = Path(temporary)
            install_answer_prompts(settings, root)
            (root / "settings.yaml").write_text(yaml.safe_dump(settings, allow_unicode=True, sort_keys=False), encoding="utf-8")
            (root / "output").symlink_to(project_path / "output", target_is_directory=True)
            worker_payload = {
                    "root_dir": str(root),
                    "question": question,
                    "method": method,
                    "model": model,
                    "response_type": response_type,
                    "community_level": selected_parameters.get("community_level", 2),
                    "dynamic_community_selection": selected_parameters.get("dynamic_community_selection", False),
                    "global_report_top_n": selected_parameters.get("global_report_top_n", DEFAULT_GLOBAL_REPORT_TOP_N),
                    "global_source_rewrite": selected_parameters.get("global_source_rewrite", True),
                }
            package_root = Path(__file__).resolve().parents[2]
            environment = os.environ.copy()
            source_path = str(package_root / "src")
            environment["PYTHONPATH"] = os.pathsep.join(
                part for part in (source_path, environment.get("PYTHONPATH", "")) if part
            )
            if timeout_seconds is None:
                from .graph_query_worker import execute_graph_query

                dataframes = None
                index_hit = False
                index_load = None
                if os.environ.get("GRAPHRAG_ENABLE_INDEX_CACHE", "true").strip().lower() not in {"0", "false", "no", "off"}:
                    try:
                        from .graph_index_cache import GraphIndexManager

                        dataframes, index_hit, index_load = GraphIndexManager.instance().get(
                            project_id, self.projects.path_for(project_id),
                        )
                    except Exception:
                        dataframes = None
                response = execute_graph_query(worker_payload, dataframes)
                response["index_cache_hit"] = index_hit
                response["index_load_sec"] = index_load
            else:
                result = subprocess.run(
                    [sys.executable, "-m", "automotive_graphrag.graph_query_worker"],
                    cwd=package_root,
                    env=environment,
                    input=json.dumps(worker_payload, ensure_ascii=False),
                    text=True,
                    capture_output=True,
                    check=False,
                    timeout=timeout_seconds,
                )
                try:
                    response = json.loads(result.stdout)
                except json.JSONDecodeError as exc:
                    detail = (result.stderr or result.stdout).strip().splitlines()
                    raise ProjectError(
                        f"GraphRAG 查詢工作程序未回傳有效結果：{detail[-1] if detail else result.returncode}"
                    ) from exc
                if result.returncode or "error" in response:
                    raise ProjectError(str(response.get("error") or result.stderr or "GraphRAG 查詢失敗"))
        context = response.get("context", {})
        context = dict(context) if isinstance(context, dict) else {}
        context["index_cache_hit"] = response.get("index_cache_hit", False)
        context["index_load_sec"] = response.get("index_load_sec")
        context["query_cache_hit"] = False
        context["query_cache_type"] = "bypass" if bypass_cache else "miss"
        context["semantic_cache_hit"] = False
        context["semantic_cache_mode"] = semantic_mode
        context.update(semantic_stats)
        llm_calls = response.get("llm_calls")
        if isinstance(llm_calls, list):
            # Carried out of the worker inside the context; `_generate_case` removes it again.
            context[LLM_CALLS_CONTEXT_KEY] = llm_calls
        try:
            cached_context = dict(context)
            cached_context.pop(LLM_CALLS_CONTEXT_KEY, None)
            if cache is not None:
                if str(response.get("answer", "")).strip():
                    value = {
                        "answer": str(response.get("answer", "")), "context": cached_context,
                        "original_latency_sec": round(time.monotonic() - query_started, 3),
                    }
                    cache.put(cache_key, value)
                    if (
                        semantic_scope is not None and semantic_mode in {"shadow", "serving"}
                        and isinstance(semantic_vector, list) and cached_context
                    ):
                        cache.put_semantic(
                            uuid.uuid4().hex, semantic_scope_hash(semantic_scope), question,
                            semantic_vector, value, cache_key,
                        )
        except Exception:  # noqa: BLE001 - a failed cache write must not fail an experiment query.
            pass
        return str(response.get("answer", "")), context

    def _validate_groups(self, groups: Sequence[ExperimentGroup]) -> None:
        seen: set[str] = set()
        for group in groups:
            if not group.group_id or group.group_id in seen:
                raise ProjectError("實驗組 ID 空白或重複")
            seen.add(group.group_id)
            if not group.name.strip():
                raise ProjectError(f"{group.group_id} 的實驗組名稱不可空白")
            if group.answer_model not in self.connections.available_chat_models():
                raise ProjectError(f"{group.group_id} 的回答模型不支援")
            if group.method not in EXPERIMENT_GROUP_METHODS:
                raise ProjectError(f"{group.group_id} 的 GraphRAG 策略不支援")
            if group.response_type not in EXPERIMENT_RESPONSE_TYPES:
                raise ProjectError(f"{group.group_id} 的 GraphRAG 回答格式不支援")
            if group.answer_reasoning_effort not in REASONING_EFFORT_OPTIONS:
                raise ProjectError(f"{group.group_id} 的推理深度不支援")
            strategy_parameters = group.strategy_parameters or default_strategy_parameters()
            for method, parameters in strategy_parameters.items():
                specs = {item[0]: item for item in EXPERIMENT_STRATEGY_PARAMETER_SPECS.get(method, ())}
                if method not in EXPERIMENT_METHODS or not isinstance(parameters, dict) or set(parameters) - set(specs):
                    raise ProjectError(f"{group.group_id} 的策略參數不支援")

    def _path(self, project_id: str) -> Path:
        return self.projects.path_for(project_id) / "runs" / "retrieval-experiment-state.json"

    def _write(self, project_id: str, value: dict[str, object]) -> None:
        self._atomic_write(self._path(project_id), json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    @staticmethod
    def _atomic_write(path: Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}-")
        try:
            with os.fdopen(handle, "w", encoding="utf-8", newline="") as output:
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary_name, path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)
