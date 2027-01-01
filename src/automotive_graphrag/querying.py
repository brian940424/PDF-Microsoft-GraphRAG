"""Single-question GraphRAG query execution and persistence."""

from __future__ import annotations

import fcntl
import json
import hashlib
import os
import re
import subprocess
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace as dataclass_replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from .cancellation import JobStopped, ProcessStopWatcher, raise_if_stopped
from .query_worker_pool import QueryWorkerPool, WorkerDied, pool_enabled
from .chapter_kinds import CHAPTER_KIND_VERSION
from .connections import ConnectionSettings, configure_completion_model, configure_embedding_model
from .adjacent_passages import ADJACENT_PASSAGES_VERSION
from .manual_scope import MANUAL_SCOPE_VERSION
from .value_check import check_answer_values
from .agentic_search import AgenticSearch
from .duplicate_passages import with_duplicate_citations
from .entity_citations import ENTITY_CITATION_VERSION, with_entity_citations
from .evidence import Evidence, EvidenceService
from .follow_up_search import FOLLOW_UP_VERSION, drift_last, follow_up_enabled
from .keyword_ranking import KEYWORD_RANKING_VERSION, keyword_ranking_enabled
from .llm_usage import (
    ANSWER_CHECK_STAGE, CITATION_TRANSLATION_STAGE, QUERY_REWRITE_STAGE, SEARCH_STAGE, tag_calls, usage_metadata,
)
from .projects import ProjectError, ProjectStore
from .answer_prompts import ANSWER_PROMPT_VERSION, install_answer_prompts
from .global_prefilter import prefilter_signature
from .global_rewrite import GLOBAL_SOURCE_REWRITE_VERSION
from .local_ranking import LOCAL_RANKING_VERSION, configure_local_context
from .query_translation import document_language_sample, needs_rewrite
from .strategy_routing import (
    AnswerCheck, SearchOutcome, StrategyRouter, context_source_count, evidence_page_records, question_identifiers,
    search_with_fallback,
)
from .query_cache import QueryResultCache, index_signature, normalize_query
from .semantic_query_cache import (
    candidate as semantic_candidate, proxy_embedding, read_project_mode,
    scope_hash as semantic_scope_hash, semantic_config,
)


QUERY_METHODS = {"local", "global", "drift", "basic"}
AUTO_METHOD = "auto"
AGENTIC_METHOD = "agentic"
# Searches that pick context with the question rewritten into the manual's language (Basic F-53, Local F-69).
REWRITTEN_QUERY_METHODS = frozenset({"basic", "local"})

_MANUAL_QUERY_ALIASES = {
    "翻譯": ("懸浮翻譯", "翻譯助理", "即時翻譯"),
    "選擇語言": ("語言設定", "變更語言", "系統語言"),
    "未知號碼": ("封鎖未知號碼", "來電封鎖", "封鎖來電"),
    "指紋": ("指紋辨識", "註冊指紋", "指紋解鎖"),
    "解鎖碼": (
        "變更螢幕鎖定方式", "鎖定螢幕與 AOD", "安全鎖定設定", "預設螢幕鎖定方式",
        "連續輸入錯誤解鎖碼", "錯誤解鎖碼達到嘗試上限", "自動原廠重設", "自動原廠重設開關",
    ),
    "藍牙無法正常運作": ("重設 Wi-Fi 與藍牙設定", "已註冊的資訊可能會遺失"),
    "過熱": ("裝置使用時發生過熱情形", "裝置過熱時的處理步驟"),
    "懸浮翻譯": ("切換逐字或整句翻譯", "聆聽原文發音"),
    "螢幕錄影": ("S Pen 游標", "顯示游標圖示"),
    "遠端拍照": (
        "使用 S Pen 拍照", "按住 S Pen 按鈕連拍", "拍攝多張相片",
        "變更拍攝模式", "切換相機",
    ),
    "隨手便利貼": (
        "釘選至 Always On Display", "備忘錄尚未儲存", "儲存至 Samsung Notes",
        "將 S Pen 重新插入插槽",
    ),
    "具備超寬頻": (
        "設定 連接 藍牙 超寬頻 (UWB)", "使用此功能將增加電池用量",
    ),
}


def expand_manual_query(question: str) -> str:
    """Add a small deterministic alias set when a manual uses a related feature name."""
    additions: list[str] = []
    for term, aliases in _MANUAL_QUERY_ALIASES.items():
        if term in question:
            additions.extend(alias for alias in aliases if alias not in question and alias not in additions)
    if not additions:
        return question
    return f"{question}\nRelated manual terms: {'; '.join(additions)}"


@dataclass(frozen=True, slots=True)
class QueryExecution:
    returncode: int
    stdout: str
    stderr: str
    context: dict[str, Any] = field(default_factory=dict)
    # LLM calls the GraphRAG search made, as recorded by the query worker.
    llm_calls: tuple[dict[str, Any], ...] = ()
    index_cache_hit: bool = False
    index_load_sec: float | None = None
    preloaded_dataframes: dict[str, object] | None = None


CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str] | QueryExecution]


@dataclass(frozen=True, slots=True)
class QueryResult:
    query_id: str
    project_id: str
    question: str
    method: str
    status: str
    answer: str
    error: str | None
    started_at: str
    completed_at: str
    duration_seconds: float
    evidence: tuple[Evidence, ...] = ()
    context: dict[str, Any] = field(default_factory=dict)
    response_type: str = "Single Paragraph"
    requested_method: str | None = None
    routing_reason: str | None = None
    source: str | None = None
    execution_metadata: dict[str, Any] = field(default_factory=dict)
    index_cache_hit: bool = False
    query_cache_hit: bool = False
    index_load_sec: float | None = None


def _query_worker_command() -> list[str]:
    return [sys.executable, "-m", "automotive_graphrag.graph_query_worker"]


class QueryService:
    def __init__(
        self,
        projects: ProjectStore,
        runner: CommandRunner | None = None,
        connection_settings: ConnectionSettings | None = None,
        evidence_service: EvidenceService | None = None,
        router: StrategyRouter | None = None,
        agentic_search: AgenticSearch | None = None,
        semantic_embedder: Callable[[str, str, str], tuple[list[float], float]] | None = None,
    ) -> None:
        self.projects = projects
        self.runner = runner or self._run
        self._custom_runner = runner is not None
        self.connection_settings = connection_settings or ConnectionSettings(projects.root)
        self.evidence_service = evidence_service or EvidenceService(projects)
        self.router = router or StrategyRouter()
        self.agentic_search = agentic_search or AgenticSearch()
        self.semantic_embedder = semantic_embedder
        self._history_lock = threading.Lock()

    def ask(
        self,
        project_id: str,
        question: str,
        method: str = "local",
        chat_model: str | None = None,
        response_type: str = "Single Paragraph",
        source: str | None = None,
        reasoning_effort: str = "medium",
        stop_event: threading.Event | None = None,
        bypass_cache: bool = False,
        on_answer_chunk: Callable[[str], None] | None = None,
    ) -> QueryResult:
        """Answer one question; setting `stop_event` terminates the query worker and raises JobStopped.

        `on_answer_chunk` receives the answer piece by piece while it is generated, for a
        Basic or Local search run in this process (no `stop_event`) and not served from cache.
        """
        raise_if_stopped(stop_event)
        project = self.projects.get(project_id)
        project_path = self.projects.path_for(project_id)
        prompt = question.strip()
        normalized_method = method.strip().lower()
        if project.status != "INDEXED":
            raise ProjectError(f"專案狀態 {project.status} 尚未完成建圖，無法查詢")
        if not prompt:
            raise ProjectError("問題為必填")
        if normalized_method not in QUERY_METHODS | {AUTO_METHOD, AGENTIC_METHOD}:
            raise ProjectError(f"不支援的查詢方法：{method}")
        selected_model = chat_model or self.connection_settings.get_chat_model()
        if selected_model not in self.connection_settings.available_chat_models():
            raise ProjectError(f"不支援的 Chat 模型：{selected_model}")
        graph_root = project_path / "graphrag"
        if not (graph_root / "output").is_dir():
            raise ProjectError("找不到此專案的 GraphRAG 索引輸出")
        self.connection_settings.apply_to_environment(project_id)
        applied_effort = self.connection_settings.reasoning_effort_for(selected_model, reasoning_effort)
        self._configure_connection(
            graph_root / "settings.yaml",
            self.connection_settings.get_api_base_url(),
            selected_model,
            self.connection_settings.get_embedding_model(),
            applied_effort,
        )
        started = datetime.now(timezone.utc)
        started_clock = time.monotonic()
        requested_method = normalized_method
        routing_reason = None
        execution_metadata: dict[str, Any] = {
            "trace_schema_version": "1",
            "model": selected_model,
            "reasoning_effort": reasoning_effort,
            "response_type": response_type,
            "requested_method": requested_method,
            "prompt_version": ANSWER_PROMPT_VERSION,
            "model_call_count": None,
            "estimated_cost_usd": None,
            "cost_status": "unknown_usage_not_returned_by_query_adapter",
            "settings_sha256": hashlib.sha256((graph_root / "settings.yaml").read_bytes()).hexdigest(),
        }
        cache_enabled = os.environ.get("GRAPHRAG_ENABLE_QUERY_CACHE", "true").strip().lower() not in {"0", "false", "no", "off"}
        cache = QueryResultCache(project_path) if cache_enabled else None
        cache_key: str | None = None
        semantic_scope: dict[str, Any] | None = None
        semantic_stats: dict[str, Any] = {"semantic_cache_hit": False, "semantic_cache_mode": "off", "semantic_embedding_calls": 0}
        semantic_match: dict[str, Any] | None = None
        semantic_vector: list[float] | None = None
        # Strategies that may run Global (directly, via Auto routing or Agentic) depend on its report
        # prefilter and source rewrite.
        global_prefilter_scope = (
            {} if normalized_method in REWRITTEN_QUERY_METHODS | {"drift"}
            else {"global_report_prefilter": prefilter_signature(), "global_source_rewrite": GLOBAL_SOURCE_REWRITE_VERSION}
        )
        # Only Auto follows up; the entry is absent when off, so existing cached answers stay valid.
        use_follow_up = normalized_method == AUTO_METHOD and follow_up_enabled()
        if use_follow_up:
            global_prefilter_scope["basic_follow_up"] = FOLLOW_UP_VERSION
        if normalized_method not in {"local", "global", "drift"} and keyword_ranking_enabled():
            global_prefilter_scope["basic_keyword_ranking"] = KEYWORD_RANKING_VERSION
        if cache is not None:
            cache_key = cache.make_key({
                "project_id": project_id,
                "index_signature": index_signature(project_path),
                "strategy": normalized_method,
                "chat_model": selected_model,
                "embedding_model": self.connection_settings.get_embedding_model(),
                "strategy_params": {
                    "response_type": response_type,
                    "reasoning_effort": applied_effort,
                    "settings_sha256": execution_metadata["settings_sha256"],
                    "answer_prompt_version": ANSWER_PROMPT_VERSION,
                    "local_ranking_version": LOCAL_RANKING_VERSION,
                    "adjacent_passages_version": ADJACENT_PASSAGES_VERSION,
                    "manual_scope_version": MANUAL_SCOPE_VERSION,
                    "entity_citation_version": ENTITY_CITATION_VERSION, "chapter_kind_version": CHAPTER_KIND_VERSION,
                    **global_prefilter_scope,
                },
                "normalized_query": normalize_query(prompt),
            })
            if not bypass_cache:
                try:
                    cached = cache.get(cache_key)
                except (OSError, sqlite3.Error, ValueError, TypeError, json.JSONDecodeError):
                    cached = None
                if cached is not None:
                    try:
                        cached_result = self._result_from_dict(cached)
                        now = datetime.now(timezone.utc).isoformat()
                        cached_result = dataclass_replace(
                            cached_result,
                            query_id=uuid.uuid4().hex,
                            question=prompt,
                            started_at=now,
                            completed_at=now,
                            duration_seconds=round(time.monotonic() - started_clock, 3),
                            source=source,
                            query_cache_hit=True,
                        )
                        cached_result.execution_metadata["query_cache_hit"] = True
                        cached_result.execution_metadata["query_cache_type"] = "exact"
                        try:
                            self._append_record(project_path / "runs" / "queries.jsonl", cached_result)
                        except FileNotFoundError:
                            pass
                        return cached_result
                    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
                        pass
            mode = read_project_mode(project_path)
            semantic_stats["semantic_cache_mode"] = mode
            config = semantic_config()
            if (
                not bypass_cache and normalized_method in QUERY_METHODS | {AUTO_METHOD}
                and mode in {"shadow", "serving"} and config is not None
                and (mode == "shadow" or config["calibrated"])
            ):
                portal_defaults = self.projects.get_portal_defaults(project_id)
                semantic_scope = {
                    "project_id": project_id, "index_signature": index_signature(project_path),
                    "requested_strategy": normalized_method, "chat_model": selected_model,
                    "embedding_model": self.connection_settings.get_embedding_model(),
                    "embedding_version": "semantic-query-embedding-v1", "normalization": "l2-v1",
                    "response_type": response_type, "reasoning_effort": applied_effort,
                    "settings_sha256": execution_metadata["settings_sha256"],
                    "answer_prompt_version": ANSWER_PROMPT_VERSION,
                    "local_ranking_version": LOCAL_RANKING_VERSION,
                    "adjacent_passages_version": ADJACENT_PASSAGES_VERSION,
                    "manual_scope_version": MANUAL_SCOPE_VERSION,
                    "entity_citation_version": ENTITY_CITATION_VERSION, "chapter_kind_version": CHAPTER_KIND_VERSION,
                    "strategy_params": dict(global_prefilter_scope), "portal_defaults": portal_defaults,
                    "safety_filter_version": 1,
                }
                embed = self.semantic_embedder or (
                    lambda text, model, pid: proxy_embedding(text, model, pid, self.connection_settings)
                )
                semantic_match, semantic_stats = semantic_candidate(
                    cache, prompt, semantic_scope, self.connection_settings.get_embedding_model(), embed, config["top_k"],
                )
                semantic_vector = semantic_stats.pop("_query_vector", None)
                semantic_stats["semantic_cache_mode"] = mode
                if semantic_match and mode == "serving":
                    try:
                        hit_result = self._result_from_dict(semantic_match["value"])
                        now = datetime.now(timezone.utc).isoformat()
                        hit_result = dataclass_replace(
                            hit_result, query_id=uuid.uuid4().hex, question=prompt,
                            started_at=now, completed_at=now,
                            duration_seconds=round(time.monotonic() - started_clock, 3),
                            source=source, query_cache_hit=False,
                        )
                        hit_result.execution_metadata.update(semantic_stats)
                        hit_result.execution_metadata.update({"semantic_cache_hit": True, "query_cache_type": "semantic"})
                        self._append_record(project_path / "runs" / "queries.jsonl", hit_result)
                        return hit_result
                    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error):
                        semantic_match = None
                        semantic_stats["semantic_cache_reject_reason"] = "corrupt_candidate_result"
        index_preloaded = False
        index_hit = False
        index_load_seconds: float | None = None
        index_dataframes: dict[str, object] | None = None
        if (
            not self._custom_runner and stop_event is None and normalized_method != AGENTIC_METHOD
            and os.environ.get("GRAPHRAG_ENABLE_INDEX_CACHE", "true").strip().lower() not in {"0", "false", "no", "off"}
        ):
            index_preloaded = True
            try:
                from .graph_index_cache import GraphIndexManager

                index_dataframes, index_hit, index_load_seconds = GraphIndexManager.instance().get(
                    project_id, project_path,
                )
            except Exception:
                index_dataframes = None
        llm_calls: list[dict[str, Any]] = []
        index_cache_stats: list[tuple[bool, float | None]] = (
            [(index_hit, index_load_seconds)] if index_preloaded else []
        )
        index_stats_recorded = index_preloaded
        retrieval_query = expand_manual_query(prompt)
        if retrieval_query != prompt:
            execution_metadata["expanded_retrieval_query"] = retrieval_query
        def run_query(
            command: list[str], on_chunk: Callable[[str], None] | None = None,
        ) -> subprocess.CompletedProcess[str] | QueryExecution:
            if self._custom_runner:
                raise_if_stopped(stop_event)
                execution = self.runner(command)
            else:
                execution = self._run(
                    command,
                    stop_event=stop_event,
                    preloaded_dataframes=index_dataframes if index_preloaded else None,
                    index_cache_hit=index_hit if index_preloaded else None,
                    index_load_sec=index_load_seconds,
                    on_answer_chunk=on_chunk,
                )
            record_search_calls(command, execution)
            return execution

        def record_search_calls(command: list[str], execution: object) -> None:
            nonlocal index_dataframes, index_stats_recorded
            method_name = command[command.index("--method") + 1] if "--method" in command else None
            llm_calls.extend(tag_calls(getattr(execution, "llm_calls", ()) or (), SEARCH_STAGE, method_name))
            if hasattr(execution, "index_cache_hit") and not index_stats_recorded:
                index_cache_stats.append((bool(getattr(execution, "index_cache_hit")), getattr(execution, "index_load_sec", None)))
                index_stats_recorded = True
            if getattr(execution, "preloaded_dataframes", None) is not None:
                index_dataframes = execution.preloaded_dataframes

        rewritten: list[str | None] = []

        def manual_retrieval_query(search_method: str) -> str | None:
            """Rewrite the question into the manual's language once, on the first Basic or Local search (F-53, F-69)."""
            if not rewritten:
                rewritten.append(self._rewrite_for_manual(
                    project_id, graph_root, prompt, selected_model, applied_effort,
                    llm_calls, execution_metadata, (index_dataframes or {}).get("text_units"), search_method,
                ))
            return rewritten[0]

        def query_command(search_method: str, search_question: str, rewrite: bool = False) -> list[str]:
            command = [
                sys.executable, "-m", "graphrag", "query", "--root", str(graph_root),
                "--method", search_method, "--response-type", response_type,
            ]
            if rewrite and search_method in REWRITTEN_QUERY_METHODS:
                retrieval = manual_retrieval_query(search_method)
                if retrieval:
                    command += ["--retrieval-query", retrieval]
            return command + [search_question]

        if normalized_method == AUTO_METHOD:
            api_base_url = self.connection_settings.get_api_base_url()
            api_key = self.connection_settings.get_api_key(project_id)

            def search(search_method: str, command: list[str] | None = None) -> SearchOutcome:
                try:
                    execution = run_query(command or query_command(search_method, retrieval_query, rewrite=True))
                except ProjectError as exc:
                    return SearchOutcome("", str(exc), QueryExecution(1, "", str(exc)))
                if execution.returncode != 0:
                    return SearchOutcome("", self._last_error(execution), execution)
                try:
                    context_value = getattr(execution, "context", {}) or {}
                    text_units = (index_dataframes or {}).get("text_units")
                    attempt_evidence = (
                        self.evidence_service.from_context(project_id, context_value, text_units=text_units)
                        if text_units is not None else self.evidence_service.from_context(project_id, context_value)
                    )
                except (ProjectError, OSError, ValueError):
                    attempt_evidence = []
                return SearchOutcome(
                    (execution.stdout or "").strip(), None, execution,
                    context_source_count(getattr(execution, "context", None)),
                    tuple(item.section_name for item in attempt_evidence),
                    evidence_page_records(attempt_evidence),
                )

            searched: list[str] = []

            def search_and_track(search_method: str) -> SearchOutcome:
                searched.append(search_method)
                return search(search_method)

            def check(answer: str):
                verdict = self.router.check_answer(
                    prompt, answer, selected_model, api_base_url, api_key, applied_effort,
                )
                llm_calls.extend(tag_calls(verdict.llm_calls, ANSWER_CHECK_STAGE, searched[-1] if searched else None))
                return verdict

            def follow_up(outcome: SearchOutcome, verdict: AnswerCheck) -> SearchOutcome | None:
                """Search for the part Basic left out and answer again with both searches' passages (F-52)."""
                context_value = getattr(outcome.payload, "context", None) or {}
                source_ids = [str(item["id"]) for item in context_value.get("sources") or [] if item.get("id") is not None]
                if not source_ids:
                    return None
                _, excerpt = document_language_sample(graph_root, (index_dataframes or {}).get("text_units"))
                queries, calls = self.router.follow_up_queries(
                    prompt, outcome.answer, verdict.missing or verdict.reason, excerpt,
                    selected_model, api_base_url, api_key, applied_effort,
                )
                llm_calls.extend(tag_calls(calls, QUERY_REWRITE_STAGE, "basic"))
                if not queries:
                    return None
                command = query_command("basic", retrieval_query)
                command[-1:-1] = [
                    "--retrieval-query", queries[0],
                    "--follow-up", json.dumps(
                        {"queries": queries, "source_ids": source_ids, "answer": outcome.answer}, ensure_ascii=False,
                    ),
                ]
                searched.append("basic")
                return dataclass_replace(search("basic", command), queries=tuple(queries))

            decision = self.router.route(prompt, selected_model, api_base_url, api_key, applied_effort)
            llm_calls.extend(decision.llm_calls)
            if use_follow_up:
                decision = drift_last(decision)
            fallback = search_with_fallback(
                decision, search_and_track, check, named_terms=question_identifiers(prompt),
                follow_up=follow_up if use_follow_up else None,
            )
            normalized_method, routing_reason = fallback.method, fallback.reason
            execution_metadata["strategy_attempts"] = list(fallback.attempts)
            result = fallback.outcome.payload or QueryExecution(0, fallback.outcome.answer, "")
            if fallback.partial:
                execution_metadata["partial_answer"] = True
                result = QueryExecution(
                    result.returncode, fallback.outcome.answer, result.stderr or "",
                    getattr(result, "context", None) or {}, tuple(getattr(result, "llm_calls", ()) or ()),
                )
        elif normalized_method == AGENTIC_METHOD:
            def execute_search(search_method: str, search_question: str, timeout_seconds: float | None = None):
                search_command = query_command(search_method, search_question)
                if not self._custom_runner:
                    execution = self._run(search_command, timeout_seconds=timeout_seconds, stop_event=stop_event)
                else:
                    raise_if_stopped(stop_event)
                    execution = self.runner(search_command)
                record_search_calls(search_command, execution)
                return execution

            decision = self.agentic_search.run(
                prompt,
                selected_model,
                self.connection_settings.get_api_base_url(),
                self.connection_settings.get_api_key(project_id),
                execute_search,
                applied_effort,
            )
            result = QueryExecution(decision.returncode, decision.answer, decision.error or "", decision.context)
            routing_reason = decision.stop_reason
            execution_metadata.update(decision.execution_metadata)
            execution_metadata["requested_method"] = requested_method
            llm_calls[:0] = execution_metadata.pop("planner_llm_calls", [])
        else:
            # Only a direct search streams: Auto may reject an attempt and Agentic re-aligns citations.
            result = run_query(query_command(normalized_method, retrieval_query, rewrite=True), on_answer_chunk)
        execution_metadata.update(usage_metadata(llm_calls))
        execution_metadata.update(semantic_stats)
        execution_metadata.setdefault("semantic_cache_hit", False)
        execution_metadata.setdefault("query_cache_type", "bypass" if bypass_cache else "miss")
        completed = datetime.now(timezone.utc)
        answer = (result.stdout or "").strip() if result.returncode == 0 else ""
        error = None if result.returncode == 0 else self._last_error(result)
        context = result.context if isinstance(result, QueryExecution) else {}
        evidence: tuple[Evidence, ...] = ()
        if context:
            try:
                text_units = (index_dataframes or {}).get("text_units")
                evidence_values = (
                    self.evidence_service.from_context(project_id, context, text_units=text_units)
                    if text_units is not None else self.evidence_service.from_context(project_id, context)
                )
                evidence = tuple(evidence_values)
            except (ProjectError, OSError, ValueError) as exc:
                context = dict(context)
                context["_evidence_warning"] = str(exc)
        if requested_method == AGENTIC_METHOD and answer:
            answer = self._align_agentic_citations(answer, context, evidence)
        if answer and evidence:
            try:
                evidence, entity_added = with_entity_citations(
                    self.projects, project_id, answer, evidence, context,
                    entities=(index_dataframes or {}).get("entities"),
                    text_units=(index_dataframes or {}).get("text_units"),
                )
            except (ProjectError, OSError, ValueError, KeyError) as exc:
                execution_metadata["entity_citations_error"] = str(exc)
            else:
                if entity_added:
                    execution_metadata["entity_citations"] = entity_added
            translate = getattr(self.router, "translate_sentences", None)
            translation_calls: list[dict[str, Any]] = []

            def translate_for_citations(sentences: list[str]) -> list[str] | None:
                """Translate answer sentences with this query's model; the call is recorded (F-59)."""
                _, excerpt = document_language_sample(
                    project_path / "graphrag", (index_dataframes or {}).get("text_units"),
                )
                translated, calls = translate(
                    sentences, excerpt, selected_model, self.connection_settings.get_api_base_url(),
                    self.connection_settings.get_api_key(project_id),
                )
                translation_calls.extend(tag_calls(calls, CITATION_TRANSLATION_STAGE, normalized_method))
                return translated

            try:
                evidence, added = with_duplicate_citations(
                    self.projects, project_id, answer, evidence, context,
                    text_units=(index_dataframes or {}).get("text_units"),
                    translate=translate_for_citations if translate is not None else None,
                )
            except (ProjectError, OSError, ValueError) as exc:
                execution_metadata["duplicate_citations_error"] = str(exc)
            else:
                if added:
                    execution_metadata["duplicate_citations"] = added
            if translation_calls:
                llm_calls.extend(translation_calls)
                execution_metadata.update(usage_metadata(llm_calls))
            try:
                # Record answer values and codes the sources do not hold; the answer is unchanged (F-84).
                value_report = check_answer_values(prompt, answer, evidence, project_path / "source")
            except Exception as exc:  # the check must never fail an answer
                execution_metadata["value_check_error"] = str(exc)
            else:
                if value_report:
                    execution_metadata["value_check"] = value_report
        if result.returncode == 0 and not answer:
            error = "GraphRAG 未回傳回答"
        query_result = QueryResult(
            query_id=uuid.uuid4().hex,
            project_id=project_id,
            question=prompt,
            method=AGENTIC_METHOD if requested_method == AGENTIC_METHOD else normalized_method,
            status="COMPLETED" if error is None else "FAILED",
            answer=answer,
            error=error,
            started_at=started.isoformat(),
            completed_at=completed.isoformat(),
            duration_seconds=round(time.monotonic() - started_clock, 3),
            evidence=evidence,
            context=context,
            response_type=response_type,
            requested_method=requested_method,
            routing_reason=routing_reason,
            source=source,
            execution_metadata=execution_metadata,
            query_cache_hit=False,
            index_cache_hit=bool(index_cache_stats) and all(hit for hit, _ in index_cache_stats),
            index_load_sec=(
                round(sum(load_seconds or 0.0 for _, load_seconds in index_cache_stats), 6)
                if index_cache_stats else None
            ),
        )
        if query_result.status == "COMPLETED":
            query_result.execution_metadata["original_latency_sec"] = query_result.duration_seconds
            query_result.execution_metadata["cached_at"] = completed.isoformat()
        if (
            cache is not None and cache_key is not None and semantic_scope is not None
            and semantic_stats.get("semantic_cache_mode") in {"shadow", "serving"}
            and query_result.status == "COMPLETED" and evidence
            and isinstance(semantic_vector, list)
        ):
            try:
                query_result.execution_metadata["semantic_embedding_calls"] = semantic_stats.get("semantic_embedding_calls", 0)
                query_result.execution_metadata["query_cache_type"] = "miss"
                semantic_stats["semantic_embedding_calls"] = 1
                cache.put_semantic(uuid.uuid4().hex, semantic_scope_hash(semantic_scope), prompt, semantic_vector, asdict(query_result), cache_key)
            except Exception:
                # Semantic indexing is best effort and cannot fail a completed answer.
                pass
        if cache is not None and cache_key is not None and query_result.status == "COMPLETED":
            try:
                cache.put(cache_key, asdict(query_result))
            except (OSError, sqlite3.Error, ValueError, TypeError):
                pass
        try:
            self._append_record(project_path / "runs" / "queries.jsonl", query_result)
        except FileNotFoundError:
            # A separate admin process may remove the project while a long query is running.
            pass
        return query_result

    def _rewrite_for_manual(
        self,
        project_id: str,
        graph_root: Path,
        question: str,
        model: str,
        reasoning_effort: str | None,
        llm_calls: list[dict[str, Any]],
        execution_metadata: dict[str, Any],
        text_units: pd.DataFrame | None = None,
        search_method: str = "basic",
    ) -> str | None:
        """Return a retrieval query in the manual's language when the question is in another one."""
        script, excerpt = document_language_sample(graph_root, text_units)
        rewrite = getattr(self.router, "rewrite_query", None)
        if rewrite is None or not needs_rewrite(question, script):
            return None
        query, calls = rewrite(
            question, excerpt, model, self.connection_settings.get_api_base_url(),
            self.connection_settings.get_api_key(project_id), reasoning_effort,
        )
        llm_calls.extend(tag_calls(calls, QUERY_REWRITE_STAGE, search_method))
        if query:
            execution_metadata["retrieval_query"] = query
        else:
            execution_metadata["retrieval_query_error"] = "改寫為手冊語言失敗，改用原題檢索"
        return query

    def history(self, project_id: str) -> list[QueryResult]:
        path = self.projects.path_for(project_id) / "runs" / "queries.jsonl"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        try:
            return [self._result_from_dict(json.loads(line)) for line in lines if line.strip()]
        except (json.JSONDecodeError, TypeError) as exc:
            raise ProjectError("問答紀錄格式錯誤") from exc

    @staticmethod
    def context_summary(context: dict[str, Any]) -> dict[str, Any]:
        """Return a bounded UI-safe summary instead of the potentially huge raw context."""
        sections: dict[str, dict[str, Any]] = {}
        for key, value in context.items():
            sections[str(key)] = {
                "type": type(value).__name__,
                "items": len(value) if isinstance(value, (list, dict, tuple)) else None,
            }
        return {
            "available": bool(context),
            "sections": sections,
            "message": "完整 Query Context 保留於後端查詢紀錄；前端僅顯示摘要以避免大型回應。",
        }

    @staticmethod
    def _align_agentic_citations(answer: str, context: dict[str, Any], evidence: tuple[Evidence, ...]) -> str:
        """Map planner-visible citations to the Evidence IDs actually shown by the UI."""
        source_by_citation: dict[str, str] = {}
        for step in context.get("agentic_steps", []):
            if not isinstance(step, dict):
                continue
            for item in step.get("evidence", []):
                if isinstance(item, dict) and item.get("citation_id") and item.get("source_id"):
                    source_by_citation[str(item["citation_id"])] = str(item["source_id"])
        visible_id_by_source = {item.context_id: item.evidence_id for item in evidence if item.context_id}

        def replace(match: re.Match[str]) -> str:
            citation = match.group(1)
            source_id = source_by_citation.get(citation)
            visible_id = visible_id_by_source.get(source_id or "")
            return f"[{visible_id}]" if visible_id else "[來源未映射]"

        return re.sub(r"\[(E\d+)\]", replace, answer)

    @staticmethod
    def _result_from_dict(value: dict[str, Any]) -> QueryResult:
        value["evidence"] = tuple(Evidence(**item) for item in value.get("evidence", []))
        value.setdefault("context", {})
        value.setdefault("execution_metadata", {})
        return QueryResult(**value)

    @staticmethod
    def _run(
        command: list[str],
        timeout_seconds: float | None = None,
        stop_event: threading.Event | None = None,
        preloaded_dataframes: dict[str, object] | None = None,
        index_cache_hit: bool | None = None,
        index_load_sec: float | None = None,
        on_answer_chunk: Callable[[str], None] | None = None,
    ) -> subprocess.CompletedProcess[str] | QueryExecution:
        method = command[command.index("--method") + 1]
        root = Path(command[command.index("--root") + 1])
        question = command[-1]
        retrieval_query = (
            command[command.index("--retrieval-query") + 1] if "--retrieval-query" in command else None
        )
        follow_up = json.loads(command[command.index("--follow-up") + 1]) if "--follow-up" in command else None
        model = ""
        settings_path = root / "settings.yaml"
        try:
            settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
            completion_models = settings.get("completion_models", {})
            model = str(next(iter(completion_models.values())).get("model", ""))
        except (OSError, StopIteration, AttributeError, TypeError, yaml.YAMLError):
            pass
        response_type = (
            command[command.index("--response-type") + 1]
            if "--response-type" in command
            else "Single Paragraph"
        )
        package_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        source_path = str(package_root / "src")
        environment["PYTHONPATH"] = os.pathsep.join(
            part for part in (source_path, environment.get("PYTHONPATH", "")) if part
        )
        worker_payload = json.dumps(
            payload := {
                "root_dir": str(root),
                "question": question,
                "method": method,
                "model": model,
                "response_type": response_type,
                "retrieval_query": retrieval_query,
                **({"follow_up": follow_up} if follow_up else {}),
            },
            ensure_ascii=False,
        )
        if stop_event is None and timeout_seconds is None:
            try:
                from .graph_index_cache import GraphIndexManager
                from .graph_query_worker import execute_graph_query

                preloaded = preloaded_dataframes
                index_hit = bool(index_cache_hit)
                index_load = index_load_sec
                index_cache_enabled = os.environ.get("GRAPHRAG_ENABLE_INDEX_CACHE", "true").strip().lower() not in {
                    "0", "false", "no", "off",
                }
                if index_cache_hit is None and index_cache_enabled:
                    try:
                        preloaded, index_hit, index_load = GraphIndexManager.instance().get(
                            root.parent.name, root.parent,
                        )
                    except Exception:
                        # A stale or unreadable in-memory cache must not block the normal GraphRAG loader.
                        preloaded = None
                response = (
                    execute_graph_query(payload, preloaded, on_answer_chunk=on_answer_chunk)
                    if on_answer_chunk is not None else execute_graph_query(payload, preloaded)
                )
                context = response.get("context", {})
                llm_calls = response.get("llm_calls", [])
                return QueryExecution(
                    0,
                    str(response.get("answer", "")),
                    "",
                    context if isinstance(context, dict) else {},
                    tuple(item for item in llm_calls if isinstance(item, dict)) if isinstance(llm_calls, list) else (),
                    index_hit,
                    index_load,
                    preloaded,
                )
            except Exception as exc:
                return QueryExecution(1, "", str(exc))
        if pool_enabled():
            # A pooled worker has GraphRAG imported already: saves about 4.5 s a question.
            try:
                response = QueryWorkerPool.instance().run(payload, environment, timeout_seconds, stop_event)
            except subprocess.TimeoutExpired:
                return QueryExecution(124, "", "Agentic GraphRAG 搜尋超過單題時間上限")
            except (WorkerDied, OSError) as exc:
                return QueryExecution(1, "", str(exc))
            if "error" in response:
                return QueryExecution(1, "", str(response.get("error") or "GraphRAG 查詢失敗"))
            context = response.get("context", {})
            llm_calls = response.get("llm_calls", [])
            return QueryExecution(
                0,
                str(response.get("answer", "")),
                "",
                context if isinstance(context, dict) else {},
                tuple(item for item in llm_calls if isinstance(item, dict)) if isinstance(llm_calls, list) else (),
                bool(response.get("index_cache_hit")),
                response.get("index_load_sec"),
            )
        try:
            completed = QueryService._run_worker(environment, package_root, worker_payload, timeout_seconds, stop_event)
            response = json.loads(completed.stdout)
            if not isinstance(response, dict):
                raise ValueError("工作程序結果不是 JSON 物件")
            if completed.returncode or "error" in response:
                error = str(response.get("error") or completed.stderr or "GraphRAG 查詢失敗")
                return QueryExecution(completed.returncode or 1, "", error)
            context = response.get("context", {})
            llm_calls = response.get("llm_calls", [])
            return QueryExecution(
                0,
                str(response.get("answer", "")),
                completed.stderr or "",
                context if isinstance(context, dict) else {},
                tuple(item for item in llm_calls if isinstance(item, dict)) if isinstance(llm_calls, list) else (),
            )
        except subprocess.TimeoutExpired:
            return QueryExecution(124, "", "Agentic GraphRAG 搜尋超過單題時間上限")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            detail = (completed.stderr or completed.stdout).strip().splitlines() if "completed" in locals() else []
            error = detail[-1] if detail else str(exc)
            return QueryExecution(1, "", error)

    @staticmethod
    def _run_worker(
        environment: dict[str, str],
        package_root: Path,
        payload: str,
        timeout_seconds: float | None,
        stop_event: threading.Event | None,
    ) -> subprocess.CompletedProcess[str]:
        command = _query_worker_command()
        if stop_event is None:
            return subprocess.run(
                command, cwd=package_root, env=environment, input=payload, text=True,
                capture_output=True, check=False, timeout=timeout_seconds,
            )
        raise_if_stopped(stop_event)
        process = subprocess.Popen(
            command,
            cwd=package_root,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            # Its own process group, so a stop also ends any helper the worker started.
            start_new_session=True,
        )
        with ProcessStopWatcher(process, stop_event) as watcher:
            try:
                stdout, stderr = process.communicate(payload, timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
                raise
        if watcher.stopped:
            raise JobStopped("查詢已由使用者停止")
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

    @staticmethod
    def _last_error(result: subprocess.CompletedProcess[str] | QueryExecution) -> str:
        lines = ((result.stderr or "") + "\n" + (result.stdout or "")).strip().splitlines()
        return lines[-1] if lines else f"GraphRAG 查詢失敗（exit {result.returncode}）"

    @staticmethod
    def _serialize_context(context: Any) -> dict[str, Any]:
        if not isinstance(context, dict):
            return {"raw": str(context)}
        def serialize(value: Any) -> Any:
            if isinstance(value, pd.DataFrame):
                return json.loads(value.to_json(orient="records", force_ascii=False))
            if isinstance(value, dict):
                return {str(key): serialize(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [serialize(item) for item in value]
            try:
                json.dumps(value)
                return value
            except (TypeError, ValueError):
                return str(value)

        return serialize(context)

    @staticmethod
    def _configure_connection(
        settings_path: Path,
        api_base_url: str,
        chat_model: str,
        embedding_model: str,
        reasoning_effort: str | None = None,
    ) -> None:
        try:
            value = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
        except FileNotFoundError as exc:
            raise ProjectError("找不到此專案的 GraphRAG settings.yaml") from exc
        for section in ("completion_models", "embedding_models"):
            for model in value.get(section, {}).values():
                model["api_base"] = api_base_url
        for model in value.get("completion_models", {}).values():
            configure_completion_model(model, chat_model, reasoning_effort)
        for model in value.get("embedding_models", {}).values():
            configure_embedding_model(model, embedding_model)
        install_answer_prompts(value, settings_path.parent)
        configure_local_context(value)
        handle, temporary_name = tempfile.mkstemp(dir=settings_path.parent, prefix=".settings-", suffix=".yaml")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as temporary:
                yaml.safe_dump(value, temporary, allow_unicode=True, sort_keys=False)
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_name, settings_path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    @contextmanager
    def _locked_history(self, path: Path):
        """Serialize history writers across threads and processes (the portal appends too)."""
        with self._history_lock, (path.parent / ".queries.lock").open("a") as lock_file:
            fcntl.flock(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file, fcntl.LOCK_UN)

    def _append_record(self, path: Path, result: QueryResult) -> None:
        line = json.dumps(asdict(result), ensure_ascii=False) + "\n"
        with self._locked_history(path), path.open("a", encoding="utf-8") as output:
            output.write(line)
            output.flush()
            os.fsync(output.fileno())

    def clear_history(self, project_id: str, sources: tuple[str | None, ...]) -> int:
        """Drop records whose source is in ``sources``; other records stay. Returns the number removed."""
        path = self.projects.path_for(project_id) / "runs" / "queries.jsonl"
        if not path.exists():
            return 0
        with self._locked_history(path):
            lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
            kept: list[str] = []
            for line in lines:
                if not line.strip():
                    continue
                try:
                    source = json.loads(line).get("source")
                except (json.JSONDecodeError, AttributeError) as exc:
                    raise ProjectError("問答紀錄格式錯誤") from exc
                if source not in sources:
                    kept.append(line if line.endswith("\n") else line + "\n")
            removed = sum(1 for line in lines if line.strip()) - len(kept)
            if removed == 0:
                return 0
            handle, temporary_name = tempfile.mkstemp(dir=path.parent, prefix=".queries-", suffix=".jsonl")
            try:
                with os.fdopen(handle, "w", encoding="utf-8") as temporary:
                    temporary.writelines(kept)
                    temporary.flush()
                    os.fsync(temporary.fileno())
                os.replace(temporary_name, path)
            finally:
                if os.path.exists(temporary_name):
                    os.unlink(temporary_name)
        return removed
