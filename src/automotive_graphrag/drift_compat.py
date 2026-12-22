"""Reasoning-model-compatible execution for Microsoft GraphRAG DRIFT queries."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any


_DRIFT_PATCH_LOCK = threading.RLock()


class SamplingParameterFilter:
    """Delegate a completion client while omitting unsupported sampling arguments."""

    def __init__(self, completion: Any) -> None:
        self._completion = completion

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completion, name)

    def completion(self, *args: Any, **kwargs: Any) -> Any:
        return self._completion.completion(*args, **self._without_sampling(kwargs))

    async def completion_async(self, *args: Any, **kwargs: Any) -> Any:
        return await self._completion.completion_async(*args, **self._without_sampling(kwargs))

    @staticmethod
    def _without_sampling(kwargs: dict[str, Any]) -> dict[str, Any]:
        return {key: value for key, value in kwargs.items() if key not in {"temperature", "top_p"}}


class LocalContextCollector:
    """Keep the context of every Local Search action that one DRIFT query runs.

    GraphRAG's DRIFT API stores only the latest ``on_context`` payload, so the
    sources of earlier follow-up questions are lost although the reduced answer
    still cites them. This collector records all payloads for merging.
    """

    def __init__(self) -> None:
        self.contexts: list[dict[str, Any]] = []
        self.intermediate_answers: list[dict[str, Any]] = []
        self.reduce_filter: dict[str, Any] = {}

    def __getattr__(self, name: str) -> Any:
        # Other query callbacks (map/reduce/token events) are irrelevant here.
        if name.startswith("on_"):
            return lambda *args, **kwargs: None
        raise AttributeError(name)

    def on_context(self, context: Any) -> None:
        if isinstance(context, dict):
            self.contexts.append(dict(context))

    def on_reduce_response_start(self, response_state: Any) -> None:
        # The reduce step only sees these per-action answers, not the passages,
        # so keeping them shows which step introduced a claim (F-43).
        try:
            self.intermediate_answers = intermediate_answers(response_state)
        except Exception:  # recording must never break the search
            self.intermediate_answers = []
        if os.environ.get("DRIFT_REDUCE_FILTER", "1").strip() == "0":
            return
        # Recorded above as generated; cleaned here so the reduce step gets the cleaned answers.
        from .drift_reduce_filter import clean_response_state

        try:
            self.reduce_filter = clean_response_state(response_state)
        except Exception as exc:  # cleaning must never break the search
            self.reduce_filter = {"error": str(exc)}

    def merged(self) -> dict[str, Any]:
        return merge_local_contexts(self.contexts)


def intermediate_answers(response_state: Any) -> list[dict[str, Any]]:
    """Each DRIFT action's query and answer as handed to the reduce step, in action order.

    Context records are left out: they are already stored, merged, under ``sources``.
    """
    if not isinstance(response_state, dict):
        return []
    parents: dict[Any, list[Any]] = {}
    for edge in response_state.get("edges") or []:
        if isinstance(edge, dict):
            parents.setdefault(edge.get("target"), []).append(edge.get("source"))
    records = []
    for node in response_state.get("nodes") or []:
        if not isinstance(node, dict):
            continue
        records.append({
            "id": node.get("id"),
            "parent_ids": parents.get(node.get("id"), []),
            "query": node.get("query"),
            "answer": node.get("answer"),
            "score": node.get("score"),
        })
    return records


def merge_local_contexts(contexts: list[dict[str, Any]]) -> dict[str, Any]:
    """Union per-action context tables, de-duplicated by record id in first-seen order."""
    import pandas as pd

    merged: dict[str, Any] = {}
    for context in contexts:
        for key, value in context.items():
            if key not in merged:
                merged[key] = value
            elif isinstance(merged[key], pd.DataFrame) and isinstance(value, pd.DataFrame):
                merged[key] = pd.concat([merged[key], value], ignore_index=True)
    for key, value in merged.items():
        if not isinstance(value, pd.DataFrame) or "id" not in value.columns or value.empty:
            continue
        frame = value.drop_duplicates(subset="id", keep="first").reset_index(drop=True)
        if "in_context" in value.columns:
            # A record used by any action counts as in context.
            used_ids = set(value.loc[value["in_context"].map(lambda item: item is not False), "id"])
            frame["in_context"] = frame["id"].isin(used_ids)
        merged[key] = frame
    return merged


def _filter_engine_model(engine: Any, config: Any) -> Any:
    """Wrap every model reference used by one DRIFT engine when it selects a reasoning model."""
    model_settings = config.get_completion_model_config(config.drift_search.completion_model_id)
    if "reasoning_effort" not in model_settings.call_args:
        return engine

    compatible_model = SamplingParameterFilter(engine.model)
    engine.model = compatible_model
    engine.context_builder.model = compatible_model
    engine.primer.chat_model = compatible_model
    engine.local_search.model = compatible_model
    return engine


def _record_primer_reports(engine: Any, sink: list[dict[str, Any]]) -> None:
    """Keep the community reports DRIFT's primer starts from (F-82 query graph).

    GraphRAG picks them by similarity to the question in ``context_builder.build_context`` and
    does not report them anywhere, so the stored context would otherwise only hold the reports
    of the follow-up Local searches.
    """
    builder = getattr(engine, "context_builder", None)
    original = getattr(builder, "build_context", None)
    if original is None:
        return

    async def build_context(query: str, *args: Any, **kwargs: Any) -> Any:
        result = await original(query, *args, **kwargs)
        try:
            top_k = result[0]
            for order, row in enumerate(top_k.to_dict("records"), start=1):
                sink.append({"id": str(row.get("community_id")), "short_id": str(row.get("short_id")), "order": order})
        except Exception:  # recording must never break the search
            pass
        return result

    builder.build_context = build_context


def run_drift_search(
    *,
    root_dir: str | Path,
    query: str,
    community_level: int = 2,
    response_type: str = "Single Paragraph",
) -> tuple[str, dict[str, Any]]:
    """Run the official GraphRAG DRIFT entry point with a scoped reasoning-model adapter.

    GraphRAG 3.2 builds its DRIFT model arguments in the search implementation,
    so this scoped factory wrapper is needed to remove unsupported sampling
    arguments without modifying the installed GraphRAG package or other queries.
    """
    from graphrag.cli import query as cli_query
    from graphrag.api import query as query_api

    def execute() -> tuple[str, dict[str, Any]]:
        original_factory = query_api.get_drift_search_engine
        collector = LocalContextCollector()
        primer_reports: list[dict[str, Any]] = []

        def compatible_factory(*args: Any, **kwargs: Any) -> Any:
            engine = original_factory(*args, **kwargs)
            config = kwargs.get("config", args[0] if args else None)
            # DRIFT shares this list with its inner LocalSearch, so the collector
            # sees every follow-up action's context records.
            callbacks = getattr(engine, "callbacks", None)
            if isinstance(callbacks, list):
                callbacks.append(collector)
            _record_primer_reports(engine, primer_reports)
            return _filter_engine_model(engine, config)

        query_api.get_drift_search_engine = compatible_factory
        try:
            result = cli_query.run_drift_search(
                data_dir=None,
                root_dir=Path(root_dir),
                community_level=community_level,
                response_type=response_type,
                streaming=False,
                query=query,
                verbose=False,
            )
            answer, context = result
            merged = collector.merged() if collector.contexts else (context if isinstance(context, dict) else {})
            if primer_reports:
                merged = {**merged, "drift_primer_reports": primer_reports}
            if collector.intermediate_answers:
                merged = {**merged, "drift_intermediate_answers": collector.intermediate_answers}
            if collector.reduce_filter:
                merged = {**merged, "drift_reduce_filter": collector.reduce_filter}
            return str(answer), merged
        finally:
            query_api.get_drift_search_engine = original_factory

    # The GraphRAG API resolves its factory through a module global. Serialize
    # DRIFT calls while that reference is temporarily wrapped to prevent races.
    with _DRIFT_PATCH_LOCK:
        try:
            original_cwd = os.getcwd()
        except OSError:
            # Recover cleanly if an earlier GraphRAG call left the app in a
            # temporary directory that has since been removed.
            original_cwd = str(Path(__file__).resolve().parents[2])
        try:
            return execute()
        finally:
            try:
                os.chdir(original_cwd)
            except FileNotFoundError:
                os.chdir(Path(__file__).resolve().parents[2])
