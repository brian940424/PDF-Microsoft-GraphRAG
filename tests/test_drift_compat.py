import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from automotive_graphrag.drift_compat import (
    SamplingParameterFilter,
    _filter_engine_model,
    intermediate_answers,
    merge_local_contexts,
    run_drift_search,
)


class FakeCompletion:
    tokenizer = object()

    def __init__(self):
        self.calls = []

    async def completion_async(self, **kwargs):
        self.calls.append(kwargs)
        return "async response"

    def completion(self, **kwargs):
        self.calls.append(kwargs)
        return "sync response"


class DriftCompatibilityTests(unittest.TestCase):
    def test_sampling_parameters_are_removed_only_at_completion_boundary(self):
        completion = FakeCompletion()
        adapter = SamplingParameterFilter(completion)

        response = asyncio.run(adapter.completion_async(
            messages="prompt", temperature=0, top_p=1, n=1, reasoning_effort="medium"
        ))

        self.assertEqual(response, "async response")
        self.assertEqual(
            completion.calls,
            [{"messages": "prompt", "n": 1, "reasoning_effort": "medium"}],
        )
        self.assertIs(adapter.tokenizer, completion.tokenizer)

    def test_gpt6_luna_engine_model_references_use_adapter(self):
        completion = FakeCompletion()
        engine = SimpleNamespace(
            model=completion,
            context_builder=SimpleNamespace(model=completion),
            primer=SimpleNamespace(chat_model=completion),
            local_search=SimpleNamespace(model=completion),
        )
        config = SimpleNamespace(
            drift_search=SimpleNamespace(completion_model_id="drift"),
            get_completion_model_config=lambda _model_id: SimpleNamespace(model="gpt-6-luna", call_args={"reasoning_effort": "medium"}),
        )

        adapted = _filter_engine_model(engine, config)

        self.assertIs(adapted.model, adapted.context_builder.model)
        self.assertIs(adapted.model, adapted.primer.chat_model)
        self.assertIs(adapted.model, adapted.local_search.model)
        self.assertIsInstance(adapted.model, SamplingParameterFilter)

    def test_other_models_are_not_wrapped(self):
        completion = FakeCompletion()
        engine = SimpleNamespace(model=completion)
        config = SimpleNamespace(
            drift_search=SimpleNamespace(completion_model_id="drift"),
            get_completion_model_config=lambda _model_id: SimpleNamespace(model="gpt-4o-mini", call_args={}),
        )

        self.assertIs(_filter_engine_model(engine, config).model, completion)

    def test_drift_entrypoint_uses_scoped_luna_adapter(self):
        from graphrag.api import query as query_api
        from graphrag.cli import query as cli_query

        original_factory = query_api.get_drift_search_engine
        completion = FakeCompletion()
        config = SimpleNamespace(
            drift_search=SimpleNamespace(completion_model_id="drift"),
            get_completion_model_config=lambda _model_id: SimpleNamespace(model="gpt-6-luna", call_args={"reasoning_effort": "medium"}),
        )
        engine = SimpleNamespace(
            model=completion,
            context_builder=SimpleNamespace(model=completion),
            primer=SimpleNamespace(chat_model=completion),
            local_search=SimpleNamespace(model=completion),
        )

        def fake_factory(*, config):
            return engine

        async def fake_completion_call():
            created = query_api.get_drift_search_engine(config=config)
            await created.model.completion_async(
                messages="prompt", temperature=0, top_p=1, max_completion_tokens=50
            )

        def fake_cli_run(**_kwargs):
            asyncio.run(fake_completion_call())
            return "Luna response", {"sources": []}

        with (
            patch.object(query_api, "get_drift_search_engine", fake_factory),
            patch.object(cli_query, "run_drift_search", fake_cli_run),
        ):
            answer, context = run_drift_search(root_dir="unused", query="question")

        self.assertEqual(answer, "Luna response")
        self.assertEqual(context, {"sources": []})
        self.assertEqual(
            completion.calls,
            [{"messages": "prompt", "max_completion_tokens": 50}],
        )
        self.assertIs(query_api.get_drift_search_engine, original_factory)

    def test_merge_local_contexts_keeps_sources_from_every_action(self):
        import pandas as pd

        first = {
            "sources": pd.DataFrame([
                {"id": "10", "text": "a", "in_context": False},
                {"id": "11", "text": "b", "in_context": True},
            ]),
            "entities": pd.DataFrame([{"id": "e1"}]),
        }
        second = {
            "sources": pd.DataFrame([
                {"id": "12", "text": "c", "in_context": True},
                {"id": "10", "text": "a", "in_context": True},
                {"id": "11", "text": "b", "in_context": True},
            ]),
            "entities": pd.DataFrame([{"id": "e1"}, {"id": "e2"}]),
        }

        merged = merge_local_contexts([first, second])

        self.assertEqual(
            merged["sources"].to_dict(orient="records"),
            [
                {"id": "10", "text": "a", "in_context": True},
                {"id": "11", "text": "b", "in_context": True},
                {"id": "12", "text": "c", "in_context": True},
            ],
        )
        self.assertEqual(list(merged["entities"]["id"]), ["e1", "e2"])

    def test_drift_entrypoint_returns_context_of_all_followups(self):
        import pandas as pd
        from graphrag.api import query as query_api
        from graphrag.cli import query as cli_query

        config = SimpleNamespace(
            drift_search=SimpleNamespace(completion_model_id="drift"),
            get_completion_model_config=lambda _model_id: SimpleNamespace(model="gpt-4o-mini", call_args={}),
        )
        callbacks = []
        engine = SimpleNamespace(model=FakeCompletion(), callbacks=callbacks)

        def fake_factory(*, config):
            return engine

        def fake_cli_run(**_kwargs):
            created = query_api.get_drift_search_engine(config=config)
            # Mimic GraphRAG: the API keeps only the latest context, while every
            # Local Search action reports its own records to all callbacks.
            latest = {}
            for source_id in ("1", "2"):
                latest = {"sources": pd.DataFrame([{"id": source_id, "text": source_id}])}
                for callback in created.callbacks:
                    callback.on_context(latest)
                    callback.on_reduce_response_start("ignored")
            return "answer", latest

        with (
            patch.object(query_api, "get_drift_search_engine", fake_factory),
            patch.object(cli_query, "run_drift_search", fake_cli_run),
        ):
            answer, context = run_drift_search(root_dir="unused", query="question")

        self.assertEqual(answer, "answer")
        self.assertEqual(list(context["sources"]["id"]), ["1", "2"])
        self.assertNotIn("drift_intermediate_answers", context)

    def test_drift_entrypoint_keeps_intermediate_answers_given_to_reduce(self):
        import pandas as pd
        from graphrag.api import query as query_api
        from graphrag.cli import query as cli_query

        config = SimpleNamespace(
            drift_search=SimpleNamespace(completion_model_id="drift"),
            get_completion_model_config=lambda _model_id: SimpleNamespace(model="gpt-4o-mini", call_args={}),
        )
        engine = SimpleNamespace(model=FakeCompletion(), callbacks=[])
        response_state = {
            "nodes": [
                {"query": "question", "answer": "primer", "score": None, "id": 0,
                 "metadata": {"context_data": {"sources": "large"}}},
                {"query": "follow-up", "answer": "data does not specify X", "score": 0.5, "id": 1, "metadata": {}},
                {"query": "unanswered", "answer": None, "score": None, "id": 2, "metadata": {}},
            ],
            "edges": [{"source": 0, "target": 1, "weight": 1.0}, {"source": 0, "target": 2, "weight": 1.0}],
        }

        def fake_cli_run(**_kwargs):
            created = query_api.get_drift_search_engine(config=config)
            context = {"sources": pd.DataFrame([{"id": "1", "text": "1"}])}
            for callback in created.callbacks:
                callback.on_context(context)
                callback.on_reduce_response_start(response_state)
            return "answer", context

        with (
            patch.object(query_api, "get_drift_search_engine", lambda *, config: engine),
            patch.object(cli_query, "run_drift_search", fake_cli_run),
        ):
            _answer, context = run_drift_search(root_dir="unused", query="question")

        self.assertEqual(context["drift_intermediate_answers"], [
            {"id": 0, "parent_ids": [], "query": "question", "answer": "primer", "score": None},
            {"id": 1, "parent_ids": [0], "query": "follow-up", "answer": "data does not specify X", "score": 0.5},
            {"id": 2, "parent_ids": [0], "query": "unanswered", "answer": None, "score": None},
        ])
        # The record keeps the answers as generated; the reduce step gets them cleaned.
        self.assertEqual([node["answer"] for node in response_state["nodes"]], ["primer", None, None])
        self.assertEqual(context["drift_reduce_filter"]["dropped_ids"], [1])

    def test_reduce_filter_can_be_turned_off(self):
        from automotive_graphrag.drift_compat import LocalContextCollector

        state = {"nodes": [{"id": 0, "answer": "應檢查間歇性故障並參照 GI-47。"},
                           {"id": 1, "answer": "提供的資料未說明 P2814 的下一步。"}], "edges": []}
        collector = LocalContextCollector()
        with patch.dict(os.environ, {"DRIFT_REDUCE_FILTER": "0"}):
            collector.on_reduce_response_start(state)
        self.assertEqual(state["nodes"][1]["answer"], "提供的資料未說明 P2814 的下一步。")
        self.assertEqual(collector.reduce_filter, {})
        self.assertEqual(len(collector.intermediate_answers), 2)

    def test_intermediate_answers_ignore_malformed_state(self):
        self.assertEqual(intermediate_answers("text"), [])
        self.assertEqual(intermediate_answers({"nodes": ["bad", {"id": 3}], "edges": ["bad"]}), [
            {"id": 3, "parent_ids": [], "query": None, "answer": None, "score": None},
        ])

    def test_drift_entrypoint_restores_process_working_directory(self):
        from graphrag.api import query as query_api
        from graphrag.cli import query as cli_query

        original_cwd = os.getcwd()
        original_factory = query_api.get_drift_search_engine

        def fake_cli_run(**_kwargs):
            os.chdir(temporary_path)
            return "answer", {}

        with tempfile.TemporaryDirectory() as temporary_path:
            with patch.object(cli_query, "run_drift_search", fake_cli_run):
                run_drift_search(root_dir=temporary_path, query="question")
            self.assertEqual(os.getcwd(), original_cwd)
        self.assertIs(query_api.get_drift_search_engine, original_factory)


if __name__ == "__main__":
    unittest.main()
