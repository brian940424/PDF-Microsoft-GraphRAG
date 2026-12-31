import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from automotive_graphrag.follow_up_search import drift_last, follow_up_enabled, merge_follow_up, named_page_units
from automotive_graphrag.projects import ProjectError
from automotive_graphrag.querying import QueryService
from automotive_graphrag.strategy_routing import (
    AnswerCheck, SearchOutcome, StrategyDecision, StrategyRouter, search_with_fallback,
)

ANSWER = "回答 [Data: Sources (1)]"
PARTIAL = AnswerCheck(False, "缺一部分", partial=True, answered_parts=1, missing="安裝位置")


@dataclasses.dataclass
class _Result:
    context_chunks: str
    context_records: dict


class DriftLastTests(unittest.TestCase):
    def test_drift_first_becomes_basic_first_and_drift_last(self) -> None:
        moved = drift_last(StrategyDecision("drift", "多跳", ("drift", "local", "basic", "global")))
        self.assertEqual(moved.attempt_order, ("basic", "local", "global", "drift"))

    def test_other_first_choice_is_kept(self) -> None:
        moved = drift_last(StrategyDecision("local", "關聯", ("local", "drift", "basic", "global")))
        self.assertEqual(moved.attempt_order, ("local", "basic", "global", "drift"))

    def test_off_by_default(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop("BASIC_FOLLOW_UP", None)
            self.assertFalse(follow_up_enabled())
            os.environ["BASIC_FOLLOW_UP"] = "1"
            self.assertTrue(follow_up_enabled())


class FallbackTests(unittest.TestCase):
    def run_search(self, verdicts, follow_up):
        tried: list[str] = []

        def search(method: str) -> SearchOutcome:
            tried.append(method)
            return SearchOutcome(ANSWER)

        remaining = iter(verdicts)
        result = search_with_fallback(
            StrategyDecision("basic", "原因"), search, lambda _: next(remaining), follow_up=follow_up,
        )
        return result, tried

    def test_follow_up_answers_before_the_next_method(self) -> None:
        seen = []

        def follow_up(outcome, verdict):
            seen.append(verdict.missing)
            return SearchOutcome("完整 [Data: Sources (1, 2)]")

        result, tried = self.run_search([PARTIAL, AnswerCheck(True, "完整")], follow_up)
        self.assertEqual((tried, seen), (["basic"], ["安裝位置"]))
        self.assertTrue(result.found)
        self.assertEqual(result.outcome.answer, "完整 [Data: Sources (1, 2)]")
        self.assertEqual([item.get("follow_up", False) for item in result.attempts], [False, True])

    def test_follow_up_runs_once_then_the_next_method(self) -> None:
        calls = []

        def follow_up(outcome, verdict):
            calls.append(1)
            return SearchOutcome(ANSWER)

        result, tried = self.run_search([PARTIAL, PARTIAL, AnswerCheck(True, "找到")], follow_up)
        self.assertEqual((len(calls), tried, result.method), (1, ["basic", "local"], "local"))
        self.assertIn("Basic 補搜 只找到部分答案", result.reason)

    def test_skipped_follow_up_leaves_no_attempt(self) -> None:
        result, tried = self.run_search([PARTIAL, AnswerCheck(True, "找到")], lambda *_: None)
        self.assertEqual(tried, ["basic", "local"])
        self.assertEqual(len(result.attempts), 2)

    def test_accepted_answer_that_admits_a_gap_is_followed_up_once(self) -> None:
        gap = "更換感知器 [Data: Sources (1)]。提供的資料未說明須先拆哪些物件。"
        found = AnswerCheck(True, "找到")
        for verdict, expected in ((found, ANSWER), (PARTIAL, gap)):
            with self.subTest(found=verdict.found):
                missing, tried = [], []
                verdicts = iter([found, verdict])

                def search(method):
                    tried.append(method)
                    return SearchOutcome(gap)

                def follow_up(outcome, check):
                    missing.append(check.missing)
                    return SearchOutcome(ANSWER, queries=("q",))

                result = search_with_fallback(
                    StrategyDecision("basic", "原因"), search, lambda _: next(verdicts), follow_up=follow_up,
                )
                self.assertTrue(result.found)
                self.assertEqual((result.outcome.answer, tried), (expected, ["basic"]))
                self.assertIn("未說明須先拆哪些物件", missing[0])
                self.assertEqual(result.attempts[1]["queries"], ["q"])

    def test_gap_stated_clauses_after_its_subject_is_followed_up(self) -> None:
        gap = "資料只說要解除 J 形扣，未說明底部與兩側的解除方式。[Data: Sources (1)]"
        result = search_with_fallback(
            StrategyDecision("basic", "原因"), lambda _: SearchOutcome(gap), lambda _: AnswerCheck(True, "找到"),
            follow_up=lambda *_: SearchOutcome(ANSWER, queries=("q",)),
        )
        self.assertEqual((result.outcome.answer, len(result.attempts)), (ANSWER, 2))

    def test_gap_is_ignored_without_follow_up(self) -> None:
        answer = "更換感知器 [Data: Sources (1)]。提供的資料未說明須先拆哪些物件。"
        result = search_with_fallback(
            StrategyDecision("basic", "原因"), lambda _: SearchOutcome(answer), lambda _: AnswerCheck(True, "找到"),
        )
        self.assertEqual((result.found, len(result.attempts)), (True, 1))

    def test_found_answer_needs_no_follow_up(self) -> None:
        result, _ = self.run_search([AnswerCheck(True, "找到")], lambda *_: self.fail("不應補搜"))
        self.assertTrue(result.found)


class RouterTests(unittest.TestCase):
    def test_queries_are_cleaned_and_limited(self) -> None:
        prompts = []

        def chat(url, key, model, prompt):
            prompts.append(prompt)
            return {"queries": [" a  b ", "", 3, "c", "d"]}

        queries, calls = StrategyRouter(chat).follow_up_queries("題目", "答案", "缺的", "excerpt", "m", "u", "k")
        self.assertEqual(queries, ["a b", "c"])
        self.assertEqual(calls[0]["stage"], "query_rewrite")
        self.assertIn("缺的", prompts[0])

    def test_failure_returns_no_queries(self) -> None:
        def chat(*_):
            raise ProjectError("失敗")

        self.assertEqual(StrategyRouter(chat).follow_up_queries("q", "a", "m", "e", "m", "u", "k")[0], [])
        self.assertEqual(StrategyRouter(lambda *_: {"x": 1}).follow_up_queries("q", "a", "m", "e", "m", "u", "k")[0], [])


class MergeTests(unittest.TestCase):
    units = pd.DataFrame([{"id": f"u{n}", "human_readable_id": n, "text": f"text {n}"} for n in range(1, 6)])

    def merge(self, store):
        frame = pd.DataFrame([{"id": "2", "text": "text 2"}, {"id": "3", "text": "text 3"}])
        return merge_follow_up(
            _Result("", {"sources": frame}), ["1", "2"], ["second"],
            {"store": store, "embedder": lambda text: [1.0], "results": [1, 2]}, Path("."), self.units,
        )

    def test_first_passages_lead_and_duplicates_are_dropped(self) -> None:
        store = SimpleNamespace(similarity_search_by_vector=lambda query_embedding, k: [
            SimpleNamespace(document=SimpleNamespace(id="u3")), SimpleNamespace(document=SimpleNamespace(id="u5")),
        ])
        merged, report = self.merge(store)
        self.assertEqual(list(merged.context_records["sources"]["id"]), ["1", "2", "3", "5"])
        self.assertEqual(report["added_ids"], ["3", "5"])
        self.assertIn("5|text 5", merged.context_chunks)

    def test_failed_extra_query_keeps_the_other_passages(self) -> None:
        def fail(**_):
            raise RuntimeError("boom")

        merged, report = self.merge(SimpleNamespace(similarity_search_by_vector=fail))
        self.assertEqual(list(merged.context_records["sources"]["id"]), ["1", "2", "3"])
        self.assertEqual(report["error"], "boom")


class NamedPageTests(unittest.TestCase):
    def test_pages_named_by_the_answer_come_before_those_of_cited_passages(self) -> None:
        vectors = {"u1": [1.0, 0.0], "u2": [0.0, 1.0], "u3": [1.0, 0.0], "u4": [0.5, 0.5]}
        store = SimpleNamespace(search_by_id=lambda unit: SimpleNamespace(vector=vectors[unit]))
        locations = {"u1": (("EM.pdf", 168),), "u2": (("GI.pdf", 47),), "u3": (("GI.pdf", 47),), "u4": (("AV.pdf", 3),)}
        with patch("automotive_graphrag.follow_up_search._locations", return_value=locations), patch(
            "automotive_graphrag.follow_up_search.page_label_matches", side_effect=lambda pdf, page, label: label != "AV-3",
        ):
            units, pages = named_page_units(
                "參照 GI-47、AV-3、ZZ-9 [Data: Sources (7)]", {"7": "Refer to EM-168"}, {"store": store}, Path("p/graphrag"),
                [[1.0, 0.0]],
            )
        self.assertEqual(units, ["u3", "u2", "u1"])
        self.assertEqual([item["page"] for item in pages], [47, 168])


class CommandTests(unittest.TestCase):
    def test_follow_up_reaches_the_worker_payload(self) -> None:
        follow_up = {"queries": ["a"], "source_ids": ["1"]}
        with tempfile.TemporaryDirectory() as root:
            base = ["python", "-m", "graphrag", "query", "--root", root, "--method", "basic"]
            payloads = []

            def execute(payload, preloaded):
                payloads.append(payload)
                return {"answer": "ok", "context": {}, "llm_calls": []}

            with patch("automotive_graphrag.graph_query_worker.execute_graph_query", execute):
                QueryService._run([*base, "--follow-up", json.dumps(follow_up), "題目"])
                QueryService._run([*base, "題目"])
        self.assertEqual(payloads[0]["follow_up"], follow_up)
        self.assertNotIn("follow_up", payloads[1])


if __name__ == "__main__":
    unittest.main()
