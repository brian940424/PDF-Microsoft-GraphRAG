import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from automotive_graphrag import keyword_ranking
from automotive_graphrag.cross_references import (
    capture_basic_retrieval, reset_capture_basic_retrieval, select_referenced_units,
)
from automotive_graphrag.keyword_ranking import (
    KeywordIndex, fuse, fuse_results, keyword_index, keyword_ranking_enabled, tokenize,
)


def hit(unit: str) -> SimpleNamespace:
    return SimpleNamespace(document=SimpleNamespace(id=unit, vector=[1.0, 0.0]), score=0.5)


class Store:
    def __init__(self, order: list[str]) -> None:
        self.order = order

    def similarity_search_by_vector(self, query_embedding, k=10, **_):
        return [hit(unit) for unit in self.order[:k]]

    def search_by_id(self, unit):
        return SimpleNamespace(id=unit, vector=[0.0, 1.0])


class KeywordRankingTests(unittest.TestCase):
    def test_off_by_default(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(keyword_ranking_enabled())
        with patch.dict(os.environ, {"BASIC_KEYWORD_RANKING": "1"}):
            self.assertTrue(keyword_ranking_enabled())

    def test_tokens_ignore_case_and_plural_and_pair_cjk_characters(self) -> None:
        self.assertEqual(tokenize("Release the Clips (A) CO-36"), ["release", "the", "clip", "a", "co", "36"])
        self.assertEqual(tokenize("拆椅背"), ["拆椅", "椅背"])
        self.assertEqual(tokenize("s"), ["s"])

    def test_rare_shared_words_rank_first_and_unrelated_passages_are_left_out(self) -> None:
        index = KeywordIndex([("a", "seat clip clip"), ("b", "seatback board hook seat"), ("c", "engine oil"), ("d", "seat")])
        self.assertEqual(index.rank("seatback hooks of the seat")[0], "b")
        self.assertNotIn("c", index.rank("seatback hooks of the seat"))
        self.assertEqual(index.rank("nothing"), [])
        self.assertEqual(KeywordIndex([]).rank("seat"), [])

    def test_fusion_prefers_passages_found_by_both(self) -> None:
        self.assertEqual(fuse([["a", "b", "c"], ["c", "d"]], 2), ["c", "a"])

    def test_passage_count_stays_and_a_keyword_only_passage_is_loaded(self) -> None:
        store = Store([f"v{i}" for i in range(80)])
        index = KeywordIndex([("far", "seatback board"), *((f"v{i}", "engine") for i in range(80))])
        chosen = fuse_results(store, [1.0, 0.0], store.similarity_search_by_vector(None, k=3), "seatback board", index)
        self.assertEqual([item.document.id for item in chosen], ["v0", "far", "v1"])

    def test_index_is_rebuilt_when_the_text_units_change(self) -> None:
        with TemporaryDirectory() as directory, patch.dict(keyword_ranking._CACHE, clear=True):
            path = Path(directory) / "output" / "text_units.parquet"
            path.parent.mkdir()
            pd.DataFrame({"id": ["a"], "text": ["seat"]}).to_parquet(path)
            first = keyword_index(Path(directory))
            self.assertIs(keyword_index(Path(directory)), first)
            pd.DataFrame({"id": ["a", "b"], "text": ["seat", "board"]}).to_parquet(path)
            self.assertEqual(keyword_index(Path(directory)).rank("board"), ["b"])


class CaptureTests(unittest.TestCase):
    def test_chosen_passages_reach_basic_while_the_margin_keeps_the_similarity_results(self) -> None:
        from graphrag_vectors.vector_store import VectorStore

        capture: dict = {}
        capture_basic_retrieval(capture, lambda store, vector, results, text: [results[0], hit(text)])
        try:
            found = VectorStore.similarity_search_by_text(Store(["a", "b"]), "kw", lambda _: [1.0], k=2)
        finally:
            reset_capture_basic_retrieval()
        self.assertEqual([item.document.id for item in found], ["a", "kw"])
        self.assertEqual([item.document.id for item in capture["results"]], ["a", "b"])
        self.assertEqual(capture["context_ids"], ["a", "kw"])

    def test_page_already_in_the_context_is_not_added_again(self) -> None:
        def select(**kwargs):
            return select_referenced_units(
                [1.0, 0.0], {"top": [1.0, 0.0]}, ["Refer to BCS-79."],
                {"top": [("BCS.pdf", 1)], "kw": [("BCS.pdf", 79)]}, {"kw": [1.0, 0.0]}.get, lambda *_: True, **kwargs,
            )

        self.assertEqual(len(select()), 1)
        self.assertEqual(select(context_units=["top", "kw"]), [])


if __name__ == "__main__":
    unittest.main()
