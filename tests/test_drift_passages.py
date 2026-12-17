import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from graphrag.data_model.text_unit import TextUnit
from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext

from automotive_graphrag.adjacent_passages import Passage, heading_path
from automotive_graphrag.drift_passages import install_drift_passages, reset_drift_passages
from automotive_graphrag.duplicate_passages import PassageGroup

DRAIN = "CO > ENGINE COOLANT > System Inspection > DRAINING ENGINE COOLANT"
REFILL = "CO > ENGINE COOLANT > System Inspection > REFILLING ENGINE COOLANT"
SRS = (
    "WARNING: When working near the Airbag Diagnosis Sensor Unit or other Airbag System sensors "
    "with the ignition ON or engine running, DO NOT use air or electric power tools."
)


def passage(key, path, pages, document="CO.pdf", body=""):
    text = f"{path}\n\n{body or 'body ' + key}"
    return Passage(key, document, pages, heading_path(text), 10, text)


class Tokenizer:
    def num_tokens(self, text: str) -> int:
        return len(text.split())


class FakeBuilder:
    def __init__(self, units):
        self.text_units = {unit.id: unit for unit in units}
        self.tokenizer = Tokenizer()


class DriftPassagesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.passages = {p.key: p for p in [
            passage("10", DRAIN, (11, 12)), passage("11", DRAIN, (13,)), passage("12", REFILL, (14,)),
            passage("20", "CCS > PRECAUTION > SRS", (2,), "CCS.pdf", SRS), passage("30", "CHG > PRECAUTION > SRS", (3,), "CHG.pdf", SRS),
        ]}
        self.units = [TextUnit(id=f"u{key}", short_id=key, text=p.text) for key, p in self.passages.items()]
        self.chosen = pd.DataFrame({"id": ["10", "30"], "text": ["a", "b"]})
        self.original = LocalSearchMixedContext._build_text_unit_context
        LocalSearchMixedContext._build_text_unit_context = lambda *args, **kwargs: ("table", {"sources": self.chosen})
        self.addCleanup(self.restore)

    def restore(self) -> None:
        reset_drift_passages()
        LocalSearchMixedContext._build_text_unit_context = self.original

    def install(self, question: str, report: dict) -> None:
        manual_by_unit = {"u10": "CO", "u11": "CO", "u12": "CO", "u20": "CCS", "u30": "CHG"}
        vectors = {"u20": np.array([1.0, 0.0]), "u30": np.array([1.0, 0.0]), "u10": np.array([0.0, 1.0]),
                   "u11": np.array([0.0, 1.0]), "u12": np.array([0.0, 1.0])}
        groups = [PassageGroup((("CCS.pdf", 2), ("CHG.pdf", 3)), SRS)]
        patches = [
            mock.patch("automotive_graphrag.drift_passages._passages", return_value=self.passages),
            mock.patch("automotive_graphrag.global_rewrite.unit_manuals", return_value=manual_by_unit),
            mock.patch("automotive_graphrag.duplicate_passages.project_passage_groups", return_value=groups),
            mock.patch("automotive_graphrag.global_sources.text_unit_vectors", return_value=vectors),
            mock.patch("automotive_graphrag.global_sources.config_embedder", return_value=lambda texts: [[1.0, 0.0]]),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        install_drift_passages(question, Path("/index"), report, text_units=pd.DataFrame())

    def build(self, budget: int = 10_000):
        builder = FakeBuilder(self.units)
        builder._f84_query = "Which manuals list the SRS warning?"
        return LocalSearchMixedContext._build_text_unit_context(builder, [object()], budget)

    def test_named_manuals_first_then_each_passage_with_its_followers(self) -> None:
        report: dict = {}
        self.install("在《CCS》與《CHG》中哪些有列？", report)

        text, data = self.build()

        self.assertEqual(list(data["sources"]["id"]), ["20", "10", "11", "12", "30"])
        self.assertIn("also appears verbatim in: CHG p.3]", text)
        self.assertEqual(report["named_ids"], ["20"])
        self.assertEqual(report["following_ids"], ["11", "12"])

    def test_without_named_manuals_only_followers_and_notes_of_other_manuals(self) -> None:
        report: dict = {}
        self.install("排放冷卻液的步驟？", report)

        text, data = self.build()

        self.assertEqual(list(data["sources"]["id"]), ["10", "11", "12", "30"])
        self.assertNotIn("also appears verbatim", text)  # CCS is not in the context
        self.assertEqual(report["named_manuals"], [])

    def test_budget_drops_the_last_passages(self) -> None:
        report: dict = {}
        self.install("排放冷卻液的步驟？", report)

        _, data = self.build(budget=30)

        self.assertEqual(list(data["sources"]["id"])[:2], ["10", "11"])
        self.assertNotIn("30", list(data["sources"]["id"]))
        self.assertGreaterEqual(report["displaced_passages"], 1)

    def test_reset_restores_the_original(self) -> None:
        self.install("x", {})
        reset_drift_passages()

        self.assertEqual(self.build()[0], "table")


if __name__ == "__main__":
    unittest.main()
