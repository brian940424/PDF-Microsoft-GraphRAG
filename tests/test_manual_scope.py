import dataclasses
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from automotive_graphrag.duplicate_passages import PassageGroup
from automotive_graphrag.manual_scope import (
    add_named_manual_passages,
    duplicate_note,
    format_locations,
    manuals_to_search,
    top_units_per_manual,
)

MANUALS = {"CCS", "CHG", "CO", "DAS", "DEF", "DLK", "BR", "BRC"}
SRS = (
    "WARNING: When working near the Airbag Diagnosis Sensor Unit or other Airbag System sensors "
    "with the ignition ON or engine running, DO NOT use air or electric power tools or strike near "
    "the sensors with a hammer. Heavy vibration could activate the sensors and deploy the air bags."
)


@dataclasses.dataclass
class FakeResult:
    context_chunks: str
    context_records: dict


class ManualsToSearchTests(unittest.TestCase):
    def test_two_or_more_named_manuals_are_searched(self) -> None:
        question = "在《CCS》、《CHG》、《CO》這三份手冊中，有哪些列出了 SRS 規定？"

        self.assertEqual(manuals_to_search(question, MANUALS), ["CCS", "CHG", "CO"])

    def test_a_single_code_is_not_enough(self) -> None:
        # "REAR DEF" is the rear defogger, not the DEF manual (yanlin Q4 Q0028).
        self.assertEqual(manuals_to_search("CONSULT 的「REAR DEF」顯示 ON", MANUALS), [])

    def test_codes_match_whole_words_only(self) -> None:
        self.assertEqual(manuals_to_search("Across the BR and BRC manuals, not BRM", MANUALS), ["BR", "BRC"])


class TopUnitsPerManualTests(unittest.TestCase):
    def test_takes_the_closest_units_of_each_manual(self) -> None:
        vectors = {
            "a1": np.array([1.0, 0.0]), "a2": np.array([0.6, 0.8]), "a3": np.array([0.0, 1.0]),
            "b1": np.array([0.8, 0.6]), "c1": np.array([1.0, 0.0]),
        }
        manual_by_unit = {"a1": "CO", "a2": "CO", "a3": "CO", "b1": "DLK", "c1": "BR"}

        chosen = top_units_per_manual([2.0, 0.0], vectors, manual_by_unit, ["CO", "DLK"], per_manual=2)

        self.assertEqual(chosen, {"CO": ["a1", "a2"], "DLK": ["b1"]})


class AddNamedManualPassagesTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text_units = pd.DataFrame(
            [("u1", 1, "CCS warning", 100), ("u2", 2, "CHG warning", 100), ("u3", 3, "CHG other", 100),
             ("u4", 4, "CO warning", 100)],
            columns=["id", "human_readable_id", "text", "n_tokens"],
        )
        self.vectors = {
            "u1": np.array([1.0, 0.0]), "u2": np.array([1.0, 0.0]), "u3": np.array([0.0, 1.0]),
            "u4": np.array([1.0, 0.0]),
        }
        self.manual_by_unit = {"u1": "CCS", "u2": "CHG", "u3": "CHG", "u4": "CO"}

    def run_add(self, question: str, frame: pd.DataFrame, **kwargs):
        with mock.patch("automotive_graphrag.global_rewrite.unit_manuals", return_value=self.manual_by_unit), \
                mock.patch("automotive_graphrag.global_sources.text_unit_vectors", return_value=self.vectors):
            return add_named_manual_passages(
                FakeResult("", {"sources": frame}), question, [1.0, 0.0], Path("/index"), self.text_units, **kwargs,
            )

    def test_adds_passages_of_every_named_manual_once(self) -> None:
        frame = pd.DataFrame({"id": ["2"], "text": ["CHG warning"]})

        updated, report = self.run_add("Which of CCS, CHG and CO list it?", frame)

        self.assertEqual(list(updated.context_records["sources"]["id"]), ["2", "1", "3", "4"])
        self.assertEqual(report["manuals"], ["CCS", "CHG", "CO"])
        self.assertEqual(report["added_ids"], ["1", "3", "4"])
        self.assertTrue(any(item.get("already_present") for item in report["passages"]))
        self.assertIn("CO warning", updated.context_chunks)

    def test_stays_within_the_token_budget(self) -> None:
        frame = pd.DataFrame({"id": ["2"], "text": ["CHG warning"]})

        updated, report = self.run_add("Which of CCS, CHG and CO list it?", frame, max_context_tokens=250)

        self.assertEqual(report["added_ids"], ["1"])
        self.assertEqual(report["skipped_for_budget"], ["3", "4"])

    def test_unchanged_without_two_named_manuals(self) -> None:
        frame = pd.DataFrame({"id": ["2"], "text": ["CHG warning"]})
        result = FakeResult("", {"sources": frame})

        with mock.patch("automotive_graphrag.global_rewrite.unit_manuals", return_value=self.manual_by_unit):
            updated, report = add_named_manual_passages(result, "What does CHG say?", [1.0, 0.0], Path("/index"), self.text_units)

        self.assertIs(updated, result)
        self.assertEqual(report, {})


class DuplicateNoteTests(unittest.TestCase):
    def setUp(self) -> None:
        self.groups = [
            PassageGroup((("CCS.pdf", 2), ("CHG.pdf", 3), ("CO.pdf", 3), ("CO.pdf", 27), ("BR.pdf", 3)), SRS),
            PassageGroup((("CHG.pdf", 3), ("CHG.pdf", 40)), "Exploded view of the generator and its mounting bolts " * 3),
        ]

    def test_lists_other_pages_in_scope_only(self) -> None:
        note, listed = duplicate_note("CHG.pdf", [2, 3], f"PRECAUTIONS\n{SRS}", self.groups, {"CCS", "CHG", "CO"})

        self.assertIn("also appears verbatim in: CCS p.2; CO p.3, p.27]", note)
        self.assertTrue(note.startswith('[The passage starting "WARNING: When working near'))
        self.assertNotIn("BR", note)
        self.assertEqual(listed, [("CCS.pdf", 2), ("CO.pdf", 3), ("CO.pdf", 27)])

    def test_other_manuals_only_leaves_out_pages_of_the_same_manual(self) -> None:
        note, listed = duplicate_note("CO.pdf", [3], SRS, self.groups, {"CCS", "CO"}, other_manuals_only=True)

        self.assertEqual(listed, [("CCS.pdf", 2)])
        self.assertIn("in: CCS p.2]", note)

    def test_groups_whose_text_is_not_in_the_passage_are_ignored(self) -> None:
        note, listed = duplicate_note("CHG.pdf", [3], "Remove the generator. Refer to CHG-40.", self.groups, {"CHG"})

        self.assertEqual((note, listed), ("", []))

    def test_format_locations_groups_pages_by_manual(self) -> None:
        self.assertEqual(format_locations([("CO.pdf", 27), ("CCS.pdf", 2), ("CO.pdf", 3)]), "CCS p.2; CO p.3, p.27")


if __name__ == "__main__":
    unittest.main()
