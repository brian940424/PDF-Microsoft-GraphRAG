import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from automotive_graphrag.entity_citations import (
    ADDED_BY,
    MAX_UNITS_PER_ENTITY,
    cited_entity_statements,
    context_entity_ids,
    select_units,
    with_entity_citations,
)
from automotive_graphrag.evaluation.source_scoring import source_score
from automotive_graphrag.evidence import Evidence, added_by_line

ABS_ROW = "VEH SPEED 1 [km/h] Indicates vehicle speed signal received from ABS on CAN communication line."
METER_ROW = "VEH SPEED 2 [km/h] Indicates vehicle speed signal received from combination meter on CAN communication line."
ANSWER = (
    "- **BCM:** Receives vehicle-speed information from the ABS actuator and electric unit over CAN "
    "[Data: Entities (2624)].\n"
    "- **AV control unit:** Receives the speed signal from the combination meter [Data: Sources (270)]."
)


def evidence(rank: int, document: str, page: int, context_id: str, **changes) -> Evidence:
    values = dict(
        evidence_id=f"E{rank}", rank=rank, context_id=context_id, text_unit_id=f"t{context_id}", chunk_id="c",
        section_id="s", section_name="s", document_id=document, page=page, block_id="b01", text="text",
    )
    values.update(changes)
    return Evidence(**values)


def gold(document: str, pages: tuple[int, ...]) -> SimpleNamespace:
    return SimpleNamespace(document_id=document, pages=pages)


CONTEXT = {"entities": [{"id": "2624", "entity": "ABS"}, {"id": "4802", "entity": "C1155"}]}


class ParsingTests(unittest.TestCase):
    def test_statement_is_the_text_since_the_previous_citation_or_line(self) -> None:
        answer = "First fact [Data: Sources (1)]. Second fact uses ABS [Data: Entities (2624, 276, +more); Sources (3)]"
        self.assertEqual(cited_entity_statements(answer), [(". Second fact uses ABS ", ["2624", "276"])])

    def test_bullets_start_a_new_statement(self) -> None:
        statements = cited_entity_statements(ANSWER)
        self.assertEqual(len(statements), 1)
        self.assertTrue(statements[0][0].startswith("- **BCM:**"))
        self.assertEqual(statements[0][1], ["2624"])

    def test_context_entity_ids_include_nested_drift_contexts(self) -> None:
        context = {"entities": [{"id": "1"}, {"id": "2", "in_context": False}], "steps": [{"entities": [{"id": "3"}]}]}
        self.assertEqual(context_entity_ids(context), {"1", "3"})


class SelectUnitsTests(unittest.TestCase):
    def test_top_two_by_word_overlap(self) -> None:
        units = [("a", "door lock switch"), ("b", "vehicle speed abs can"), ("c", "vehicle speed"), ("d", "abs can bcm speed")]
        self.assertEqual(select_units("BCM receives vehicle speed from ABS over CAN", units), ["b", "d"])

    def test_ties_with_the_last_kept_unit_are_kept_up_to_the_cap(self) -> None:
        units = [(f"u{index}", ABS_ROW) for index in range(MAX_UNITS_PER_ENTITY + 2)]
        self.assertEqual(len(select_units("speed from ABS over CAN", units)), MAX_UNITS_PER_ENTITY)

    def test_one_or_two_units_are_all_kept(self) -> None:
        self.assertEqual(select_units("anything", [("only", "unrelated")]), ["only"])


class WithEntityCitationsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.output = root / "P1" / "graphrag" / "output"
        self.output.mkdir(parents=True)
        units = [
            ("t270", "270", "AV.pdf", 220, "Wiring diagram TO CAN SYSTEM"),
            ("t524", "524", "BCS.pdf", 16, ABS_ROW),
            ("t538", "538", "BCS.pdf", 22, ABS_ROW + " " + METER_ROW),
            ("t550", "550", "BCS.pdf", 27, ABS_ROW),
            ("t900", "900", "BRC.pdf", 42, "C1155 VDC and TCS are suspended"),
        ]
        pd.DataFrame({"id": [u[0] for u in units], "human_readable_id": [u[1] for u in units]}).to_parquet(
            self.output / "text_units.parquet"
        )
        (self.output / "source_metadata.jsonl").write_text("".join(json.dumps({
            "text_unit_id": u[0], "chunk_id": f"c{u[1]}", "project_id": "P1", "section_id": "s", "section_name": "S",
            "document_id": u[2], "page": u[3], "block_id": "b01", "text": u[4], "section_path": u[2].removesuffix(".pdf"),
        }) + "\n" for u in units), encoding="utf-8")
        pd.DataFrame({
            "human_readable_id": [2624, 4802],
            "text_unit_ids": [["t524", "t538", "t550"], ["t900"]],
        }).to_parquet(self.output / "entities.parquet")
        self.projects = SimpleNamespace(path_for=lambda project_id: root / project_id)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_cited_entity_adds_its_tied_passages_and_scores_the_gold_page(self) -> None:
        original = (evidence(1, "AV.pdf", 220, "270", text_unit_id="t270"),)
        result, added = with_entity_citations(self.projects, "P1", ANSWER, original, CONTEXT)

        self.assertEqual([(item.document_id, item.page) for item in result[1:]], [("BCS.pdf", 16), ("BCS.pdf", 22), ("BCS.pdf", 27)])
        self.assertTrue(all(item.added_by == ADDED_BY for item in result[1:]))
        self.assertEqual(result[2].context_id, "538")
        self.assertEqual([record["entity"] for record in added], ["2624"] * 3)
        self.assertEqual(source_score(ANSWER, original, [gold("BCS.pdf", (22,))]), 0.0)
        self.assertEqual(source_score(ANSWER, result, [gold("BCS.pdf", (22,))]), 1.0)

    def test_retrieved_but_uncited_passage_is_marked_not_added(self) -> None:
        answer = "The VDC and TCS are suspended [Data: Entities (4802)]."
        original = (evidence(1, "BRC.pdf", 42, "900", text_unit_id="t900"),)
        result, added = with_entity_citations(self.projects, "P1", answer, original, CONTEXT)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].added_by, ADDED_BY)
        self.assertEqual(added, [{"entity": "4802", "document_id": "BRC.pdf", "page": 42, "retrieved": True}])

    def test_already_cited_passage_is_left_alone(self) -> None:
        answer = "The VDC and TCS are suspended [Data: Entities (4802); Sources (900)]."
        original = (evidence(1, "BRC.pdf", 42, "900", text_unit_id="t900"),)
        result, added = with_entity_citations(self.projects, "P1", answer, original, CONTEXT)

        self.assertEqual(result, original)
        self.assertEqual(added, [])

    def test_entity_not_in_the_context_or_index_adds_nothing(self) -> None:
        original = (evidence(1, "AV.pdf", 220, "270", text_unit_id="t270"),)
        for answer, context in (
            (ANSWER, {"entities": [{"id": "4802"}]}),
            ("A made-up fact [Data: Entities (9999)].", {"entities": [{"id": "9999"}]}),
            ("No entity citation [Data: Sources (270)].", CONTEXT),
        ):
            self.assertEqual(with_entity_citations(self.projects, "P1", answer, original, context), (original, []))

    def test_missing_entities_table_adds_nothing(self) -> None:
        (self.output / "entities.parquet").unlink()
        original = (evidence(1, "AV.pdf", 220, "270", text_unit_id="t270"),)
        self.assertEqual(with_entity_citations(self.projects, "P1", ANSWER, original, CONTEXT), (original, []))

    def test_preloaded_entities_frame_is_used(self) -> None:
        entities = pd.DataFrame({"human_readable_id": [2624], "text_unit_ids": [["t538"]]})
        original = (evidence(1, "AV.pdf", 220, "270", text_unit_id="t270"),)
        result, _ = with_entity_citations(self.projects, "P1", ANSWER, original, CONTEXT, entities=entities)
        self.assertEqual([(item.document_id, item.page) for item in result[1:]], [("BCS.pdf", 22)])


class AddedByLineTests(unittest.TestCase):
    def test_labels_code_added_evidence_only(self) -> None:
        self.assertEqual(added_by_line(""), "")
        self.assertIn("實體", added_by_line(ADDED_BY))
        self.assertIn("重複", added_by_line("duplicate_passage"))
        self.assertIn("other", added_by_line("other"))


if __name__ == "__main__":
    unittest.main()
