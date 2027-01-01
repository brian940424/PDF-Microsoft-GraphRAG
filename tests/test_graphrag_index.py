import asyncio
import subprocess
import sys
import unittest

import pandas as pd
from graphrag.index.operations.extract_graph import extract_graph
from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from graphrag.index.workflows import create_base_text_units
from graphrag_chunking.token_chunker import TokenChunker

from automotive_graphrag.graphrag_index import (
    GENERIC_TITLES, name_key, passage_object, patch_entity_merge, patch_generic_titles, patch_graph_extractor,
    patch_text_units, spelling_resolver,
)

FIRST = (
    '("entity"<|>GENERATOR<|>COMPONENT<|>Charges the battery)\n##\n'
    '("relationship"<|>GENERATOR<|>BATTERY<|>The generator charges the battery<|>9)\n<|COMPLETE|>'
)
GLEANED = '("entity"<|>BATTERY<|>COMPONENT<|>Charged by the generator)\n<|COMPLETE|>'


class GraphRagIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        original = GraphExtractor._process_result
        self.addCleanup(setattr, GraphExtractor, "_process_result", original)
        patch_graph_extractor()
        patch_graph_extractor()

    def test_records_on_both_sides_of_the_gleaning_boundary_survive(self) -> None:
        extractor = GraphExtractor(model=None, prompt="", max_gleanings=1)

        entities, relationships = extractor._process_result(FIRST + GLEANED, "unit-1", "<|>", "##")

        self.assertEqual(entities["title"].tolist(), ["GENERATOR", "BATTERY"])
        self.assertEqual(entities["description"].tolist(), ["Charges the battery", "Charged by the generator"])
        self.assertEqual(relationships["weight"].tolist(), [9.0])

    def test_contents_passage_without_records_stays_empty(self) -> None:
        extractor = GraphExtractor(model=None, prompt="", max_gleanings=1)

        entities, relationships = extractor._process_result("<|COMPLETE|><|COMPLETE|>", "unit-1", "<|>", "##")

        self.assertTrue(entities.empty and relationships.empty)

    def test_module_accepts_the_graphrag_command_line(self) -> None:
        result = subprocess.run(
            [sys.executable, "-m", "automotive_graphrag.graphrag_index", "index", "--help"],
            capture_output=True, text=True, timeout=120,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--root", result.stdout)

    def test_passage_object_is_the_named_part_or_topic(self) -> None:
        for path, expected in (
            ("EC [VQ35DE] > DTC/CIRCUIT DIAGNOSIS > P0443 EVAP VALVE > Diagnosis Procedure", "P0443 EVAP VALVE"),
            ("DLK > REMOVAL AND INSTALLATION > DOOR > DOOR ASSEMBLY : Removal and Installation", "DOOR ASSEMBLY"),
            ("STR [QR25DE] > REMOVAL AND INSTALLATION > STARTER MOTOR > QR25DE : Exploded View", "STARTER MOTOR"),
            ("TM > SYSTEM DESCRIPTION > SYSTEM > CVT CONTROL SYSTEM", "CVT CONTROL SYSTEM"),
            ("CHG [QR25DE] > SYSTEM DESCRIPTION", "CHG"),
        ):
            self.assertEqual(passage_object(path), expected)

    def test_bare_subsection_titles_are_named_after_their_passage(self) -> None:
        reply = (
            '("entity"<|>DIAGNOSIS PROCEDURE<|>PROCEDURE<|>Steps)\n##\n("entity"<|>FUSE<|>COMPONENT<|>Checked)\n##\n'
            '("relationship"<|>DIAGNOSIS PROCEDURE<|>FUSE<|>Checks the fuse<|>8)'
        )

        async def process(self, text, entity_types):
            return reply

        self.addCleanup(setattr, GraphExtractor, "__call__", GraphExtractor.__call__)
        self.addCleanup(setattr, GraphExtractor, "_process_document", GraphExtractor._process_document)
        GraphExtractor._process_document = process
        patch_generic_titles()
        patch_generic_titles()
        extractor = GraphExtractor(model=None, prompt="", max_gleanings=0)

        def titles(text: str) -> tuple[list[str], list[str]]:
            entities, relationships = asyncio.run(extractor(text, entity_types=[], source_id="u"))
            return entities["title"].tolist(), relationships["source"].tolist()

        self.assertEqual(
            titles("PCS > DTC/CIRCUIT DIAGNOSIS > U1000 CAN\n\n1. Check the fuse."),
            (["U1000 CAN DIAGNOSIS PROCEDURE", "FUSE"], ["U1000 CAN DIAGNOSIS PROCEDURE"]),
        )
        self.assertEqual(titles("No path."), (["DIAGNOSIS PROCEDURE", "FUSE"], ["DIAGNOSIS PROCEDURE"]))

        reply = "<|COMPLETE|>"
        self.assertEqual(titles("PCS > U1000 CAN\n\nNothing."), ([], []))

    def patch_merge(self) -> None:
        self.addCleanup(setattr, extract_graph, "_merge_entities", extract_graph._merge_entities)
        self.addCleanup(setattr, extract_graph, "_merge_relationships", extract_graph._merge_relationships)
        patch_entity_merge()
        patch_entity_merge()

    def test_name_key_joins_spellings_but_not_signs_or_numbers(self) -> None:
        for left, right in (
            ("JOINT CONNECTOR-M05", "JOINT CONNECTOR - M05"), ("FUSE [13]", "FUSE 13"), ("10 A FUSE", "10A FUSE"),
            ("U1000: CAN COMM CIRCUIT", "U1000 CAN COMM CIRCUIT"), ("SPARK PLUG NO.1", "SPARK PLUG NO. 1"),
            ("HO2S2(B1)", "HO2S2 (B1)"), ("SELF-DIAGNOSIS", "SELF DIAGNOSIS"), ("ILL(-)", "ILL-"),
        ):
            self.assertEqual(name_key(left), name_key(right), (left, right))
        for left, right in (
            ("ILL+", "ILL-"), ("ILL (-)", "ILL"), ("SPEAKER −", "SPEAKER"), ("8.2", "82"), ("1, 5", "15"), ("1. 5", "15"),
            ("PINS 2-5", "PINS 2.5"), ("FUSE (1) 3", "FUSE 13"), ("TEMP -40", "TEMP 40"), ("M502*", "M502"),
            ("△ SWITCH", "▽ SWITCH"), ("–", "(-)"),
        ):
            self.assertNotEqual(name_key(left), name_key(right), (left, right))

    def test_spelling_variants_become_one_entity_with_its_relationships(self) -> None:
        self.patch_merge()
        columns = ["title", "type", "description", "source_id"]
        frames = [
            pd.DataFrame([("CONNECTOR M05", "COMPONENT", "a", "u1"), ("BCM", "COMPONENT", "x", "u1")], columns=columns),
            pd.DataFrame([("CONNECTOR-M05", "COMPONENT", "b", "u2"), ("CONNECTOR-M05", "COMPONENT", "c", "u3")], columns=columns),
        ]
        edge_columns = ["source", "target", "description", "source_id", "weight"]
        edges = [
            pd.DataFrame([("BCM", "CONNECTOR M05", "r1", "u1", 5.0)], columns=edge_columns),
            pd.DataFrame([("BCM", "CONNECTOR-M05", "r2", "u2", 3.0), ("CONNECTOR M05", "CONNECTOR-M05", "same", "u2", 1.0)],
                         columns=edge_columns),
        ]

        entities = extract_graph._merge_entities(frames)
        relationships = extract_graph._merge_relationships(edges)

        self.assertEqual(entities["title"].tolist(), ["CONNECTOR-M05", "BCM"])
        self.assertEqual(entities["description"].tolist(), [["a", "b", "c"], ["x"]])
        self.assertEqual(relationships[["source", "target", "weight"]].values.tolist(), [["BCM", "CONNECTOR-M05", 8.0]])
        self.assertEqual(relationships["text_unit_ids"].tolist(), [["u1", "u2"]])

    def test_abbreviation_and_its_full_name_become_one_entity(self) -> None:
        titles = [
            *["BCM"] * 5, *["BCM (BODY CONTROL MODULE)"] * 9, "BCM BODY CONTROL MODULE",
            *["IPDM E/R"] * 2, "IPDM E/R (INTELLIGENT POWER DISTRIBUTION MODULE ENGINE ROOM)",
            "IPDM ER (INTELLIGENT POWER DISTRIBUTION MODULE (ENGINE ROOM))",
            "N/H (NORMAL HIGH)",
            # Another thing with the same letters: only the usual full name joins the abbreviation.
            "TCM", *["TCM (TRANSMISSION CONTROL MODULE)"] * 3, "TCM (TELEMATICS CONTROL MODULE)",
        ]
        resolve = spelling_resolver(pd.Series(titles))
        for title, name in (
            ("BCM (BODY CONTROL MODULE)", "BCM"), ("BCM BODY CONTROL MODULE", "BCM"), ("BCM", "BCM"),
            ("IPDM E/R (INTELLIGENT POWER DISTRIBUTION MODULE ENGINE ROOM)", "IPDM E/R"),
            ("IPDM ER (INTELLIGENT POWER DISTRIBUTION MODULE (ENGINE ROOM))", "IPDM E/R"),
            ("N/H (NORMAL HIGH)", "N/H (NORMAL HIGH)"),
            ("TCM (TRANSMISSION CONTROL MODULE)", "TCM"),
            ("TCM (TELEMATICS CONTROL MODULE)", "TCM (TELEMATICS CONTROL MODULE)"),
        ):
            self.assertEqual(resolve(title), name)

        different = [
            "ENGINE", "ENGINE (VQ35DE)", "ILL", "ILL (+)", "CAN", "CAN (L)", "BCM", "BCM (BODY CONTROL MODULE) (M18)",
            "FUSE BLOCK", "FUSE BLOCK (J/B)", "ECM", "ECM (WITH QR25DE)", "MIL", "MIL (TURNS OFF)",
        ]
        resolve = spelling_resolver(pd.Series(different))
        self.assertEqual([resolve(title) for title in different], different)

    def test_full_name_with_its_abbreviation_in_brackets_joins_them(self) -> None:
        resolve = spelling_resolver(pd.Series([
            "SRS", *["SUPPLEMENTAL RESTRAINT SYSTEM (SRS)"] * 3,
            "BCM", "BCM (BODY CONTROL MODULE)", "BODY CONTROL MODULE (BCM)",
            "IPDM E/R", "INTELLIGENT POWER DISTRIBUTION MODULE (ENGINE ROOM) (IPDM E/R)",
            "HIGH STRENGTH STEEL (HSS)",
            "PBR", "PBR (POTENTIO BALANCE RESISTOR)", *["POSITION BALANCED RESISTOR (PBR)"] * 3,
        ]))
        for title, name in (
            ("SUPPLEMENTAL RESTRAINT SYSTEM (SRS)", "SRS"),
            ("BCM (BODY CONTROL MODULE)", "BCM"), ("BODY CONTROL MODULE (BCM)", "BCM"),
            ("INTELLIGENT POWER DISTRIBUTION MODULE (ENGINE ROOM) (IPDM E/R)", "IPDM E/R"),
            ("HIGH STRENGTH STEEL (HSS)", "HIGH STRENGTH STEEL (HSS)"),
            ("PBR (POTENTIO BALANCE RESISTOR)", "PBR"),
            ("POSITION BALANCED RESISTOR (PBR)", "POSITION BALANCED RESISTOR (PBR)"),
        ):
            self.assertEqual(resolve(title), name)

        different = [
            # LD is also the signal name of a shield wire.
            "LD", "LEFT DISTANCE (LD)", "VQ35DE", "ENGINE (VQ35DE)", "J/B", "FUSE BLOCK (J/B)",
            "SRS", "SUPPLEMENTAL RESTRAINT SYSTEM (AIR BAG)", "QR25DE", "DTC INDEX (QR25DE)",
        ]
        resolve = spelling_resolver(pd.Series(different))
        self.assertEqual([resolve(title) for title in different], different)

    def test_full_name_alone_joins_its_abbreviation(self) -> None:
        resolve = spelling_resolver(pd.Series([
            "BCM", "BODY CONTROL MODULE (BCM)", *["BODY CONTROL MODULE"] * 4, "BODY CONTROL MODULE CIRCUIT",
            # No title is the bare abbreviation, so the most frequent spelling names the group.
            "THROTTLE POSITION SENSOR (TPS)", *["THROTTLE POSITION SENSOR"] * 2, "THROTTLE POSITION SENSOR CIRCUIT",
            # The full name that was not chosen for TCM stays apart.
            "TCM", *["TCM (TRANSMISSION CONTROL MODULE)"] * 2, "TCM (TELEMATICS CONTROL MODULE)",
            "TRANSMISSION CONTROL MODULE", "TELEMATICS CONTROL MODULE",
            # Two letters are too few, and a full name never seen with its abbreviation has no group.
            "N/H", "N/H (NORMAL HIGH)", "NORMAL HIGH", "ECM", "ENGINE CONTROL MODULE",
        ]))
        for title, name in (
            ("BODY CONTROL MODULE", "BCM"), ("BODY CONTROL MODULE CIRCUIT", "BODY CONTROL MODULE CIRCUIT"),
            ("THROTTLE POSITION SENSOR", "THROTTLE POSITION SENSOR"),
            ("THROTTLE POSITION SENSOR (TPS)", "THROTTLE POSITION SENSOR"),
            ("THROTTLE POSITION SENSOR CIRCUIT", "THROTTLE POSITION SENSOR CIRCUIT"),
            ("TRANSMISSION CONTROL MODULE", "TCM"), ("TELEMATICS CONTROL MODULE", "TELEMATICS CONTROL MODULE"),
            ("NORMAL HIGH", "NORMAL HIGH"), ("ENGINE CONTROL MODULE", "ENGINE CONTROL MODULE"),
        ):
            self.assertEqual(resolve(title), name)

    def test_abbreviation_merge_keeps_every_description_and_passage(self) -> None:
        self.patch_merge()
        columns = ["title", "type", "description", "source_id"]
        full = "BCM (BODY CONTROL MODULE)"
        entities = extract_graph._merge_entities([pd.DataFrame([
            ("BCM", "COMPONENT", "a", "u1"), (full, "SYSTEM", "b", "u2"), ("BCM", "COMPONENT", "c", "u3"),
            ("FUSE", "COMPONENT", "f", "u1"),
        ], columns=columns)])
        relationships = extract_graph._merge_relationships([pd.DataFrame([
            (full, "FUSE", "r1", "u2", 1.0), ("BCM", "FUSE", "r2", "u3", 2.0), ("BCM", full, "same", "u2", 1.0),
        ], columns=["source", "target", "description", "source_id", "weight"])])

        merged = entities.set_index("title")
        self.assertEqual(sorted(merged.index), ["BCM", "FUSE"])
        self.assertEqual(sorted(merged.loc["BCM", "description"]), ["a", "b", "c"])
        self.assertEqual(sorted(merged.loc["BCM", "text_unit_ids"]), ["u1", "u2", "u3"])
        self.assertEqual(relationships[["source", "target", "weight"]].values.tolist(), [["BCM", "FUSE", 3.0]])

    def test_chapter_names_are_generic_but_intermittent_incident_is_not(self) -> None:
        self.assertLessEqual({
            "BASIC INSPECTION", "SYMPTOM DIAGNOSIS", "DTC/CIRCUIT DIAGNOSIS", "DIAGNOSIS AND REPAIR WORKFLOW",
            "DIAGNOSIS AND REPAIR WORK FLOW", "PERIODIC MAINTENANCE", "PREPARATION",
        }, GENERIC_TITLES)
        self.assertNotIn("INTERMITTENT INCIDENT", GENERIC_TITLES)

    def test_entity_keeps_descriptions_and_passages_of_every_type(self) -> None:
        self.patch_merge()
        frames = [
            pd.DataFrame([("ABS", "COMPONENT", "a", "u1"), ("FUSE", "COMPONENT", "f", "u1")],
                         columns=["title", "type", "description", "source_id"]),
            pd.DataFrame(columns=["title", "type", "description", "source_id"]),
            pd.DataFrame([("ABS", "SYSTEM", "b", "u2"), ("ABS", "SYSTEM", "c", "u3")],
                         columns=["title", "type", "description", "source_id"]),
        ]

        merged = extract_graph._merge_entities(frames).set_index("title")

        self.assertEqual(merged.index.tolist(), ["ABS", "FUSE"])
        self.assertEqual(merged.loc["ABS", "type"], "SYSTEM")
        self.assertEqual(merged.loc["ABS", "description"], ["a", "b", "c"])
        self.assertEqual(merged.loc["ABS", "text_unit_ids"], ["u1", "u2", "u3"])
        self.assertEqual(merged.loc["ABS", "frequency"], 3)
        self.assertEqual(frames[0]["type"].tolist(), ["COMPONENT", "COMPONENT"])

    def test_every_piece_of_a_split_record_starts_with_its_path(self) -> None:
        self.addCleanup(setattr, create_base_text_units, "chunk_document", create_base_text_units.chunk_document)
        chunker = TokenChunker(
            size=60, overlap=10, encode=lambda text: [ord(char) for char in text],
            decode=lambda tokens: "".join(map(chr, tokens)),
        )
        path = "EM [VQ35DE] > OIL PAN"
        long_text = f"{path}\n\n" + "Tighten the bolts in order. " * 6
        plain = "No path here. " * 10
        before = {text: create_base_text_units.chunk_document({"id": "d", "text": text}, chunker) for text in (long_text, plain)}
        patch_text_units()
        patch_text_units()

        pieces = create_base_text_units.chunk_document({"id": "d", "text": long_text}, chunker)

        self.assertGreater(len(pieces), 2)
        self.assertEqual(len(pieces), len(before[long_text]))
        self.assertEqual(pieces[0], before[long_text][0])
        for piece, original in zip(pieces[1:], before[long_text][1:]):
            self.assertEqual(piece, f"{path}\n\n{original.lstrip()}")
        self.assertEqual(create_base_text_units.chunk_document({"id": "d", "text": plain}, chunker), before[plain])
        short = f"{path}\n\nShort."
        self.assertEqual(create_base_text_units.chunk_document({"id": "d", "text": short}, chunker), [short])


if __name__ == "__main__":
    unittest.main()
