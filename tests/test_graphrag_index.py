import subprocess
import sys
import unittest

import pandas as pd
from graphrag.index.operations.extract_graph import extract_graph
from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
from graphrag.index.workflows import create_base_text_units
from graphrag_chunking.token_chunker import TokenChunker

from automotive_graphrag.graphrag_index import patch_entity_merge, patch_graph_extractor, patch_text_units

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

    def test_entity_keeps_descriptions_and_passages_of_every_type(self) -> None:
        self.addCleanup(setattr, extract_graph, "_merge_entities", extract_graph._merge_entities)
        patch_entity_merge()
        patch_entity_merge()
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
