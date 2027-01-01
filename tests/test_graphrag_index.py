import subprocess
import sys
import unittest

from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor

from automotive_graphrag.graphrag_index import patch_graph_extractor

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


if __name__ == "__main__":
    unittest.main()
