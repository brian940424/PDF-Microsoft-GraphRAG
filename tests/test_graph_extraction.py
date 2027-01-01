import tempfile
import unittest
from pathlib import Path

from automotive_graphrag.graph_extraction import (
    COMMUNITY_REPORT_PROMPT,
    COMMUNITY_REPORT_PROMPT_PATH,
    SUMMARIZE_DESCRIPTIONS_PROMPT,
    SUMMARIZE_PROMPT_PATH,
    ENTITY_TYPES,
    EXTRACT_GRAPH_PROMPT,
    GRAPH_EXTRACTION_PROMPT_PATH,
    configure_graph_extraction,
)


class GraphExtractionTests(unittest.TestCase):
    def test_prompt_keeps_graphrag_placeholders_and_format(self) -> None:
        filled = EXTRACT_GRAPH_PROMPT.format(entity_types=",".join(ENTITY_TYPES), input_text="BRC > C1155")
        self.assertIn("Entity_types: COMPONENT,SYSTEM", filled)
        self.assertTrue(filled.rstrip().endswith("Output:"))
        for marker in ('("entity"<|>', '("relationship"<|>', "**##**", "<|COMPLETE|>"):
            self.assertIn(marker, EXTRACT_GRAPH_PROMPT)

    def test_prompt_asks_for_part_names_without_action_suffixes(self) -> None:
        self.assertIn("write STEERING SWITCH, not STEERING SWITCH REPLACEMENT", EXTRACT_GRAPH_PROMPT)
        self.assertIn("Every passage that contains manual content has at least one entity", EXTRACT_GRAPH_PROMPT)

    def test_prompt_explains_torque_callouts_without_units(self) -> None:
        self.assertIn('Write it as "11 N·m (1.1 kg-m, 8 ft-lb)"', EXTRACT_GRAPH_PROMPT)
        self.assertIn("Never give a number from inside the parentheses as N·m", EXTRACT_GRAPH_PROMPT)

    def test_prompts_keep_variants_and_drop_the_organization_template(self) -> None:
        summary = SUMMARIZE_DESCRIPTIONS_PROMPT.format(max_length=500, entity_name="ECM", description_list="[]")
        report = COMMUNITY_REPORT_PROMPT.format(max_report_length=2000, input_text="Entities")
        for prompt in (EXTRACT_GRAPH_PROMPT, summary, report):
            self.assertIn("VQ35DE", prompt)
        self.assertNotIn("IMPACT SEVERITY", report)
        for key in ("title", "summary", "rating", "rating_explanation", "findings", "explanation"):
            self.assertIn(f'"{key}"', report)
        self.assertIn('ends with "> CONTENTS"', EXTRACT_GRAPH_PROMPT)
        self.assertIn("such as [VDC/TCS/ABS], [BCM] or [LDW], are not a variant", EXTRACT_GRAPH_PROMPT)

    def test_configure_points_summaries_and_reports_at_manual_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = {"community_reports": {"max_length": 2000, "text_prompt": "prompts/community_report_text.txt"}}
            configure_graph_extraction(settings, root)
            for section, key, path, content in (
                ("summarize_descriptions", "prompt", SUMMARIZE_PROMPT_PATH, SUMMARIZE_DESCRIPTIONS_PROMPT),
                ("community_reports", "graph_prompt", COMMUNITY_REPORT_PROMPT_PATH, COMMUNITY_REPORT_PROMPT),
            ):
                self.assertEqual(Path(settings[section][key]), (root / path).resolve())
                self.assertEqual((root / path).read_text(encoding="utf-8"), content)
            self.assertEqual(settings["community_reports"]["max_length"], 2000)

    def test_configure_writes_prompt_and_overrides_default_entity_types(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            settings = {"extract_graph": {"completion_model_id": "m", "entity_types": ["organization", "person"]}}

            configure_graph_extraction(settings, root)
            configure_graph_extraction(settings, root)

            section = settings["extract_graph"]
            self.assertEqual(section["completion_model_id"], "m")
            self.assertEqual(section["entity_types"], list(ENTITY_TYPES))
            self.assertEqual(section["max_gleanings"], 1)
            self.assertEqual(Path(section["prompt"]), (root / GRAPH_EXTRACTION_PROMPT_PATH).resolve())
            self.assertEqual(Path(section["prompt"]).read_text(encoding="utf-8"), EXTRACT_GRAPH_PROMPT)


if __name__ == "__main__":
    unittest.main()
