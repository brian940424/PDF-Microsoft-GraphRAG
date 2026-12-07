import unittest

from automotive_graphrag.evidence import split_heading_path


class SplitHeadingPathTests(unittest.TestCase):
    def test_leading_path_line_is_separated_from_body(self) -> None:
        text = "AV > WIRING DIAGRAM > DISPLAY AUDIO WITHOUT BOSE > Connector Color WHITE\n\n| Connector No. | D119 |"
        self.assertEqual(
            split_heading_path(text, "AV", "AV"),
            ("AV > WIRING DIAGRAM > DISPLAY AUDIO WITHOUT BOSE > Connector Color WHITE", "| Connector No. | D119 |"),
        )

    def test_quoted_title_prefix_is_accepted(self) -> None:
        text = "> title：AV > WIRING DIAGRAM\n\nBody."
        self.assertEqual(split_heading_path(text, "AV", "AV"), ("AV > WIRING DIAGRAM", "Body."))

    def test_text_without_a_path_line_is_unchanged(self) -> None:
        for text in ("Connector No. E35\nConnector Color BLACK", "BRC > OTHER\n\nBody.", "設定\n開啟功能。"):
            self.assertEqual(split_heading_path(text, "AV", "AV"), ("", text))


if __name__ == "__main__":
    unittest.main()
