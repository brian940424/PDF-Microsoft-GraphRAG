import unittest

from automotive_graphrag.app import apply_margins_to_all_rows
from automotive_graphrag.projects import ProjectError


class BatchMarginTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            ["a.pdf", 10, 0.0, 0.0, 3.0, 0.0, 0, 9],
            ["b.pdf", 20, 5.0, 5.0, 0.0, 4.0, 2, 15],
        ]

    def test_filled_values_apply_to_every_row(self) -> None:
        updated = apply_margins_to_all_rows(self.rows, [8, 6, 2, 2])
        for row in updated:
            self.assertEqual(row[2:6], [8.0, 6.0, 2.0, 2.0])

    def test_blank_values_keep_each_row_and_page_range(self) -> None:
        updated = apply_margins_to_all_rows(self.rows, [7, None, "", None])
        self.assertEqual(updated[0], ["a.pdf", 10, 7.0, 0.0, 3.0, 0.0, 0, 9])
        self.assertEqual(updated[1], ["b.pdf", 20, 7.0, 5.0, 0.0, 4.0, 2, 15])

    def test_invalid_combination_names_the_pdf(self) -> None:
        with self.assertRaisesRegex(ProjectError, "b.pdf"):
            apply_margins_to_all_rows(self.rows, [96, None, None, None])

    def test_text_input_from_textboxes(self) -> None:
        updated = apply_margins_to_all_rows(self.rows, [" 4.5 ", "", "  ", ""])
        self.assertEqual(updated[1], ["b.pdf", 20, 4.5, 5.0, 0.0, 4.0, 2, 15])

    def test_non_numeric_text_is_rejected(self) -> None:
        with self.assertRaisesRegex(ProjectError, "數字"):
            apply_margins_to_all_rows(self.rows, ["abc", "", "", ""])

    def test_empty_table(self) -> None:
        self.assertEqual(apply_margins_to_all_rows(None, [1, 1, 1, 1]), [])


if __name__ == "__main__":
    unittest.main()
