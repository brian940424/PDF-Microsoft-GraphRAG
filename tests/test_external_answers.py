import json
import re
import tempfile
import unittest
from pathlib import Path

from automotive_graphrag.automatic_evaluation import AutomaticEvaluationService
from automotive_graphrag.connections import ConnectionSettings
from automotive_graphrag.external_answers import (
    MISSING_ANSWER,
    build_external_question_set,
    parse_external_answers,
)
from automotive_graphrag.projects import ProjectError, ProjectStore
from automotive_graphrag.question_sets import QuestionSetService

PROJECT = "L33-SM3E"
DOCUMENTS = ["ACC.pdf", "BR.pdf"]


def judge(base_url: str, api_key: str, model: str, prompt: str) -> dict[str, object]:
    """Level 5 unless the system answer is NOT_FOUND or missing."""
    case = json.loads(prompt.split("Evaluation case: ", 1)[1])
    wrong = case["system_answer"] in {"NOT_FOUND", MISSING_ANSWER}
    return {"item": {"question_id": case["question_id"], "level": 0 if wrong else 5, "reason": "ok"}}


class ExternalAnswersTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name)
        self.store = ProjectStore(root / "projects")
        self.store.create(project_id=PROJECT, display_name="L33", vehicle_name="L33", manual_version="SM3E")
        source = root / "questions.json"
        source.write_text(json.dumps({"questions": [
            {"number": 1, "question": "加速踏板行程？", "expected_answer": "50.5 – 53.5 mm",
             "question_sources": [], "answer_sources": [{"document_name": "ACC.pdf", "pages": [5]}]},
            {"number": 2, "question": "煞車踏板高度？", "expected_answer": "150 mm",
             "question_sources": [], "answer_sources": [{"document_name": "BR.pdf", "pages": [3]}]},
        ]}, ensure_ascii=False), encoding="utf-8")
        self.question_sets = QuestionSetService(self.store)
        self.base = self.question_sets.import_file(PROJECT, source)
        connections = ConnectionSettings(self.store.root)
        connections.save("https://api.openai.com/v1", "test-key")
        self.evaluation = AutomaticEvaluationService(self.store, self.question_sets, connections, judge)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def build(self, answers: dict, allow_missing: bool = False):
        return build_external_question_set(
            self.question_sets, PROJECT, self.base, answers, "ChatGPT", DOCUMENTS, allow_missing,
        )

    def test_parse_accepts_fenced_json_and_string_numbers(self) -> None:
        text = '說明文字\n```json\n{"questions": [{"number": "1", "answer": "50 mm", "answer_sources": []}]}\n```'
        self.assertEqual(parse_external_answers(text), {1: {"answer": "50 mm", "answer_sources": []}})

    def test_parse_rejects_empty_answer_and_duplicates(self) -> None:
        text = json.dumps({"questions": [
            {"number": 1, "answer": " "}, {"number": 2, "answer": "a"}, {"number": 2, "answer": "b"},
        ]})
        with self.assertRaises(ProjectError) as raised:
            parse_external_answers(text)
        self.assertIn("questions[0].answer", str(raised.exception))
        self.assertIn("重複題號 2", str(raised.exception))

    def test_answers_are_judged_and_cited_pages_scored(self) -> None:
        answers = parse_external_answers(json.dumps({"questions": [
            {"number": 1, "answer": "50.5–53.5 mm",
             "answer_sources": [{"document_name": "acc", "pages": [6, "ACC-5"]}, {"document_name": "XX.pdf", "pages": [1]}]},
            {"number": 2, "answer": "NOT_FOUND", "answer_sources": []},
        ]}))
        created, warnings = self.build(answers)

        self.assertEqual(created.questions[0].answer, "50.5–53.5 mm [Data: Sources (1)]")
        self.assertTrue(any("ACC-5" in warning for warning in warnings))
        self.assertTrue(any("XX.pdf" in warning for warning in warnings))
        self.assertEqual(created.questions[0].reference_answer, "50.5 – 53.5 mm")
        self.assertEqual(self.question_sets.get(PROJECT, self.base.question_set_id).questions[0].answer, "")

        result = self.evaluation.evaluate(PROJECT, created.question_set_id, model="gpt-6-luna")
        first, second = result.items
        self.assertTrue(first.is_correct)
        self.assertEqual(first.source_score, 1.0)  # page 6 is within one page of gold page 5
        self.assertFalse(second.is_correct)
        self.assertEqual(second.source_score, 0.0)
        self.assertNotIn("Data: Sources", result.judge_prompt)
        self.assertTrue(re.search(r'"system_answer": "50.5–53.5 mm"', result.judge_prompt))

    def test_missing_questions_fail_unless_allowed(self) -> None:
        answers = {1: {"answer": "50 mm", "answer_sources": []}}
        with self.assertRaises(ProjectError):
            self.build(answers)
        created, warnings = self.build(answers, allow_missing=True)
        self.assertEqual(created.questions[1].answer, MISSING_ANSWER)
        self.assertEqual(created.questions[1].status, "COMPLETED")
        self.assertTrue(warnings)

    def test_unknown_question_number_is_rejected(self) -> None:
        with self.assertRaises(ProjectError):
            self.build({1: {"answer": "a", "answer_sources": []}, 2: {"answer": "b", "answer_sources": []},
                        3: {"answer": "c", "answer_sources": []}})


if __name__ == "__main__":
    unittest.main()
