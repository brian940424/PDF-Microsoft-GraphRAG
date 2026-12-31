import json
import tempfile
import unittest
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from automotive_graphrag.automatic_evaluation import AutomaticEvaluationService
from automotive_graphrag.automatic_qa import AutomaticQATestService
from automotive_graphrag.connections import ConnectionSettings
from automotive_graphrag.evaluation_history import answer_model_summary, history_directory
from automotive_graphrag.projects import ProjectError, ProjectStore
from automotive_graphrag.question_sets import BatchQuestion, QuestionSetService
from automotive_graphrag.querying import QueryResult


class ModelQuery:
    """Answers with the model's name, and records the model as GraphRAG queries do."""

    def ask(self, project_id, question, method="local", chat_model=None,
            response_type="Single Paragraph", source=None, reasoning_effort="medium"):
        now = datetime.now(timezone.utc).isoformat()
        return QueryResult(
            query_id=f"query-{chat_model}-{question}", project_id=project_id, question=question, method=method,
            status="COMPLETED", answer=f"{chat_model} 的回答", error=None, started_at=now, completed_at=now,
            duration_seconds=0.1,
            execution_metadata={"model": chat_model, "reasoning_effort": reasoning_effort},
        )


@dataclass
class RetrievalResult:
    evidence_hit_rate: float
    items: tuple


class FakeRetrieval:
    def evaluate(self, *args, **kwargs):
        return RetrievalResult(0.5, ({"question_id": "Q0001", "evidence_hit": True, "retrieved_evidence": ["長文"]},))


def judge_client(_url, _key, _model, prompt):
    question_id = json.loads(prompt.split("Evaluation case:", 1)[1])["question_id"]
    return {"item": {"question_id": question_id, "level": 5, "reason": "ok"}}


class EvaluationHistoryTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.store = ProjectStore(Path(temporary.name) / "projects")
        self.store.create(project_id="P", display_name="P", vehicle_name="V", manual_version="1")
        self.store.update_status("P", "INDEXED")
        self.question_sets = QuestionSetService(self.store)
        self.id = self.question_sets.create_with_questions(
            "P", "題組", [BatchQuestion("Q0001", "問題一", "答案一"), BatchQuestion("Q0002", "問題二", "答案二")],
        ).question_set_id
        connections = ConnectionSettings(self.store.root)
        connections.save("https://api.openai.com/v1", "test-key")
        self.judging = AutomaticEvaluationService(self.store, self.question_sets, connections, judge_client)
        self.service = AutomaticQATestService(
            self.store, None, None, ModelQuery(), self.question_sets, self.judging, FakeRetrieval(),
        )
        self.runs = self.store.path_for("P") / "runs"

    def answer(self, model: str, effort: str = "medium"):
        return self.service.answer_existing("P", self.id, model, "local", 1, reasoning_effort=effort)

    def judge(self):
        return self.service.evaluate_existing("P", self.id, "ignored", "gpt-6-luna", "local")

    def history(self, kind: str = "") -> list[dict]:
        directory = history_directory(self.store.path_for("P"), self.id)
        records = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(directory.glob("*.json"))]
        return [item for item in records if not kind or item["kind"] == kind]

    def test_rerun_with_another_model_keeps_the_earlier_run(self) -> None:
        self.answer("model-a")
        self.judge()
        self.answer("model-b", "high")
        self.judge()

        first, second = self.history("evaluation")
        self.assertEqual(first["answer_model"], "model-a（medium）")
        self.assertEqual(first["answers"][0]["answer"], "model-a 的回答")
        self.assertEqual(first["answers"][0]["query_id"], "query-model-a-問題一")
        self.assertEqual(first["evaluation"]["average_score"], 1.0)
        self.assertEqual(first["retrieval"]["evidence_hit_rate"], 0.5)
        self.assertNotIn("retrieved_evidence", first["retrieval"]["items"][0])
        self.assertEqual(second["answer_model"], "model-b（high）")
        self.assertEqual(self.judging.last_result("P", self.id).answer_model, "model-b（high）")

    def test_answers_are_kept_without_being_judged(self) -> None:
        self.answer("model-a")
        self.answer("model-b")
        self.assertEqual([item["answers"][1]["answer"] for item in self.history("answers")],
                         ["model-a 的回答", "model-b 的回答"])

    def test_result_saved_by_an_older_version_is_archived_once_before_a_rerun(self) -> None:
        self.answer("model-a")
        self.judge()
        path = self.runs / f"automatic-evaluation-{self.id}.json"
        value = json.loads(path.read_text(encoding="utf-8"))
        for key in ("answer_model", "judge_reasoning_effort", "history_file"):
            del value[key]
        value["average_score"] = 0.42
        path.write_text(json.dumps(value), encoding="utf-8")
        (self.runs / f"retrieval-evaluation-{self.id}.json").write_text(
            json.dumps({"evidence_hit_rate": 0.7, "items": []}), encoding="utf-8")
        self.assertEqual(self.judging.last_result("P", self.id).answer_model, "")

        self.answer("model-b")

        archived = [item for item in self.history("evaluation") if item["evaluation"]["average_score"] == 0.42]
        self.assertEqual(len(archived), 1)
        self.assertEqual(archived[0]["answers"][0]["answer"], "model-a 的回答")
        self.assertEqual(archived[0]["retrieval"]["evidence_hit_rate"], 0.7)
        self.assertFalse(path.exists())

    def test_rerun_stops_when_the_previous_result_cannot_be_archived(self) -> None:
        self.answer("model-a")
        self.judge()
        for item in history_directory(self.store.path_for("P"), self.id).glob("*-evaluation-*"):
            item.unlink()
        with patch("automotive_graphrag.automatic_evaluation.save_run", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(ProjectError, "無法保存前次評測結果"):
                self.answer("model-b")
        self.assertEqual(self.question_sets.get("P", self.id).questions[0].answer, "model-a 的回答")
        self.assertIsNotNone(self.judging.last_result("P", self.id))

    def test_manual_score_updates_the_same_run_and_keeps_its_retrieval_metrics(self) -> None:
        self.answer("model-a")
        self.judge()
        self.judging.update_manual_results("P", self.id, {"Q0001": 0})
        (record,) = self.history("evaluation")
        self.assertEqual(record["evaluation"]["average_score"], 0.5)
        self.assertEqual(record["retrieval"]["evidence_hit_rate"], 0.5)

    def test_answer_model_summary_lists_each_model_once(self) -> None:
        item = BatchQuestion("Q0001", "問", "答", answer_model="m", answer_reasoning_effort="low")
        self.assertEqual(answer_model_summary([item, item, replace(item, answer_model="n")]), "m（low）、n（low）")
        self.assertEqual(answer_model_summary([item.reset()]), "")


if __name__ == "__main__":
    unittest.main()
