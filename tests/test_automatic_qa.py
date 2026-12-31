import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

from automotive_graphrag.automatic_evaluation import AutomaticEvaluationService
from automotive_graphrag.automatic_qa import AutomaticQATestService
from automotive_graphrag.connections import ConnectionSettings
from automotive_graphrag.question_generation import GeneratedQuestion
from automotive_graphrag.projects import ProjectError, ProjectStore
from automotive_graphrag.querying import QueryResult
from automotive_graphrag.question_sets import BatchQuestion, GoldEvidence, QuestionSetService
from automotive_graphrag.source_sampling import SourceSample


class ConcurrentQuery:
    def __init__(self):
        self.active = 0
        self.maximum_active = 0
        self.models = []
        self.response_types = []
        self.reasoning_efforts = []
        self.lock = threading.Lock()

    def ask(
        self, project_id, question, method="local", chat_model=None,
        response_type="Single Paragraph", source=None, reasoning_effort="medium",
    ):
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            self.models.append(chat_model)
            self.response_types.append(response_type)
            self.reasoning_efforts.append(reasoning_effort)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        now = datetime.now(timezone.utc).isoformat()
        return QueryResult(
            query_id=question, project_id=project_id, question=question, method=method,
            status="COMPLETED", answer="回答", error=None, started_at=now,
            completed_at=now, duration_seconds=0.02,
        )


class NoJudge:
    def evaluate(self, *args, **kwargs):
        raise ProjectError("test judge unavailable")

    def clear_result(self, *args, **kwargs):
        return None

    def preserve_result(self, *args, **kwargs):
        return None


class NoRetrieval:
    def evaluate(self, *args, **kwargs):
        raise ProjectError("test gold unavailable")


class FakeSampling:
    def __init__(self, documents):
        self.samples = [
            SourceSample(
                sample_id=name + "-chunk", chunk_id=name + "-chunk", project_id="TEST",
                section_id=name, section_name=name, document_id=name, page=1, block_id="b1",
                content_type="general", character_count=100, text="原文內容" * 30,
            )
            for name in documents
        ]

    def scan(self, project_id, minimum_characters=1):
        return self.samples


class ConcurrentGeneration:
    def __init__(self):
        self.active = 0
        self.maximum_active = 0
        self.active_by_document = {}
        self.maximum_by_document = {}
        self.lock = threading.Lock()

    def generate_for_document(self, project_id, document_id, samples, count, model, **kwargs):
        with self.lock:
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            self.active_by_document[document_id] = self.active_by_document.get(document_id, 0) + 1
            self.maximum_by_document[document_id] = max(
                self.maximum_by_document.get(document_id, 0), self.active_by_document[document_id]
            )
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
            self.active_by_document[document_id] -= 1
        sample = next(item for item in samples if item.document_id == document_id)
        return tuple(
            GeneratedQuestion(
                question_id=f"generated-{document_id}-{index}",
                question=f"{document_id} 的測試問題 {index}？",
                reference_answer="依照手冊內容處理。",
                gold_evidence=(GoldEvidence(document_id, (1,), (sample.chunk_id,)),),
                source_sample_ids=(sample.sample_id,), difficulty="simple",
                generation_status="pending_review",
            )
            for index in range(count)
        )


class AutomaticQATests(unittest.TestCase):
    def test_evaluate_existing_supports_classic_only_without_judge_requests(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary) / "projects")
            store.create(project_id="TEST", display_name="Test", vehicle_name="Vehicle", manual_version="Version")
            store.update_status("TEST", "INDEXED")
            sets = QuestionSetService(store)
            question_set = sets.create_with_questions(
                "TEST", "automatic", [BatchQuestion("Q0001", "問題", "回答")]
            )
            query = ConcurrentQuery()
            connections = ConnectionSettings(store.root)
            judging = AutomaticEvaluationService(
                store, sets, connections,
                client=lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Judge should not run")),
            )
            service = AutomaticQATestService(
                store, object(), object(), query, sets, judging, NoRetrieval()
            )
            service.answer_existing(
                "TEST", question_set.question_set_id, "gpt-4o-mini", "local", 1
            )

            report = service.evaluate_existing(
                "TEST", question_set.question_set_id, "gpt-4o-mini", "gpt-4o-mini", "local",
                enable_llm_judge=False, enable_classic_metrics=True,
            )

            self.assertIsNotNone(report.judge)
            self.assertEqual(report.judge.items, ())
            self.assertEqual(report.judge.average_answer_em, 1.0)
            self.assertEqual(report.judge.average_answer_f1, 1.0)
            self.assertEqual(len(query.models), 1)

    def test_evaluate_existing_scores_retrieval_with_strategy_that_produced_answers(self):
        class RecordingRetrieval:
            def __init__(self):
                self.methods = []

            def evaluate(self, project_id, question_set_id, top_k=5, method="local"):
                self.methods.append(method)
                raise ProjectError("recorded")

        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary) / "projects")
            store.create(project_id="TEST", display_name="Test", vehicle_name="Vehicle", manual_version="Version")
            store.update_status("TEST", "INDEXED")
            sets = QuestionSetService(store)
            question_set = sets.create_with_questions("TEST", "automatic", [BatchQuestion("Q0001", "問題", "回答")])
            retrieval = RecordingRetrieval()
            service = AutomaticQATestService(
                store, object(), object(), ConcurrentQuery(), sets, NoJudge(), retrieval
            )
            service.answer_existing("TEST", question_set.question_set_id, "gpt-4o-mini", "auto", 1)

            # The page selector was reset to Local after reloading, but answers came from auto.
            service.evaluate_existing("TEST", question_set.question_set_id, "gpt-4o-mini", "gpt-4o-mini", "local")

            self.assertEqual(retrieval.methods, ["auto"])

    def test_luna_can_run_and_evaluate_with_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary) / "projects")
            store.create(
                project_id="TEST", display_name="Test", vehicle_name="Vehicle", manual_version="Version"
            )
            store.update_status("TEST", "INDEXED")
            sets = QuestionSetService(store)
            question_set = sets.create_with_questions(
                "TEST", "automatic", [BatchQuestion("Q0001", "問題", "正解")]
            )
            query = ConcurrentQuery()
            service = AutomaticQATestService(
                store, object(), object(), query, sets, NoJudge(), NoRetrieval()
            )

            report = service.answer_existing(
                "TEST", question_set.question_set_id, "gpt-6-luna", "drift", 1,
                "List of 3-7 Points",
                reasoning_effort="high",
            )
            self.assertEqual(report.answer_model, "gpt-6-luna")
            self.assertEqual(report.question_set.questions[0].status, "COMPLETED")
            self.assertEqual(query.models, ["gpt-6-luna"])
            self.assertEqual(query.response_types, ["List of 3-7 Points"])
            self.assertEqual(query.reasoning_efforts, ["high"])
            self.assertEqual(report.question_set.response_type, "List of 3-7 Points")

            report = service.evaluate_existing(
                "TEST", question_set.question_set_id,
                "gpt-6-luna", "gpt-4o-mini", "drift",
                response_type="List of 3-7 Points",
            )
            self.assertEqual(report.answer_model, "gpt-6-luna")

    def test_answer_existing_persists_answers_without_judging(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary) / "projects")
            store.create(
                project_id="TEST", display_name="Test", vehicle_name="Vehicle", manual_version="Version"
            )
            store.update_status("TEST", "INDEXED")
            sets = QuestionSetService(store)
            question_set = sets.create_with_questions(
                "TEST", "automatic", [BatchQuestion("Q0001", "問題", "正解")]
            )
            query = ConcurrentQuery()
            service = AutomaticQATestService(
                store, object(), object(), query, sets, NoJudge(), NoRetrieval()
            )

            with self.assertRaisesRegex(ProjectError, "完成所有題目"):
                service.evaluate_existing(
                    "TEST", question_set.question_set_id,
                    "gpt-4.1-mini", "gpt-4o-mini", "local",
                )

            report = service.answer_existing(
                "TEST", question_set.question_set_id, "gpt-4.1-mini", "local", 1
            )

            self.assertIsNone(report.judge)
            self.assertEqual(report.question_set.questions[0].answer, "回答")
            self.assertEqual(report.question_set.questions[0].status, "COMPLETED")
            evaluated = service.evaluate_existing(
                "TEST", question_set.question_set_id, "gpt-4.1-mini", "gpt-4o-mini", "local"
            )
            self.assertEqual(len(query.models), 1)
            self.assertIn("test judge unavailable", evaluated.judge_error)

    def test_answer_existing_accepts_agentic_search_method(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary) / "projects")
            store.create(
                project_id="TEST", display_name="Test", vehicle_name="Vehicle", manual_version="Version"
            )
            store.update_status("TEST", "INDEXED")
            sets = QuestionSetService(store)
            question_set = sets.create_with_questions(
                "TEST", "automatic", [BatchQuestion("Q0001", "問題", "正解")]
            )
            query = ConcurrentQuery()
            service = AutomaticQATestService(
                store, object(), object(), query, sets, NoJudge(), NoRetrieval()
            )

            report = service.answer_existing(
                "TEST", question_set.question_set_id, "gpt-4.1-mini", "agentic", 1,
            )

            self.assertEqual(query.models, ["gpt-4.1-mini"])
            self.assertEqual(report.question_set.method, "agentic")
            self.assertEqual(report.question_set.questions[0].status, "COMPLETED")

    def test_answer_concurrency_and_model_are_applied_to_all_questions(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = ProjectStore(Path(temporary) / "projects")
            store.create(
                project_id="TEST", display_name="Test", vehicle_name="Vehicle", manual_version="Version"
            )
            store.update_status("TEST", "INDEXED")
            query = ConcurrentQuery()
            sets = QuestionSetService(store)
            question_set = sets.create_with_questions(
                "TEST", "automatic", [
                    BatchQuestion("Q0001", "問題一", "答案一"),
                    BatchQuestion("Q0002", "問題二", "答案二"),
                    BatchQuestion("Q0003", "問題三", "答案三"),
                ],
            )
            service = AutomaticQATestService(
                store, object(), object(), query, sets, NoJudge(), NoRetrieval()
            )

            report = service.run_existing(
                "TEST", question_set.question_set_id, "gpt-4.1-mini",
                "gpt-4o-mini", "local", answer_concurrency=2,
            )

            self.assertEqual(query.maximum_active, 2)
            self.assertEqual(query.models, ["gpt-4.1-mini"] * 3)
            self.assertTrue(all(item.status == "COMPLETED" for item in report.question_set.questions))
            self.assertIn("test judge unavailable", report.judge_error)

    def test_parallel_generation_never_overlaps_for_the_same_pdf(self):
        for parallel, expected_maximum in ((False, 1), (True, 3)):
            with self.subTest(parallel=parallel), tempfile.TemporaryDirectory() as temporary:
                store = ProjectStore(Path(temporary) / "projects")
                project = store.create(
                    project_id="TEST", display_name="Test", vehicle_name="Vehicle", manual_version="Version"
                )
                store.update_status("TEST", "INDEXED")
                source = store.path_for(project.project_id) / "source"
                for document in ("one.pdf", "two.pdf", "three.pdf", "four.pdf"):
                    (source / document).write_bytes(b"")
                generation = ConcurrentGeneration()
                service = AutomaticQATestService(
                    store, FakeSampling(["one.pdf", "two.pdf", "three.pdf", "four.pdf"]), generation, ConcurrentQuery(),
                    QuestionSetService(store), NoJudge(), NoRetrieval(),
                )

                report = service.generate_and_run(
                    "TEST", 1, parallel, "gpt-4o-mini", "gpt-4o-mini",
                    "gpt-4o-mini", "local", 1,
                )

                self.assertEqual(len(report.question_set.questions), 4)
                self.assertEqual(generation.maximum_active, expected_maximum)
                self.assertEqual(set(generation.maximum_by_document.values()), {1})


if __name__ == "__main__":
    unittest.main()


class QuestionSetSelectorUiTests(unittest.TestCase):
    def setUp(self) -> None:
        from automotive_graphrag.app import create_app

        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name) / "projects"
        self.store = ProjectStore(root)
        self.store.create(project_id="P", display_name="P", vehicle_name="V", manual_version="1")
        app = create_app(root)
        self.app = app
        functions = {getattr(event.fn, "__name__", ""): event.fn for event in app.fns.values()}
        self.functions = functions
        self.delete = functions["delete_autoqa_question_set"]
        closure = dict(zip(
            self.delete.__code__.co_freevars, (cell.cell_contents for cell in self.delete.__closure__)
        ))
        self.question_sets = closure["question_sets"]
        self.jobs = closure["jobs"]
        self.experiments = closure["retrieval_experiments"]
        self.older = self.question_sets.create("P", "舊題目集")
        time.sleep(0.01)
        self.newer = self.question_sets.create("P", "新題目集")
        self.runs = self.store.path_for("P") / "runs"
        self.runs.mkdir(exist_ok=True)
        self.history = self.runs / "evaluation-history"
        for question_set in (self.older, self.newer):
            (self.history / question_set.question_set_id).mkdir(parents=True)
            (self.history / question_set.question_set_id / "run.json").write_text("{}", encoding="utf-8")
        for prefix in ("automatic-evaluation", "retrieval-evaluation"):
            (self.runs / f"{prefix}-{self.newer.question_set_id}.json").write_text("{}", encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def ids(self) -> list[str]:
        return [item.question_set_id for item in self.question_sets.list("P")]

    def test_confirmed_delete_removes_set_and_its_records_then_loads_remaining_set(self) -> None:
        message, *view, confirmation = self.delete("P", self.newer.question_set_id, True)

        self.assertIn("已刪除題目集「新題目集」", message)
        self.assertEqual(self.ids(), [self.older.question_set_id])
        self.assertEqual(list(self.runs.glob(f"*{self.newer.question_set_id}*")), [])
        self.assertEqual([path.name for path in self.history.iterdir()], [self.older.question_set_id])
        self.assertEqual(view[1], self.older.question_set_id)
        self.assertFalse(confirmation)

    def test_cancelled_confirmation_keeps_set(self) -> None:
        self.delete("P", self.newer.question_set_id, False)

        self.assertIn(self.newer.question_set_id, self.ids())
        self.assertEqual(len(list(self.runs.glob(f"*{self.newer.question_set_id}*"))), 2)

    def test_running_question_job_blocks_delete(self) -> None:
        job = self.jobs.begin("P", "qa_answer")
        try:
            message, *_rest = self.delete("P", self.newer.question_set_id, True)
        finally:
            job.release()

        self.assertIn("檢索並生成回答", message)
        self.assertIn(self.newer.question_set_id, self.ids())

    def test_set_used_by_retrieval_experiment_is_not_deleted(self) -> None:
        state = self.experiments.load("P")
        state["question_set_ids"] = [self.newer.question_set_id]
        self.experiments._write("P", state)

        message, *_rest = self.delete("P", self.newer.question_set_id, True)

        self.assertIn("4 檢索實驗", message)
        self.assertIn(self.newer.question_set_id, self.ids())

    def test_selector_lists_import_and_generate_options_after_saved_sets(self) -> None:
        from automotive_graphrag.app import AUTOQA_GENERATE_OPTION, AUTOQA_IMPORT_OPTION

        choices = self.functions["autoqa_question_set_choices"]("P", AUTOQA_IMPORT_OPTION)

        values = [value for _label, value in choices["choices"]]
        self.assertEqual(values[-2:], [AUTOQA_IMPORT_OPTION, AUTOQA_GENERATE_OPTION])
        self.assertEqual(set(values[:-2]), {self.older.question_set_id, self.newer.question_set_id})
        self.assertIsNone(choices["value"])

    def test_action_options_only_reveal_their_section(self) -> None:
        from automotive_graphrag.app import AUTOQA_GENERATE_OPTION, AUTOQA_IMPORT_OPTION

        views = self.functions["autoqa_question_set_section_views"]
        visible = lambda selected: [update.get("visible") for update in views("P", selected)]
        # import, generate, export, delete, questions table (None: left as the loaded set sets it)
        self.assertEqual(visible(None), [False, False, False, False, None])
        self.assertEqual(visible(AUTOQA_IMPORT_OPTION), [True, False, False, False, False])
        self.assertEqual(visible(AUTOQA_GENERATE_OPTION), [False, True, False, False, False])
        self.assertEqual(visible(self.newer.question_set_id), [False, False, True, True, None])

    def test_choosing_an_action_option_does_not_load_a_question_set(self) -> None:
        import gradio as gr
        from automotive_graphrag.app import AUTOQA_IMPORT_OPTION

        outputs = self.functions["select_autoqa_question_set"]("P", AUTOQA_IMPORT_OPTION)

        self.assertEqual(list(outputs), [gr.skip()] * 8)
        loaded = self.functions["select_autoqa_question_set"]("P", self.older.question_set_id)
        self.assertEqual(loaded[2], self.older.question_set_id)

    def test_running_generation_keeps_generate_section_visible(self) -> None:
        job = self.jobs.begin("P", "qa_generate")
        try:
            updates = self.functions["autoqa_question_set_section_views"]("P", self.newer.question_set_id)
        finally:
            job.release()

        self.assertTrue(updates[1]["visible"])


class AutoQAAutosaveTests(unittest.TestCase):
    def setUp(self) -> None:
        import json

        from automotive_graphrag.app import create_app

        self.temporary_directory = tempfile.TemporaryDirectory()
        root = Path(self.temporary_directory.name) / "projects"
        ProjectStore(root).create(project_id="P", display_name="P", vehicle_name="V", manual_version="1")
        self.app = create_app(root)
        functions = {getattr(event.fn, "__name__", ""): event.fn for event in self.app.fns.values()}
        self.autosave = functions["autosave_automatic_questions"]
        closure = dict(zip(
            self.autosave.__code__.co_freevars, (cell.cell_contents for cell in self.autosave.__closure__)
        ))
        save = closure["save_autoqa_edits"]
        save_closure = dict(zip(save.__code__.co_freevars, (cell.cell_contents for cell in save.__closure__)))
        self.question_rows = save_closure["autoqa_question_rows"]
        self.question_sets = save_closure["question_sets"]
        source = Path(self.temporary_directory.name) / "set.json"
        source.write_text(json.dumps({"questions": [
            {"number": index, "question": f"問題{index}", "expected_answer": f"答案{index}", "question_sources": [],
             "answer_sources": [{"document_name": "S25.pdf", "pages": [index]}]}
            for index in (1, 2)
        ]}, ensure_ascii=False), encoding="utf-8")
        imported = self.question_sets.import_file("P", source)
        # Compare against the stored form: on disk an empty question source is written as the answer source.
        self.question_set = self.question_sets.get("P", imported.question_set_id)
        self.path = root / "P" / "question_sets" / f"{self.question_set.question_set_id}.json"

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_autosave_is_bound_to_user_input_only(self) -> None:
        triggers = [
            event_name
            for event in self.app.fns.values() if getattr(event.fn, "__name__", "") == "autosave_automatic_questions"
            for _block, event_name in event.targets
        ]
        self.assertEqual(triggers, ["input"])

    def test_unedited_table_does_not_rewrite_file(self) -> None:
        before = self.path.read_bytes()

        message = self.autosave("P", self.question_set.question_set_id, self.question_rows(self.question_set))

        self.assertIn("已自動儲存", message)
        self.assertEqual(self.path.read_bytes(), before)

    def test_editing_question_text_keeps_untouched_sources_exactly(self) -> None:
        rows = self.question_rows(self.question_set)
        rows[0][1] = "修改後的問題"

        self.autosave("P", self.question_set.question_set_id, rows)

        saved = self.question_sets.get("P", self.question_set.question_set_id)
        original = self.question_set.questions
        self.assertEqual(saved.questions[0].question, "修改後的問題")
        for field in ("question_source_evidence", "answer_source_evidence", "gold_evidence", "source_documents"):
            self.assertEqual(getattr(saved.questions[0], field), getattr(original[0], field), field)
        self.assertEqual(saved.questions[1], original[1])

    def test_editing_source_cell_parses_only_that_cell(self) -> None:
        rows = self.question_rows(self.question_set)
        rows[0][4] = "S25.pdf: 1, 9"

        self.autosave("P", self.question_set.question_set_id, rows)

        saved = self.question_sets.get("P", self.question_set.question_set_id).questions[0]
        self.assertEqual(saved.answer_source_evidence[0].pages, (1, 9))
        self.assertEqual(saved.answer_source_evidence[0].document_name, "S25.pdf")
        self.assertEqual(saved.gold_evidence, saved.answer_source_evidence)
        self.assertEqual(saved.question_source_evidence, self.question_set.questions[0].question_source_evidence)
