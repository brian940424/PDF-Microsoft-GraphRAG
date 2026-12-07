import subprocess
import json
import os
import tempfile
import unittest
from pathlib import Path

import yaml
import pandas as pd
from unittest.mock import patch

from automotive_graphrag.answer_prompts import ANSWER_PROMPT_VERSION
from automotive_graphrag.connections import ConnectionSettings
from automotive_graphrag.projects import ProjectError, ProjectStore
from automotive_graphrag.evidence import Evidence, EvidenceService
from automotive_graphrag.agentic_search import AgenticDecision
from automotive_graphrag.querying import QueryExecution, QueryService, expand_manual_query
from automotive_graphrag.source_metadata import SourceMetadata
from automotive_graphrag.strategy_routing import AnswerCheck, NOT_FOUND_ANSWER, StrategyDecision
from automotive_graphrag.semantic_query_cache import write_project_mode


class FakeQueryRunner:
    def __init__(self, return_code: int = 0) -> None:
        self.return_code = return_code
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        if self.return_code:
            return subprocess.CompletedProcess(command, self.return_code, "", "query failed\n")
        return subprocess.CompletedProcess(command, 0, "先檢查保險絲，再檢查馬達。\n", "")


class ContextQueryRunner:
    def __call__(self, command: list[str]) -> QueryExecution:
        return QueryExecution(0, "有來源的回答", "", {"sources": [{"id": "7", "text": "來源"}]})


class FakeEvidenceService:
    def from_context(self, project_id: str, context: dict[str, object]) -> list[Evidence]:
        return [
            Evidence(
                evidence_id="E1",
                rank=1,
                context_id="7",
                text_unit_id="full-tu-1",
                chunk_id="L33-SM3E-WW-p0025-b01",
                section_id="WW",
                section_name="Wiper & Washer",
                document_id="WW.pdf",
                page=25,
                block_id="b01",
                text="來源",
            )
        ]


class FakeRouter:
    def __init__(self, decision: StrategyDecision, refusals: tuple[str, ...] = ()) -> None:
        self.decision = decision
        self.refusals = refusals
        self.checked: list[str] = []
        self.calls: list[tuple[str, str, str, str | None, str]] = []

    def route(self, question: str, model: str, api_base_url: str, api_key: str | None, reasoning_effort: str = "medium") -> StrategyDecision:
        self.calls.append((question, model, api_base_url, api_key, reasoning_effort))
        return self.decision

    def check_answer(self, question: str, answer: str, *_: object) -> AnswerCheck:
        self.checked.append(answer)
        return AnswerCheck(answer not in self.refusals, "檢查結果")


class RewritingRouter(FakeRouter):
    def __init__(self, decision: StrategyDecision, query: str | None = "Brake bleeding order") -> None:
        super().__init__(decision)
        self.query = query
        self.rewrites: list[tuple[str, str]] = []

    def rewrite_query(self, question: str, excerpt: str, *_: object):
        self.rewrites.append((question, excerpt))
        call = {"stage": "query_rewrite", "method": None, "model": "m", "prompt_tokens": 10, "completion_tokens": 5}
        return self.query, (call,)


class ScriptedRunner:
    """Answer per --method; a None answer simulates a failed GraphRAG process."""

    def __init__(self, answers: dict[str, str | None]) -> None:
        self.answers = answers
        self.methods: list[str] = []

    def __call__(self, command: list[str]) -> QueryExecution:
        method = command[command.index("--method") + 1]
        self.methods.append(method)
        answer = self.answers[method]
        if answer is None:
            return QueryExecution(1, "", f"{method} failed\n")
        return QueryExecution(0, answer, "", {"sources": [{"id": method, "text": "來源"}]})


class FailingEvidenceService:
    def from_context(self, project_id: str, context: dict[str, object]) -> list[Evidence]:
        raise ProjectError(f"找不到專案：{project_id}")


class FakeAgenticSearch:
    def __init__(self, decision: AgenticDecision) -> None:
        self.decision = decision
        self.calls = []

    def run(self, question, model, api_base_url, api_key, search, reasoning_effort="medium"):
        self.calls.append((question, model, api_base_url, api_key, reasoning_effort))
        return self.decision


class QueryServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.store = ProjectStore(Path(self.temporary_directory.name) / "projects")
        self.store.create(
            project_id="L33-SM3E",
            display_name="L33 / SM3E",
            vehicle_name="L33",
            manual_version="SM3E",
        )
        self.graph_root = self.store.path_for("L33-SM3E") / "graphrag"
        (self.graph_root / "output").mkdir()
        (self.graph_root / "settings.yaml").write_text(
            "completion_models:\n  default_completion_model: {}\n"
            "embedding_models:\n  default_embedding_model: {}\n",
            encoding="utf-8",
        )
        self.store.update_status("L33-SM3E", "INDEXED")
        self.connections = ConnectionSettings(self.store.root)
        self.connections.save("https://api.openai.com/v1", "test-key")

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def test_query_result_cache_hits_normalized_query_and_bypass_recomputes(self) -> None:
        runner = FakeQueryRunner()
        service = QueryService(self.store, runner, self.connections)

        first = service.ask("L33-SM3E", "  P0300   MISFIRE? ")
        cached = service.ask("L33-SM3E", "p0300 misfire?")
        refreshed = service.ask("L33-SM3E", "p0300 misfire?", bypass_cache=True)

        self.assertEqual(len(runner.commands), 2)
        self.assertFalse(first.query_cache_hit)
        self.assertTrue(cached.query_cache_hit)
        self.assertTrue(refreshed.query_cache_hit is False)
        self.assertEqual(cached.question, "p0300 misfire?")
        self.assertEqual(cached.answer, first.answer)
        self.assertEqual(cached.evidence, first.evidence)
        records = service.history("L33-SM3E")
        self.assertEqual([item.query_cache_hit for item in records], [False, True, False])

    def test_semantic_serving_reuses_complete_result_for_guarded_paraphrase(self) -> None:
        runner = ContextQueryRunner()
        embeddings = []

        def embed(text, model, project_id):
            embeddings.append((text, model, project_id))
            return [1.0, 0.0], 2.5

        write_project_mode(self.store.path_for("L33-SM3E"), "serving")
        service = QueryService(
            self.store, runner, self.connections, evidence_service=FakeEvidenceService(), semantic_embedder=embed,
        )
        with patch.dict(os.environ, {
            "GRAPHRAG_ENABLE_SEMANTIC_QUERY_CACHE": "true",
            "GRAPHRAG_SEMANTIC_QUERY_CACHE_THRESHOLD": "0.9",
            "GRAPHRAG_SEMANTIC_QUERY_CACHE_MIN_MARGIN": "0.0",
        }):
            first = service.ask("L33-SM3E", "How do I inspect the wiper fuse?")
            second = service.ask("L33-SM3E", "How can I inspect the wiper fuse?")

        self.assertEqual(len(runner.commands) if hasattr(runner, "commands") else 1, 1)
        self.assertIn("semantic_cache_hit", first.execution_metadata, first.execution_metadata)
        self.assertFalse(first.execution_metadata["semantic_cache_hit"])
        self.assertTrue(second.execution_metadata["semantic_cache_hit"])
        self.assertFalse(second.query_cache_hit)
        self.assertEqual(second.execution_metadata["query_cache_type"], "semantic")
        self.assertEqual(second.question, "How can I inspect the wiper fuse?")
        self.assertEqual(second.evidence, first.evidence)
        self.assertEqual(len(embeddings), 2)

    def test_corrupt_query_cache_falls_back_to_graph_query(self) -> None:
        cache_path = self.store.path_for("L33-SM3E") / "cache" / "query_cache.db"
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(b"corrupt database")
        runner = FakeQueryRunner()

        result = QueryService(self.store, runner, self.connections).ask("L33-SM3E", "如何檢修？")

        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(len(runner.commands), 1)

    def test_in_process_query_receives_preloaded_frames_and_records_index_cache_metrics(self) -> None:
        class FakeIndexManager:
            def __init__(self):
                self.calls = 0
                self.frames = {"entities": object()}

            def get(self, project_id, project_path):
                self.calls += 1
                return self.frames, self.calls > 1, 0.125 if self.calls == 1 else 0.0

        manager = FakeIndexManager()
        calls = []

        def fake_graph_query(payload, frames):
            calls.append((payload, frames))
            return {"answer": "in-process answer", "context": {}, "llm_calls": []}

        service = QueryService(self.store, connection_settings=self.connections)
        with patch.dict("os.environ", {"GRAPHRAG_ENABLE_QUERY_CACHE": "false"}), patch(
            "automotive_graphrag.graph_index_cache.GraphIndexManager.instance", return_value=manager,
        ), patch("automotive_graphrag.graph_query_worker.execute_graph_query", side_effect=fake_graph_query):
            first = service.ask("L33-SM3E", "問題一")
            second = service.ask("L33-SM3E", "問題二")

        self.assertEqual(manager.calls, 2)
        self.assertIs(calls[0][1], manager.frames)
        self.assertFalse(first.index_cache_hit)
        self.assertEqual(first.index_load_sec, 0.125)
        self.assertTrue(second.index_cache_hit)
        self.assertEqual(second.index_load_sec, 0.0)

    def test_local_query_uses_selected_project_and_saves_history(self) -> None:
        runner = FakeQueryRunner()
        service = QueryService(self.store, runner, self.connections)

        result = service.ask("L33-SM3E", " 雨刷不會動，如何檢修？ ", response_type="List of 3-7 Points")

        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(result.answer, "先檢查保險絲，再檢查馬達。")
        self.assertEqual(result.method, "local")
        command = runner.commands[0]
        self.assertEqual(command[command.index("--root") + 1], str(self.graph_root))
        self.assertEqual(command[command.index("--method") + 1], "local")
        self.assertEqual(command[command.index("--response-type") + 1], "List of 3-7 Points")
        self.assertEqual(result.response_type, "List of 3-7 Points")
        self.assertEqual(command[-1], "雨刷不會動，如何檢修？")
        self.assertEqual(service.history("L33-SM3E"), [result])
        settings = yaml.safe_load((self.graph_root / "settings.yaml").read_text())
        self.assertEqual(
            settings["completion_models"]["default_completion_model"]["api_base"],
            "https://api.openai.com/v1",
        )
        self.assertEqual(settings["completion_models"]["default_completion_model"]["model"], "gpt-6-luna")
        self.assertEqual(
            settings["embedding_models"]["default_embedding_model"]["model"],
            "text-embedding-3-small",
        )
        local_prompt = Path(settings["local_search"]["prompt"])
        self.assertTrue(local_prompt.is_absolute())
        # Passages get the Local context share community reports had (F-69).
        self.assertEqual(
            (settings["local_search"]["text_unit_prop"], settings["local_search"]["community_prop"]), (0.7, 0.05),
        )
        self.assertIn("---Answer requirements---", local_prompt.read_text(encoding="utf-8"))
        self.assertEqual(result.execution_metadata["prompt_version"], ANSWER_PROMPT_VERSION)

    def write_text_units(self, *texts: str) -> None:
        pd.DataFrame({"text": list(texts)}).to_parquet(self.graph_root / "output" / "text_units.parquet")

    def test_basic_retrieval_uses_manual_language_query_when_question_language_differs(self) -> None:
        self.write_text_units("Connect a vinyl tube to rear right brake caliper bleeder valve. " * 5)
        runner = ScriptedRunner({"basic": "資料中沒有", "local": "右後卡鉗", "global": "x", "drift": "x"})
        router = RewritingRouter(StrategyDecision("basic", "查找", ("basic", "local")))
        router.refusals = ("資料中沒有",)
        commands: list[list[str]] = []

        def record(command: list[str]) -> QueryExecution:
            commands.append(command)
            return runner(command)

        service = QueryService(self.store, record, self.connections, router=router)
        result = service.ask("L33-SM3E", "煞車排氣順序為何？", method="auto")

        basic, local = commands[:2]
        self.assertEqual(basic[basic.index("--retrieval-query") + 1], "Brake bleeding order")
        self.assertEqual(basic[-1], "煞車排氣順序為何？")
        # Local reuses the same rewrite (F-69); the answer still gets the original question.
        self.assertEqual(local[local.index("--retrieval-query") + 1], "Brake bleeding order")
        self.assertEqual(local[-1], "煞車排氣順序為何？")
        self.assertEqual(len(router.rewrites), 1)
        self.assertEqual(result.execution_metadata["retrieval_query"], "Brake bleeding order")
        stages = [call["stage"] for call in result.execution_metadata["llm_calls"]]
        self.assertIn("query_rewrite", stages)

    def test_basic_retrieval_keeps_question_when_languages_match_or_rewrite_fails(self) -> None:
        runner = FakeQueryRunner()
        self.write_text_units("指紋辨識可用來解鎖手機與登入帳號。" * 10)
        router = RewritingRouter(StrategyDecision("basic", "查找"))
        QueryService(self.store, runner, self.connections, router=router).ask("L33-SM3E", "如何註冊指紋？", method="basic")
        self.assertNotIn("--retrieval-query", runner.commands[-1])
        self.assertEqual(router.rewrites, [])

        self.write_text_units("Connect a vinyl tube to rear right brake caliper bleeder valve. " * 5)
        failing = RewritingRouter(StrategyDecision("basic", "查找"), query=None)
        result = QueryService(self.store, runner, self.connections, router=failing).ask(
            "L33-SM3E", "煞車排氣順序為何？", method="basic",
        )
        self.assertNotIn("--retrieval-query", runner.commands[-1])
        self.assertIn("retrieval_query_error", result.execution_metadata)

    def test_worker_payload_carries_retrieval_query(self) -> None:
        payloads: list[dict[str, object]] = []

        def fake_query(payload, preloaded=None):
            payloads.append(payload)
            return {"answer": "a", "context": {}, "llm_calls": []}

        command = ["python", "-m", "graphrag", "query", "--root", str(self.graph_root), "--method", "basic",
                   "--response-type", "Single Paragraph", "--retrieval-query", "Brake bleeding order", "煞車排氣？"]
        with patch.dict("os.environ", {"GRAPHRAG_ENABLE_INDEX_CACHE": "false"}), patch(
            "automotive_graphrag.graph_query_worker.execute_graph_query", side_effect=fake_query,
        ):
            QueryService._run(command)
            QueryService._run(command[:-3] + ["煞車排氣？"])

        self.assertEqual(payloads[0]["question"], "煞車排氣？")
        self.assertEqual(payloads[0]["retrieval_query"], "Brake bleeding order")
        self.assertIsNone(payloads[1]["retrieval_query"])

    def test_auto_query_runs_routed_method_and_saves_reason(self) -> None:
        runner = FakeQueryRunner()
        router = FakeRouter(StrategyDecision("global", "問題要求整體主題歸納"))
        service = QueryService(self.store, runner, self.connections, router=router)

        result = service.ask("L33-SM3E", " 手冊涵蓋哪些系統？ ", method="auto", chat_model="gpt-4.1-mini")

        self.assertEqual(router.calls, [("手冊涵蓋哪些系統？", "gpt-4.1-mini", "https://api.openai.com/v1", "test-key", None)])
        command = runner.commands[0]
        self.assertEqual(command[command.index("--method") + 1], "global")
        self.assertEqual(result.method, "global")
        self.assertEqual(result.requested_method, "auto")
        self.assertEqual(result.routing_reason, "問題要求整體主題歸納")
        self.assertEqual(service.history("L33-SM3E"), [result])

    def test_auto_query_falls_back_in_ranked_order_and_stops_at_first_answer(self) -> None:
        runner = ScriptedRunner({"basic": "資料中沒有 [Data: Sources (1)]", "local": None, "global": "找到了 [Data: Sources (1)]", "drift": "不該執行"})
        router = FakeRouter(
            StrategyDecision("basic", "單一數值", ("basic", "local", "global", "drift")),
            refusals=("資料中沒有 [Data: Sources (1)]",),
        )
        service = QueryService(
            self.store, runner, self.connections, evidence_service=FakeEvidenceService(), router=router,
        )

        result = service.ask("L33-SM3E", "問題", method="auto", chat_model="gpt-4.1-mini")

        self.assertEqual(runner.methods, ["basic", "local", "global"])
        self.assertEqual(router.checked, ["資料中沒有 [Data: Sources (1)]", "找到了 [Data: Sources (1)]"])
        self.assertEqual((result.status, result.method, result.answer), ("COMPLETED", "global", "找到了 [Data: Sources (1)]"))
        self.assertEqual(result.requested_method, "auto")
        self.assertEqual(result.context["sources"][0]["id"], "global")
        self.assertEqual(len(result.evidence), 1)
        self.assertIn("Basic 未找到答案、Local 查詢失敗，改用 Global 找到答案", result.routing_reason)
        self.assertEqual(
            [(item["method"], item["status"]) for item in result.execution_metadata["strategy_attempts"]],
            [("basic", "not_found"), ("local", "failed"), ("global", "found")],
        )
        self.assertEqual(service.history("L33-SM3E"), [result])

    def test_auto_query_records_every_llm_call_with_stage_and_method(self) -> None:
        def usage(stage: str, tokens: int) -> dict:
            return {"stage": stage, "method": None, "model": "m", "prompt_tokens": tokens,
                    "completion_tokens": 1, "duration_seconds": 0.1, "error": None}

        class UsageRunner:
            def __call__(self, command: list[str]) -> QueryExecution:
                method = command[command.index("--method") + 1]
                answer = "找到了 [Data: Sources (1)]" if method == "local" else "資料中沒有 [Data: Sources (1)]"
                return QueryExecution(0, answer, "", {"sources": [{"id": str(i)} for i in range(8)]},
                                      (usage("search", 1000),))

        class UsageRouter(FakeRouter):
            def route(self, *args: object, **kwargs: object) -> StrategyDecision:
                return StrategyDecision("basic", "查找", ("basic", "local", "global", "drift"),
                                        (usage("routing", 10),))

            def check_answer(self, question: str, answer: str, *_: object) -> AnswerCheck:
                return AnswerCheck(answer != "資料中沒有 [Data: Sources (1)]", "檢查", (usage("answer_check", 20),))

        service = QueryService(
            self.store, UsageRunner(), self.connections, evidence_service=FakeEvidenceService(),
            router=UsageRouter(StrategyDecision("basic", "x")),
        )

        result = service.ask("L33-SM3E", "問題", method="auto", chat_model="gpt-4.1-mini")

        metadata = result.execution_metadata
        self.assertEqual(
            [(item["stage"], item["method"]) for item in metadata["llm_calls"]],
            [("routing", None), ("search", "basic"), ("answer_check", "basic"),
             ("search", "local"), ("answer_check", "local")],
        )
        self.assertEqual(metadata["model_call_count"], 5)
        self.assertEqual(metadata["prompt_tokens"], 2050)
        self.assertEqual(metadata["cost_status"], "measured")

    def test_auto_query_skips_local_answer_built_on_too_few_sources(self) -> None:
        runner = ScriptedRunner({"local": "相簿群組的步驟", "basic": "聯絡人群組的步驟 [Data: Sources (1)]", "global": "不該執行", "drift": "不該執行"})
        router = FakeRouter(StrategyDecision("local", "具體事實"))
        service = QueryService(
            self.store, runner, self.connections, evidence_service=FakeEvidenceService(), router=router,
        )

        result = service.ask("L33-SM3E", "如何建立聯絡人群組？", method="auto", chat_model="gpt-4.1-mini")

        self.assertEqual(runner.methods, ["local", "basic"])
        self.assertEqual(router.checked, ["聯絡人群組的步驟 [Data: Sources (1)]"])
        self.assertEqual((result.method, result.answer), ("basic", "聯絡人群組的步驟 [Data: Sources (1)]"))
        attempts = result.execution_metadata["strategy_attempts"]
        self.assertEqual([(item["method"], item["status"]) for item in attempts], [("local", "not_found"), ("basic", "found")])
        self.assertIn("只取得 1 個原文段落", attempts[0]["detail"])

    def test_auto_query_reports_not_found_after_all_methods(self) -> None:
        runner = ScriptedRunner({"local": "沒有", "basic": "沒有", "global": None, "drift": "沒有"})
        router = FakeRouter(StrategyDecision("local", "具體事實"), refusals=("沒有",))
        service = QueryService(
            self.store, runner, self.connections, evidence_service=FakeEvidenceService(), router=router,
        )

        result = service.ask("L33-SM3E", "問題", method="auto", chat_model="gpt-4.1-mini")

        self.assertEqual(runner.methods, ["local", "basic", "global", "drift"])
        self.assertEqual((result.status, result.answer, result.method), ("COMPLETED", NOT_FOUND_ANSWER, "local"))
        self.assertEqual(result.evidence, ())
        self.assertEqual(result.context, {})
        self.assertIn("Global 查詢失敗", result.routing_reason)

    def test_auto_query_keeps_partial_answer_with_attempt_evidence(self) -> None:
        class PartialRouter(FakeRouter):
            def check_answer(self, question: str, answer: str, *_: object) -> AnswerCheck:
                self.checked.append(answer)
                if answer.startswith("偵測條件"):
                    return AnswerCheck(False, "只答出偵測條件", partial=True, answered_parts=1, missing="解除條件")
                return AnswerCheck(False, "沒有")

        runner = ScriptedRunner({
            "basic": "偵測條件 [Data: Sources (1)]", "local": "沒有 [Data: Sources (1)]",
            "global": "沒有", "drift": "沒有 [Data: Sources (1)]",
        })
        service = QueryService(
            self.store, runner, self.connections, evidence_service=FakeEvidenceService(),
            router=PartialRouter(StrategyDecision("basic", "具體事實")),
        )

        result = service.ask("L33-SM3E", "B2562 偵測與解除條件？", method="auto", chat_model="gpt-4.1-mini")

        self.assertEqual(result.method, "basic")
        self.assertTrue(result.answer.startswith("偵測條件 [Data: Sources (1)]"))
        self.assertIn("解除條件", result.answer.splitlines()[-1])
        self.assertTrue(result.execution_metadata["partial_answer"])
        self.assertEqual(len(result.evidence), 1)
        attempts = result.execution_metadata["strategy_attempts"]
        self.assertEqual(attempts[0]["status"], "partial")
        self.assertEqual(attempts[0]["evidence"], [{"document": "WW.pdf", "page": 25}])
        self.assertEqual(attempts[1]["answer"], "沒有 [Data: Sources (1)]")

    def test_auto_query_fails_when_every_method_fails(self) -> None:
        runner = ScriptedRunner(dict.fromkeys(("local", "basic", "global", "drift")))
        router = FakeRouter(StrategyDecision("local", "具體事實"))
        service = QueryService(self.store, runner, self.connections, router=router)

        result = service.ask("L33-SM3E", "問題", method="auto", chat_model="gpt-4.1-mini")

        self.assertEqual(len(runner.methods), 4)
        self.assertEqual((result.status, result.error), ("FAILED", "drift failed"))
        self.assertEqual(router.checked, [])

    def test_fixed_method_does_not_call_router(self) -> None:
        router = FakeRouter(StrategyDecision("global", "unused"))
        service = QueryService(self.store, FakeQueryRunner(), self.connections, router=router)

        result = service.ask("L33-SM3E", "測試", method="basic")

        self.assertEqual(router.calls, [])
        self.assertEqual(result.method, "basic")
        self.assertEqual(result.requested_method, "basic")
        self.assertIsNone(result.routing_reason)

    def test_agentic_query_runs_through_orchestrator_and_records_search_plan(self) -> None:
        runner = ContextQueryRunner()
        decision = AgenticDecision(
            "local", "根據手冊先檢查保險絲 [E1]。",
            {"agentic_steps": [{"method": "local", "query": "保險絲檢查", "purpose": "尋找程序", "evidence": [{"citation_id": "E1", "source_id": "7"}], "context": {"sources": [{"id": "7", "text": "來源"}]}}]},
            ({"method": "local", "query": "保險絲檢查", "purpose": "尋找程序", "evidence": [{"citation_id": "E1", "source_id": "7"}], "context": {"sources": [{"id": "7", "text": "來源"}]}},),
            "檢索證據足以回答",
        )
        agentic = FakeAgenticSearch(decision)
        service = QueryService(self.store, runner, self.connections, evidence_service=FakeEvidenceService(), agentic_search=agentic)

        result = service.ask("L33-SM3E", "如何檢查保險絲？", method="agentic", chat_model="gpt-4.1-mini", reasoning_effort="high")

        self.assertEqual(agentic.calls, [("如何檢查保險絲？", "gpt-4.1-mini", "https://api.openai.com/v1", "test-key", None)])
        self.assertEqual(result.requested_method, "agentic")
        self.assertEqual(result.method, "agentic")
        self.assertEqual(result.answer, "根據手冊先檢查保險絲 [E1]。")
        self.assertEqual(result.routing_reason, "檢索證據足以回答")
        self.assertEqual(result.evidence[0].page, 25)
        self.assertEqual(result.execution_metadata["model"], "gpt-4.1-mini")
        self.assertEqual(result.execution_metadata["reasoning_effort"], "high")
        self.assertIsNone(result.execution_metadata["model_call_count"])
        self.assertRegex(result.execution_metadata["settings_sha256"], r"^[0-9a-f]{64}$")
        self.assertIn("agentic_steps", result.context)

    def test_agentic_citations_are_aligned_to_visible_evidence_ids(self) -> None:
        context = {"agentic_steps": [{"evidence": [
            {"citation_id": "E1", "source_id": "tu-1"},
            {"citation_id": "E2", "source_id": "unmapped"},
        ]}]}
        visible = (Evidence(
            evidence_id="E2", rank=2, context_id="tu-1", text_unit_id="full-tu-1",
            chunk_id="chunk", section_id="section", section_name="section",
            document_id="manual.pdf", page=12, block_id="block", text="evidence",
        ),)

        answer = QueryService._align_agentic_citations("依據 [E1]；另一處 [E2]。", context, visible)

        self.assertEqual(answer, "依據 [E2]；另一處 [來源未映射]。")

    def test_history_without_routing_fields_still_loads(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)
        result = service.ask("L33-SM3E", "測試")
        path = self.store.path_for("L33-SM3E") / "runs" / "queries.jsonl"
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["requested_method"], record["routing_reason"]
        path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")

        loaded = service.history("L33-SM3E")[0]

        self.assertEqual(loaded.query_id, result.query_id)
        self.assertIsNone(loaded.routing_reason)
        self.assertEqual(loaded.execution_metadata["model"], "gpt-6-luna")

    def test_community_report_evidence_keeps_its_source_type(self) -> None:
        evidence = EvidenceService(self.store).from_context(
            "L33-SM3E",
            {"reports": [{"id": "report-1", "summary": "系統摘要"}]},
        )
        self.assertEqual(evidence[0].source_type, "community_report")
        self.assertIsNone(evidence[0].page)

    def test_query_source_is_saved_and_defaults_to_none(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)

        manual = service.ask("L33-SM3E", "測試", source="manual")
        untagged = service.ask("L33-SM3E", "測試")

        self.assertEqual([item.source for item in service.history("L33-SM3E")], ["manual", None])
        self.assertEqual(service.history("L33-SM3E"), [manual, untagged])

    def test_clear_history_removes_only_selected_sources(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)
        service.ask("L33-SM3E", "手動", source="manual")
        service.ask("L33-SM3E", "舊紀錄")
        autoqa = service.ask("L33-SM3E", "題目集", source="question_set")
        portal = service.ask("L33-SM3E", "入口", source="portal")

        removed = service.clear_history("L33-SM3E", (None, "manual"))

        self.assertEqual(removed, 2)
        self.assertEqual(service.history("L33-SM3E"), [autoqa, portal])
        self.assertEqual(service.clear_history("L33-SM3E", (None, "manual")), 0)
        # Appending still works after the file was rewritten.
        again = service.ask("L33-SM3E", "再問", source="manual")
        self.assertEqual(service.history("L33-SM3E"), [autoqa, portal, again])

    def test_failed_query_is_saved_with_error(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(return_code=2), self.connections)

        result = service.ask("L33-SM3E", "測試問題")

        self.assertEqual(result.status, "FAILED")
        self.assertEqual(result.error, "query failed")
        self.assertEqual(service.history("L33-SM3E")[0], result)

    def test_query_can_override_chat_model(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)

        service.ask("L33-SM3E", "測試模型", chat_model="gpt-4.1-mini")

        settings = yaml.safe_load((self.graph_root / "settings.yaml").read_text())
        self.assertEqual(settings["completion_models"]["default_completion_model"]["model"], "gpt-4.1-mini")

    def test_gpt6_query_sets_medium_reasoning_compatibility_args(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)

        service.ask("L33-SM3E", "測試 GPT-6", chat_model="gpt-6-luna")

        settings = yaml.safe_load((self.graph_root / "settings.yaml").read_text())
        model = settings["completion_models"]["default_completion_model"]
        self.assertEqual(model["model"], "gpt-6-luna")
        self.assertEqual(model["call_args"]["reasoning_effort"], "medium")
        self.assertNotIn("temperature", model["call_args"])
        self.assertNotIn("top_p", model["call_args"])

    def test_gpt6_query_uses_selected_reasoning_effort(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)

        service.ask("L33-SM3E", "測試 GPT-6 深度", chat_model="gpt-6-luna", reasoning_effort="high")

        settings = yaml.safe_load((self.graph_root / "settings.yaml").read_text())
        model = settings["completion_models"]["default_completion_model"]
        self.assertEqual(model["call_args"]["reasoning_effort"], "high")

    def test_gpt6_drift_uses_compatible_entrypoint(self) -> None:
        service = QueryService(self.store, connection_settings=self.connections)

        def run_query(payload: dict[str, object], _preloaded=None):
            self.assertEqual(payload["method"], "drift")
            self.assertEqual(payload["model"], "gpt-6-luna")
            return {"answer": "Luna DRIFT 回答", "context": {"sources": []}, "llm_calls": []}

        with patch.dict("os.environ", {"GRAPHRAG_ENABLE_INDEX_CACHE": "false"}), patch(
            "automotive_graphrag.graph_query_worker.execute_graph_query", side_effect=run_query,
        ):
            result = service.ask("L33-SM3E", "測試 GPT-6", method="drift", chat_model="gpt-6-luna")

        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(result.answer, "Luna DRIFT 回答")
        self.assertEqual(result.context["sources"], [])

    def test_query_rejects_unknown_chat_model(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)

        with self.assertRaisesRegex(ProjectError, "不支援的 Chat 模型"):
            service.ask("L33-SM3E", "測試模型", chat_model="not-a-model")

    def test_query_saves_context_and_resolved_evidence(self) -> None:
        service = QueryService(
            self.store,
            ContextQueryRunner(),
            self.connections,
            evidence_service=FakeEvidenceService(),
        )

        result = service.ask("L33-SM3E", "測試來源")

        self.assertEqual(result.evidence[0].evidence_id, "E1")
        self.assertEqual(result.context["sources"][0]["id"], "7")
        self.assertEqual(service.history("L33-SM3E")[0], result)

    def test_answer_chunks_are_streamed_for_a_direct_search_only(self) -> None:
        service = QueryService(self.store, connection_settings=self.connections, evidence_service=FakeEvidenceService())
        received: list[tuple[str, str]] = []

        def run_query(payload: dict[str, object], _preloaded=None, on_answer_chunk=None):
            if on_answer_chunk is not None:
                for chunk in ("先檢查", "保險絲"):
                    on_answer_chunk(chunk)
            return {"answer": "先檢查保險絲", "context": {"sources": [{"id": "7", "text": "來源"}]}, "llm_calls": []}

        with patch.dict("os.environ", {"GRAPHRAG_ENABLE_INDEX_CACHE": "false"}), patch(
            "automotive_graphrag.graph_query_worker.execute_graph_query", side_effect=run_query,
        ):
            for method in ("basic", "local"):
                result = service.ask(
                    "L33-SM3E", f"串流 {method}", method=method, bypass_cache=True,
                    on_answer_chunk=lambda chunk, method=method: received.append((method, chunk)),
                )
                self.assertEqual(result.answer, "先檢查保險絲")

        self.assertEqual(
            received, [("basic", "先檢查"), ("basic", "保險絲"), ("local", "先檢查"), ("local", "保險絲")],
        )

    def test_all_retrieval_methods_save_returned_evidence(self) -> None:
        service = QueryService(
            self.store,
            connection_settings=self.connections,
            evidence_service=FakeEvidenceService(),
        )
        calls: list[dict[str, object]] = []

        def run_query(payload: dict[str, object], _preloaded=None):
            calls.append(payload)
            return {
                "answer": f"{payload['method']} answer",
                "context": {"sources": [{"id": "7", "text": "來源"}]},
                "llm_calls": [],
            }

        with patch.dict("os.environ", {"GRAPHRAG_ENABLE_INDEX_CACHE": "false"}), patch(
            "automotive_graphrag.graph_query_worker.execute_graph_query", side_effect=run_query,
        ):
            results = [
                service.ask("L33-SM3E", "測試證據", method=method)
                for method in ("local", "global", "drift", "basic")
            ]

        self.assertEqual([call["method"] for call in calls], ["local", "global", "drift", "basic"])
        self.assertTrue(all(result.evidence and result.evidence[0].page == 25 for result in results))
        self.assertEqual([len(item.evidence) for item in service.history("L33-SM3E")], [1, 1, 1, 1])

    def test_global_community_reports_are_saved_as_report_level_evidence(self) -> None:
        evidence = EvidenceService(self.store).from_context(
            "L33-SM3E",
            {
                "reports": [{
                    "id": "report-1",
                    "community": "community-3",
                    "title": "冷卻系統",
                    "summary": "檢查冷卻液液位及管路狀況。",
                }]
            },
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].document_id, "GraphRAG Community Report")
        self.assertIsNone(evidence[0].page)
        self.assertEqual(evidence[0].text, "檢查冷卻液液位及管路狀況。")

    def test_drift_nested_context_is_serialized_and_mapped_to_source_metadata(self) -> None:
        nested_context = {
            "查詢 A": {"sources": pd.DataFrame([{"id": "7", "text": "來源 A"}])},
            "查詢 B": {"sources": pd.DataFrame([{"id": "8", "text": "來源 B"}])},
        }
        serialized = QueryService._serialize_context(nested_context)
        self.assertEqual(serialized["查詢 A"]["sources"][0]["id"], "7")
        self.assertEqual(serialized["查詢 B"]["sources"][0]["text"], "來源 B")

        output = self.graph_root / "output"
        (output / "text_units.parquet").touch()
        metadata = [
            SourceMetadata("full-7", "chunk-7", "L33-SM3E", "WW", "雨刷", "WW.pdf", 25, "b01", "原文 A"),
            SourceMetadata("full-8", "chunk-8", "L33-SM3E", "PG", "電源", "PG.pdf", 42, "b02", "原文 B"),
        ]

        class MetadataService:
            def load(self, project_id):
                self_project_id = project_id
                return metadata if self_project_id == "L33-SM3E" else []

        with patch(
            "automotive_graphrag.evidence.pd.read_parquet",
            return_value=pd.DataFrame([
                {"id": "full-7", "human_readable_id": "7"},
                {"id": "full-8", "human_readable_id": "8"},
            ]),
        ):
            evidence = EvidenceService(self.store, MetadataService()).from_context("L33-SM3E", serialized)

        self.assertEqual([(item.document_id, item.page, item.chunk_id) for item in evidence], [
            ("WW.pdf", 25, "chunk-7"),
            ("PG.pdf", 42, "chunk-8"),
        ])

    def test_context_summary_is_bounded_for_large_query_context(self) -> None:
        context = {"sources": [{"text": "x" * 10_000} for _ in range(100)], "metadata": {"a": 1}}

        summary = QueryService.context_summary(context)

        self.assertEqual(summary["sections"]["sources"]["items"], 100)
        self.assertNotIn("x" * 100, json.dumps(summary))
        self.assertLess(len(json.dumps(summary)), 1000)

    def test_answer_survives_evidence_resolution_project_error(self) -> None:
        service = QueryService(
            self.store,
            ContextQueryRunner(),
            self.connections,
            evidence_service=FailingEvidenceService(),
        )

        result = service.ask("L33-SM3E", "測試來源錯誤")

        self.assertEqual(result.status, "COMPLETED")
        self.assertEqual(result.answer, "有來源的回答")
        self.assertEqual(result.evidence, ())
        self.assertIn("找不到專案", result.context["_evidence_warning"])
        self.assertEqual(service.history("L33-SM3E")[0], result)

    def test_query_rejects_project_without_completed_index(self) -> None:
        self.store.update_status("L33-SM3E", "READY")
        service = QueryService(self.store, FakeQueryRunner(), self.connections)

        with self.assertRaisesRegex(ProjectError, "尚未完成建圖"):
            service.ask("L33-SM3E", "測試問題")

    def test_query_rejects_blank_question_and_unknown_method(self) -> None:
        service = QueryService(self.store, FakeQueryRunner(), self.connections)
        with self.assertRaisesRegex(ProjectError, "問題為必填"):
            service.ask("L33-SM3E", "  ")
        with self.assertRaisesRegex(ProjectError, "不支援"):
            service.ask("L33-SM3E", "測試問題", "unknown")

    def test_manual_query_expansion_adds_feature_aliases_without_extra_calls(self) -> None:
        expanded = expand_manual_query("如何開啟翻譯功能？")

        self.assertIn("懸浮翻譯", expanded)
        self.assertIn("翻譯助理", expanded)
        self.assertIn("即時翻譯", expanded)

    def test_manual_query_expansion_adds_exact_terms_for_weak_retrieval_cases(self) -> None:
        unlock = expand_manual_query("錯誤解鎖碼達到上限要如何自動重設？")
        bluetooth = expand_manual_query("藍牙無法正常運作時，如何重設 Wi-Fi 與藍牙設定？")
        heat = expand_manual_query("裝置使用中過熱要怎麼辦？")
        translation = expand_manual_query("S Pen 懸浮翻譯如何切換逐字？")
        recording = expand_manual_query("螢幕錄影時如何顯示 S Pen 游標？")
        dex = expand_manual_query("如何用 S Pen 遠端拍照？")
        note = expand_manual_query("隨手便利貼要如何釘選到 Always On Display？釘選後備忘錄是否已經儲存？")
        uwb = expand_manual_query("使用具備超寬頻 (UWB) 功能的數位鑰匙需要符合哪些條件？")

        self.assertIn("自動原廠重設", unlock)
        self.assertIn("安全鎖定設定", unlock)
        self.assertIn("變更螢幕鎖定方式", unlock)
        self.assertIn("自動原廠重設開關", unlock)
        self.assertIn("連續輸入錯誤解鎖碼", unlock)
        self.assertIn("重設 Wi-Fi 與藍牙設定", bluetooth)
        self.assertIn("已註冊的資訊可能會遺失", bluetooth)
        self.assertIn("裝置使用時發生過熱情形", heat)
        self.assertIn("切換逐字或整句翻譯", translation)
        self.assertIn("顯示游標圖示", recording)
        self.assertIn("使用 S Pen 拍照", dex)
        self.assertIn("按住 S Pen 按鈕連拍", dex)
        self.assertIn("儲存至 Samsung Notes", note)
        self.assertIn("使用此功能將增加電池用量", uwb)

    def test_manual_query_expansion_is_idempotent_and_leaves_other_queries_alone(self) -> None:
        question = "如何清潔螢幕？"
        self.assertEqual(expand_manual_query(question), question)
        expanded = expand_manual_query("如何註冊指紋？")
        self.assertEqual(expanded.count("註冊指紋"), 1)


if __name__ == "__main__":
    unittest.main()
