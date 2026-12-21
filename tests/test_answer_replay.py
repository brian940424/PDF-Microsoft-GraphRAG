import json

from automotive_graphrag.answer_replay import context_table, recorded_basic_queries


def _record(question, method="basic", status="COMPLETED", sources=None, query_id="q"):
    return {
        "query_id": query_id, "question": question, "method": method, "status": status,
        "context": {"sources": sources if sources is not None else [{"id": "1", "text": "a"}]},
    }


def test_recorded_basic_queries_keeps_latest_basic_record_with_sources(tmp_path):
    path = tmp_path / "queries.jsonl"
    rows = [
        _record("Q one", query_id="old"),
        _record("Q one", method="local", query_id="local"),
        _record("Q one", status="FAILED", query_id="failed"),
        _record("Q one", sources=[], query_id="empty"),
        _record("Q one", query_id="new"),
        _record("other question", query_id="other"),
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n\n", encoding="utf-8")

    found = recorded_basic_queries(path, {"Q0001": "Q one", "Q0002": "missing"})

    assert list(found) == ["Q0001"]
    assert found["Q0001"]["query_id"] == "new"


def test_context_table_matches_graphrag_basic_format():
    table = context_table([{"id": 12, "text": "line|with pipe\nnext"}, {"id": "3", "text": "plain"}])

    assert table.splitlines()[0] == "id|text"
    assert table.startswith('id|text\n12|"line|with pipe\nnext"\n3|plain\n')
