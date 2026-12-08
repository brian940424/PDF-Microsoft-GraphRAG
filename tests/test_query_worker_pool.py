import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from automotive_graphrag.cancellation import JobStopped
from automotive_graphrag.query_worker_pool import QueryWorkerPool, WorkerDied

# A stand-in for `graph_query_worker --serve`: one JSON line in, one JSON line out.
# "sleep" delays the answer, "die" exits before answering, "die_once" exits only the
# first time (marked by a file), and the answer reports the worker pid and one variable.
FAKE_WORKER = """
import json, os, sys, time
for line in sys.stdin:
    request = json.loads(line)
    os.environ.clear()
    os.environ.update(request["environment"])
    payload = request["payload"]
    if payload.get("die"):
        sys.exit(3)
    marker = payload.get("die_once")
    if marker and not os.path.exists(marker):
        open(marker, "w").close()
        sys.exit(4)
    time.sleep(payload.get("sleep", 0))
    print("stray output that is not JSON", flush=True)
    print(json.dumps({"pid": os.getpid(), "key": os.environ.get("POOL_TEST_KEY")}), flush=True)
"""


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        # A killed child that is not yet reaped is a zombie: it no longer runs.
        state = Path(f"/proc/{pid}/stat").read_text().split()[2]
    except OSError:
        return False
    return state != "Z"


class QueryWorkerPoolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pool = QueryWorkerPool(command=[sys.executable, "-c", FAKE_WORKER], max_idle=2, idle_seconds=60)
        self.addCleanup(self.pool.close_all)

    def run_query(self, payload: dict, key: str = "a", **kwargs) -> dict:
        return self.pool.run(payload, {**os.environ, "POOL_TEST_KEY": key}, **kwargs)

    def test_worker_is_reused_and_takes_each_request_environment(self) -> None:
        first = self.run_query({}, key="project-a")
        second = self.run_query({}, key="project-b")

        self.assertEqual(first["pid"], second["pid"])
        self.assertEqual((first["key"], second["key"]), ("project-a", "project-b"))
        self.assertEqual(self.pool.idle_count(), 1)

    def test_parallel_requests_use_separate_workers_and_keep_at_most_max_idle(self) -> None:
        results: list[dict] = []
        threads = [threading.Thread(target=lambda: results.append(self.run_query({"sleep": 0.5}))) for _ in range(3)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len({result["pid"] for result in results}), 3)
        self.assertEqual(self.pool.idle_count(), 2)

    def test_stop_kills_the_worker_and_the_next_request_gets_a_new_one(self) -> None:
        first_pid = self.run_query({})["pid"]
        stop = threading.Event()
        threading.Timer(0.3, stop.set).start()
        started = time.monotonic()

        with self.assertRaises(JobStopped):
            self.run_query({"sleep": 30}, stop_event=stop)

        self.assertLess(time.monotonic() - started, 10)
        self.assertFalse(process_alive(first_pid))
        self.assertNotEqual(self.run_query({})["pid"], first_pid)

    def test_timeout_kills_the_worker(self) -> None:
        first_pid = self.run_query({})["pid"]

        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_query({"sleep": 30}, timeout_seconds=0.5)

        self.assertFalse(process_alive(first_pid))

    def test_a_worker_that_dies_is_replaced_and_the_request_retried_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            result = self.run_query({"die_once": str(Path(temporary) / "died")})
        self.assertEqual(result["key"], "a")

        with self.assertRaises(WorkerDied):
            self.run_query({"die": True})

    def test_idle_workers_are_closed_after_the_idle_time(self) -> None:
        pool = QueryWorkerPool(command=[sys.executable, "-c", FAKE_WORKER], max_idle=2, idle_seconds=0.3)
        self.addCleanup(pool.close_all)
        pid = pool.run({}, dict(os.environ))["pid"]

        deadline = time.monotonic() + 5
        while (pool.idle_count() or process_alive(pid)) and time.monotonic() < deadline:
            time.sleep(0.1)

        self.assertEqual(pool.idle_count(), 0)
        self.assertFalse(process_alive(pid))


class ServeModeTests(unittest.TestCase):
    def test_real_worker_answers_line_by_line_and_survives_a_failed_request(self) -> None:
        root = Path(__file__).resolve().parents[1]
        environment = {**os.environ, "PYTHONPATH": str(root / "src")}
        process = subprocess.Popen(
            [sys.executable, "-m", "automotive_graphrag.graph_query_worker", "--serve"],
            cwd=root, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True,
        )
        self.addCleanup(process.kill)
        request = json.dumps({
            "payload": {"root_dir": "/tmp/none/graphrag", "question": "q", "method": "unknown"},
            "environment": environment,
        }) + "\n"
        assert process.stdin is not None and process.stdout is not None
        answers = []
        for _ in range(2):
            process.stdin.write(request)
            process.stdin.flush()
            answers.append(json.loads(process.stdout.readline()))

        self.assertTrue(all("不支援的 GraphRAG 檢索策略" in answer["error"] for answer in answers))
        self.assertIsNone(process.poll())


if __name__ == "__main__":
    unittest.main()
