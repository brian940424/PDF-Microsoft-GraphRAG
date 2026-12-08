"""Long-lived GraphRAG query worker processes, reused across queries.

A fresh `python -m automotive_graphrag.graph_query_worker` spends about 4.5 s importing
GraphRAG and litellm before it can answer. Batch answering runs every question in a
worker process (so a stop can kill it mid-request and questions run in parallel), and
paid that import on every question. A pooled worker imports once and answers requests
line by line (`graph_query_worker.serve`).

Stopping or timing out a request still kills its worker's process group; the pool
starts a new worker for the next request. A worker that dies mid-request is replaced
and the request is sent once more to the new worker.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cancellation import JobStopped, terminate_process_group

DEFAULT_MAX_IDLE_WORKERS = 4
DEFAULT_IDLE_SECONDS = 300.0
_POLL_SECONDS = 0.2


def pool_enabled() -> bool:
    return os.environ.get("GRAPHRAG_QUERY_WORKER_POOL", "true").strip().lower() not in {"0", "false", "no", "off"}


def _positive_env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, ""))
    except ValueError:
        return default
    return value if value > 0 else default


class WorkerDied(RuntimeError):
    """The worker process ended before answering."""


@dataclass(eq=False)
class PooledWorker:
    process: subprocess.Popen
    lines: queue.Queue = field(default_factory=queue.Queue)
    stderr_tail: deque = field(default_factory=lambda: deque(maxlen=20))
    idle_since: float = field(default_factory=time.monotonic)

    def start_readers(self) -> None:
        def read_stdout() -> None:
            assert self.process.stdout is not None
            for line in self.process.stdout:
                self.lines.put(line)
            self.lines.put(None)  # end of stream: the worker exited

        def read_stderr() -> None:
            # Drained continuously so a chatty library can never fill the pipe and block the worker.
            assert self.process.stderr is not None
            for line in self.process.stderr:
                self.stderr_tail.append(line.rstrip())

        threading.Thread(target=read_stdout, daemon=True).start()
        threading.Thread(target=read_stderr, daemon=True).start()

    def alive(self) -> bool:
        return self.process.poll() is None

    def close(self) -> None:
        terminate_process_group(self.process)

    def last_error(self) -> str:
        lines = [line for line in self.stderr_tail if line.strip()]
        return lines[-1] if lines else f"查詢工作程序意外結束（exit {self.process.poll()}）"


class QueryWorkerPool:
    def __init__(
        self,
        command: list[str] | None = None,
        cwd: Path | None = None,
        max_idle: int | None = None,
        idle_seconds: float | None = None,
    ) -> None:
        self.command = command or [sys.executable, "-m", "automotive_graphrag.graph_query_worker", "--serve"]
        self.cwd = cwd or Path(__file__).resolve().parents[2]
        self.max_idle = max_idle if max_idle is not None else int(
            _positive_env_float("GRAPHRAG_QUERY_WORKER_POOL_SIZE", DEFAULT_MAX_IDLE_WORKERS)
        )
        self.idle_seconds = idle_seconds if idle_seconds is not None else _positive_env_float(
            "GRAPHRAG_QUERY_WORKER_IDLE_SECONDS", DEFAULT_IDLE_SECONDS
        )
        self._idle: list[PooledWorker] = []
        self._lock = threading.Lock()
        self._reaper: threading.Thread | None = None

    _instance: QueryWorkerPool | None = None
    _instance_lock = threading.Lock()

    @classmethod
    def instance(cls) -> QueryWorkerPool:
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def run(
        self,
        payload: dict[str, Any],
        environment: dict[str, str],
        timeout_seconds: float | None = None,
        stop_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        """Answer one query in a pooled worker and return its JSON response.

        Raises JobStopped when `stop_event` is set, subprocess.TimeoutExpired after
        `timeout_seconds`, and WorkerDied when two workers in a row die on the request.
        """
        request = json.dumps({"payload": payload, "environment": environment}, ensure_ascii=False) + "\n"
        deadline = time.monotonic() + timeout_seconds if timeout_seconds is not None else None
        for attempt in range(2):
            worker = self._acquire()
            try:
                response = self._exchange(worker, request, deadline, stop_event, timeout_seconds)
            except WorkerDied:
                worker.close()
                if attempt == 1:
                    raise
                continue
            except BaseException:
                # Stopped, timed out or interrupted mid-request: the worker's state is unknown.
                worker.close()
                raise
            self._release(worker)
            return response
        raise AssertionError("unreachable")

    def close_all(self) -> int:
        with self._lock:
            workers, self._idle = self._idle, []
        for worker in workers:
            worker.close()
        return len(workers)

    def idle_count(self) -> int:
        with self._lock:
            return len(self._idle)

    def _exchange(
        self,
        worker: PooledWorker,
        request: str,
        deadline: float | None,
        stop_event: threading.Event | None,
        timeout_seconds: float | None,
    ) -> dict[str, Any]:
        try:
            assert worker.process.stdin is not None
            worker.process.stdin.write(request)
            worker.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise WorkerDied(worker.last_error()) from exc
        while True:
            if stop_event is not None and stop_event.is_set():
                raise JobStopped("查詢已由使用者停止")
            wait = _POLL_SECONDS
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(self.command, timeout_seconds or 0)
                wait = min(wait, remaining)
            try:
                line = worker.lines.get(timeout=wait)
            except queue.Empty:
                continue
            if line is None:
                worker.process.wait()
                raise WorkerDied(worker.last_error())
            try:
                response = json.loads(line)
            except json.JSONDecodeError:
                continue  # not a protocol line; the worker keeps its protocol on its own stdout copy
            if isinstance(response, dict):
                return response
            raise WorkerDied("查詢工作程序結果不是 JSON 物件")

    def _acquire(self) -> PooledWorker:
        with self._lock:
            while self._idle:
                worker = self._idle.pop()
                if worker.alive():
                    return worker
        return self._spawn()

    def _release(self, worker: PooledWorker) -> None:
        if not worker.alive():
            return
        worker.idle_since = time.monotonic()
        with self._lock:
            if len(self._idle) < self.max_idle:
                self._idle.append(worker)
                self._start_reaper()
                return
        worker.close()

    def _spawn(self) -> PooledWorker:
        environment = os.environ.copy()
        source_path = str(self.cwd / "src")
        environment["PYTHONPATH"] = os.pathsep.join(
            part for part in (source_path, environment.get("PYTHONPATH", "")) if part
        )
        process = subprocess.Popen(
            self.command,
            cwd=self.cwd,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            # Its own process group, so a stop also ends any helper the worker started.
            start_new_session=True,
        )
        worker = PooledWorker(process)
        worker.start_readers()
        return worker

    def _start_reaper(self) -> None:
        """Called with `_lock` held; the reaper clears `_reaper` under the same lock when it exits."""
        if self._reaper is not None:
            return

        def reap() -> None:
            while True:
                time.sleep(min(30.0, self.idle_seconds))
                now = time.monotonic()
                with self._lock:
                    expired = [item for item in self._idle if now - item.idle_since >= self.idle_seconds]
                    self._idle = [item for item in self._idle if item not in expired]
                    empty = not self._idle
                for worker in expired:
                    worker.close()
                if empty:
                    with self._lock:
                        if not self._idle:
                            self._reaper = None
                            return

        self._reaper = threading.Thread(target=reap, name="graphrag-worker-reaper", daemon=True)
        self._reaper.start()
