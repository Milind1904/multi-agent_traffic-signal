"""Owns the one-subprocess-per-run lifecycle: starts `worker.py`, tails its
stdout on a background thread, fans each parsed line out to any WebSocket
subscribers for that run, and persists the final metrics to the database
when a run finishes, is stopped, or errors.
"""
import asyncio
import datetime
import json
import subprocess
import threading

from app.config import CHECKPOINTS, PYTHON_EXE, REPO_ROOT, WORKER_SCRIPT
from app.db import SessionLocal
from app.models import Run


class RunHandle:
    def __init__(self, run_id: str, process: subprocess.Popen):
        self.run_id = run_id
        self.process = process
        self.subscribers: set[asyncio.Queue] = set()
        self.last_tick: dict | None = None
        self.finished = False
        self.lock = threading.Lock()


class SimulationManager:
    def __init__(self):
        self._runs: dict[str, RunHandle] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop):
        """Call once at app startup so background threads can safely hand
        data back to asyncio-world WebSocket queues."""
        self._loop = loop

    def start(self, run_id: str, method: str, demand: str, seed: str, comm_k: int = 2) -> RunHandle:
        checkpoint = CHECKPOINTS.get(method)
        cmd = [
            PYTHON_EXE, WORKER_SCRIPT,
            "--method", method, "--demand", demand, "--seed", str(seed), "--comm-k", str(comm_k),
        ]
        if checkpoint:
            cmd += ["--checkpoint", checkpoint]

        process = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, cwd=str(REPO_ROOT),
        )

        handle = RunHandle(run_id, process)
        self._runs[run_id] = handle
        threading.Thread(target=self._tail, args=(run_id, handle), daemon=True).start()
        return handle

    def stop(self, run_id: str) -> bool:
        handle = self._runs.get(run_id)
        if handle is None or handle.finished:
            return False
        try:
            handle.process.stdin.write("stop\n")
            handle.process.stdin.flush()
        except (BrokenPipeError, OSError):
            return False
        return True

    def get_handle(self, run_id: str) -> RunHandle | None:
        return self._runs.get(run_id)

    def subscribe(self, run_id: str) -> asyncio.Queue | None:
        handle = self._runs.get(run_id)
        if handle is None:
            return None
        queue: asyncio.Queue = asyncio.Queue()
        handle.subscribers.add(queue)
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue):
        handle = self._runs.get(run_id)
        if handle:
            handle.subscribers.discard(queue)

    def _broadcast(self, handle: RunHandle, data: dict):
        if self._loop is None:
            return
        for queue in list(handle.subscribers):
            self._loop.call_soon_threadsafe(queue.put_nowait, data)

    def _tail(self, run_id: str, handle: RunHandle):
        for raw_line in handle.process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue

            if data.get("type") == "tick":
                handle.last_tick = data
            self._broadcast(handle, data)

            if data.get("type") in ("done", "error"):
                self._finalize(run_id, handle, data)
                return

        # stdout closed without a done/error line (killed, crashed) --
        # record it as stopped so it doesn't look "running" forever.
        if not handle.finished:
            stderr = handle.process.stderr.read() if handle.process.stderr else ""
            self._finalize(run_id, handle, {"type": "error", "message": stderr[-2000:] or "worker exited unexpectedly"})

    def _finalize(self, run_id: str, handle: RunHandle, data: dict):
        handle.finished = True
        db = SessionLocal()
        try:
            run = db.query(Run).filter(Run.id == run_id).first()
            if run is None:
                return
            if data["type"] == "error":
                run.status = "failed"
                run.error = data.get("message", "unknown error")
            else:
                run.status = "stopped" if data.get("stopped_early") else "finished"
                metrics = data.get("metrics", {})
                run.vehicles_completed = metrics.get("vehicles_completed")
                run.avg_travel_time_s = metrics.get("avg_travel_time_s")
                run.avg_queue_length = metrics.get("avg_queue_length")
                run.throughput_veh_per_s = metrics.get("throughput_veh_per_s")
                run.fairness_variance = metrics.get("fairness_variance")
                run.total_reward = data.get("total_reward")
            run.finished_at = datetime.datetime.utcnow()
            db.commit()
        finally:
            db.close()
        self._broadcast(handle, data)


manager = SimulationManager()
