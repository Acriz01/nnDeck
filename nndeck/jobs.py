"""Work that takes time: a queue, progress, stop and resume.

Two lanes. The heavy lane does one thing at a time, because two trainings on one graphics
card only make both slow. Imports and small checks run in the light lane next to it.
"""
from __future__ import annotations

import collections
import json
import os
import queue
import re
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path

import psutil

from . import config, hardware
from .imaging import ImageProblem

MARK = "@@ND "
HEAVY = {"train", "analyze", "engine"}
_PERCENT = re.compile(r"(\d{1,3})%\|")


class Stopped(Exception):
    pass


class Job:
    FIELDS = ("id", "kind", "title", "state", "created", "started", "finished", "params", "progress", "stage",
              "stage_values", "info", "error", "history", "result")

    def __init__(self, kind: str, title: str, params: dict):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self.kind, self.title, self.params = kind, title, params
        self.state = "queued"        # queued running done failed stopped interrupted
        self.created, self.started, self.finished = time.time(), None, None
        self.progress, self.stage, self.stage_values = 0.0, "job.queued", {}
        self.info: dict = {}
        self.error: dict | None = None
        self.history: list[dict] = []
        self.result: dict = {}
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._tail = collections.deque(maxlen=400)
        self._saved = 0.0

    @property
    def folder(self) -> Path:
        return config.workspace().jobs / self.id

    def to_dict(self, full: bool = True) -> dict:
        d = {k: getattr(self, k) for k in self.FIELDS}
        d["stopping"] = self._stop.is_set() and self.state == "running"
        if not full:
            d["history"] = self.history[-1:]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Job":
        job = cls(d["kind"], d["title"], d["params"])
        for k in cls.FIELDS:
            if k in d:
                setattr(job, k, d[k])
        return job

    # ---- used by the work functions

    def save(self, force: bool = True) -> None:
        if force or time.time() - self._saved > 2:
            self._saved = time.time()
            config.write_json(self.folder / "job.json", self.to_dict())

    def set(self, progress: float | None, stage: str = "", **values) -> None:
        if self._stop.is_set() and self._proc is None:
            raise Stopped
        if progress is not None:
            self.progress = round(min(1.0, max(0.0, progress)), 4)
        if stage:
            self.stage, self.stage_values = stage, values
        self.save(force=False)

    def log(self, text: str) -> None:
        self._tail.append(text)
        with open(self.folder / "log.txt", "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def tail(self) -> list[str]:
        if not self._tail and (self.folder / "log.txt").is_file():
            with open(self.folder / "log.txt", encoding="utf-8", errors="replace") as f:
                self._tail.extend(line.rstrip("\n") for line in collections.deque(f, maxlen=400))
        return list(self._tail)

    @property
    def stop_file(self) -> Path:
        return self.folder / "stop"

    def run(self, command: list[str], env: dict | None = None, on_event=None, on_percent=None) -> None:
        """Run one process, keep its output, and hand its ``@@ND`` lines to ``on_event``."""
        if self._stop.is_set():
            raise Stopped
        full_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "TQDM_MININTERVAL": "3",
                    "NNDECK_STOP_FILE": str(self.stop_file), "NO_COLOR": "1", **(env or {})}
        full_env.pop("VIRTUAL_ENV", None)
        full_env.pop("PYTHONHOME", None)
        self.log("> " + " ".join(Path(command[0]).name if i == 0 else c for i, c in enumerate(command)))
        error = None
        self._proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=full_env,
                                      stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                      cwd=self.folder, creationflags=hardware.NO_WINDOW)
        try:
            for line in self._proc.stdout:
                line = line.rstrip()
                if line.startswith(MARK):
                    try:
                        event = json.loads(line[len(MARK):])
                    except ValueError:
                        continue
                    if event["event"] == "error":
                        error = event
                    elif on_event:
                        on_event(event)
                    self.save(force=False)
                    continue
                m = _PERCENT.search(line)
                if m:
                    if on_percent:
                        on_percent(int(m[1]) / 100)
                    continue                         # progress bars would fill the log
                if line.strip():
                    self.log(line)
            code = self._proc.wait()
        finally:
            self._proc = None
        if self._stop.is_set():
            raise Stopped
        if error:
            raise ImageProblem(error["key"], detail=error.get("detail", ""))
        if code != 0:
            raise ImageProblem("err.process", code=code, detail="\n".join(self.tail()[-8:]))

    def stop(self, now: bool = False) -> None:
        self._stop.set()
        try:
            self.stop_file.touch()
        except OSError:
            pass
        proc = self._proc
        # Training stops by itself after the current epoch and keeps its progress. Everything
        # else has nothing to lose and is ended at once.
        if proc and (now or self.kind not in ("train", "analyze")):
            try:
                family = psutil.Process(proc.pid).children(recursive=True) + [psutil.Process(proc.pid)]
            except psutil.NoSuchProcess:
                return
            for p in family:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass


class JobCenter:
    def __init__(self, handlers: dict):
        self.handlers = handlers
        self.jobs: dict[str, Job] = {}
        self._lanes = {True: queue.Queue(), False: queue.Queue()}
        self._lock = threading.RLock()
        self._load()
        for heavy, q in self._lanes.items():
            threading.Thread(target=self._work, args=(q,), daemon=True,
                             name="heavy" if heavy else "light").start()

    def _load(self) -> None:
        for path in sorted(config.workspace().jobs.glob("*/job.json")):
            data = config.read_json(path)
            if not data:
                continue
            job = Job.from_dict(data)
            if job.state in ("running", "queued"):
                # nnDeck was closed or the computer switched off in between.
                job.state = "interrupted"
                job.stage, job.stage_values = "job.interrupted", {}
                job.save()
            self.jobs[job.id] = job

    def start(self, kind: str, title: str, params: dict) -> Job:
        job = Job(kind, title, params)
        job.save()
        with self._lock:
            self.jobs[job.id] = job
        self._lanes[kind in HEAVY].put(job)
        return job

    def resume(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        if job.state not in ("failed", "stopped", "interrupted"):
            return job
        job._stop.clear()
        job.stop_file.unlink(missing_ok=True)
        job.state, job.error, job.finished = "queued", None, None
        job.stage, job.stage_values = "job.queued", {}
        job.save()
        self._lanes[job.kind in HEAVY].put(job)
        return job

    def stop(self, job_id: str, now: bool = False) -> Job:
        job = self.jobs[job_id]
        if job.state == "queued":
            job._stop.set()
            job.state, job.finished = "stopped", time.time()
            job.stage = "job.stopped"
            job.save()
        elif job.state == "running":
            job.stop(now)
        return job

    def remove(self, job_id: str) -> None:
        import shutil
        job = self.jobs[job_id]
        if job.state in ("running", "queued"):
            raise ImageProblem("err.job_running")
        with self._lock:
            del self.jobs[job_id]
        shutil.rmtree(job.folder, ignore_errors=True)

    def running(self) -> list[Job]:
        return [j for j in self.jobs.values() if j.state == "running"]

    def shutdown(self) -> None:
        for job in self.running():
            job.stop(now=True)

    def _work(self, q: queue.Queue) -> None:
        while True:
            job: Job = q.get()
            if job.state != "queued":
                continue
            job.state, job.started, job.stage = "running", time.time(), "job.starting"
            job.save()
            hardware.keep_awake(True)
            try:
                self.handlers[job.kind](job)
                job.state, job.progress, job.stage, job.stage_values = "done", 1.0, "job.done", {}
            except Stopped:
                job.state, job.stage, job.stage_values = "stopped", "job.stopped", {}
            except ImageProblem as e:
                values = dict(e.values)
                job.error = {"key": e.key, "values": values, "detail": values.pop("detail", "")}
                job.state, job.stage = "failed", "job.failed"
            except Exception as e:                   # noqa: BLE001 - shown to the user, never swallowed
                job.log(traceback.format_exc())
                full = getattr(e, "errno", None) == 28 or getattr(e, "winerror", None) == 112
                job.error = {"key": "err.disk_full" if full else "err.unexpected", "values": {},
                             "detail": f"{type(e).__name__}: {e}"}
                job.state, job.stage = "failed", "job.failed"
            finally:
                hardware.keep_awake(False)
                job.finished = time.time()
                job.save()
