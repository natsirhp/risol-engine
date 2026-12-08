"""NDJSON events on stdout and control messages on stdin (spec §10.10, round 3d stage B).

Events (one JSON object per line, field ``type``): ``solve.started``, ``solve.block.started``,
``solve.block.finished``, ``solve.recycle.iteration``, ``solve.warning``, ``solve.results.patch``,
``solve.finished``. Control messages on stdin: ``{"type":"abort"}``, ``{"type":"pause"}``,
``{"type":"continue"}``.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from typing import IO


class Aborted(Exception):
    """Raised inside the solve loop when the person aborts the run."""


class Events:
    def __init__(self, out: IO[str] | None = None, enabled: bool = True):
        self.out = out or sys.stdout
        self.enabled = enabled
        self._lock = threading.Lock()
        self.log: list[dict] = []  # every event emitted, for tests and the run summary

    def emit(self, type_: str, **fields) -> None:
        ev = {"type": type_, **fields}
        self.log.append(ev)
        if not self.enabled:
            return
        line = json.dumps(ev, ensure_ascii=False, default=float)
        with self._lock:
            self.out.write(line + "\n")
            self.out.flush()


class Control:
    """Reads control messages from ``stream`` on a daemon thread. ``check()`` is called by the solver between
    blocks and iterations: it raises ``Aborted`` after an abort and waits while paused."""

    def __init__(self, stream: IO[str] | None = None, block_delay_s: float = 0.0):
        self.aborted = threading.Event()
        self._running = threading.Event()
        self._running.set()
        self.block_delay_s = block_delay_s
        self.unknown: list[dict] = []
        if stream is not None:
            t = threading.Thread(target=self._read, args=(stream,), daemon=True)
            t.start()

    def _read(self, stream: IO[str]) -> None:
        try:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = msg.get("type") if isinstance(msg, dict) else None
                if kind == "abort":
                    self.aborted.set()
                    self._running.set()  # a paused run must still see the abort
                elif kind == "pause":
                    self._running.clear()
                elif kind == "continue":
                    self._running.set()
                else:
                    self.unknown.append(msg)  # kept, never fatal
        except (OSError, ValueError):
            pass

    def abort(self) -> None:
        self.aborted.set()
        self._running.set()

    def check(self) -> None:
        if self.block_delay_s:
            end = time.monotonic() + self.block_delay_s
            while time.monotonic() < end and not self.aborted.is_set():
                time.sleep(0.005)
        while not self._running.is_set():
            self._running.wait(0.05)
        if self.aborted.is_set():
            raise Aborted()
