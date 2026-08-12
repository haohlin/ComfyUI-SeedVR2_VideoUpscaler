from __future__ import annotations

import json
import sys
import threading
import time
from typing import Callable, TextIO


SCHEMA_VERSION = 1
MAX_EVENT_BYTES = 4096
MAX_COUNTER = 2**63 - 1
DEFAULT_HEARTBEAT_INTERVAL = 10.0

EVENTS = frozenset({
    "model_preparation_started",
    "model_preparation_completed",
    "chunk_started",
    "phase_progress",
    "chunk_completed",
    "heartbeat",
    "output_started",
    "completed",
})
PHASES = frozenset({
    "preparing",
    "encoding",
    "upscaling",
    "decoding",
    "postprocessing",
    "output",
    "completed",
})
UPSTREAM_PHASES = {
    "Phase 1: Encoding": "encoding",
    "Phase 2: Upscaling": "upscaling",
    "Phase 3: Decoding": "decoding",
    "Phase 4: Post-processing": "postprocessing",
}


class ProgressReporter:
    def __init__(
        self,
        progress_format: str = "human",
        stream: TextIO | None = None,
        clock: Callable[[], float] = time.monotonic,
        heartbeat_interval: float = DEFAULT_HEARTBEAT_INTERVAL,
    ) -> None:
        if progress_format not in {"human", "jsonl"}:
            raise ValueError("progress_format must be 'human' or 'jsonl'")
        if heartbeat_interval <= 0:
            raise ValueError("heartbeat_interval must be positive")
        self.enabled = progress_format == "jsonl"
        self._stream = stream if stream is not None else sys.stdout
        self._clock = clock
        self._heartbeat_interval = heartbeat_interval
        self._started_at = 0.0
        self._sequence = 0
        self._work_sequence = 0
        self._completed_unique_frames = 0
        self._total_unique_frames: int | None = None
        self._output_started = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = {
            "phase": "preparing",
            "current_unit": 0,
            "total_units": 0,
            "current_frames": 0,
            "chunk_index": 0,
            "chunk_count": 0,
            "chunk_unique_frames": 0,
            "chunk_context_frames": 0,
            "completed_unique_frames": 0,
            "total_unique_frames": 0,
        }
        self._phase_counters: dict[tuple[int, str], tuple[int, int]] = {}

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._started_at = self._clock()
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            name="seedvr2-progress-heartbeat",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._heartbeat_interval * 2))
            self._thread = None

    def begin_file(self) -> None:
        """Reset file-local validation state while preserving invocation counters."""
        if not self.enabled:
            return
        with self._lock:
            self._completed_unique_frames = 0
            self._total_unique_frames = None
            self._phase_counters.clear()
            self._state = {
                "phase": "preparing",
                "current_unit": 0,
                "total_units": 0,
                "current_frames": 0,
                "chunk_index": 0,
                "chunk_count": 0,
                "chunk_unique_frames": 0,
                "chunk_context_frames": 0,
                "completed_unique_frames": 0,
                "total_unique_frames": 0,
            }

    def emit(
        self,
        event_type: str,
        *,
        phase: str,
        current_unit: int = 0,
        total_units: int = 0,
        current_frames: int = 0,
        chunk_index: int = 0,
        chunk_count: int = 0,
        chunk_unique_frames: int = 0,
        chunk_context_frames: int = 0,
        completed_unique_frames: int = 0,
        total_unique_frames: int = 0,
    ) -> None:
        if not self.enabled:
            return
        if event_type not in EVENTS:
            raise ValueError("unknown progress event")
        if phase not in PHASES:
            raise ValueError("unknown progress phase")
        values = (
            current_unit,
            total_units,
            current_frames,
            chunk_index,
            chunk_count,
            chunk_unique_frames,
            chunk_context_frames,
            completed_unique_frames,
            total_unique_frames,
        )
        if any(
            not isinstance(value, int) or value < 0 or value > MAX_COUNTER
            for value in values
        ):
            raise ValueError("progress counters must be bounded non-negative integers")
        if total_units and current_unit > total_units:
            raise ValueError("current_unit cannot exceed total_units")
        if chunk_count and (chunk_index < 1 or chunk_index > chunk_count):
            raise ValueError("chunk_index must be within chunk_count")
        if completed_unique_frames > total_unique_frames:
            raise ValueError("completed unique frames cannot exceed total")
        if event_type in {"chunk_started", "phase_progress"} and (
            completed_unique_frames + chunk_unique_frames > total_unique_frames
        ):
            raise ValueError("chunk unique frames exceed remaining unique work")
        if event_type == "chunk_completed" and completed_unique_frames < chunk_unique_frames:
            raise ValueError("completed unique frames cannot omit current chunk")
        if total_unique_frames:
            if self._total_unique_frames is None:
                self._total_unique_frames = total_unique_frames
            elif total_unique_frames != self._total_unique_frames:
                raise ValueError("total unique frames cannot change")
        if event_type in {"chunk_started", "phase_progress"} and (
            completed_unique_frames != self._completed_unique_frames
        ):
            raise ValueError("completed unique frame counter mismatch")
        if event_type == "chunk_completed":
            expected_completed = self._completed_unique_frames + chunk_unique_frames
            if completed_unique_frames != expected_completed:
                raise ValueError("chunk completion must add unique frames exactly once")
            self._completed_unique_frames = completed_unique_frames

        state = {
            "phase": phase,
            "current_unit": current_unit,
            "total_units": total_units,
            "current_frames": current_frames,
            "chunk_index": chunk_index,
            "chunk_count": chunk_count,
            "chunk_unique_frames": chunk_unique_frames,
            "chunk_context_frames": chunk_context_frames,
            "completed_unique_frames": completed_unique_frames,
            "total_unique_frames": total_unique_frames,
        }
        with self._lock:
            self._state = state
            measured_work = event_type in {"phase_progress", "chunk_completed"}
            if measured_work:
                self._work_sequence += 1
            self._write_locked(event_type, state, measured_work=measured_work)

    def phase_callback(
        self,
        *,
        chunk_index: int,
        chunk_count: int,
        chunk_unique_frames: int,
        chunk_context_frames: int,
        completed_unique_frames: int,
        total_unique_frames: int,
    ) -> Callable[[int, int, int, str], None]:
        def callback(
            current_step: int,
            total_steps: int,
            current_frames: int,
            phase_name: str,
        ) -> None:
            phase_key = phase_name.split(" (")[0]
            phase = UPSTREAM_PHASES.get(phase_key)
            if phase is None:
                raise ValueError("unknown upstream progress phase")
            key = (chunk_index, phase)
            previous = self._phase_counters.get(key)
            if current_step < 0 or total_steps <= 0 or current_step > total_steps:
                raise ValueError("invalid phase progress counters")
            if previous is not None:
                if total_steps != previous[1] or current_step < previous[0]:
                    raise ValueError("phase progress counter regression")
                if current_step == previous[0]:
                    return
            self._phase_counters[key] = (current_step, total_steps)
            self.emit(
                "phase_progress",
                phase=phase,
                current_unit=current_step,
                total_units=total_steps,
                current_frames=current_frames,
                chunk_index=chunk_index,
                chunk_count=chunk_count,
                chunk_unique_frames=chunk_unique_frames,
                chunk_context_frames=chunk_context_frames,
                completed_unique_frames=completed_unique_frames,
                total_unique_frames=total_unique_frames,
            )

        return callback

    def mark_output_started(
        self,
        *,
        chunk_index: int,
        chunk_count: int,
        chunk_unique_frames: int,
        chunk_context_frames: int,
        completed_unique_frames: int,
        total_unique_frames: int,
    ) -> None:
        if not self.enabled:
            return
        with self._lock:
            if self._output_started:
                return
            self._output_started = True
        self.emit(
            "output_started",
            phase="output",
            chunk_index=chunk_index,
            chunk_count=chunk_count,
            chunk_unique_frames=chunk_unique_frames,
            chunk_context_frames=chunk_context_frames,
            completed_unique_frames=completed_unique_frames,
            total_unique_frames=total_unique_frames,
        )

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self._heartbeat_interval):
            with self._lock:
                self._write_locked("heartbeat", self._state, measured_work=False)

    def _write_locked(
        self,
        event_type: str,
        state: dict[str, int | str],
        *,
        measured_work: bool,
    ) -> None:
        self._sequence += 1
        payload = {
            "schema_version": SCHEMA_VERSION,
            "sequence": self._sequence,
            "work_sequence": self._work_sequence,
            "measured_work": measured_work,
            "event_type": event_type,
            "elapsed_seconds": round(max(0.0, self._clock() - self._started_at), 3),
            **state,
        }
        line = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
        if len(line.encode("utf-8")) > MAX_EVENT_BYTES:
            raise ValueError("progress event exceeds maximum size")
        self._stream.write(line + "\n")
        self._stream.flush()
