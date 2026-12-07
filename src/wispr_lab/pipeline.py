"""Push-to-talk session: transcribe finished segments while the key is held,
and only the last piece after release."""

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from wispr_lab.asr import AsrResult
from wispr_lab.audio import int16_to_float32
from wispr_lab.vad import Segmenter

log = logging.getLogger(__name__)


class Asr(Protocol):
    """What the session needs from a transcriber."""

    def transcribe(self, audio: np.ndarray) -> AsrResult: ...


@dataclass
class SessionTimings:
    """Per-stage timings for one dictation, in milliseconds."""

    held_s: float = 0.0
    segments_during_hold: int = 0
    flush_ms: float = 0.0
    worker_wait_ms: float = 0.0
    tail_asr_ms: float = 0.0
    release_to_text_ms: float = 0.0
    vad_chunk_ms: list[float] = field(default_factory=list)


@dataclass
class SessionResult:
    """Joined transcript and the timings behind it."""

    text: str
    timings: SessionTimings


_STOP = object()


class PushToTalkSession:
    """Feed it blocks while the key is down, call stop() on release."""

    def __init__(self, asr: Asr, segmenter: Segmenter) -> None:
        self._asr, self._segmenter = asr, segmenter
        self._queue: queue.Queue = queue.Queue()
        self._texts: list[str] = []
        self._worker: threading.Thread | None = None
        self._timings = SessionTimings()
        self._t_start = 0.0
        self._lock = threading.Lock()  # audio thread feeds, key thread flushes

    def start(self) -> None:
        """Begin a new recording."""
        self._segmenter.reset()
        self._queue = queue.Queue()
        self._texts = []
        self._timings = SessionTimings()
        self._t_start = time.perf_counter()
        self._worker = threading.Thread(target=self._work, name="asr-worker", daemon=True)
        self._worker.start()

    def feed(self, block: np.ndarray) -> None:
        """Take one int16 block. Completed segments go to the worker thread."""
        t0 = time.perf_counter()
        with self._lock:
            segments = self._segmenter.feed(int16_to_float32(block))
        self._timings.vad_chunk_ms.append((time.perf_counter() - t0) * 1000)
        for seg in segments:
            self._timings.segments_during_hold += 1
            self._queue.put(seg)

    def stop(self) -> SessionResult:
        """Key released: flush the tail, transcribe only it, join the texts in order."""
        t_release = time.perf_counter()
        with self._lock:
            tail = self._segmenter.flush()
        self._timings.flush_ms = (time.perf_counter() - t_release) * 1000
        self._timings.held_s = t_release - self._t_start

        t_wait = time.perf_counter()
        self._queue.put(_STOP)
        if self._worker is not None:
            self._worker.join()  # earlier segments may still be decoding
        self._timings.worker_wait_ms = (time.perf_counter() - t_wait) * 1000

        if tail is not None and len(tail):
            res = self._asr.transcribe(tail)
            self._timings.tail_asr_ms = res.ms
            if res.text:
                self._texts.append(res.text)
        self._timings.release_to_text_ms = (time.perf_counter() - t_release) * 1000
        text = " ".join(self._texts).strip()
        log.info("release to text %.0f ms (wait %.0f, tail asr %.0f): %r",
                 self._timings.release_to_text_ms, self._timings.worker_wait_ms,
                 self._timings.tail_asr_ms, text)
        return SessionResult(text, self._timings)

    def _work(self) -> None:
        while (item := self._queue.get()) is not _STOP:
            try:
                res = self._asr.transcribe(item)
            except Exception:
                log.exception("background transcription failed; segment dropped")
                continue
            if res.text:
                self._texts.append(res.text)
