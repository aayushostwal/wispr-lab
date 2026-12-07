"""Speech to text with faster-whisper on the CPU."""

import logging
import time
from dataclasses import dataclass

import numpy as np

from wispr_lab.audio import RATE

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AsrResult:
    """Transcript plus how long it took and how long the audio was."""

    text: str
    ms: float
    audio_s: float


class Transcriber:
    """Wraps WhisperModel(size, device="cpu", compute_type="int8")."""

    def __init__(self, size: str = "base", beam_size: int = 1, model=None, device: str = "cpu") -> None:
        if model is None:
            from faster_whisper import WhisperModel

            log.info("loading whisper model '%s' (int8, %s)", size, device)
            model = WhisperModel(size, device=device, compute_type="int8")
        self._model = model
        self.size, self.beam_size, self.device = size, beam_size, device

    def transcribe(self, audio: np.ndarray, beam_size: int | None = None) -> AsrResult:
        """Transcribe a float32 array (16 kHz, -1..1)."""
        if audio.dtype != np.float32:
            raise TypeError(f"expected float32 audio, got {audio.dtype}")
        t0 = time.perf_counter()
        segments, _ = self._model.transcribe(
            audio, beam_size=beam_size or self.beam_size, language="en"
        )
        # segments is a generator: the decoding work happens while we join it,
        # so the join has to stay inside the timed region.
        text = " ".join(s.text.strip() for s in segments).strip()
        ms = (time.perf_counter() - t0) * 1000
        log.debug("asr %.0f ms for %.2f s of audio: %r", ms, len(audio) / RATE, text)
        return AsrResult(text=text, ms=ms, audio_s=len(audio) / RATE)

    def warm_up(self) -> None:
        """Run one second of silence so the first real call is not slow."""
        self.transcribe(np.zeros(RATE, dtype=np.float32))
