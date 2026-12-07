"""Microphone capture and WAV helpers. Audio is 16 kHz mono int16 in 512-sample blocks."""

import logging
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

RATE = 16_000
BLOCK = 512  # 32 ms, the block size Silero VAD expects at 16 kHz

BlockCallback = Callable[[np.ndarray], None]


def int16_to_float32(block: np.ndarray) -> np.ndarray:
    """Scale int16 samples to float32 in -1..1."""
    return block.astype(np.float32) / 32768.0


def read_wav(path: str | Path) -> np.ndarray:
    """Read a 16 kHz mono 16-bit WAV file into an int16 array."""
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit WAV")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def write_wav(path: str | Path, pcm: np.ndarray) -> None:
    """Write int16 samples as a 16 kHz mono WAV file."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.astype(np.int16).tobytes())


class Microphone:
    """Wraps a sounddevice InputStream that delivers int16 blocks to a callback."""

    def __init__(self, on_block: BlockCallback) -> None:
        self._on_block = on_block
        self._stream = None

    def _callback(self, indata, frames, time_info, status) -> None:
        if status:
            log.warning("audio stream status: %s", status)
        self._on_block(indata[:, 0].copy())

    def start(self) -> None:
        """Open the input stream. Raises if the microphone is unavailable."""
        import sounddevice as sd

        self._stream = sd.InputStream(
            samplerate=RATE, channels=1, dtype="int16",
            blocksize=BLOCK, latency="low", callback=self._callback,
        )
        self._stream.start()
        log.info("microphone open: %d Hz, %d-sample blocks", RATE, BLOCK)

    def stop(self) -> None:
        """Close the input stream."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
