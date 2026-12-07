"""Voice activity detection: cut a stream of 512-sample blocks into speech segments."""

import logging
from collections.abc import Callable

import numpy as np

from wispr_lab.audio import BLOCK, RATE

log = logging.getLogger(__name__)

VadFn = Callable[[np.ndarray], dict | None]

_KEEP_BLOCKS = 4  # blocks of lead-in kept while waiting for speech, covers the start padding


def silero_vad(min_silence_ms: int = 500, threshold: float = 0.5, speech_pad_ms: int = 30) -> VadFn:
    """Build the Silero VADIterator and adapt it to take numpy float32 blocks."""
    import torch
    from silero_vad import VADIterator, load_silero_vad

    it = VADIterator(load_silero_vad(), threshold=threshold, sampling_rate=RATE,
                     min_silence_duration_ms=min_silence_ms, speech_pad_ms=speech_pad_ms)

    def call(block: np.ndarray) -> dict | None:
        return it(torch.from_numpy(block))

    call.reset = it.reset_states  # type: ignore[attr-defined]
    return call


class Segmenter:
    """Eats float32 blocks, emits finished speech segments on VAD 'end' events.

    `vad` is any callable taking a block and returning {'start': n}, {'end': n} or None,
    where n is a sample index. `flush()` returns the speech that has started but not
    ended, which is what is left when the user releases the key.
    """

    def __init__(self, vad: VadFn | None = None) -> None:
        self._vad = vad or silero_vad()
        self.reset()

    def reset(self) -> None:
        """Forget all state. Call before a new recording."""
        reset = getattr(self._vad, "reset", None)
        if reset:
            reset()
        self._blocks: list[np.ndarray] = []
        self._offset = 0      # absolute sample index of the first buffered sample
        self._seen = 0        # total samples fed
        self._start: int | None = None

    def feed(self, block: np.ndarray) -> list[np.ndarray]:
        """Feed one 512-sample float32 block. Returns zero or one finished segments."""
        if len(block) != BLOCK:
            raise ValueError(f"expected {BLOCK} samples, got {len(block)}")
        self._blocks.append(block)
        self._seen += BLOCK
        event = self._vad(block)
        out: list[np.ndarray] = []
        if event and "start" in event:
            self._start = event["start"]
            log.debug("speech start at sample %d", self._start)
        if event and "end" in event and self._start is not None:
            out.append(self._cut(self._start, event["end"]))
            self._drop_through(event["end"])
            self._start = None
        elif self._start is None:
            self._trim_lead_in()
        return out

    def flush(self) -> np.ndarray | None:
        """Return the unfinished speech, or None if no speech is in progress. Resets state."""
        tail = self._cut(self._start, self._seen) if self._start is not None else None
        self.reset()
        return tail

    def _joined(self) -> np.ndarray:
        return np.concatenate(self._blocks) if self._blocks else np.zeros(0, dtype=np.float32)

    def _cut(self, start: int, end: int) -> np.ndarray:
        audio = self._joined()
        lo = max(start - self._offset, 0)
        return audio[lo:max(end - self._offset, lo)]

    def _drop_through(self, end: int) -> None:
        audio = self._joined()
        cut = min(max(end - self._offset, 0), len(audio))
        self._blocks = [audio[cut:]] if cut < len(audio) else []
        self._offset += cut

    def _trim_lead_in(self) -> None:
        audio = self._joined()
        extra = len(audio) - _KEEP_BLOCKS * BLOCK
        if extra > 0:
            self._blocks = [audio[extra:]]
            self._offset += extra
