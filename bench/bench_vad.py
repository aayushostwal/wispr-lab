"""VAD cost per chunk, and the delay from the last loud sample to the 'end' event.

    python -m bench.bench_vad
"""

import time

import numpy as np

from bench.common import DATA, format_table, save_results, start
from bench.data.utterances import UTTS
from wispr_lab.audio import BLOCK, RATE, int16_to_float32, read_wav
from wispr_lab.metrics import percentile
from wispr_lab.vad import silero_vad

MIN_SILENCE_MS = 500
LOUD = 300  # int16 amplitude that counts as speech when finding the true end


def measure_clip(vad, pcm: np.ndarray) -> tuple[list[float], float | None]:
    """Return per-chunk costs (ms) and ms from last loud sample to the end event."""
    reset = getattr(vad, "reset", None)
    if reset:
        reset()
    true_end = int(np.where(np.abs(pcm) > LOUD)[0][-1])
    x = int16_to_float32(np.concatenate([pcm, np.zeros(2 * RATE, dtype=np.int16)]))
    costs, wait = [], None
    for s in range(0, len(x) - BLOCK + 1, BLOCK):
        t0 = time.perf_counter()
        event = vad(x[s:s + BLOCK])
        costs.append((time.perf_counter() - t0) * 1000)
        if event and "end" in event:
            wait = (s + BLOCK - true_end) / (RATE / 1000)
            break
    return costs, wait


def main() -> None:
    """Run the benchmark."""
    info = start("VAD benchmark")
    vad = silero_vad(min_silence_ms=MIN_SILENCE_MS)
    costs, waits = [], []
    for i in range(len(UTTS)):
        c, w = measure_clip(vad, read_wav(DATA / f"u{i:02d}.wav"))
        costs += c
        if w is not None:
            waits.append(w)
    rows = [["per-chunk cost (ms)", f"{percentile(costs, 50):.2f}", f"{percentile(costs, 95):.2f}"],
            [f"last loud sample to end event, min_silence={MIN_SILENCE_MS} ms",
             f"{percentile(waits, 50):.0f}", f"{percentile(waits, 95):.0f}"]]
    print(format_table(["measure", "p50", "p95"], rows))
    print(f"end event fired on {len(waits)} of {len(UTTS)} clips")
    save_results("vad", {"machine": info, "chunk_ms_p50": percentile(costs, 50),
                         "chunk_ms_p95": percentile(costs, 95),
                         "end_wait_ms": waits, "min_silence_ms": MIN_SILENCE_MS})


if __name__ == "__main__":
    main()
