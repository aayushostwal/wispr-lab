"""End to end: replay each clip in real time, then add up the stage medians.

    python -m bench.bench_e2e [--backend sdk|cli] [--model base] [--limit 20]

Each clip is fed in 32 ms blocks at real-time speed, followed by a short pause, then
the key is "released". Insert is not run (it needs keyboard access); only its pre-paste settle sleep
(50 ms) is added to the total. The 150 ms sleep after the paste is not on the user's wait.
"""

import argparse
import time

import numpy as np

from bench.common import DATA, format_table, save_results, start
from bench.data.utterances import UTTS
from wispr_lab.asr import Transcriber
from wispr_lab.audio import BLOCK, RATE, read_wav
from wispr_lab.cleanup import SYSTEM, make_cleaner
from wispr_lab.insert import SETTLE_S
from wispr_lab.metrics import percentile
from wispr_lab.pipeline import PushToTalkSession
from wispr_lab.vad import Segmenter


def replay(session: PushToTalkSession, pcm: np.ndarray, tail_ms: int):
    """Feed a clip at real-time speed, plus tail_ms of silence, then release."""
    padded = np.concatenate([pcm, np.zeros(tail_ms * RATE // 1000, dtype=np.int16)])
    session.start()
    t0 = time.perf_counter()
    for n, s in enumerate(range(0, len(padded) - BLOCK + 1, BLOCK), 1):
        session.feed(padded[s:s + BLOCK])
        wait = t0 + n * BLOCK / RATE - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
    return session.stop()


def main() -> None:
    """Run the benchmark."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["sdk", "cli"], default="sdk")
    ap.add_argument("--model", default="base")
    ap.add_argument("--limit", type=int, default=len(UTTS))
    ap.add_argument("--tail-ms", type=int, default=300, help="silence before release")
    args = ap.parse_args()
    info = start("End-to-end benchmark")
    asr = Transcriber(args.model)
    asr.warm_up()
    session = PushToTalkSession(asr, Segmenter())
    cleaner = make_cleaner(args.backend, SYSTEM)
    vad_chunk, flush, wait, tail, release, clean = [], [], [], [], [], []
    for i in range(args.limit):
        res = replay(session, read_wav(DATA / f"u{i:02d}.wav"), args.tail_ms)
        t = res.timings
        vad_chunk += t.vad_chunk_ms
        flush.append(t.flush_ms)
        wait.append(t.worker_wait_ms)
        tail.append(t.tail_asr_ms)
        release.append(t.release_to_text_ms)
        out = cleaner.clean(res.text)
        if not out.fell_back and out.total_ms is not None:
            clean.append(out.total_ms)
    insert_ms = SETTLE_S * 1000  # the PASTE_S sleep runs after the text has already appeared
    p50 = {"vad per chunk": percentile(vad_chunk, 50), "flush on release": percentile(flush, 50),
           "wait for background ASR": percentile(wait, 50), "final segment ASR": percentile(tail, 50),
           "release to raw text": percentile(release, 50),
           "cleanup total": percentile(clean, 50) if clean else float("nan"),
           "insert (settle sleep)": insert_ms}
    p95 = {"release to raw text": percentile(release, 95),
           "cleanup total": percentile(clean, 95) if clean else float("nan")}
    print(format_table(["stage", "p50 ms"], [[k, f"{v:.1f}"] for k, v in p50.items()]))
    print(f"p95: release to raw text {p95['release to raw text']:.0f} ms, cleanup total {p95['cleanup total']:.0f} ms")
    total = p50["release to raw text"] + p50["cleanup total"] + insert_ms
    print(f"release to inserted text, sum of p50s: {total:.0f} ms (cleanup runs that did not fall back: {len(clean)})")
    save_results("e2e", {"machine": info, "options": vars(args), "stage_p50_ms": p50, "stage_p95_ms": p95, "sum_p50_ms": total, "backend": args.backend})


if __name__ == "__main__":
    main()
