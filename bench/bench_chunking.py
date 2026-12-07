"""Whole clip vs final segment only: what the user waits for after releasing the key.

    python -m bench.bench_chunking [--size base] [--repeats 20]

Needs bench/data/long.wav (run `python -m bench.make_audio`).
"""

import argparse

import numpy as np

from bench.common import DATA, format_table, save_results, start
from wispr_lab.asr import Transcriber
from wispr_lab.audio import BLOCK, int16_to_float32, read_wav
from wispr_lab.metrics import percentile
from wispr_lab.vad import Segmenter


def split_segments(audio: np.ndarray) -> list[np.ndarray]:
    """Run the clip through the Segmenter as if the key were released at its end."""
    seg, out = Segmenter(), []
    for s in range(0, len(audio) - BLOCK + 1, BLOCK):
        out += seg.feed(audio[s:s + BLOCK])
    tail = seg.flush()
    return out + ([tail] if tail is not None and len(tail) else [])


def main() -> None:
    """Run the benchmark."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--size", default="base")
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()
    info = start("Chunking benchmark")
    audio = int16_to_float32(read_wav(DATA / "long.wav"))
    segments = split_segments(audio)
    final = segments[-1]
    print(f"clip {len(audio) / 16000:.1f} s, {len(segments)} segments, final segment {len(final) / 16000:.1f} s")
    asr = Transcriber(args.size)
    asr.warm_up()
    whole = [asr.transcribe(audio).ms for _ in range(args.repeats)]
    last = [asr.transcribe(final).ms for _ in range(args.repeats)]
    rows = [["whole clip after release", f"{percentile(whole, 50):.0f}", f"{percentile(whole, 95):.0f}"],
            ["final segment only", f"{percentile(last, 50):.0f}", f"{percentile(last, 95):.0f}"]]
    print(format_table(["after release", "p50 ms", "p95 ms"], rows))
    save_results("chunking", {"machine": info, "model": args.size, "segments": len(segments),
                              "whole_ms": whole, "final_ms": last})


if __name__ == "__main__":
    main()
