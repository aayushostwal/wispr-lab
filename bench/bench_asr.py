"""ASR latency by model size and beam width, with a rough word error rate.

    python -m bench.bench_asr [--sizes tiny base small] [--beams 1 5]

The first run of each size downloads the model.
"""

import argparse

from bench.common import DATA, format_table, save_results, start
from bench.data.utterances import UTTS
from wispr_lab.asr import Transcriber
from wispr_lab.audio import int16_to_float32, read_wav
from wispr_lab.metrics import percentile, wer


def run_config(asr: Transcriber, clips: list, beam: int) -> dict:
    """Transcribe every clip once and return timing and WER stats."""
    ms, rtf, wers, texts = [], [], [], []
    for audio, script in zip(clips, UTTS):
        res = asr.transcribe(audio, beam_size=beam)
        ms.append(res.ms)
        rtf.append(res.ms / 1000 / res.audio_s)
        wers.append(wer(script, res.text))
        texts.append(res.text)
    return {"p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95),
            "rtf_p50": percentile(rtf, 50), "wer_mean": sum(wers) / len(wers),
            "texts": texts, "times_ms": ms}


def main() -> None:
    """Run the benchmark."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", nargs="+", default=["tiny", "base", "small"])
    ap.add_argument("--beams", nargs="+", type=int, default=[1, 5])
    ap.add_argument("--device", default="cpu", help="cpu, or mps to try ctranslate2's experimental Apple GPU backend")
    args = ap.parse_args()
    info = start("ASR benchmark")
    clips = [int16_to_float32(read_wav(DATA / f"u{i:02d}.wav")) for i in range(len(UTTS))]
    results, rows = {}, []
    for size in args.sizes:
        asr = Transcriber(size, device=args.device)
        asr.warm_up()
        for beam in args.beams:
            r = run_config(asr, clips, beam)
            results[f"{size}_beam{beam}"] = r
            rows.append([size, beam, f"{r['p50_ms']:.0f}", f"{r['p95_ms']:.0f}",
                         f"{r['rtf_p50']:.2f}", f"{r['wer_mean']:.3f}"])
    print(format_table(["model", "beam", "p50 ms", "p95 ms", "rtf p50", "WER"], rows))
    print("WER is rough: it compares against the spoken script, so fillers and number words count.")
    save_results("asr" if args.device == "cpu" else f"asr-{args.device}", {"machine": info, "device": args.device, "results": results})


if __name__ == "__main__":
    main()
