"""Cleanup latency for the SDK and CLI backends.

    python -m bench.bench_cleanup --backend sdk --runs 20 --effort low
    python -m bench.bench_cleanup --backend sdk --thinking-disabled
    python -m bench.bench_cleanup --backend cli

Each run cleans one of the 20 raw scripts in utterances.py. One warm-up call is not
counted. Runs that fell back to the raw text are counted and left out of the timings.
"""

import argparse

from bench.common import format_table, save_results, start
from bench.data.utterances import UTTS
from wispr_lab.cleanup import SYSTEM, AnthropicSDKCleaner, ClaudeCLICleaner, Cleaner
from wispr_lab.context import build_system
from wispr_lab.metrics import percentile


def build(args: argparse.Namespace) -> Cleaner:
    """Create the requested cleaner."""
    system = build_system(SYSTEM) if args.with_context else SYSTEM
    if args.backend == "cli":
        return ClaudeCLICleaner(system=system)
    effort = None if args.effort == "none" else args.effort
    return AnthropicSDKCleaner(system=system, effort=effort, thinking_disabled=args.thinking_disabled)


def summarize(results: list) -> dict:
    """Percentiles over the runs that did not fall back."""
    ok = [r for r in results if not r.fell_back]
    if not ok:
        return {"ok": 0, "fallbacks": len(results)}
    ttft = [r.ttft_ms for r in ok if r.ttft_ms is not None]
    total = [r.total_ms for r in ok if r.total_ms is not None]
    return {"ok": len(ok), "fallbacks": len(results) - len(ok),
            "ttft_p50": percentile(ttft, 50) if ttft else None,
            "ttft_p95": percentile(ttft, 95) if ttft else None,
            "total_p50": percentile(total, 50), "total_p95": percentile(total, 95),
            "output_tokens_mean": _mean([r.output_tokens for r in ok]),
            "thinking_tokens_mean": _mean([r.thinking_tokens for r in ok])}


def _mean(values: list) -> float | None:
    """Mean of the values that were reported; None if the backend reported none."""
    got = [v for v in values if v is not None]
    return sum(got) / len(got) if got else None


def fmt(v) -> str:
    """Format a number or a missing value."""
    return "-" if v is None else f"{v:.0f}"


def main() -> None:
    """Run the benchmark."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["sdk", "cli"], default="sdk")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--effort", choices=["low", "medium", "high", "none"], default="low",
                    help="SDK only; 'none' sends no effort setting")
    ap.add_argument("--thinking-disabled", action="store_true", help="SDK only; overrides --effort")
    ap.add_argument("--with-context", action="store_true", help="add the dictionary and style lines")
    args = ap.parse_args()
    info = start("Cleanup benchmark")
    cleaner = build(args)
    cleaner.clean(UTTS[0])  # warm-up
    results = [cleaner.clean(UTTS[i % len(UTTS)]) for i in range(args.runs)]
    s = summarize(results)
    if not s["ok"]:
        print(f"all {s['fallbacks']} runs fell back to the raw text; check the log above")
        return
    rows = [["TTFT ms", fmt(s["ttft_p50"]), fmt(s["ttft_p95"])],
            ["total ms", fmt(s["total_p50"]), fmt(s["total_p95"])]]
    print(format_table([f"{args.backend} backend", "p50", "p95"], rows))
    out_t, think_t = s["output_tokens_mean"], s["thinking_tokens_mean"]
    print(f"mean output tokens {'-' if out_t is None else f'{out_t:.1f}'}, mean thinking tokens "
          f"{'-' if think_t is None else f'{think_t:.1f}'}, fallbacks {s['fallbacks']}")
    save_results(f"cleanup-{args.backend}", {"machine": info, "options": vars(args), "summary": s,
                                              "runs": [r.__dict__ for r in results]})


if __name__ == "__main__":
    main()
