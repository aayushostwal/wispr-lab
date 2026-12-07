"""Build the test clips with macOS `say` and ffmpeg. Needs both tools on PATH.

    python -m bench.make_audio [--voice Samantha]

Writes bench/data/uNN.wav for each script in utterances.py and long.wav, a dictation
of four sentences separated by 800 ms of silence.
"""

import argparse
import subprocess
import tempfile
from pathlib import Path

from bench.common import DATA
from bench.data.utterances import LONG_SENTENCES, UTTS

SILENCE = " [[slnc 800]] "


def synthesize(text: str, out: Path, voice: str) -> None:
    """Speak `text` and convert it to a 16 kHz mono 16-bit WAV."""
    with tempfile.TemporaryDirectory() as tmp:
        aiff = Path(tmp) / "clip.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff),
                        "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(out)], check=True)


def main() -> None:
    """Generate all clips."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--voice", default="Samantha")
    ap.add_argument("--only-long", action="store_true", help="skip the 20 short clips")
    args = ap.parse_args()
    if not args.only_long:
        for i, text in enumerate(UTTS):
            synthesize(text, DATA / f"u{i:02d}.wav", args.voice)
            print(f"u{i:02d}.wav")
    synthesize(SILENCE.join(LONG_SENTENCES), DATA / "long.wav", args.voice)
    print("long.wav")


if __name__ == "__main__":
    main()
