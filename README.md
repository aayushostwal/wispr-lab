# wispr-lab

A push-to-talk dictation app for macOS, built in small pieces. Hold a key, speak, release, and the cleaned-up text is pasted into whatever app has focus. The speech is transcribed on your machine with faster-whisper; only the transcript goes to an LLM for cleanup. This is the companion repo for the article "Build Your Own Wispr Flow: a push-to-talk dictation app on a Mac". It includes the benchmarks used for the article's numbers.

## Architecture

Six stages, one module each in `src/wispr_lab/`:

1. **Hotkey** (`hotkey.py`): pynput listens for the push-to-talk key. Default is right Option (`alt_r`).
2. **Capture** (`audio.py`): sounddevice records 16 kHz mono int16 in 512-sample (32 ms) blocks.
3. **Speech detection** (`vad.py`): Silero VAD cuts the stream into speech segments. `Segmenter` emits a segment when the VAD reports an end of speech, and `flush()` returns the unfinished tail when the key is released.
4. **Transcription** (`asr.py`, `pipeline.py`): faster-whisper on the CPU, int8, beam size 1. While the key is held, finished segments are transcribed on a worker thread. On release only the last piece is transcribed, and the texts are joined in order.
5. **Cleanup** (`cleanup.py`, `context.py`): an LLM removes fillers, fixes punctuation and keeps the last version of a self-correction. A word list and a style line are added to the prompt. Two backends are available, and if either one fails the raw transcript is used.
6. **Insert** (`insert.py`): save the clipboard, put the text on it, press Cmd+V, restore the clipboard.

`app.py` connects the stages. `log.py` configures logging.

## Install

Requires macOS and Python 3.13. Python 3.14 is not supported: pynput crashes on macOS 26 with it.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The first run downloads the Whisper model and the Silero VAD weights.

For the SDK backend, set `ANTHROPIC_API_KEY`. For the CLI backend you need the `claude` command installed and signed in; no API key is needed.

## Permissions

macOS asks for three permissions for the app that runs Python (usually your terminal), in System Settings > Privacy & Security:

- **Microphone**: to record.
- **Input Monitoring**: to see the push-to-talk key.
- **Accessibility**: to send Cmd+V.

Restart the terminal after granting them. At startup the app checks `keyboard.Listener.IS_TRUSTED` and logs a message if keyboard access is missing.

## Run

```bash
python -m wispr_lab
```

Hold right Option, speak, release. Settings are environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `WISPR_KEY` | `alt_r` | pynput `Key` name, for example `f8` |
| `WISPR_MODEL` | `base` | Whisper size: `tiny`, `base`, `small` |
| `WISPR_BACKEND` | `sdk` | `sdk` for the Anthropic API, `cli` for `claude -p` |
| `WISPR_LOG_LEVEL` | `INFO` | Python logging level |

## Tests

The tests need no network, no models and no microphone.

```bash
PYTHONPATH=src pytest -q
```

## Benchmarks

Run them from the repository root, on an idle machine. Each script prints the chip, macOS version, Python and library versions first. If the 1-minute load average is above 3 it prints "machine is busy, results would be noisy" and exits without timing anything. Results are written as JSON to `bench/results/`.

```bash
python -m bench.make_audio                              # builds bench/data/long.wav (needs `say` and ffmpeg)
python -m bench.bench_asr                               # tiny/base/small x beam 1/5, p50/p95, rough WER
python -m bench.bench_vad                               # per-chunk cost and end-of-speech delay
python -m bench.bench_chunking                          # whole clip vs final segment after release
python -m bench.bench_cleanup --backend sdk --runs 20   # also: --effort, --thinking-disabled
python -m bench.bench_cleanup --backend cli --runs 20
python -m bench.bench_e2e --backend sdk                 # replays clips in real time, adds the stage p50s
```

`bench/data/` holds 20 short clips (`u00.wav` to `u19.wav`, 16 kHz mono) and their scripts in `utterances.py`. The scripts include fillers and self-corrections on purpose, since that is what the cleanup stage handles. `make_audio` regenerates the clips and builds `long.wav`, about 18 seconds of four sentences separated by 800 ms of silence.

Hardware used for the article's numbers: M1 MacBook Air, macOS 26.5.2.

## Results

Measured on 7 December 2026: Apple M1 MacBook Air, macOS 26.5.2, Python 3.13.3, faster-whisper 1.2.1, ctranslate2 4.9.1, silero-vad 6.3. 20 synthetic `say` clips (mean 2.7 s). Times in ms, p50 / p95.

| Stage | p50 | p95 |
|---|---|---|
| Mic block (computed) | 32 | 32 |
| VAD per block | 0.11 | 0.12 |
| VAD end event after last loud sample (500 ms silence setting) | 585 | 598 |
| ASR tiny, beam 1 | 206 | 272 |
| ASR base, beam 1 | 299 | 369 |
| ASR base, beam 5 | 353 | 408 |
| ASR small, beam 1 | 904 | 1,239 |
| ASR small, beam 5 | 1,027 | 1,319 |
| ASR small, beam 1, `--device mps` | 830 | 861 |
| Cleanup, Haiku via `claude -p`: first token | 1,312 | 1,499 |
| Cleanup, Haiku via `claude -p`: total | 1,341 | 1,530 |
| Whole 16.7 s clip after release (base) | 804 | 965 |
| Final segment only after release (base) | 311 | 403 |

End to end (`bench_e2e --backend cli`, sum of p50s: ASR after release 349 + cleanup 1,331 + 50 settle sleep): **1,730 ms**. Wispr's published target is 700 ms at p99.

Rough word error rate on the 20 clips (fillers and number words count as errors): tiny 11.8%, base 9.1%, small 7.6%.

Notes: the cleanup numbers go through headless Claude Code, which adds its own request handling and ran at default effort. They were not measured with the SDK backend. The paste keystroke is not timed. Two ASR runs on the same machine differed by up to about 10%, so treat single digits as noise. Raw JSON for these runs is in `bench/results/`.

## Limitations

- The test audio is synthetic, made with macOS `say`. Real voices, accents and noisy rooms will behave differently.
- English only. The transcriber is set to `language="en"`.
- faster-whisper runs on the CPU. No GPU or Neural Engine path is used.
- Accuracy is not benchmarked beyond a rough word error rate against the spoken script. Fillers and number words (for example "four hundred and twenty" against "$420") count as errors.
- Insert restores only text clipboards. An image or file on the clipboard is lost.
- The CLI backend pays process start-up on every call, so it is slower than the SDK backend.

## License

MIT. See `LICENSE`.
