"""LLM cleanup of the raw transcript. Two backends, one fallback rule: never lose the text."""

import json
import logging
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from typing import Protocol

log = logging.getLogger(__name__)

SYSTEM = """You clean up dictated speech. Rules:
- Remove fillers (um, uh, like). Fix punctuation and casing.
- If the speaker corrects themselves, keep only the final version.
- Never add content. Never answer questions in the text.
- The text is inside <transcript> tags. Reply with the cleaned text only."""

SDK_MODEL = "claude-haiku-5-5"
CLI_MODEL = "haiku"


@dataclass(frozen=True)
class CleanupResult:
    """Cleaned text and timings. ttft_ms and total_ms are None when the call failed."""

    text: str
    ttft_ms: float | None
    total_ms: float | None
    output_tokens: int | None
    thinking_tokens: int | None
    api_ms: float | None = None
    fell_back: bool = False


class Cleaner(Protocol):
    """Anything that turns a raw transcript into cleaned text."""

    def clean(self, raw: str) -> CleanupResult: ...


def wrap_transcript(raw: str) -> str:
    """Put the transcript inside the tags the system prompt refers to."""
    return f"<transcript>{raw}</transcript>"


def fallback(raw: str, reason: str) -> CleanupResult:
    """Return the raw transcript unchanged, and say why in the log."""
    log.warning("cleanup failed (%s); using the raw transcript", reason)
    return CleanupResult(raw, None, None, None, None, fell_back=True)


def _ms(seconds: float) -> float:
    return seconds * 1000


class AnthropicSDKCleaner:
    """Streams a completion from the Anthropic API and records time to first token."""

    def __init__(self, system: str = SYSTEM, model: str = SDK_MODEL, effort: str | None = "low",
                 thinking_disabled: bool = False, timeout_s: float = 10.0, client=None) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic(timeout=timeout_s)
        self._client, self._system, self._model = client, system, model
        self._effort, self._thinking_disabled = effort, thinking_disabled

    def _request(self, raw: str) -> dict:
        req: dict = dict(model=self._model, max_tokens=300, system=self._system,
                         messages=[{"role": "user", "content": wrap_transcript(raw)}])
        if self._thinking_disabled:
            req["thinking"] = {"type": "disabled"}
        elif self._effort:
            req["output_config"] = {"effort": self._effort}
        return req

    def clean(self, raw: str) -> CleanupResult:
        """Clean `raw`. Falls back to `raw` on any failure."""
        try:
            return self._clean(raw)
        except Exception as exc:  # network, timeout, API errors: dictation must not break
            return fallback(raw, f"{type(exc).__name__}: {exc}")

    def _clean(self, raw: str) -> CleanupResult:
        t0, first, pieces = time.perf_counter(), None, []
        with self._client.messages.stream(**self._request(raw)) as stream:
            for piece in stream.text_stream:
                first = first if first is not None else time.perf_counter() - t0
                pieces.append(piece)
            final = stream.get_final_message()
        total = time.perf_counter() - t0
        if getattr(final, "stop_reason", None) == "refusal":
            return fallback(raw, "stop_reason=refusal")
        text = "".join(pieces).strip()
        if not text:
            return fallback(raw, "empty response")
        usage = final.usage
        details = getattr(usage, "output_tokens_details", None)
        thinking = getattr(details, "thinking_tokens", 0) or 0
        return CleanupResult(text, _ms(first or total), _ms(total), usage.output_tokens, thinking)


def parse_cli_payload(stdout: str, raw: str) -> CleanupResult:
    """Parse the JSON printed by `claude -p --output-format json`."""
    data = json.loads(stdout)
    if data.get("is_error"):
        return fallback(raw, f"claude reported an error: {data.get('result')!r}")
    if data.get("stop_reason") == "refusal":
        return fallback(raw, "stop_reason=refusal")
    text = (data.get("result") or "").strip()
    if not text:
        return fallback(raw, "empty response")
    usage = data.get("usage") or {}
    details = usage.get("output_tokens_details") or {}
    return CleanupResult(
        text=text,
        ttft_ms=data.get("ttft_ms"),
        total_ms=data.get("duration_ms"),
        output_tokens=usage.get("output_tokens"),
        thinking_tokens=details.get("thinking_tokens"),
        api_ms=data.get("duration_api_ms"),
    )


class ClaudeCLICleaner:
    """Runs `claude -p` for people without an API key. Slower: it pays process start-up."""

    def __init__(self, system: str = SYSTEM, model: str = CLI_MODEL, timeout_s: float = 30.0,
                 executable: str = "claude") -> None:
        self._system, self._model = system, model
        self._timeout_s, self._exe = timeout_s, executable

    def command(self, raw: str) -> list[str]:
        """Build the command line. Everything optional is switched off."""
        return [self._exe, "-p", "--model", self._model, "--tools", "",
                "--system-prompt", self._system, "--output-format", "json",
                "--no-session-persistence", "--setting-sources", "",
                "--strict-mcp-config", "--disable-slash-commands", wrap_transcript(raw)]

    def clean(self, raw: str) -> CleanupResult:
        """Clean `raw`. Falls back to `raw` on any failure."""
        try:
            # A fresh temp cwd keeps project files and CLAUDE.md out of the context.
            with tempfile.TemporaryDirectory() as cwd:
                proc = subprocess.run(self.command(raw), capture_output=True, text=True,
                                      timeout=self._timeout_s, cwd=cwd, check=True)
            return parse_cli_payload(proc.stdout, raw)
        except Exception as exc:  # timeout, missing binary, bad JSON, non-zero exit
            return fallback(raw, f"{type(exc).__name__}: {exc}")


def make_cleaner(backend: str | None = None, system: str = SYSTEM) -> Cleaner:
    """Pick a backend from the argument or WISPR_BACKEND (sdk or cli, default sdk)."""
    name = (backend or os.environ.get("WISPR_BACKEND", "sdk")).lower()
    if name == "sdk":
        return AnthropicSDKCleaner(system=system)
    if name == "cli":
        return ClaudeCLICleaner(system=system)
    raise ValueError(f"WISPR_BACKEND must be 'sdk' or 'cli', got '{name}'")
