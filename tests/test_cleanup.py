import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from wispr_lab import cleanup
from wispr_lab.cleanup import (AnthropicSDKCleaner, ClaudeCLICleaner, make_cleaner,
                               parse_cli_payload)

RAW = "um so the meeting is on tuesday"


def fake_client(pieces, stop_reason="end_turn", thinking=0, tokens=12, raises=None):
    """A client whose messages.stream() context manager yields `pieces`."""
    stream = MagicMock()
    stream.text_stream = iter(pieces)
    stream.get_final_message.return_value = SimpleNamespace(
        stop_reason=stop_reason,
        usage=SimpleNamespace(output_tokens=tokens,
                              output_tokens_details=SimpleNamespace(thinking_tokens=thinking)))
    client = MagicMock()
    if raises:
        client.messages.stream.side_effect = raises
    client.messages.stream.return_value.__enter__.return_value = stream
    return client


def test_sdk_success_reads_text_and_usage():
    c = AnthropicSDKCleaner(client=fake_client(["The meeting ", "is on Tuesday."], thinking=3))
    r = c.clean(RAW)
    assert r.text == "The meeting is on Tuesday."
    assert not r.fell_back
    assert (r.output_tokens, r.thinking_tokens) == (12, 3)
    assert r.ttft_ms is not None and r.total_ms >= r.ttft_ms


def test_sdk_request_shape():
    client = fake_client(["ok"])
    AnthropicSDKCleaner(client=client).clean(RAW)
    kw = client.messages.stream.call_args.kwargs
    assert kw["model"] == "claude-haiku-5-5" and kw["max_tokens"] == 300
    assert kw["output_config"] == {"effort": "low"}
    assert kw["messages"][0]["content"] == f"<transcript>{RAW}</transcript>"


def test_sdk_thinking_disabled_option():
    client = fake_client(["ok"])
    AnthropicSDKCleaner(client=client, thinking_disabled=True).clean(RAW)
    kw = client.messages.stream.call_args.kwargs
    assert kw["thinking"] == {"type": "disabled"} and "output_config" not in kw


@pytest.mark.parametrize("client", [
    fake_client([]),                                    # empty
    fake_client(["   "]),                               # whitespace only
    fake_client(["text"], stop_reason="refusal"),       # refusal
    fake_client([], raises=TimeoutError("slow")),       # timeout
    fake_client([], raises=RuntimeError("boom")),       # anything else
], ids=["empty", "blank", "refusal", "timeout", "exception"])
def test_sdk_falls_back_to_raw(client, caplog):
    r = AnthropicSDKCleaner(client=client).clean(RAW)
    assert r.text == RAW and r.fell_back
    assert "using the raw transcript" in caplog.text


PAYLOAD = {
    "type": "result", "is_error": False, "result": "The meeting is on Tuesday.\n",
    "ttft_ms": 640, "duration_ms": 1480, "duration_api_ms": 1320, "stop_reason": "end_turn",
    "usage": {"output_tokens": 9, "output_tokens_details": {"thinking_tokens": 2}},
}


def test_cli_payload_parsing():
    r = parse_cli_payload(json.dumps(PAYLOAD), RAW)
    assert r.text == "The meeting is on Tuesday."
    assert (r.ttft_ms, r.total_ms, r.api_ms) == (640, 1480, 1320)
    assert (r.output_tokens, r.thinking_tokens) == (9, 2)
    assert not r.fell_back


def test_cli_payload_missing_usage_is_tolerated():
    r = parse_cli_payload(json.dumps({"result": "Hi."}), RAW)
    assert r.text == "Hi." and r.output_tokens is None


@pytest.mark.parametrize("payload", [
    {**PAYLOAD, "result": ""},
    {**PAYLOAD, "stop_reason": "refusal"},
    {**PAYLOAD, "is_error": True},
])
def test_cli_payload_fallbacks(payload):
    r = parse_cli_payload(json.dumps(payload), RAW)
    assert r.text == RAW and r.fell_back


def run_cli(monkeypatch, run):
    monkeypatch.setattr(cleanup.subprocess, "run", run)
    return ClaudeCLICleaner().clean(RAW)


def test_cli_cleaner_runs_command_in_temp_cwd(monkeypatch):
    seen = {}

    def run(cmd, **kw):
        seen.update(cmd=cmd, **kw)
        return SimpleNamespace(stdout=json.dumps(PAYLOAD))

    r = run_cli(monkeypatch, run)
    assert r.text == "The meeting is on Tuesday."
    cmd = seen["cmd"]
    assert cmd[:2] == ["claude", "-p"] and cmd[-1] == f"<transcript>{RAW}</transcript>"
    for flag in ["--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands"]:
        assert flag in cmd
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--setting-sources") + 1] == ""
    assert cmd[cmd.index("--system-prompt") + 1] == cleanup.SYSTEM
    assert seen["cwd"] != os.getcwd()


@pytest.mark.parametrize("exc", [
    subprocess.TimeoutExpired("claude", 30),
    FileNotFoundError("claude"),
    subprocess.CalledProcessError(1, "claude"),
])
def test_cli_cleaner_falls_back_on_process_errors(monkeypatch, exc):
    def run(cmd, **kw):
        raise exc

    r = run_cli(monkeypatch, run)
    assert r.text == RAW and r.fell_back


def test_cli_cleaner_falls_back_on_bad_json(monkeypatch):
    r = run_cli(monkeypatch, lambda cmd, **kw: SimpleNamespace(stdout="not json"))
    assert r.text == RAW and r.fell_back


def test_make_cleaner_selects_backend(monkeypatch):
    monkeypatch.setenv("WISPR_BACKEND", "cli")
    assert isinstance(make_cleaner(), ClaudeCLICleaner)
    with pytest.raises(ValueError):
        make_cleaner("nope")
