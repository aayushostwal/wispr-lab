import threading

from tests.conftest import FakeVad, int16_blocks
from wispr_lab.asr import AsrResult
from wispr_lab.audio import BLOCK
from wispr_lab.pipeline import PushToTalkSession
from wispr_lab.vad import Segmenter


class FakeAsr:
    """Returns scripted texts in call order and records (length, thread name)."""

    def __init__(self, texts):
        self.texts, self.calls = texts, []

    def transcribe(self, audio):
        self.calls.append((len(audio), threading.current_thread().name))
        return AsrResult(self.texts.pop(0), 1.0, len(audio) / 16000)


def make_session(events, texts):
    asr = FakeAsr(texts)
    return PushToTalkSession(asr, Segmenter(FakeVad(events))), asr


def feed_all(session, n):
    for b in int16_blocks(n):
        session.feed(b)


def test_texts_are_joined_in_order_with_tail_last():
    events = {0: {"start": 0}, 2: {"end": 3 * BLOCK},
              5: {"start": 5 * BLOCK}, 7: {"end": 8 * BLOCK},
              10: {"start": 10 * BLOCK}}
    session, asr = make_session(events, ["one", "two", "three"])
    session.start()
    feed_all(session, 13)
    result = session.stop()
    assert result.text == "one two three"
    assert result.timings.segments_during_hold == 2


def test_background_segments_use_worker_thread_and_tail_runs_after_release():
    events = {0: {"start": 0}, 2: {"end": 3 * BLOCK}, 6: {"start": 6 * BLOCK}}
    session, asr = make_session(events, ["first", "last"])
    session.start()
    feed_all(session, 9)
    assert len(asr.calls) <= 1                      # nothing but the finished segment so far
    result = session.stop()
    assert [name for _, name in asr.calls] == ["asr-worker", "MainThread"]
    assert asr.calls[1][0] == 3 * BLOCK             # the tail is only the last piece
    assert result.text == "first last"


def test_only_tail_is_transcribed_after_release_when_earlier_work_is_done():
    events = {0: {"start": 0}, 1: {"end": 2 * BLOCK}, 4: {"start": 4 * BLOCK}}
    session, asr = make_session(events, ["a", "b"])
    session.start()
    feed_all(session, 8)
    session.stop()
    assert len(asr.calls) == 2                      # one background, one tail: no re-run


def test_no_speech_gives_empty_text_and_no_asr_calls():
    session, asr = make_session({}, [])
    session.start()
    feed_all(session, 5)
    result = session.stop()
    assert result.text == "" and asr.calls == []


def test_session_can_be_reused():
    session, asr = make_session({0: {"start": 0}}, ["x", "y"])
    for expected in ["x", "y"]:
        session.start()
        session.feed(int16_blocks(1)[0])
        assert session.stop().text == expected
