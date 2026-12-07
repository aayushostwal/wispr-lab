import numpy as np
import pytest

from tests.conftest import FakeVad, blocks
from wispr_lab.audio import BLOCK
from wispr_lab.vad import Segmenter


def run(events, n):
    seg, out = Segmenter(FakeVad(events)), []
    for b in blocks(n, 0.0):
        out += seg.feed(b)
    return seg, out


def test_segment_emitted_on_end_event():
    # speech starts at block 2, ends at the end of block 4 (sample 5 * BLOCK)
    seg, out = run({2: {"start": 2 * BLOCK}, 4: {"end": 5 * BLOCK}}, 8)
    assert len(out) == 1
    assert len(out[0]) == 3 * BLOCK
    assert out[0][0] == 2.0 and out[0][-1] == 4.0  # blocks 2..4, values are block indexes
    assert seg.flush() is None


def test_two_segments_in_order():
    events = {1: {"start": BLOCK}, 2: {"end": 3 * BLOCK},
              5: {"start": 5 * BLOCK}, 6: {"end": 7 * BLOCK}}
    _, out = run(events, 9)
    assert [int(s[0]) for s in out] == [1, 5]


def test_flush_returns_unfinished_tail():
    seg, out = run({3: {"start": 3 * BLOCK}}, 6)
    assert out == []
    tail = seg.flush()
    assert len(tail) == 3 * BLOCK
    assert tail[0] == 3.0 and tail[-1] == 5.0


def test_flush_without_speech_is_none():
    seg, _ = run({}, 6)
    assert seg.flush() is None


def test_flush_resets_state():
    vad = FakeVad({0: {"start": 0}})
    seg = Segmenter(vad)
    seg.feed(blocks(1)[0])
    assert seg.flush() is not None
    assert seg.flush() is None
    assert vad.resets >= 2


def test_lead_in_buffer_is_bounded():
    seg, _ = run({}, 200)
    assert sum(len(b) for b in seg._blocks) <= 4 * BLOCK


def test_tail_after_a_segment_keeps_correct_offsets():
    events = {0: {"start": 0}, 1: {"end": 2 * BLOCK}, 10: {"start": 10 * BLOCK}}
    seg, out = run(events, 13)
    assert len(out) == 1
    tail = seg.flush()
    assert len(tail) == 3 * BLOCK and tail[0] == 10.0


def test_wrong_block_size_rejected():
    seg = Segmenter(FakeVad({}))
    with pytest.raises(ValueError):
        seg.feed(np.zeros(100, dtype=np.float32))
