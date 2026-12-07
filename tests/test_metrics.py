import numpy as np
import pytest

from wispr_lab.metrics import percentile, wer


def test_wer_identical_is_zero():
    assert wer("the cat sat", "The cat sat.") == 0.0


def test_wer_counts_substitution_insertion_deletion():
    assert wer("a b c d", "a x c d") == 0.25
    assert wer("a b c d", "a b c d e") == 0.25
    assert wer("a b c d", "a b d") == 0.25


def test_wer_empty_cases():
    assert wer("", "") == 0.0
    assert wer("", "word") == 1.0
    assert wer("one two", "") == 1.0


@pytest.mark.parametrize("q", [0, 25, 50, 95, 100])
def test_percentile_matches_numpy(q):
    data = [5.0, 1.0, 9.0, 3.0, 7.0, 2.0]
    assert percentile(data, q) == pytest.approx(float(np.percentile(data, q)))


def test_percentile_single_value_and_empty():
    assert percentile([4.0], 95) == 4.0
    with pytest.raises(ValueError):
        percentile([], 50)
