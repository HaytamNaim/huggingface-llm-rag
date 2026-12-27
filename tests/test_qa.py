import numpy as np

from hf_nlp.qa import best_span


def test_picks_most_likely_span():
    start, end, score = best_span(np.array([0.1, 0.8, 0.1]), np.array([0.1, 0.2, 0.7]))
    assert (start, end) == (1, 2)
    assert np.isclose(score, 0.56)


def test_end_never_precedes_start():
    start, end, _ = best_span(np.array([0.1, 0.0, 0.9]), np.array([0.9, 0.0, 0.1]))
    assert start <= end


def test_span_length_is_limited():
    start, end, _ = best_span(np.array([0.9, 0.0, 0.1]), np.array([0.1, 0.0, 0.9]), max_tokens=2)
    assert end - start < 2
