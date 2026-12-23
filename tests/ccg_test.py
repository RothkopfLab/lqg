import numpy as np
import pytest

from lqg import xcorr


def test_xcorr_identical_signals():
    """Check that identical signals correlate perfectly at lag zero."""
    x = np.array([1.0, 2.0, 3.0, 4.0])
    lags, correls = xcorr(x, x, maxlags=3)

    assert lags[np.argmax(correls)] == 0
    assert np.isclose(correls.max(), 1.0)


def test_xcorr_known_values():
    """Check lags and correlations against a hand-computed example."""
    x = np.array([1.0, 0.0, 0.0])
    y = np.array([0.0, 1.0, 0.0])
    lags, correls = xcorr(x, y, maxlags=None, normed=False)

    assert np.array_equal(lags, [-2, -1, 0, 1, 2])
    assert np.allclose(correls, [0.0, 1.0, 0.0, 0.0, 0.0])


def test_xcorr_invalid_maxlags():
    """Check that invalid maxlags values raise an error."""
    x = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        xcorr(x, x, maxlags=3)
