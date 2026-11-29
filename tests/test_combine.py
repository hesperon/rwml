import numpy as np
import pytest

from rwml import combine


def test_equal_and_weighted_average():
    a, b = np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])
    assert np.array_equal(combine(a, b), [2.0, 2.0, 2.0])
    assert np.allclose(combine(a, b, weights=[3, 1]), 0.75 * a + 0.25 * b)
    assert np.array_equal(a, [1.0, 2.0, 3.0])  # inputs unchanged


def test_bad_inputs():
    with pytest.raises(ValueError):
        combine(np.ones(3))
    with pytest.raises(ValueError):
        combine(np.ones(3), np.ones(4))
    with pytest.raises(ValueError):
        combine(np.ones(3), np.array([1.0, np.nan, 1.0]))
    with pytest.raises(ValueError):
        combine(np.ones(3), np.ones(3), weights=[1, -1])
