import numpy as np
import pytest

from melman.retargeting.retargeting_solver import RetargetingSolverParams


def test_accepts_positive_parameters():
    params = RetargetingSolverParams(iterations=100, rate=0.05)

    assert params.iterations == 100
    assert params.rate == 0.05


@pytest.mark.parametrize("iterations", [0, -1, 1.5, True])
def test_rejects_invalid_iterations(iterations):
    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        RetargetingSolverParams(iterations=iterations, rate=0.05)


@pytest.mark.parametrize("rate", [0.0, -0.1, np.inf, -np.inf, np.nan])
def test_rejects_invalid_rate(rate):
    with pytest.raises(ValueError, match="rate must be finite and greater than zero"):
        RetargetingSolverParams(iterations=100, rate=rate)
