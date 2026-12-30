import numpy as np
import pytest
from numpy.testing import assert_allclose

from StatTools.analysis import (
    analyse_cross_ff,
    analyse_cross_ff_linregress,
    analyse_ff,
    cross_fcn_sloped,
)


@pytest.fixture
def fluctuation_samples():
    scales = np.geomspace(1, 1000, 30)
    values = 10 ** cross_fcn_sloped(
        np.log10(scales), 0, 1.5, 0.65, 1.15, 2, crossover_amount=1
    )
    return np.array([values, values * 1.01]), scales


def test_linear_regression_respects_minimum_window(fluctuation_samples):
    hs, s = fluctuation_samples
    with pytest.raises(ValueError, match="min_window_size=16"):
        analyse_ff(hs, s, 1, min_window_size=16)


def test_linear_regression_matches_direct_call(fluctuation_samples):
    hs, s = fluctuation_samples
    expected, residuals = analyse_cross_ff_linregress(hs, s, 1, min_window_size=12)
    actual, actual_residuals = analyse_ff(
        hs, s, 1, method="LINREGRESS", min_window_size=12
    )
    assert actual == expected
    assert_allclose(actual_residuals, residuals)


def test_nonlinear_regression_respects_slope_bound(fluctuation_samples):
    hs, s = fluctuation_samples
    kwargs = {"max_slope_current": 0.8, "max_ridigity": 4}
    expected, residuals = analyse_cross_ff(hs, s, 1, **kwargs)
    actual, actual_residuals = analyse_ff(hs, s, 1, method="relu_analyse", **kwargs)
    assert all(p.value <= 0.8 + 1e-9 for p in actual.slopes)
    assert actual == expected
    assert_allclose(actual_residuals, residuals)


@pytest.mark.parametrize(
    "method, direct",
    [
        ("linregress", analyse_cross_ff_linregress),
        ("relu_analyse", analyse_cross_ff),
    ],
)
def test_default_options_match_direct_call(fluctuation_samples, method, direct):
    hs, s = fluctuation_samples
    expected, residuals = direct(hs, s, 1)
    actual, actual_residuals = analyse_ff(hs, s, 1, method=method)
    assert actual == expected
    assert_allclose(actual_residuals, residuals)


@pytest.mark.parametrize("method", ["linregress", "relu_analyse"])
def test_unknown_options_are_not_silently_ignored(fluctuation_samples, method):
    hs, s = fluctuation_samples
    with pytest.raises(TypeError, match="unknown_option"):
        analyse_ff(hs, s, 1, method=method, unknown_option=True)
