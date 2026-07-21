import pytest

from triplicate.variance import range_compression, spread, unstable


def test_identical_replicates_have_no_spread():
    result = spread([1.0, 1.0, 1.0])
    assert result.stdev == 0.0
    assert result.range == 0.0
    assert result.cv == 0.0


def test_spread_reports_extremes():
    result = spread([2.0, 14.0, 3.0])
    assert result.minimum == 2.0
    assert result.maximum == 14.0
    assert result.range == 12.0


def test_spread_needs_at_least_two_replicates():
    with pytest.raises(ValueError, match="at least 2"):
        spread([1.0])


def test_cv_is_infinite_at_zero_mean():
    assert spread([-1.0, 1.0]).cv == float("inf")


def test_single_divergent_run_counts_as_unstable():
    # Four tight runs and one outlier: stdev stays smallish, range does not.
    values = [1.0, 1.1, 1.0, 1.05, 12.0]
    assert unstable(values, tolerance=10.0)


def test_tight_replicates_are_stable():
    assert not unstable([1.0, 1.1, 1.05], tolerance=10.0)


def test_compression_detects_regression_to_the_mean():
    # Predictions span 2 kcal/mol while truth spans 10 — the failure mode
    # reported for Boltz-2.
    predicted = [4.0, 5.0, 6.0]
    observed = [0.0, 5.0, 10.0]
    assert range_compression(predicted, observed).ratio == pytest.approx(0.2)


def test_faithful_range_scores_near_one():
    values = [1.0, 5.0, 9.0]
    assert range_compression(values, values).ratio == pytest.approx(1.0)


def test_mismatched_lengths_are_rejected():
    with pytest.raises(ValueError, match="same length"):
        range_compression([1.0, 2.0], [1.0])


def test_flat_ground_truth_is_infinite():
    assert range_compression([1.0, 2.0], [3.0, 3.0]).ratio == float("inf")
