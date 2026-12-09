import numpy as np
import pandas as pd

from src.features import (make_features, phm_score, rolling_mean,
                          rolling_mean_naive, rolling_slope)


def signal(n=120):
    rng = np.random.default_rng(0)
    return 600 + np.cumsum(rng.normal(size=n))


def test_fast_rolling_mean_matches_naive():
    x = signal()
    np.testing.assert_allclose(rolling_mean(x, 30), rolling_mean_naive(x, 30))


def test_rolling_slope_matches_polyfit():
    x, window = signal(), 30
    slope = rolling_slope(x, window)
    for i in range(1, len(x)):
        y = x[max(0, i - window + 1): i + 1]
        assert np.isclose(slope[i], np.polyfit(np.arange(len(y)), y, 1)[0])


def test_features_do_not_use_the_future():
    df = pd.DataFrame({"unit": 1, "cycle": np.arange(1, 121), "s2": signal()})
    full = make_features(df, ["s2"], window=30)
    cut = make_features(df.iloc[:50], ["s2"], window=30)
    pd.testing.assert_frame_equal(full.iloc[:50], cut)


def test_late_predictions_cost_more_than_early():
    assert phm_score([50], [50]) == 0
    assert phm_score([50], [70]) > phm_score([50], [30])
