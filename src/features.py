"""Data loading, features and scoring for the NASA C-MAPSS engine data."""
import numpy as np
import pandas as pd

# 26 columns: engine id, cycle, 3 operating settings, 21 sensors
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "setting1", "setting2", "setting3"] + SENSORS

# Short names, assuming the sensors follow the order of Table 2 in Saxena et al. (2008)
SENSOR_NAMES = dict(zip(SENSORS, [
    "T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30",
    "phi", "NRf", "NRc", "BPR", "farB", "htBleed", "Nf_dmd", "PCNfR_dmd", "W31", "W32",
]))


def load_data(path):
    """Read one space-separated C-MAPSS file."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)


def useful_sensors(train, min_unique=3):
    """Drop sensors that are constant (or nearly constant) in the training data."""
    return [s for s in SENSORS if train[s].nunique() >= min_unique]


def add_rul(df, cap=125):
    """Remaining useful life for run-to-failure data.

    RUL is capped because a healthy engine shows no wear signal yet, so the
    model should not be asked to tell 250 cycles left from 180 cycles left.
    """
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    return df.assign(rul=(last_cycle - df["cycle"]).clip(upper=cap))


def rolling_mean_naive(x, window):
    """Mean of the last `window` values. O(n * window) time."""
    return np.array([np.mean(x[max(0, i - window + 1): i + 1]) for i in range(len(x))])


def rolling_mean(x, window):
    """Same result in O(n) time: add the new value, subtract the one that left."""
    out = np.empty(len(x))
    total = 0.0
    for i, value in enumerate(x):
        total += value
        if i >= window:
            total -= x[i - window]
        out[i] = total / min(i + 1, window)
    return out


def rolling_slope(x, window):
    """Least-squares slope over the last `window` values, in O(n) time.

    Keeps two running sums: sum(y) and sum(position * y).
    """
    out = np.zeros(len(x))
    sum_y = sum_iy = 0.0
    for i, value in enumerate(x):
        sum_y += value
        sum_iy += i * value
        if i >= window:
            sum_y -= x[i - window]
            sum_iy -= (i - window) * x[i - window]
        m = min(i + 1, window)
        if m > 1:
            start = i - m + 1
            sum_p = m * (m - 1) / 2                    # positions 0 .. m-1
            sum_pp = (m - 1) * m * (2 * m - 1) / 6
            sum_py = sum_iy - start * sum_y
            out[i] = (m * sum_py - sum_p * sum_y) / (m * sum_pp - sum_p ** 2)
    return out


def make_features(df, sensors, window=30):
    """Current value, rolling mean and rolling trend of each sensor, per engine.

    Only past and present cycles are used, so no future information leaks in.
    `df` must be sorted by unit and cycle.
    """
    parts = []
    for _, engine in df.groupby("unit", sort=False):
        columns = {"cycle": engine["cycle"].to_numpy()}
        for s in sensors:
            x = engine[s].to_numpy(dtype=float)
            columns[s] = x
            columns[f"{s}_mean"] = rolling_mean(x, window)
            columns[f"{s}_slope"] = rolling_slope(x, window)
        parts.append(pd.DataFrame(columns, index=engine.index))
    return pd.concat(parts)


def phm_score(true_rul, predicted_rul):
    """Asymmetric score from the PHM08 challenge (lower is better).

    Predicting too much life left (late warning) costs more than too little.
    Note: the paper prints a1=10 for early and a2=13 for late, which contradicts
    its own text. This uses 13 for early and 10 for late, which matches the text.
    """
    d = np.asarray(predicted_rul, dtype=float) - np.asarray(true_rul, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13), np.exp(d / 10)) - 1))
