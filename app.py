"""Streamlit app: engine failure prediction on NASA C-MAPSS (FD001).

Run with:  streamlit run app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from matplotlib.ticker import MaxNLocator
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.features import (SENSOR_NAMES, SENSORS, add_rul, load_data,  # noqa: E402
                          make_features, phm_score, rolling_mean, useful_sensors)

CAP = 125
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.axisbelow": True, "grid.color": "#e8e8e8", "font.size": 9})

st.set_page_config(page_title="Engine failure prediction", layout="wide")


# ---------------------------------------------------------------- helpers
def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def make_xgb():
    return xgb.XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=10, random_state=42)


def show(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def sensor_label(s):
    return f"{SENSOR_NAMES[s]} ({s})"


# ---------------------------------------------------------------- data and models (cached)
@st.cache_data
def load_all():
    train = load_data(ROOT / "data" / "train_FD001.txt")
    test = load_data(ROOT / "data" / "test_FD001.txt")
    true_rul = np.loadtxt(ROOT / "data" / "RUL_FD001.txt")
    return train, test, true_rul


@st.cache_resource(show_spinner="Training XGBoost on the 100 training engines...")
def build_model(window):
    train, test, true_rul = load_all()
    sensors = useful_sensors(train)
    train = add_rul(train, CAP)
    median_life = train.groupby("unit")["cycle"].max().median()

    X = make_features(train, sensors, window)
    model = make_xgb().fit(X, train["rul"])

    test = test.assign(pred=np.clip(model.predict(make_features(test, sensors, window)), 0, CAP))
    last = test.groupby("unit")["cycle"].idxmax()
    final = test.loc[last, ["unit", "cycle", "pred"]].set_index("unit")
    final = final.rename(columns={"cycle": "last_cycle"})
    final["true_rul"] = true_rul                      # file order = engine 1..100
    final["baseline"] = np.clip(median_life - final["last_cycle"], 0, CAP)
    return {"sensors": sensors, "train": train, "X": X, "model": model, "test": test,
            "final": final, "median_life": median_life}


def scores(true, pred):
    true, pred = np.asarray(true), np.asarray(pred)
    return {"RMSE": rmse(true, pred), "MAE": float(np.mean(np.abs(true - pred))),
            "PHM score": phm_score(true, pred)}


@st.cache_data(show_spinner="Fitting the anomaly detector on held-out engines...")
def anomaly_scores():
    """Out-of-fold Isolation Forest scores: each engine is scored by a detector that never saw it."""
    train, _, _ = load_all()
    sensors = useful_sensors(train)
    smooth = pd.DataFrame({s: np.concatenate([rolling_mean(g[s].to_numpy(), 5)
                                              for _, g in train.groupby("unit", sort=False)])
                           for s in sensors})
    score = np.zeros(len(train))
    fold = np.zeros(len(train), dtype=int)
    healthy_scores = {}
    for f, (fit_idx, check_idx) in enumerate(GroupKFold(5).split(smooth, groups=train["unit"])):
        healthy = fit_idx[train["cycle"].to_numpy()[fit_idx] <= 50]
        detector = IsolationForest(n_estimators=200, random_state=42).fit(smooth.iloc[healthy])
        healthy_scores[f] = -detector.score_samples(smooth.iloc[healthy])
        score[check_idx] = -detector.score_samples(smooth.iloc[check_idx])
        fold[check_idx] = f
    return train.assign(score=score, fold=fold), healthy_scores


def find_alerts(quantile, run_length):
    data, healthy_scores = anomaly_scores()
    thresholds = {f: float(np.quantile(v, quantile)) for f, v in healthy_scores.items()}
    rows = []
    for unit, g in data.groupby("unit"):
        threshold = thresholds[int(g["fold"].iloc[0])]
        sustained = (g["score"] > threshold).astype(int).rolling(run_length).sum() == run_length
        first = g.loc[sustained, "cycle"].min()
        rows.append({"unit": unit, "threshold": threshold, "first_alert": first,
                     "failure_cycle": g["cycle"].max(), "warning_cycles": g["cycle"].max() - first})
    return pd.DataFrame(rows).set_index("unit")


@st.cache_data
def shap_table(window):
    """Exact TreeSHAP values from XGBoost itself (pred_contribs), summed per sensor."""
    m = build_model(window)
    contrib = m["model"].get_booster().predict(xgb.DMatrix(m["X"]), pred_contribs=True)[:, :-1]
    per_feature = pd.Series(np.abs(contrib).mean(axis=0), index=m["X"].columns)
    group = ["engine age" if c == "cycle" else SENSOR_NAMES[c.split("_")[0]] for c in per_feature.index]
    return per_feature.groupby(group).sum().sort_values(ascending=False), per_feature.sort_values(ascending=False)


@st.cache_data(show_spinner="Running 5-fold cross-validation with whole engines held out (about a minute)...")
def cross_validation(window):
    m = build_model(window)
    X, train = m["X"], m["train"]
    y, groups, folds = train["rul"], train["unit"], GroupKFold(5)
    models = {
        "Ridge regression": make_pipeline(StandardScaler(), Ridge()),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=10, max_features=0.33,
                                               n_jobs=-1, random_state=42),
        "XGBoost": make_xgb(),
    }
    out = {"Baseline (age only)": rmse(y, np.clip(m["median_life"] - train["cycle"], 0, CAP))}
    for name, model in models.items():
        out[name] = rmse(y, cross_val_predict(model, X, y, groups=groups, cv=folds))
    out["XGBoost without engine age"] = rmse(
        y, cross_val_predict(make_xgb(), X.drop(columns="cycle"), y, groups=groups, cv=folds))
    return out


# ---------------------------------------------------------------- sidebar
train_raw, test_raw, true_rul = load_all()

with st.sidebar:
    st.header("Settings")
    window = st.selectbox("Rolling window (cycles)", [15, 30, 50, 70], index=2,
                          help="Length of the history used for each sensor's rolling mean and trend. "
                               "50 gave the best cross-validation score in the notebook.")
    st.caption("The window changes the model on the Predict RUL, What drives it and Validation tabs. "
               "Early warning does not use it.")
    st.divider()
    st.caption("Data: NASA C-MAPSS FD001, 100 training engines run to failure and 100 test engines "
               "stopped before failure. Simulated jet engines, not diesel.")

model_info = build_model(window)
final = model_info["final"]
test_scores = scores(final["true_rul"], final["pred"])
base_scores = scores(final["true_rul"], final["baseline"])
alerts_default = find_alerts(0.99, 5)

st.title("Engine failure prediction")
st.write("How many operating cycles does an engine have left, and can we warn before it fails? "
         "Built from engine sensor readings over time.")

tab_over, tab_sens, tab_rul, tab_warn, tab_why, tab_val = st.tabs(
    ["Overview", "Sensors", "Predict RUL", "Early warning", "What drives it", "Validation"])

# ---------------------------------------------------------------- overview
with tab_over:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Test error (RMSE)", f"{test_scores['RMSE']:.1f} cycles",
              delta=f"{test_scores['RMSE'] - base_scores['RMSE']:.1f} vs age-only guess",
              delta_color="inverse", help="Root mean squared error of predicted remaining life at the "
                                          "last recorded cycle of each of the 100 test engines.")
    c2.metric("Average miss (MAE)", f"{test_scores['MAE']:.1f} cycles",
              delta=f"{test_scores['MAE'] - base_scores['MAE']:.1f} vs age-only guess", delta_color="inverse")
    c3.metric("Median early warning", f"{alerts_default['warning_cycles'].median():.0f} cycles",
              help="Median number of cycles between the first alert and failure, with the default "
                   "alert settings, on engines the detector never saw.")
    c4.metric("Engines alerted", f"{int(alerts_default['first_alert'].notna().sum())} of {len(alerts_default)}")

    st.subheader("Test result against NASA's true remaining life")
    st.dataframe(pd.DataFrame({"Baseline (age only)": base_scores, "XGBoost": test_scores}).T.style.format(
        {"RMSE": "{:.1f}", "MAE": "{:.1f}", "PHM score": "{:,.0f}"}), width="content")
    st.caption("PHM score punishes predicting too much life (a late warning) more than too little. Lower is better. "
               f"Window: {window} cycles.")

    left, right = st.columns(2)
    with left:
        st.subheader("How it works")
        st.markdown(
            "1. **Drop 7 sensors** that never change.\n"
            f"2. **Target:** remaining useful life, capped at {CAP} cycles.\n"
            f"3. **Features** per sensor: current value, rolling mean and rolling trend over {window} cycles, "
            "using only past data. The rolling code runs in O(n) time.\n"
            "4. **Model:** XGBoost, compared against Ridge, Random Forest and an age-only baseline.\n"
            "5. **Validate by engine**, so no engine appears in both training and validation.\n"
            "6. **Early warning:** an Isolation Forest learns what healthy cycles look like and alerts when "
            "an engine drifts away for several cycles in a row."
        )
    with right:
        st.subheader("Limits")
        st.markdown(
            "- Simulated **jet engine** data, not real engines and not diesel equipment.\n"
            "- One operating condition and one fault type (FD001 only).\n"
            "- Engine age is a strong input because all engines come from one simulated fleet.\n"
            "- Settings were lightly tuned. The early-warning settings were chosen on the training engines, "
            "so treat that result as indicative.\n"
            "- Reference: Saxena, Goebel, Simon and Eklund, *Damage Propagation Modeling for Aircraft "
            "Engine Run-to-Failure Simulation*, PHM08, 2008."
        )

# ---------------------------------------------------------------- sensors
with tab_sens:
    st.write("Each blue line is one training engine, lined up by cycles left before failure. "
             "The orange line is the median. A useful sensor drifts as failure gets closer.")
    kept = model_info["sensors"]
    default = [s for s in ["s11", "s4", "s12", "s7", "s15", "s9"] if s in kept]
    chosen = st.multiselect("Sensors to show (up to 6)", kept, default=default, format_func=sensor_label,
                            max_selections=6)
    if chosen:
        train = model_info["train"]
        to_failure = train.groupby("unit")["cycle"].transform("max") - train["cycle"]
        cols = min(3, len(chosen))
        rows = int(np.ceil(len(chosen) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.6 * rows), sharex=True, squeeze=False)
        for ax, s in zip(axes.flat, chosen):
            for _, g in train.groupby("unit"):
                ax.plot(to_failure[g.index], g[s], color=BLUE, alpha=0.08, linewidth=0.7)
            ax.plot(train[s].groupby(to_failure).median().loc[:250], color=ORANGE, linewidth=2)
            ax.set_title(SENSOR_NAMES[s])
            ax.set_xlim(250, 0)
        for ax in axes.flat[len(chosen):]:
            ax.set_visible(False)
        for ax in axes[-1]:
            ax.set_xlabel("cycles left before failure")
        show(fig)
    dropped = [s for s in SENSORS if s not in kept]
    with st.expander("Sensors dropped because they barely change"):
        st.write(", ".join(sensor_label(s) for s in dropped))
        st.caption("Sensor names assume the column order of Table 2 in the NASA paper.")

# ---------------------------------------------------------------- predict RUL
with tab_rul:
    st.write("Pick a test engine and replay it. At every cycle the model predicts how many cycles are left, "
             "using only what it has seen up to that cycle.")
    unit = st.slider("Test engine", 1, 100, 1)
    row = final.loc[unit]
    error = row["pred"] - row["true_rul"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted RUL at last cycle", f"{row['pred']:.0f} cycles")
    m2.metric("True RUL", f"{row['true_rul']:.0f} cycles")
    m3.metric("Error", f"{error:+.0f} cycles",
              help="Positive: the model predicts more life than the engine has (a late warning). "
                   "Negative: it predicts less (an early warning).")

    left, right = st.columns([3, 2])
    with left:
        engine = model_info["test"].query("unit == @unit")
        true_line = np.minimum(row["true_rul"] + (row["last_cycle"] - engine["cycle"]), CAP)
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        ax.plot(engine["cycle"], true_line, color=GREY, linestyle="--", linewidth=1.5,
                label=f"true RUL (capped at {CAP})")
        ax.plot(engine["cycle"], engine["pred"], color=BLUE, linewidth=2, label="predicted RUL")
        ax.set_ylim(0, 135)
        ax.set_xlabel("cycle")
        ax.set_ylabel("remaining useful life (cycles)")
        ax.set_title(f"Test engine {unit}: last recorded cycle {int(row['last_cycle'])}")
        ax.legend(frameon=False)
        show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        ax.plot([0, 150], [0, 150], color=GREY, linewidth=1, linestyle="--")
        others = final.drop(index=unit)
        ax.scatter(others["true_rul"], others["pred"], color=BLUE, s=20, edgecolor="white", linewidth=0.5,
                   label="other engines")
        ax.scatter([row["true_rul"]], [row["pred"]], color=ORANGE, s=60, edgecolor="white", linewidth=0.8,
                   zorder=3, label=f"engine {unit}")
        ax.set_xlabel("true RUL (cycles)")
        ax.set_ylabel("predicted RUL (cycles)")
        ax.set_title("All 100 test engines (dashed: perfect)")
        ax.legend(frameon=False)
        show(fig)

# ---------------------------------------------------------------- early warning
with tab_warn:
    st.write("The detector never sees remaining-life labels. It learns what the first 50 cycles look like and "
             "raises an alert when an engine stays unlike that for several cycles in a row. "
             "Each engine below is scored by a detector trained without it.")
    s1, s2 = st.columns(2)
    quantile = s1.select_slider("Threshold: percentile of healthy scores", [0.95, 0.97, 0.98, 0.99, 0.995, 0.999],
                                value=0.99, format_func=lambda q: f"{q * 100:g}th",
                                help="Higher means fewer alerts and later warnings.")
    run_length = s2.slider("Cycles in a row above the threshold", 1, 10, 5,
                           help="Higher means fewer false alarms from one noisy reading, but later alerts.")
    alerts = find_alerts(quantile, run_length)
    n_alerted = int(alerts["first_alert"].notna().sum())
    very_early = int((alerts["warning_cycles"] > CAP).sum())

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Engines alerted", f"{n_alerted} of {len(alerts)}")
    a2.metric("Median warning", f"{alerts['warning_cycles'].median():.0f} cycles")
    a3.metric("Shortest warning", f"{alerts['warning_cycles'].min():.0f} cycles")
    a4.metric(f"Alerts over {CAP} cycles early", f"{very_early}",
              help="Wear should only start to show about this long before failure, so these are likely "
                   "false alarms. Lower is better.")

    left, right = st.columns([3, 2])
    with left:
        unit = st.slider("Engine to inspect", 1, 100, 1, key="warn_unit")
        data, _ = anomaly_scores()
        engine = data.query("unit == @unit")
        info = alerts.loc[unit]
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        ax.plot(engine["cycle"], engine["score"], color=BLUE, linewidth=1.5, label="anomaly score")
        ax.axhline(info["threshold"], color=GREY, linewidth=1, linestyle="--", label="alert threshold")
        if pd.notna(info["first_alert"]):
            ax.axvline(info["first_alert"], color=ORANGE, linewidth=2,
                       label=f"first alert (cycle {info['first_alert']:.0f})")
        ax.set_xlabel("cycle")
        ax.set_title(f"Engine {unit} fails after cycle {int(info['failure_cycle'])}")
        ax.legend(frameon=False, loc="upper left")
        show(fig)
        if pd.notna(info["first_alert"]):
            st.caption(f"Warning time for this engine: {info['warning_cycles']:.0f} cycles before failure.")
        else:
            st.caption("No alert before this engine failed with these settings.")
    with right:
        st.write("")
        st.write("")
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.hist(alerts["warning_cycles"].dropna(), bins=np.arange(0, 175, 10), color=BLUE,
                edgecolor="white", linewidth=0.8)
        ax.axvline(CAP, color=ORANGE, linewidth=1.5)
        ax.text(CAP + 2, ax.get_ylim()[1] * 0.92, f"{CAP}", color=ORANGE, fontsize=8)
        ax.set_xlabel("warning time (cycles before failure)")
        ax.set_ylabel("engines")
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title("Warning time, all 100 engines")
        show(fig)

# ---------------------------------------------------------------- explain
with tab_why:
    st.write("SHAP measures how much each input pushes a prediction up or down. Here the value, mean and trend "
             "of each sensor are added together. This explains the model, not the physical cause of failure.")
    by_sensor, by_feature = shap_table(window)
    top = by_sensor.head(8)[::-1]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    ax.barh(top.index, top.values, color=BLUE, height=0.6)
    ax.set_xlabel("mean |SHAP| (cycles)")
    ax.set_title("What the XGBoost model relies on")
    ax.grid(axis="y", visible=False)
    show(fig)
    st.caption("Engine age ranks first. The Validation tab shows the model without it.")
    with st.expander("Top 15 individual inputs"):
        st.dataframe(by_feature.head(15).rename("mean |SHAP|").round(2).to_frame())

# ---------------------------------------------------------------- validation
with tab_val:
    st.write("Rows from one engine look very alike, so a random split would put the same engine in training and "
             "validation and flatter the score. This test holds out whole engines (5 folds) using the training "
             "engines only. The test engines are not used here.")
    done = st.session_state.setdefault("cv_done", set())
    if st.button("Run cross-validation (about a minute)"):
        done.add(window)
    if window in done:
        results = cross_validation(window)
        names = list(results)
        values = [results[n] for n in names]
        fig, ax = plt.subplots(figsize=(9, 3))
        bars = ax.barh(names[::-1], values[::-1], height=0.6,
                       color=[GREY if n.startswith("Baseline") else BLUE for n in names[::-1]])
        for bar, v in zip(bars, values[::-1]):
            ax.text(v + 0.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}", va="center", fontsize=8)
        ax.set_xlabel("cross-validation RMSE (cycles, lower is better)")
        ax.set_xlim(0, max(values) * 1.12)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Rolling window: {window} cycles")
        show(fig)
        st.caption("Without engine age the model is still far better than the age-only baseline, "
                   "so it is reading the sensors, not just counting cycles.")
