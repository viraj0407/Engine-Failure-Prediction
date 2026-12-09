
"""
EngineGuard AI
Engine Failure Prediction using NASA C-MAPSS FD001

Run:
streamlit run app.py
"""

from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb

from matplotlib.ticker import MaxNLocator
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import (
    SENSOR_NAMES,
    SENSORS,
    add_rul,
    load_data,
    make_features,
    phm_score,
    rolling_mean,
    useful_sensors
)


# =====================================================
# 1. CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent

CAP = 125

BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#777777"

st.set_page_config(
    page_title="EngineGuard AI",
    page_icon="⚙️",
    layout="wide"
)

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e8e8e8",
    "font.size": 8
})


# =====================================================
# 2. DASHBOARD DESIGN
# =====================================================

st.markdown("""
<style>

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 1rem;
    padding-left: 3%;
    padding-right: 3%;
    max-width: 1400px;
}

h1 {
    font-size: 2rem !important;
}

h2 {
    font-size: 1.35rem !important;
}

h3 {
    font-size: 1.05rem !important;
}

[data-testid="stMetric"] {
    background-color: rgba(128,128,128,0.07);
    padding: 12px;
    border-radius: 10px;
}

[data-testid="stMetricValue"] {
    font-size: 1.35rem;
}

@media (max-width: 640px) {
    .block-container {
        padding-left: 0.8rem;
        padding-right: 0.8rem;
    }

    h1 {
        font-size: 1.5rem !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.05rem;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. HELPER FUNCTIONS
# =====================================================

def rmse(actual, predicted):

    return float(
        np.sqrt(
            np.mean(
                (np.asarray(actual) - np.asarray(predicted)) ** 2
            )
        )
    )


def make_xgb():

    return xgb.XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        random_state=42
    )


def show_chart(fig, height=2.8):

    """
    Display a compact chart that fits the available screen width.
    """

    fig.set_size_inches(6, height)
    fig.tight_layout(pad=1.2)

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)


def sensor_label(sensor):

    return f"{SENSOR_NAMES[sensor]} ({sensor})"


def get_scores(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    return {
        "RMSE": rmse(actual, predicted),

        "MAE": float(
            np.mean(np.abs(actual - predicted))
        ),

        "PHM Score": phm_score(actual, predicted)
    }


# =====================================================
# 4. LOAD NASA DATASET
# =====================================================

@st.cache_data
def load_all():

    train = load_data(
        ROOT / "data" / "train_FD001.txt"
    )

    test = load_data(
        ROOT / "data" / "test_FD001.txt"
    )

    true_rul = np.loadtxt(
        ROOT / "data" / "RUL_FD001.txt"
    )

    return train, test, true_rul


# =====================================================
# 5. TRAIN XGBOOST MODEL
# =====================================================

@st.cache_resource(show_spinner="Training engine prediction model...")
def build_model(window):

    train, test, true_rul = load_all()

    # Select useful sensors
    sensors = useful_sensors(train)

    # Calculate RUL for training data
    train = add_rul(train, CAP)

    # Median engine life for baseline comparison
    median_life = train.groupby("unit")["cycle"].max().median()

    # Prepare training features
    X = make_features(
        train,
        sensors,
        window
    )

    y = train["rul"]

    # Train XGBoost
    model = make_xgb()

    model.fit(X, y)

    # Prepare test features
    X_test = make_features(
        test,
        sensors,
        window
    )

    # Predict RUL
    test = test.copy()

    test["pred"] = np.clip(
        model.predict(X_test),
        0,
        CAP
    )

    # Find last recorded cycle of every test engine
    last_rows = test.groupby("unit")["cycle"].idxmax()

    final = test.loc[
        last_rows,
        ["unit", "cycle", "pred"]
    ].copy()

    final = final.set_index("unit").sort_index()

    final = final.rename(
        columns={"cycle": "last_cycle"}
    )

    # Actual RUL
    final["true_rul"] = true_rul

    # Simple age-only baseline
    final["baseline"] = np.clip(
        median_life - final["last_cycle"],
        0,
        CAP
    )

    return {
        "sensors": sensors,
        "train": train,
        "X": X,
        "model": model,
        "test": test,
        "final": final,
        "median_life": median_life
    }


# =====================================================
# 6. ANOMALY DETECTION
# =====================================================

@st.cache_data(show_spinner="Analyzing engine sensor conditions...")
def anomaly_scores():

    train, _, _ = load_all()

    sensors = useful_sensors(train)

    # Smooth sensor readings
    smooth = pd.DataFrame({
        sensor: np.concatenate([
            rolling_mean(group[sensor].to_numpy(), 5)
            for _, group in train.groupby("unit", sort=False)
        ])
        for sensor in sensors
    })

    scores = np.zeros(len(train))

    folds = np.zeros(len(train), dtype=int)

    healthy_scores = {}

    # Hold out complete engines
    cv = GroupKFold(n_splits=5)

    for fold, (fit_idx, check_idx) in enumerate(
        cv.split(smooth, groups=train["unit"])
    ):

        # Use first 50 cycles as healthy reference
        healthy_idx = fit_idx[
            train["cycle"].to_numpy()[fit_idx] <= 50
        ]

        detector = IsolationForest(
            n_estimators=200,
            random_state=42
        )

        detector.fit(
            smooth.iloc[healthy_idx]
        )

        healthy_scores[fold] = (
            -detector.score_samples(
                smooth.iloc[healthy_idx]
            )
        )

        scores[check_idx] = (
            -detector.score_samples(
                smooth.iloc[check_idx]
            )
        )

        folds[check_idx] = fold

    result = train.copy()

    result["anomaly_score"] = scores
    result["fold"] = folds

    return result, healthy_scores


def find_alerts(quantile, run_length):

    data, healthy_scores = anomaly_scores()

    thresholds = {
        fold: float(np.quantile(values, quantile))
        for fold, values in healthy_scores.items()
    }

    results = []

    for unit, group in data.groupby("unit"):

        threshold = thresholds[
            int(group["fold"].iloc[0])
        ]

        # Check consecutive abnormal cycles
        abnormal = (
            group["anomaly_score"] > threshold
        ).astype(int)

        sustained = (
            abnormal.rolling(run_length).sum()
            == run_length
        )

        first_alert = group.loc[
            sustained, "cycle"
        ].min()

        failure_cycle = group["cycle"].max()

        warning = (
            failure_cycle - first_alert
            if pd.notna(first_alert)
            else np.nan
        )

        results.append({
            "unit": unit,
            "threshold": threshold,
            "first_alert": first_alert,
            "failure_cycle": failure_cycle,
            "warning_cycles": warning
        })

    return pd.DataFrame(results).set_index("unit")


# =====================================================
# 7. SHAP FEATURE EXPLANATION
# =====================================================

@st.cache_data
def shap_table(window):

    info = build_model(window)

    model = info["model"]

    X = info["X"]

    # TreeSHAP contributions from XGBoost
    contributions = model.get_booster().predict(
        xgb.DMatrix(X),
        pred_contribs=True
    )[:, :-1]

    feature_importance = pd.Series(
        np.abs(contributions).mean(axis=0),
        index=X.columns
    )

    groups = [
        "Engine Age"
        if feature == "cycle"
        else SENSOR_NAMES[feature.split("_")[0]]
        for feature in feature_importance.index
    ]

    by_sensor = (
        feature_importance.groupby(groups)
        .sum()
        .sort_values(ascending=False)
    )

    by_feature = feature_importance.sort_values(
        ascending=False
    )

    return by_sensor, by_feature


# =====================================================
# 8. MODEL VALIDATION
# =====================================================

@st.cache_data(show_spinner="Running engine-based cross-validation...")
def cross_validation(window):

    info = build_model(window)

    X = info["X"]

    train = info["train"]

    y = train["rul"]

    groups = train["unit"]

    cv = GroupKFold(n_splits=5)

    models = {

        "Ridge Regression": make_pipeline(
            StandardScaler(),
            Ridge()
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            min_samples_leaf=10,
            max_features=0.33,
            n_jobs=-1,
            random_state=42
        ),

        "XGBoost": make_xgb()
    }

    results = {}

    # Baseline
    baseline = np.clip(
        info["median_life"] - train["cycle"],
        0,
        CAP
    )

    results["Age-only Baseline"] = rmse(
        y, baseline
    )

    # Compare models
    for name, model in models.items():

        predictions = cross_val_predict(
            model,
            X,
            y,
            groups=groups,
            cv=cv
        )

        results[name] = rmse(
            y, predictions
        )

    # Test without engine age
    no_age_predictions = cross_val_predict(
        make_xgb(),
        X.drop(columns="cycle"),
        y,
        groups=groups,
        cv=cv
    )

    results["XGBoost Without Age"] = rmse(
        y,
        no_age_predictions
    )

    return results


# =====================================================
# 9. MAIN DASHBOARD
# =====================================================

st.title("⚙️ EngineGuard AI")

st.caption(
    "AI-powered engine condition monitoring and predictive maintenance"
)

st.write(
    "Analyze engine sensor readings, predict remaining useful life "
    "and identify abnormal operating conditions."
)


# Sidebar
with st.sidebar:

    st.header("Dashboard Settings")

    window = st.selectbox(
        "Sensor Rolling Window",
        [15, 30, 50, 70],
        index=2,
        help="Number of previous cycles used to calculate sensor trends."
    )

    st.caption(
        "Changes the RUL model and feature explanation."
    )

    st.divider()

    st.subheader("Dataset Information")

    st.write("NASA C-MAPSS FD001")

    st.write("100 training engines")

    st.write("100 test engines")

    st.write("125-cycle RUL cap")

    st.divider()

    st.caption(
        "This is simulated turbofan engine data, "
        "not real industrial diesel engine data."
    )


# Train model
with st.spinner("Preparing EngineGuard AI..."):

    info = build_model(window)

    final = info["final"]

    model = info["model"]

    train = info["train"]

    test = info["test"]

    sensors = info["sensors"]

    X = info["X"]


# Calculate metrics
test_scores = get_scores(
    final["true_rul"],
    final["pred"]
)

baseline_scores = get_scores(
    final["true_rul"],
    final["baseline"]
)


# Default early warning metrics
alerts_default = find_alerts(0.99, 5)


# =====================================================
# 10. DASHBOARD TABS
# =====================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview",
    "Sensors",
    "Predict RUL",
    "Early Warning",
    "What Drives It",
    "Validation"
])


# =====================================================
# TAB 1: OVERVIEW
# =====================================================

with tab1:

    st.header("Engine Monitoring Overview")

    st.caption(
        "A summary of engine predictions and monitoring performance."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test Engines",
        len(final)
    )

    c2.metric(
        "RMSE",
        f"{test_scores['RMSE']:.1f}"
    )

    c3.metric(
        "MAE",
        f"{test_scores['MAE']:.1f}"
    )

    c4.metric(
        "Engines Alerted",
        f"{alerts_default['first_alert'].notna().sum()}/100"
    )

    st.divider()

    st.subheader("Model Performance")

    comparison = pd.DataFrame({
        "Age-only Baseline": baseline_scores,
        "XGBoost": test_scores
    }).T

    comparison.index.name = "Model"

    st.dataframe(
        comparison.round(2),
        use_container_width=True
    )

    st.caption(
        "RMSE and MAE measure prediction error. "
        "PHM Score penalizes late predictions more heavily. "
        "Lower values are better."
    )

    st.divider()

    st.subheader("How EngineGuard AI Works")

    st.markdown("""
    1. Load engine sensor data from NASA.
    2. Select sensors that contain useful information.
    3. Calculate Remaining Useful Life for training engines.
    4. Extract sensor values, rolling averages and trends.
    5. Train an XGBoost prediction model.
    6. Predict RUL for unseen test engines.
    7. Use Isolation Forest to detect unusual sensor patterns.
    """)

    st.info(
        "Project limitation: FD001 represents one simulated operating "
        "condition and one fault type. It does not establish real-world "
        "maintenance safety."
    )


# =====================================================
# TAB 2: SENSOR ANALYSIS
# =====================================================

with tab2:

    st.header("Engine Sensor Analysis")

    st.write(
        "Select sensors to understand how engine measurements "
        "change as the engine approaches failure."
    )

    default_sensors = [
        s for s in ["s11", "s4", "s12", "s7"]
        if s in sensors
    ]

    selected_sensors = st.multiselect(
        "Choose sensors",
        sensors,
        default=default_sensors,
        format_func=sensor_label,
        max_selections=4
    )

    if selected_sensors:

        # Calculate cycles remaining for each row
        remaining = (
            train.groupby("unit")["cycle"].transform("max")
            - train["cycle"]
        )

        # Two charts per row at most
        for start in range(0, len(selected_sensors), 2):

            current_sensors = selected_sensors[
                start:start + 2
            ]

            columns = st.columns(len(current_sensors))

            for col, sensor in zip(columns, current_sensors):

                with col:

                    fig, ax = plt.subplots()

                    # Individual engine lines
                    for _, group in train.groupby("unit"):

                        ax.plot(
                            remaining.loc[group.index],
                            group[sensor],
                            color=BLUE,
                            alpha=0.07,
                            linewidth=0.6
                        )

                    # Median sensor pattern
                    median = (
                        train[sensor]
                        .groupby(remaining)
                        .median()
                        .sort_index()
                    )

                    ax.plot(
                        median.loc[median.index <= 250].index,
                        median.loc[median.index <= 250].values,
                        color=ORANGE,
                        linewidth=1.8,
                        label="Median"
                    )

                    ax.set_title(
                        SENSOR_NAMES[sensor],
                        fontsize=9
                    )

                    ax.set_xlabel("Cycles before failure")
                    ax.set_ylabel("Sensor value")

                    ax.invert_xaxis()

                    ax.legend(fontsize=7)

                    show_chart(fig, 2.3)

        st.info(
            "Graph explanation: Blue lines represent individual training "
            "engines. The orange line represents the median sensor reading. "
            "Changes in the pattern may indicate engine degradation."
        )

    dropped = [
        s for s in SENSORS
        if s not in sensors
    ]

    with st.expander("View sensors removed from analysis"):

        st.write(
            ", ".join(sensor_label(s) for s in dropped)
        )

        st.caption(
            "These sensors were removed because they provide little "
            "variation in this dataset."
        )


# =====================================================
# TAB 3: RUL PREDICTION
# =====================================================

with tab3:

    st.header("Remaining Useful Life Prediction")

    st.write(
        "Select an engine to inspect its predicted remaining life."
    )

    engine_id = st.selectbox(
        "Select Test Engine",
        final.index.tolist()
    )

    row = final.loc[engine_id]

    error = row["pred"] - row["true_rul"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicted RUL",
        f"{row['pred']:.0f} cycles"
    )

    c2.metric(
        "Actual RUL",
        f"{row['true_rul']:.0f} cycles"
    )

    c3.metric(
        "Prediction Error",
        f"{error:+.1f} cycles"
    )

    if row["pred"] <= 20:

        st.error("Low predicted RUL: Requires attention.")

    elif row["pred"] <= 50:

        st.warning("Moderate predicted RUL: Monitor condition.")

    else:

        st.success("Relatively high predicted RUL.")

    st.subheader("RUL Over Engine Cycles")

    engine_data = test[
        test["unit"] == engine_id
    ]

    true_line = np.minimum(
        row["true_rul"]
        + (row["last_cycle"] - engine_data["cycle"]),
        CAP
    )

    fig, ax = plt.subplots()

    ax.plot(
        engine_data["cycle"],
        engine_data["pred"],
        color=BLUE,
        linewidth=1.8,
        label="Predicted RUL"
    )

    ax.plot(
        engine_data["cycle"],
        true_line,
        color=GREY,
        linestyle="--",
        linewidth=1.4,
        label="Actual RUL"
    )

    ax.set_ylim(0, 135)

    ax.set_xlabel("Operating cycles")
    ax.set_ylabel("Remaining useful life")

    ax.set_title(f"Engine {engine_id}")

    ax.legend(fontsize=8)

    show_chart(fig, 2.7)

    st.caption(
        "Graph explanation: The blue line shows the model's predicted "
        "remaining life at each recorded cycle. The dashed line shows "
        "the reference RUL calculated using NASA's test labels."
    )

    st.subheader("All Test Engines")

    fig, ax = plt.subplots()

    ax.plot(
        [0, CAP],
        [0, CAP],
        color=GREY,
        linestyle="--",
        label="Perfect prediction"
    )

    ax.scatter(
        final["true_rul"],
        final["pred"],
        color=BLUE,
        s=18,
        alpha=0.7
    )

    ax.scatter(
        [row["true_rul"]],
        [row["pred"]],
        color=ORANGE,
        s=45,
        label=f"Engine {engine_id}"
    )

    ax.set_xlabel("Actual RUL")
    ax.set_ylabel("Predicted RUL")

    ax.set_title("Prediction accuracy")

    ax.legend(fontsize=8)

    show_chart(fig, 2.7)

    st.caption(
        "Graph explanation: Each dot represents a test engine. "
        "Dots close to the dashed diagonal line indicate more accurate predictions."
    )


# =====================================================
# TAB 4: EARLY WARNING
# =====================================================

with tab4:

    st.header("Engine Early Warning System")

    st.write(
        "Isolation Forest identifies unusual sensor readings "
        "and detects sustained abnormal behaviour."
    )

    col1, col2 = st.columns(2)

    with col1:

        quantile = st.select_slider(
            "Anomaly threshold",
            options=[0.95, 0.97, 0.98, 0.99, 0.995, 0.999],
            value=0.99,
            format_func=lambda q: f"{q * 100:g}%"
        )

    with col2:

        run_length = st.slider(
            "Consecutive abnormal cycles",
            1, 10, 5
        )

    alerts = find_alerts(
        quantile,
        run_length
    )

    n_alerted = int(
        alerts["first_alert"].notna().sum()
    )

    warning_median = alerts["warning_cycles"].median()

    shortest = alerts["warning_cycles"].min()

    early_count = int(
        (alerts["warning_cycles"] > CAP).sum()
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Engines Alerted",
        f"{n_alerted}/100"
    )

    c2.metric(
        "Median Warning",
        f"{warning_median:.0f} cycles"
        if pd.notna(warning_median) else "N/A"
    )

    c3.metric(
        "Very Early Alerts",
        early_count
    )

    st.caption(
        "These are retrospective results on held-out training engines, "
        "not a live operational warning guarantee."
    )

    st.subheader("Inspect an Engine")

    engine_id = st.selectbox(
        "Choose Engine",
        alerts.index.tolist(),
        key="alert_engine"
    )

    data, _ = anomaly_scores()

    engine = data[
        data["unit"] == engine_id
    ]

    alert_info = alerts.loc[engine_id]

    fig, ax = plt.subplots()

    ax.plot(
        engine["cycle"],
        engine["anomaly_score"],
        color=BLUE,
        linewidth=1.5,
        label="Anomaly score"
    )

    ax.axhline(
        alert_info["threshold"],
        color=GREY,
        linestyle="--",
        label="Alert threshold"
    )

    if pd.notna(alert_info["first_alert"]):

        ax.axvline(
            alert_info["first_alert"],
            color=ORANGE,
            linewidth=1.5,
            label="First alert"
        )

    ax.set_xlabel("Operating cycles")
    ax.set_ylabel("Anomaly score")

    ax.set_title(f"Engine {engine_id} anomaly detection")

    ax.legend(fontsize=8)

    show_chart(fig, 2.7)

    if pd.notna(alert_info["first_alert"]):

        st.warning(
            f"First abnormal alert at cycle "
            f"{alert_info['first_alert']:.0f}. "
            f"Estimated warning interval: "
            f"{alert_info['warning_cycles']:.0f} cycles."
        )

    else:

        st.info(
            "No sustained abnormal alert was detected before the recorded endpoint."
        )

    st.caption(
        "Graph explanation: A high anomaly score means sensor readings "
        "are more unusual compared with the healthy reference. "
        "The dashed line is the threshold used to trigger an alert."
    )

    st.subheader("Warning Time Distribution")

    fig, ax = plt.subplots()

    valid_warnings = alerts["warning_cycles"].dropna()

    ax.hist(
        valid_warnings,
        bins=12,
        color=BLUE,
        edgecolor="white"
    )

    ax.axvline(
        CAP,
        color=ORANGE,
        linestyle="--",
        label="125-cycle reference"
    )

    ax.set_xlabel("Warning time (cycles)")
    ax.set_ylabel("Number of engines")

    ax.legend(fontsize=8)

    ax.yaxis.set_major_locator(
        MaxNLocator(integer=True)
    )

    show_chart(fig, 2.5)

    st.caption(
        "Graph explanation: This histogram shows how many engines "
        "received warnings at different intervals before their recorded endpoint."
    )


# =====================================================
# TAB 5: FEATURE IMPORTANCE / SHAP
# =====================================================

with tab5:

    st.header("What Drives the Prediction?")

    st.write(
        "Understand which sensor measurements and engine age "
        "contribute most to XGBoost predictions."
    )

    by_sensor, by_feature = shap_table(window)

    top = by_sensor.head(8).sort_values()

    fig, ax = plt.subplots()

    ax.barh(
        top.index,
        top.values,
        color=BLUE,
        height=0.55
    )

    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("Most influential sensor groups")

    show_chart(fig, 2.8)

    st.caption(
        "Graph explanation: Larger bars indicate greater average "
        "contributions to model predictions. This explains model behaviour, "
        "not the physical cause of engine failure."
    )

    with st.expander("View top 15 individual features"):

        st.dataframe(
            by_feature.head(15)
            .rename("Mean absolute SHAP")
            .round(3)
            .to_frame(),
            use_container_width=True
        )


# =====================================================
# TAB 6: MODEL VALIDATION
# =====================================================

with tab6:

    st.header("Model Validation")

    st.write(
        "Compare different machine learning algorithms "
        "using five-fold cross-validation."
    )

    st.info(
        "Complete engines are held out during validation. "
        "This prevents readings from the same engine appearing "
        "in both training and validation folds."
    )

    if st.button("Run Model Validation"):

        results = cross_validation(window)

        st.session_state["validation_results"] = results

    if "validation_results" in st.session_state:

        results = st.session_state["validation_results"]

        names = list(results.keys())

        values = list(results.values())

        fig, ax = plt.subplots()

        bars = ax.barh(
            names[::-1],
            values[::-1],
            color=[
                GREY if name == "Age-only Baseline" else BLUE
                for name in names[::-1]
            ],
            height=0.55
        )

        for bar, value in zip(bars, values[::-1]):

            ax.text(
                value + 0.2,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.1f}",
                va="center",
                fontsize=8
            )

        ax.set_xlabel("Cross-validation RMSE (cycles)")

        ax.set_title("Model comparison")

        ax.set_xlim(
            0,
            max(values) * 1.15
        )

        show_chart(fig, 3.0)

        st.caption(
            "Graph explanation: Each bar represents a model's average "
            "prediction error across five engine-based validation folds. "
            "Shorter bars indicate better predictions."
        )

        results_table = pd.DataFrame({
            "Model": names,
            "RMSE": values
        })

        st.dataframe(
            results_table.round(2),
            use_container_width=True,
            hide_index=True
        )


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.caption(
    "EngineGuard AI | Python | XGBoost | Scikit-learn | "
    "Isolation Forest | SHAP | Streamlit | NASA C-MAPSS FD001"
)
