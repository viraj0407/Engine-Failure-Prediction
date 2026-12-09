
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

from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

from src.features import (
    load_data,
    add_rul,
    useful_sensors,
    make_features,
    SENSOR_NAMES
)


# --------------------------------
# 1. APP CONFIGURATION
# --------------------------------

ROOT = Path(__file__).resolve().parent
CAP = 125

st.set_page_config(
    page_title="EngineGuard AI",
    page_icon="⚙️",
    layout="wide"
)

st.title("⚙️ EngineGuard AI")
st.subheader("Engine Condition Monitoring & Failure Prediction")

st.write(
    "An AI-powered application that analyzes engine sensor data "
    "and predicts the Remaining Useful Life (RUL) of engines."
)


# --------------------------------
# 2. LOAD DATASET
# --------------------------------

@st.cache_data
def load_dataset():

    train = load_data(
        ROOT / "data" / "train_FD001.txt"
    )

    test = load_data(
        ROOT / "data" / "test_FD001.txt"
    )

    actual_rul = np.loadtxt(
        ROOT / "data" / "RUL_FD001.txt"
    )

    return train, test, actual_rul


# --------------------------------
# 3. TRAIN MACHINE LEARNING MODEL
# --------------------------------

@st.cache_resource
def train_model():

    train, test, actual_rul = load_dataset()

    # Select useful sensors
    sensors = useful_sensors(train)

    # Calculate Remaining Useful Life
    train = add_rul(train, CAP)

    # Create training features
    X_train = make_features(
        train, sensors, 50
    )

    y_train = train["rul"]

    # Create XGBoost model
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Prepare test features
    X_test = make_features(
        test, sensors, 50
    )

    # Predict RUL
    test["predicted_rul"] = np.clip(
        model.predict(X_test),
        0,
        CAP
    )

    # Get the latest reading of every engine
    last_rows = test.groupby("unit")["cycle"].idxmax()

    final = test.loc[
        last_rows,
        ["unit", "cycle", "predicted_rul"]
    ].copy()

    final = final.sort_values("unit").reset_index(drop=True)

    # Add actual RUL for evaluation
    final["actual_rul"] = actual_rul

    return model, train, test, final, sensors, X_train


# --------------------------------
# 4. EVALUATE MODEL
# --------------------------------

def evaluate_model(actual, predicted):

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(
        actual, predicted
    )

    return rmse, mae


# --------------------------------
# 5. LOAD TRAINED MODEL
# --------------------------------

with st.spinner("Loading engine data and training AI model..."):

    model, train, test, final, sensors, X_train = train_model()


actual = final["actual_rul"]
predicted = final["predicted_rul"]

rmse, mae = evaluate_model(actual, predicted)


# --------------------------------
# 6. DASHBOARD OVERVIEW
# --------------------------------

st.divider()

st.header("Engine Monitoring Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Test Engines",
    len(final)
)

col2.metric(
    "Model RMSE",
    f"{rmse:.2f} cycles"
)

col3.metric(
    "Model MAE",
    f"{mae:.2f} cycles"
)

st.info(
    "RMSE and MAE measure prediction errors. "
    "Lower values indicate better predictions."
)


# --------------------------------
# 7. DASHBOARD TABS
# --------------------------------

tab1, tab2, tab3 = st.tabs([
    "📊 Sensor Analysis",
    "🤖 RUL Prediction",
    "📈 Model Performance"
])


# =================================
# TAB 1: SENSOR ANALYSIS
# =================================

with tab1:

    st.header("Engine Sensor Analysis")

    st.write(
        "Explore how engine sensor readings change "
        "during engine operation."
    )

    selected_sensor = st.selectbox(
        "Select a sensor",
        sensors,
        format_func=lambda s: f"{SENSOR_NAMES[s]} ({s})"
    )

    fig, ax = plt.subplots(figsize=(10, 4))

    # Plot first 10 training engines
    for unit, group in train.groupby("unit"):

        if unit <= 10:

            ax.plot(
                group["cycle"],
                group[selected_sensor],
                alpha=0.5,
                label=f"Engine {unit}"
            )

    ax.set_title(
        f"Sensor Analysis: {SENSOR_NAMES[selected_sensor]}"
    )

    ax.set_xlabel("Operating Cycles")
    ax.set_ylabel("Sensor Reading")

    ax.legend(fontsize=7, ncol=2)

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Each line represents one training engine. "
        "Changes in sensor readings can indicate changing engine conditions."
    )


# =================================
# TAB 2: RUL PREDICTION
# =================================

with tab2:

    st.header("Remaining Useful Life Prediction")

    st.write(
        "Select an engine to see its predicted remaining useful life."
    )

    engine_id = st.selectbox(
        "Select Engine",
        final["unit"].tolist()
    )

    engine = final[
        final["unit"] == engine_id
    ].iloc[0]

    predicted_rul = engine["predicted_rul"]
    actual_rul = engine["actual_rul"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Predicted RUL",
        f"{predicted_rul:.0f} cycles"
    )

    c2.metric(
        "Actual RUL",
        f"{actual_rul:.0f} cycles"
    )

    c3.metric(
        "Prediction Error",
        f"{predicted_rul - actual_rul:+.1f} cycles"
    )

    # Simple engine status
    if predicted_rul <= 20:

        st.error("High attention: Low predicted remaining life.")

    elif predicted_rul <= 50:

        st.warning("Monitor engine condition closely.")

    else:

        st.success("Predicted remaining life is relatively high.")

    st.subheader("Predicted vs Actual RUL")

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        ["Actual RUL", "Predicted RUL"],
        [actual_rul, predicted_rul]
    )

    ax.set_ylabel("Remaining Useful Life (Cycles)")
    ax.set_title(f"Engine {engine_id} Prediction")

    st.pyplot(fig)
    plt.close(fig)


# =================================
# TAB 3: MODEL PERFORMANCE
# =================================

with tab3:

    st.header("Machine Learning Model Performance")

    st.write(
        "This section evaluates how accurately "
        "XGBoost predicts the remaining life of test engines."
    )

    st.subheader("Actual vs Predicted RUL")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        actual,
        predicted,
        alpha=0.7
    )

    ax.plot(
        [0, CAP],
        [0, CAP],
        linestyle="--",
        color="red",
        label="Perfect Prediction"
    )

    ax.set_xlabel("Actual RUL")
    ax.set_ylabel("Predicted RUL")

    ax.set_title("XGBoost Prediction Results")

    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Feature Importance")

    importance = pd.Series(
        model.feature_importances_,
        index=X_train.columns
    ).sort_values(ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(9, 5))

    importance.sort_values().plot(
        kind="barh",
        ax=ax
    )

    ax.set_xlabel("Importance Score")
    ax.set_title("Top 10 Important Features")

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Evaluation Metrics")

    results = pd.DataFrame({
        "Metric": ["RMSE", "MAE"],
        "Value": [rmse, mae]
    })

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Feature importance indicates which inputs the model uses most. "
        "It does not prove physical causation."
    )


# --------------------------------
# 8. FOOTER
# --------------------------------

st.divider()

st.caption(
    "EngineGuard AI | Powered by Python, XGBoost, "
    "Pandas, Scikit-learn and Streamlit | NASA C-MAPSS FD001"
)
