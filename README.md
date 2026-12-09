# Engine Failure Prediction from Sensor Time Series

Predicts how many cycles a turbofan engine has left before failure, and raises an early warning when it stops behaving like a healthy engine. Uses NASA's simulated C-MAPSS data (FD001).

## Results

Test set: 100 engines, compared with NASA's true remaining life.

| Model | RMSE (cycles) | MAE (cycles) | PHM score (lower is better) |
| --- | --- | --- | --- |
| Baseline: engine age only | 37.8 | 28.3 | 25,970 |
| XGBoost | 12.4 | 9.5 | 235 |

If true values are capped at 125, as many papers do, XGBoost RMSE is 11.3.

Model choice used 5-fold cross-validation with whole engines held out (RMSE): baseline 31.0, Ridge 18.6, Random Forest 10.1, XGBoost 9.5. Without engine age as an input, XGBoost scores 11.0.

**Early warning:** an Isolation Forest trained on healthy cycles alerted on all 100 held-out training engines before failure. The median warning was about 56 cycles and the shortest 22. Five alerts came more than 125 cycles early and may be false alarms.

![Predicted against true remaining life](figures/predicted_vs_true.png)
![Early warning for one engine](figures/early_warning.png)
![Most important inputs](figures/shap_importance.png)

## Method

1. Dropped 7 sensors that are constant or nearly constant.
2. Target: remaining useful life, capped at 125 cycles.
3. Features per sensor: current value, rolling mean and rolling slope over 50 cycles, using past data only.
4. Rolling statistics use running sums, so they take O(n) time instead of O(n × window).
5. Split by engine (`GroupKFold`) to avoid leakage.
6. Anomaly detection for early warning and SHAP to explain the model.

## Run it

```bash
pip install -r requirements.txt
pytest
jupyter notebook engine_rul.ipynb
streamlit run app.py
```

## Streamlit app

`app.py` shows the work as an interactive app. It trains on start (about 15 seconds) and has six tabs:

- **Overview:** headline numbers, test table, method and limits.
- **Sensors:** how chosen sensors drift as engines approach failure.
- **Predict RUL:** replay any test engine and compare predicted with true remaining life.
- **Early warning:** change the alert threshold and run length, and inspect any engine.
- **What drives it:** SHAP importance per sensor.
- **Validation:** 5-fold cross-validation by engine, run on demand (about a minute).

The sidebar changes the rolling window. To deploy for free, push this folder to GitHub, open [Streamlit Community Cloud](https://share.streamlit.io), choose the repository and set the main file to `app.py`.

## Files

| Path | Contents |
| --- | --- |
| `app.py` | Streamlit app |
| `engine_rul.ipynb` | Full analysis with results and charts |
| `src/features.py` | Data loading, features and scoring |
| `tests/test_features.py` | Checks for the features and score |
| `data/` | FD001 train, test and true remaining life |

## Limitations

- Simulated jet engine data, not real engines or diesel equipment.
- One operating condition and one fault type (FD001 only).
- Engine age is a strong input because all engines come from one simulated fleet.
- Settings were lightly tuned. Window 50 was picked from 15, 30 and 50, and the longest scored best. A window of 70 scores slightly better still (cross-validation RMSE 9.0 against 9.5, test RMSE 12.2 against 12.4), so the best window is probably longer than 50.
- Early-warning settings were chosen on the training engines, so that result is indicative.

## Reference

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, 2008.

The paper's printed scoring constants penalise early predictions more, while its text says late predictions should cost more. This project follows the text (13 for early, 10 for late).
