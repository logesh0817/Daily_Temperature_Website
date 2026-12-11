import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.graph_objects as go

st.set_page_config(page_title="Daily Temperature Forecast", page_icon="🌤️", layout="wide")
ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "saved_model"
MODEL_PATH = MODEL_DIR / "daily_temperature_gru.keras"
SCALER_PATH = MODEL_DIR / "minmax_scaler.pkl"
META_PATH = MODEL_DIR / "metadata.json"
SAMPLE_PATH = ROOT / "DailyDelhiClimateTest.csv"
FEATURES = ["meantemp", "humidity", "wind_speed", "meanpressure"]
REQUIRED_COLUMNS = ["date"] + FEATURES

@st.cache_resource
def load_artifacts():
    missing = [p.name for p in [MODEL_PATH, SCALER_PATH, META_PATH] if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing trained artifacts: " + ", ".join(missing) +
            ". Run the web-ready notebook's save-model cell and copy its saved_model folder here."
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
    if metadata.get("features", FEATURES) != FEATURES:
        raise ValueError("Feature order in metadata does not match the app.")
    return model, scaler, metadata

def validate_csv(frame):
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError("CSV is missing columns: " + ", ".join(missing))
    frame = frame[REQUIRED_COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("The date column contains invalid dates.")
    for col in FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[FEATURES].isna().any().any():
        raise ValueError("Weather columns contain missing or non-numeric values.")
    return frame.sort_values("date").drop_duplicates("date", keep="last")

def make_forecast(frame, model, scaler, metadata):
    window_size = int(metadata["window_size"])
    if len(frame) < window_size:
        raise ValueError(f"This model needs at least {window_size} daily rows; got {len(frame)}.")
    recent = frame.tail(window_size).copy()
    scaled = scaler.transform(recent[FEATURES])
    x = np.asarray(scaled, dtype=np.float32).reshape(1, window_size, len(FEATURES))
    pred_scaled = float(model.predict(x, verbose=0).ravel()[0])
    target_idx = FEATURES.index("meantemp")
    prediction_c = pred_scaled * scaler.data_range_[target_idx] + scaler.data_min_[target_idx]
    forecast_date = recent["date"].iloc[-1] + pd.Timedelta(days=1)
    return prediction_c, forecast_date, recent

st.title("🌤️ Daily Temperature Forecasting")
st.caption("Daily Delhi Climate | GRU-based next-day mean temperature prediction")

with st.sidebar:
    st.header("Forecast input")
    source = st.radio("Choose input method", ["Upload a CSV", "Choose dates from sample test data"])

try:
    model, scaler, metadata = load_artifacts()
except Exception as exc:
    st.error(str(exc))
    st.stop()

window_size = int(metadata["window_size"])
input_data = None

if source == "Upload a CSV":
    uploaded = st.sidebar.file_uploader("Upload weather CSV", type=["csv"])
    if uploaded is not None:
        try:
            input_data = validate_csv(pd.read_csv(uploaded))
        except Exception as exc:
            st.error(f"Could not use uploaded CSV: {exc}")
else:
    if SAMPLE_PATH.exists():
        try:
            sample = validate_csv(pd.read_csv(SAMPLE_PATH))
            min_date, max_date = sample["date"].min().date(), sample["date"].max().date()
            date_range = st.sidebar.date_input(
                "Select sample date range", value=(min_date, max_date),
                min_value=min_date, max_value=max_date
            )
            if isinstance(date_range, tuple) and len(date_range) == 2:
                start_date, end_date = date_range
                selected = sample[
                    (sample["date"].dt.date >= start_date) &
                    (sample["date"].dt.date <= end_date)
                ]
                if len(selected) >= window_size:
                    input_data = selected
                else:
                    st.warning(f"Select at least {window_size} daily rows; selected {len(selected)}.")
        except Exception as exc:
            st.error(f"Could not load sample data: {exc}")
    else:
        st.warning("Put DailyDelhiClimateTest.csv beside app.py to enable sample date selection.")

if input_data is not None:
    try:
        prediction_c, forecast_date, recent = make_forecast(input_data, model, scaler, metadata)
        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted next-day temperature", f"{prediction_c:.2f} °C")
        c2.metric("Last observed temperature", f"{recent['meantemp'].iloc[-1]:.2f} °C")
        c3.metric("Forecast date", forecast_date.strftime("%d %b %Y"))

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recent["date"], y=recent["meantemp"], mode="lines+markers",
            name="Observed temperature"
        ))
        fig.add_trace(go.Scatter(
            x=[forecast_date], y=[prediction_c], mode="markers", name="Forecast",
            marker=dict(size=14, symbol="star")
        ))
        fig.update_layout(
            title="Recent temperatures and next-day forecast",
            xaxis_title="Date", yaxis_title="Mean temperature (°C)",
            hovermode="x unified", legend=dict(orientation="h")
        )
        st.plotly_chart(fig, use_container_width=True)

        mae = metadata.get("test_mae_celsius")
        if mae is not None:
            st.info(
                f"Model accuracy: held-out test MAE = {float(mae):.2f} °C. "
                "This is the average absolute error on the test dataset; individual forecasts may vary."
            )
        else:
            st.info("Test MAE was not saved in model metadata. Re-run the web-ready notebook save cell.")

        with st.expander("View the observations used"):
            st.dataframe(recent[REQUIRED_COLUMNS], use_container_width=True)
        st.caption(
            f"Model: {metadata.get('model_type', 'GRU')} | Window: {window_size} days | "
            f"Features: {', '.join(metadata['features'])}"
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
else:
    st.info(f"Upload a CSV or select a sample date range with at least {window_size} daily rows.")

st.divider()
st.subheader("About this project")
st.write(
    "This application uses a trained GRU network to predict next-day mean temperature. "
    "It loads the same fitted scaler, feature order and input window size used during training."
)
