"""
Intelligent Predictive Maintenance System — Stage 11: Interactive Streamlit Dashboard
سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه — مرحله ۱۱: داشبورد تعاملی Streamlit

Run with:
    streamlit run app.py

Features:
  1. Engine Health Status & RUL KPIs (with Risk Gauge)
  2. Multi-Sensor Degradation Trends
  3. Anomaly Detection Alerts (Stage 7 integration)
  4. Explainable AI (XAI) Local Attribution Breakdown (Stage 8 integration)
  5. Engine Health & RUL Trajectory History
  6. Maintenance Decision & Resource-Constrained Fleet Scheduling (Stage 10 integration)
  7. Interactive Input: Select NASA Test Engine, Upload Engine CSV, or Simulate Live Sensor Sliders
"""

from __future__ import annotations

import os
import json
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

# Optional Plotly for interactive hover charts (falls back cleanly to matplotlib if missing)
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# Local project modules (Stages 4, 7, 10)
import preprocessing_pipeline as pp
import anomaly_detection as ad
import decision_engine as de


# ==============================================================================
# Page Configuration & Styling
# ==============================================================================

st.set_page_config(
    page_title="Intelligent Predictive Maintenance System",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.0rem;
        font-weight: 700;
        color: #1f4e79;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #555;
        margin-bottom: 1.2rem;
    }
    .status-badge-critical {
        background-color: #c0392b; color: white; padding: 6px 14px;
        border-radius: 6px; font-weight: 700; display: inline-block;
    }
    .status-badge-high {
        background-color: #e67e22; color: white; padding: 6px 14px;
        border-radius: 6px; font-weight: 700; display: inline-block;
    }
    .status-badge-medium {
        background-color: #f1c40f; color: #222; padding: 6px 14px;
        border-radius: 6px; font-weight: 700; display: inline-block;
    }
    .status-badge-low {
        background-color: #27ae60; color: white; padding: 6px 14px;
        border-radius: 6px; font-weight: 700; display: inline-block;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

ARTIFACTS_DIR = "artifacts"
DATA_DIR = "data"
SUBSET = "FD001"
RUL_CAP = 125.0

INFORMATIVE_SENSORS = [
    "sensor_2", "sensor_3", "sensor_4", "sensor_7", "sensor_8",
    "sensor_9", "sensor_11", "sensor_12", "sensor_13", "sensor_14",
    "sensor_15", "sensor_17", "sensor_20", "sensor_21",
]

SENSOR_LABELS = {
    "sensor_2":  "T24 - LPC Outlet Temp (°R)",
    "sensor_3":  "T30 - HPC Outlet Temp (°R)",
    "sensor_4":  "T50 - LPT Outlet Temp (°R)",
    "sensor_7":  "P30 - HPC Outlet Pressure (psia)",
    "sensor_8":  "Nf - Physical Fan Speed (rpm)",
    "sensor_9":  "Nc - Physical Core Speed (rpm)",
    "sensor_11": "Ps30 - HPC Static Pressure (psia)",
    "sensor_12": "phi - Fuel Flow / Ps30 Ratio",
    "sensor_13": "NRf - Corrected Fan Speed (rpm)",
    "sensor_14": "NRc - Corrected Core Speed (rpm)",
    "sensor_15": "BPR - Bypass Ratio",
    "sensor_17": "htBleed - Bleed Enthalpy",
    "sensor_20": "W31 - HPT Coolant Bleed (lbm/s)",
    "sensor_21": "W32 - LPT Coolant Bleed (lbm/s)",
}

# Direction of degradation for each sensor (+1 = increases near failure, -1 = decreases near failure)
DEGRADATION_SIGN = {
    "sensor_2": +1, "sensor_3": +1, "sensor_4": +1, "sensor_7": -1,
    "sensor_8": +1, "sensor_9": +1, "sensor_11": +1, "sensor_12": -1,
    "sensor_13": +1, "sensor_14": +1, "sensor_15": +1, "sensor_17": +1,
    "sensor_20": -1, "sensor_21": -1,
}


# ==============================================================================
# Cached Resource Loaders (Real Artifacts + Graceful Demo Fallback)
# ==============================================================================

def _generate_demo_fleet(n_engines: int = 20) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a realistic synthetic C-MAPSS-like fleet if local data/artifacts are absent."""
    rng = np.random.default_rng(42)
    rows = []
    true_ruls = []

    base_means = {
        "sensor_2": 642.0, "sensor_3": 1585.0, "sensor_4": 1400.0, "sensor_7": 554.0,
        "sensor_8": 2388.0, "sensor_9": 9050.0, "sensor_11": 47.2, "sensor_12": 522.0,
        "sensor_13": 2388.0, "sensor_14": 8135.0, "sensor_15": 8.41, "sensor_17": 392.0,
        "sensor_20": 39.0, "sensor_21": 23.4,
    }
    base_scales = {
        "sensor_2": 1.2, "sensor_3": 12.0, "sensor_4": 18.0, "sensor_7": 2.0,
        "sensor_8": 0.18, "sensor_9": 35.0, "sensor_11": 0.65, "sensor_12": 1.6,
        "sensor_13": 0.18, "sensor_14": 30.0, "sensor_15": 0.08, "sensor_17": 3.0,
        "sensor_20": 0.35, "sensor_21": 0.22,
    }

    for uid in range(1, n_engines + 1):
        total_life = int(rng.integers(150, 260))
        true_rul = int(rng.integers(6, 130))
        observed = max(40, total_life - true_rul)
        true_ruls.append({"unit_number": uid, "RUL": true_rul})

        for c in range(1, observed + 1):
            rem = total_life - c
            deg = max(0.0, (110.0 - rem) / 110.0) ** 2
            row = {
                "unit_number": uid,
                "time_in_cycles": c,
                "operational_setting_1": 0.0,
                "operational_setting_2": 0.0,
                "operational_setting_3": 100.0,
            }
            for s in range(1, 22):
                col = f"sensor_{s}"
                if col in base_means:
                    sign = DEGRADATION_SIGN[col]
                    row[col] = base_means[col] + sign * base_scales[col] * 2.4 * deg + rng.normal(0, base_scales[col] * 0.15)
                else:
                    row[col] = 100.0
            rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(true_ruls)


@st.cache_resource
def load_system_resources():
    """Load trained models & datasets if available; otherwise initialize Demo Simulation Mode."""
    resources = {
        "mode": "DEMO_SIMULATION",
        "pipeline": None,
        "rul_model": None,
        "rul_model_name": "Demo Degradation Estimator",
        "rul_features": None,
        "anomaly_detector": None,
        "test_raw": None,
        "rul_test_raw": None,
        "sensor_cols": INFORMATIVE_SENSORS,
    }

    # 1. Load NASA C-MAPSS test data if present
    test_path = os.path.join(DATA_DIR, f"test_{SUBSET}.txt")
    rul_path = os.path.join(DATA_DIR, f"RUL_{SUBSET}.txt")
    if os.path.exists(test_path) and os.path.exists(rul_path):
        _, test_raw, rul_test_raw = pp.load_cmapss_subset(data_dir=DATA_DIR, subset=SUBSET)
        resources["test_raw"] = test_raw
        resources["rul_test_raw"] = rul_test_raw
    else:
        demo_test, demo_rul = _generate_demo_fleet(n_engines=20)
        resources["test_raw"] = demo_test
        resources["rul_test_raw"] = demo_rul

    # 2. Load trained Stage 4 preprocessing pipeline & Stage 5 RUL model
    pipe_path = os.path.join(ARTIFACTS_DIR, "preprocessing_pipeline_std.joblib")
    model_path = os.path.join(ARTIFACTS_DIR, "best_baseline_model.joblib")
    if os.path.exists(pipe_path) and os.path.exists(model_path):
        try:
            resources["pipeline"] = pp.load_pipeline(pipe_path)
            bundle = joblib.load(model_path)
            resources["rul_model"] = bundle["model"]
            resources["rul_model_name"] = bundle.get("model_name", "Trained Model")
            resources["rul_features"] = bundle["features"]
            resources["mode"] = "TRAINED_MODEL"
        except Exception:
            pass

    # 3. Load trained Stage 7 Anomaly Detector (or fit lightweight Isolation Forest on healthy demo cycles)
    anom_path = os.path.join(ARTIFACTS_DIR, "best_anomaly_detector.joblib")
    if os.path.exists(anom_path):
        try:
            resources["anomaly_detector"] = ad.BaseAnomalyDetector.load(anom_path)
        except Exception:
            pass

    if resources["anomaly_detector"] is None:
        healthy_df = ad.extract_healthy_cycles(resources["test_raw"], healthy_cycles_limit=20)
        det = ad.IsolationForestDetector(n_estimators=100, threshold_quantile=0.95, random_state=42)
        det.fit(healthy_df[INFORMATIVE_SENSORS].values)
        resources["anomaly_detector"] = det

    return resources


# ==============================================================================
# Inference, History & XAI Helpers
# ==============================================================================

def predict_engine_trajectory(engine_df: pd.DataFrame, res: dict) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Predict RUL across every cycle of `engine_df` and compute local sensor
    attributions (XAI) for the final cycle.
    """
    df_sorted = engine_df.sort_values("time_in_cycles").reset_index(drop=True)
    sensor_cols = res["sensor_cols"]

    if res["mode"] == "TRAINED_MODEL" and res["pipeline"] is not None and res["rul_model"] is not None:
        X_feat = res["pipeline"].transform(df_sorted[pp.ALL_COLS])
        preds = np.clip(res["rul_model"].predict(X_feat[res["rul_features"]]), 0.0, RUL_CAP)

        # Fast local XAI: perturbation-based sensor attribution on the final cycle
        # (works reliably for any trained model without heavy SHAP overhead in UI)
        last_pred = float(preds[-1])
        healthy_ref = df_sorted.iloc[: min(5, len(df_sorted))]
        attributions = {}
        for s in sensor_cols:
            df_pert = df_sorted.copy()
            df_pert[s] = float(healthy_ref[s].mean())
            X_p = res["pipeline"].transform(df_pert[pp.ALL_COLS])
            p_pert = float(np.clip(res["rul_model"].predict(X_p.iloc[[-1]][res["rul_features"]])[0], 0.0, RUL_CAP))
            # Negative value = sensor pushed RUL DOWN (signaling degradation)
            attributions[s] = round(last_pred - p_pert, 2)
        return preds, attributions

    # Demo Simulation Mode: physics-consistent normalized degradation index
    healthy_ref = df_sorted.iloc[: min(10, len(df_sorted))]
    fleet_std = res["test_raw"][sensor_cols].std().replace(0, 1.0)

    z_scores = pd.DataFrame(index=df_sorted.index)
    for s in sensor_cols:
        sign = DEGRADATION_SIGN.get(s, 1)
        z_scores[s] = sign * (df_sorted[s] - healthy_ref[s].mean()) / fleet_std[s]

    deg_index = np.clip(z_scores.mean(axis=1).rolling(5, min_periods=1).mean(), 0.0, 3.0)
    preds = np.clip(RUL_CAP - deg_index * 45.0, 2.0, RUL_CAP).values

    # Local XAI attribution for the final cycle
    last_z = z_scores.iloc[-1]
    attributions = {s: round(float(-last_z[s] * 3.5), 2) for s in sensor_cols}
    return preds, attributions


def render_gauge_chart(rul_value: float, title: str = "Predicted RUL (Cycles)"):
    """Render an industrial RUL gauge using Plotly (or metric fallback)."""
    if not HAS_PLOTLY:
        st.metric(title, f"{rul_value:.1f} Cycles")
        return

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=rul_value,
            number={"suffix": " cycles", "font": {"size": 28}},
            title={"text": title, "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 125], "tickwidth": 1},
                "bar": {"color": "#1f4e79"},
                "steps": [
                    {"range": [0, 20], "color": "#f5b7b1"},
                    {"range": [20, 50], "color": "#fad7a0"},
                    {"range": [50, 100], "color": "#f9e79f"},
                    {"range": [100, 125], "color": "#abebc6"},
                ],
                "threshold": {
                    "line": {"color": "#c0392b", "width": 4},
                    "thickness": 0.75,
                    "value": 20,
                },
            },
        )
    )
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=40, b=10))
    st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# Main Application Layout
# ==============================================================================

res = load_system_resources()
test_raw = res["test_raw"]
rul_test_raw = res["rul_test_raw"]

# Header
st.markdown('<div class="main-header">✈️ Intelligent Predictive Maintenance System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Turbofan Engine RUL Prediction • Anomaly Detection • Explainable AI (XAI) • Maintenance Decision & Scheduling</div>',
    unsafe_allow_html=True,
)

# Mode banner
if res["mode"] == "TRAINED_MODEL":
    st.success(f"**Live Trained Model Mode** — Active RUL Model: `{res['rul_model_name']}` | Anomaly Detector: `{res['anomaly_detector'].name}`")
else:
    st.info(
        "**Interactive Demo Mode** (trained `.joblib` artifacts not found in `artifacts/`). "
        "Run Stages 4–7 notebooks to automatically switch to your trained NASA C-MAPSS models."
    )

# Sidebar Controls
st.sidebar.header("⚙️ System Controls")

input_mode = st.sidebar.radio(
    "Data Input Source / منبع داده موتور",
    options=[
        "Select Engine from Fleet",
        "Upload Engine CSV / TXT",
        "Live Sensor Simulator (What-If)",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("🛠️ Decision Policy (Demo Thresholds)")
crit_thresh = st.sidebar.slider("Critical Threshold (< cycles)", 10, 35, 20)
high_thresh = st.sidebar.slider("Schedule Maintenance (< cycles)", 35, 70, 50)
norm_thresh = st.sidebar.slider("Normal Monitoring (> cycles)", 80, 120, 100)
max_bays = st.sidebar.slider("Maintenance Bays (Capacity)", 1, 6, 3)

decision_cfg = de.DecisionConfig(
    normal_min_rul=float(norm_thresh),
    enhanced_min_rul=float(high_thresh),
    schedule_min_rul=float(crit_thresh),
)
decision_engine = de.MaintenanceDecisionEngine(config=decision_cfg)

# ==============================================================================
# Acquire Selected / Uploaded / Simulated Engine Data
# ==============================================================================

available_units = sorted(test_raw["unit_number"].unique().tolist())
selected_unit_id = available_units[0]
reference_true_rul: Optional[float] = None

if input_mode == "Select Engine from Fleet":
    selected_unit_id = st.sidebar.selectbox("Select Engine Unit #", available_units, index=0)
    engine_df = test_raw[test_raw["unit_number"] == selected_unit_id].copy()
    if rul_test_raw is not None:
        match = rul_test_raw[rul_test_raw["unit_number"] == selected_unit_id]
        if not match.empty:
            reference_true_rul = float(match["RUL"].values[0])

elif input_mode == "Upload Engine CSV / TXT":
    uploaded = st.sidebar.file_uploader("Upload single-engine CSV or space-separated TXT (26 C-MAPSS columns)", type=["csv", "txt"])
    if uploaded is not None:
        try:
            if uploaded.name.endswith(".csv"):
                engine_df = pd.read_csv(uploaded)
            else:
                engine_df = pd.read_csv(uploaded, sep=r"\s+", header=None, names=pp.ALL_COLS)
            if "unit_number" not in engine_df.columns:
                engine_df.columns = pp.ALL_COLS[: engine_df.shape[1]]
            selected_unit_id = int(engine_df["unit_number"].iloc[0])
            st.sidebar.success(f"Loaded {len(engine_df)} cycles for Unit #{selected_unit_id}")
        except Exception as e:
            st.sidebar.error(f"Failed to parse file: {e}")
            engine_df = test_raw[test_raw["unit_number"] == available_units[0]].copy()
    else:
        st.sidebar.warning("No file uploaded yet — showing Unit #1 as preview.")
        engine_df = test_raw[test_raw["unit_number"] == available_units[0]].copy()

else:
    # Live Sensor Simulator: start from Unit #1 and let user inject degradation stress
    base_unit = st.sidebar.selectbox("Base Engine Template", available_units, index=0)
    selected_unit_id = base_unit
    engine_df = test_raw[test_raw["unit_number"] == base_unit].copy().sort_values("time_in_cycles").reset_index(drop=True)

    st.sidebar.markdown("**Inject Sensor Stress (Last 10 Cycles):**")
    stress_s11 = st.sidebar.slider("HPC Static Pressure (sensor_11) +σ", 0.0, 4.0, 1.5, 0.1)
    stress_s4  = st.sidebar.slider("LPT Outlet Temp (sensor_4) +σ", 0.0, 4.0, 1.2, 0.1)
    stress_s15 = st.sidebar.slider("Bypass Ratio (sensor_15) +σ", 0.0, 4.0, 1.0, 0.1)
    stress_s7  = st.sidebar.slider("HPC Outlet Pressure (sensor_7) -σ", 0.0, 4.0, 1.0, 0.1)

    stds = test_raw[INFORMATIVE_SENSORS].std()
    tail_idx = engine_df.index[-min(10, len(engine_df)) :]
    ramp = np.linspace(0.2, 1.0, len(tail_idx))
    engine_df.loc[tail_idx, "sensor_11"] += stress_s11 * stds["sensor_11"] * ramp
    engine_df.loc[tail_idx, "sensor_4"]  += stress_s4  * stds["sensor_4"]  * ramp
    engine_df.loc[tail_idx, "sensor_15"] += stress_s15 * stds["sensor_15"] * ramp
    engine_df.loc[tail_idx, "sensor_7"]  -= stress_s7  * stds["sensor_7"]  * ramp

# ==============================================================================
# Run Full Intelligence Stack on Selected Engine
# ==============================================================================

rul_trajectory, xai_attributions = predict_engine_trajectory(engine_df, res)
current_pred_rul = float(rul_trajectory[-1])

anom_df = ad.generate_engine_alerts(
    res["anomaly_detector"],
    engine_df,
    res["sensor_cols"],
    min_consecutive=3,
)
current_anom_status = str(anom_df.iloc[-1]["status"])
current_anom_score = float(anom_df.iloc[-1]["anomaly_score"])
anom_threshold = float(anom_df.iloc[-1]["threshold"])

# Top 3 sensors pushing RUL down
top_drivers = [k for k, _ in sorted(xai_attributions.items(), key=lambda kv: kv[1])[:3]]

recommendation = decision_engine.evaluate_engine(
    unit_number=selected_unit_id,
    predicted_rul=current_pred_rul,
    anomaly_status=current_anom_status,
    top_sensors=top_drivers,
)

# ==============================================================================
# Dashboard Tabs
# ==============================================================================

tab_monitor, tab_sensors, tab_xai, tab_fleet = st.tabs([
    "📊 Engine Health & Decision",
    "📈 Sensor Trends & Anomaly Alerts",
    "🧠 Explainable AI (XAI)",
    "📅 Fleet Overview & Scheduling",
])

# --- TAB 1: Engine Health, RUL, Alerts & Maintenance Recommendation ---
with tab_monitor:
    col_g, col_kpi1, col_kpi2 = st.columns([1.3, 1.2, 1.5])

    with col_g:
        render_gauge_chart(recommendation.effective_rul, title=f"Unit #{selected_unit_id} — Effective RUL")

    with col_kpi1:
        st.metric("Predicted RUL (Model)", f"{recommendation.predicted_rul:.1f} cycles")
        st.metric("Current Operating Cycle", f"{int(engine_df['time_in_cycles'].max())} cycles")
        st.metric("Operational Risk Score", f"{recommendation.risk_score:.1f} / 100")
        if reference_true_rul is not None:
            st.caption(f"Reference NASA True RUL: **{reference_true_rul:.0f} cycles**")

    with col_kpi2:
        sev = recommendation.severity_label
        badge_cls = f"status-badge-{sev.lower()}"
        st.markdown(f"**Engine Status:** <span class='{badge_cls}'>{sev}</span>", unsafe_allow_html=True)
        st.markdown(f"### 🛠️ {recommendation.action_en}")
        st.markdown(f"**پیشنهاد سیستم:** {recommendation.action_fa}")
        st.write(f"**Anomaly Detector:** `{current_anom_status}` (Score: `{current_anom_score:.3f}` vs Threshold: `{anom_threshold:.3f}`)")
        st.write(f"**Key Contributing Sensors:** `{', '.join(top_drivers)}`")
        st.info(recommendation.rationale)

    st.markdown("---")
    st.subheader("📉 Engine Health & RUL Trajectory History / تاریخچه وضعیت موتور")

    hist_df = pd.DataFrame({
        "Cycle": engine_df.sort_values("time_in_cycles")["time_in_cycles"].values,
        "Predicted RUL": rul_trajectory,
        "Anomaly Score": anom_df["anomaly_score"].values,
    })

    if HAS_PLOTLY:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(x=hist_df["Cycle"], y=hist_df["Predicted RUL"], mode="lines", name="Predicted RUL", line=dict(color="#1f4e79", width=3)))
        fig_hist.add_hline(y=crit_thresh, line_dash="dash", line_color="#c0392b", annotation_text=f"Critical ({crit_thresh})")
        fig_hist.add_hline(y=high_thresh, line_dash="dot", line_color="#e67e22", annotation_text=f"Schedule ({high_thresh})")
        fig_hist.update_layout(height=340, xaxis_title="Operating Cycle", yaxis_title="Predicted RUL (Cycles)", margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.line_chart(hist_df.set_index("Cycle")[["Predicted RUL"]])

# --- TAB 2: Sensor Trends & Anomaly Alerts ---
with tab_sensors:
    st.subheader("📈 Multi-Sensor Degradation Monitoring")
    selected_sensors = st.multiselect(
        "Select Sensors to Inspect",
        options=res["sensor_cols"],
        default=["sensor_11", "sensor_4", "sensor_15", "sensor_7"],
        format_func=lambda s: f"{s} — {SENSOR_LABELS.get(s, '')}",
    )

    if selected_sensors:
        sorted_eng = engine_df.sort_values("time_in_cycles")
        if HAS_PLOTLY:
            # Normalize selected sensors to [0, 1] for clean overlay comparison
            norm_df = pd.DataFrame({"Cycle": sorted_eng["time_in_cycles"].values})
            for s in selected_sensors:
                vals = sorted_eng[s].values
                denom = (vals.max() - vals.min()) if (vals.max() - vals.min()) > 1e-9 else 1.0
                norm_df[s] = (vals - vals.min()) / denom
            fig_s = px.line(norm_df, x="Cycle", y=selected_sensors, title="Normalized Sensor Trends [0, 1]")
            fig_s.update_layout(height=360, yaxis_title="Normalized Reading")
            st.plotly_chart(fig_s, use_container_width=True)
        else:
            st.line_chart(sorted_eng.set_index("time_in_cycles")[selected_sensors])

    st.markdown("---")
    st.subheader("🚨 Anomaly Detection Score & Alert Timeline")
    if HAS_PLOTLY:
        fig_a = go.Figure()
        fig_a.add_trace(go.Scatter(x=anom_df["time_in_cycles"], y=anom_df["anomaly_score"], mode="lines", name="Anomaly Score", line=dict(color="#2c3e50", width=2)))
        fig_a.add_hline(y=anom_threshold, line_dash="dash", line_color="crimson", annotation_text="Alert Threshold")
        alert_pts = anom_df[anom_df["alert_active"] == 1]
        if not alert_pts.empty:
            fig_a.add_trace(go.Scatter(x=alert_pts["time_in_cycles"], y=alert_pts["anomaly_score"], mode="markers", name="Sustained ALERT", marker=dict(color="#e74c3c", size=7)))
        fig_a.update_layout(height=320, xaxis_title="Operating Cycle", yaxis_title="Anomaly Score")
        st.plotly_chart(fig_a, use_container_width=True)
    else:
        st.line_chart(anom_df.set_index("time_in_cycles")[["anomaly_score", "threshold"]])

# --- TAB 3: Explainable AI (XAI) ---
with tab_xai:
    st.subheader(f"🧠 Local Prediction Explanation — Unit #{selected_unit_id} (Predicted RUL = {current_pred_rul:.1f} cycles)")
    st.caption(
        "Negative values (red) indicate sensors whose degraded readings pushed the predicted RUL **down**. "
        "Note: Feature attribution reflects model influence, not necessarily physical root-cause proof."
    )

    xai_df = pd.DataFrame([
        {
            "Sensor": s,
            "Description": SENSOR_LABELS.get(s, s),
            "Attribution (Cycles)": val,
            "Direction": "Reduces RUL (Degradation)" if val < 0 else "Increases RUL (Healthy)",
        }
        for s, val in xai_attributions.items()
    ]).sort_values("Attribution (Cycles)")

    if HAS_PLOTLY:
        fig_xai = px.bar(
            xai_df,
            x="Attribution (Cycles)",
            y="Sensor",
            color="Direction",
            orientation="h",
            hover_data=["Description"],
            color_discrete_map={
                "Reduces RUL (Degradation)": "#c0392b",
                "Increases RUL (Healthy)": "#2980b9",
            },
            title="Sensor-Level Attribution for Current Cycle Prediction",
        )
        fig_xai.update_layout(height=460, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig_xai, use_container_width=True)
    else:
        st.bar_chart(xai_df.set_index("Sensor")["Attribution (Cycles)"])

    st.dataframe(xai_df, use_container_width=True, hide_index=True)

# --- TAB 4: Fleet Overview & Resource-Constrained Maintenance Scheduling ---
with tab_fleet:
    st.subheader("📅 Fleet-Wide Maintenance Decisions & Resource-Constrained Schedule")
    st.caption(f"Scheduling Horizon: Effective RUL ≤ {high_thresh} cycles | Available Maintenance Bays: **{max_bays}**")

    # Compute fleet summary (first 25 engines for snappy interactive demo)
    fleet_sample_ids = available_units[:25]
    fleet_rows = []
    for uid in fleet_sample_ids:
        u_df = test_raw[test_raw["unit_number"] == uid]
        u_preds, _ = predict_engine_trajectory(u_df, res)
        u_anom = ad.generate_engine_alerts(res["anomaly_detector"], u_df, res["sensor_cols"], min_consecutive=3)
        fleet_rows.append({
            "unit_number": uid,
            "predicted_rul": float(u_preds[-1]),
            "anomaly_status": str(u_anom.iloc[-1]["status"]),
        })

    fleet_decisions = decision_engine.evaluate_fleet(pd.DataFrame(fleet_rows))
    scheduler = de.MaintenanceScheduler(
        max_bays=max_bays,
        repair_duration_cycles=5,
        schedule_horizon_rul=float(high_thresh),
        config=decision_cfg,
    )
    schedule_df, kpis = scheduler.schedule_fleet(fleet_decisions)

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Engines Scheduled", kpis["engines_scheduled"])
    k2.metric("On-Time Rate", f"{kpis['on_time_rate (%)']}%")
    k3.metric("At-Risk (Overflow)", kpis["at_risk_count"])
    k4.metric("Est. Savings vs Reactive", f"${kpis['avoided_failure_savings ($)']:,.0f}")

    if not schedule_df.empty:
        st.markdown("#### Maintenance Bay Gantt Schedule")
        if HAS_PLOTLY:
            fig_gantt = go.Figure()
            color_map = {
                "ON-TIME (Within Buffer)": "#27ae60",
                "ON-TIME (Tight Margin)": "#f39c12",
                "AT RISK (Capacity Overflow)": "#c0392b",
            }
            for _, r in schedule_df.iterrows():
                fig_gantt.add_trace(
                    go.Bar(
                        y=[r["assigned_bay"]],
                        x=[r["duration_cycles"]],
                        base=[r["start_cycle"]],
                        orientation="h",
                        name=f"Unit #{int(r['unit_number'])}",
                        text=f"U#{int(r['unit_number'])}",
                        textposition="inside",
                        marker_color=color_map.get(r["schedule_status"], "#2980b9"),
                        hovertemplate=(
                            f"Unit #{int(r['unit_number'])}<br>"
                            f"Bay: {r['assigned_bay']}<br>"
                            f"Start–End: Cycle {r['start_cycle']}–{r['end_cycle']}<br>"
                            f"Status: {r['schedule_status']}<extra></extra>"
                        ),
                        showlegend=False,
                    )
                )
            fig_gantt.update_layout(
                barmode="overlay",
                height=300,
                xaxis_title="Planning Horizon (Cycles from Now)",
                yaxis_title="Maintenance Bay",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(fig_gantt, use_container_width=True)

        st.dataframe(schedule_df, use_container_width=True, hide_index=True)
    else:
        st.success("No engines currently require scheduled maintenance within the selected horizon.")

    with st.expander("View Full Fleet Decision Table"):
        st.dataframe(
            fleet_decisions[["unit_number", "predicted_rul", "effective_rul", "anomaly_status", "severity_label", "action_fa", "risk_score"]],
            use_container_width=True,
            hide_index=True,
        )
