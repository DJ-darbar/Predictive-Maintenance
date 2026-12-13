# ✈️ Intelligent Predictive Maintenance System (IPMS)

### سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه (تخمین RUL، تشخیص ناهنجاری و هوش مصنوعی توضیح‌پذیر)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-f7931e?logo=scikit-learn)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-189fdd)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 1. Problem Statement | معرفی مسئله

**EN:**  
Unexpected industrial machinery failures cause costly downtime, safety hazards, and inefficient maintenance schedules. This project implements an end-to-end **Intelligent Predictive Maintenance System (IPMS)** for aircraft turbofan engines using the **NASA C-MAPSS** run-to-failure dataset. Moving beyond pure **Remaining Useful Life (RUL)** regression, the system integrates **Unsupervised Anomaly Detection**, **Explainable AI (XAI)**, a **Resource-Constrained Maintenance Decision & Scheduling Engine**, and an interactive **Streamlit Dashboard**.

**FA:**  
خرابی ناگهانی تجهیزات صنعتی منجر به توقف‌های پرهزینه خط تولید و خطرات ایمنی می‌شود. این پروژه یک **سیستم جامع و هوشمند نگهداری پیش‌بینانه (IPMS)** برای موتورهای توربوفن (بر اساس دیتاست رسمی NASA C-MAPSS) پیاده‌سازی می‌کند که علاوه بر پیش‌بینی عمر مفید باقی‌مانده (**RUL**)، شامل **تشخیص ناهنجاری سنسورها**، **توضیح‌پذیری مدل (XAI)**، **موتور تصمیم‌گیری و زمان‌بندی تعمیرات با محدودیت منابع** و **داشبورد تعاملی Streamlit** است.

---

## 2. System Architecture | معماری سیستم

```text
┌───────────────────────────┐      ┌─────────────────────────────────────────────────┐
│  Raw Multivariate Sensors │ ───► │  Leak-Free Pipeline (preprocessing_pipeline.py) │
│  (NASA C-MAPSS: 26 cols)  │      │  • Constant Sensor Removal                      │
└───────────────────────────┘      │  • Per-Engine Rolling / EWMA / Baseline Drift   │
                                   │  • Piecewise RUL (cap = 125 cycles)             │
                                   │  • Engine-Grouped Split + Scaling               │
                                   └────────────────────────┬────────────────────────┘
                                                            │
                         ┌──────────────────────────────────┴──────────────────────────────────┐
                         ▼                                                                     ▼
      ┌─────────────────────────────────────┐                               ┌─────────────────────────────────────┐
      │   RUL Prediction Models             │                               │   Anomaly Detection Module          │
      │   • Tabular: Linear, Ridge, RF,     │                               │   (anomaly_detection.py)            │
      │     Gradient Boosting, XGBoost      │                               │   • Isolation Forest                │
      │   • Deep Learning (30-cycle window):│                               │   • One-Class SVM                   │
      │     LSTM, GRU, 1D CNN, CNN-LSTM     │                               │   • PyTorch Autoencoder             │
      └──────────────────┬──────────────────┘                               │   • 3-Cycle Persistence Filter      │
                         │                                                  └──────────────────┬──────────────────┘
                         ▼                                                                     │
      ┌─────────────────────────────────────┐                                                  │
      │   Explainable AI (XAI) Layer        │                                                  │
      │   • SHAP & Permutation Importance   │                                                  │
      │   • Integrated Gradients (2D Time×S)│                                                  │
      │   • Feature/Temporal Occlusion      │                                                  │
      │   • Faithfulness & Stability Audit  │                                                  │
      └──────────────────┬──────────────────┘                                                  │
                         │                                                                     │
                         └──────────────────────────────────┬──────────────────────────────────┘
                                                            ▼
                                   ┌─────────────────────────────────────────────────┐
                                   │  Decision & Scheduling (decision_engine.py)     │
                                   │  • Risk Scoring & Anomaly Escalation            │
                                   │  • Priority-Weighted EDF Bay Scheduler          │
                                   └────────────────────────┬────────────────────────┘
                                                            ▼
                                   ┌─────────────────────────────────────────────────┐
                                   │  Interactive Streamlit Dashboard (app.py)       │
                                   │  • Live RUL Gauge, Trends, XAI & Gantt Schedule │
                                   └─────────────────────────────────────────────────┘
```

---

## 3. Repository Structure | ساختار مخزن

```text
Predictive-Maintenance/
├── data/
│   └── README.md                             # Instructions to download NASA C-MAPSS (raw files git-ignored)
├── artifacts/
│   ├── benchmark_plots/                      # Final model comparison & NASA score charts
│   ├── xai_plots/                            # SHAP, Permutation, Integrated Gradients & Audit plots
│   ├── decision_plots/                       # Fleet decision summary & Maintenance Gantt chart
│   ├── final_benchmark_results.csv           # Unified 9-model benchmark results
│   ├── baseline_results.csv                  # Stage 5 tabular model metrics
│   ├── timeseries_results.csv                # Stage 6 deep learning model metrics
│   ├── anomaly_results.csv                   # Stage 7 anomaly detection proxy metrics
│   ├── fleet_decisions.csv                   # Stage 10 prioritized fleet recommendations
│   ├── maintenance_schedule.csv              # Stage 10 resource-constrained bay schedule
│   └── ts_model_config.json                  # Best sequence model metadata
├── assets/
│   ├── dashboard_health.png                  # Dashboard Tab 1: Health, RUL Gauge & Decision
│   ├── dashboard_xai.png                     # Dashboard Tab 3: Local XAI Attribution
│   └── dashboard_scheduling.png              # Dashboard Tab 4: Fleet Gantt Scheduler
├── 01_EDA.ipynb                              # Stage 3: Exploratory Data Analysis & sensor screening
├── 02_Preprocessing.ipynb                    # Stage 4: Leak-free preprocessing & Feature Engineering
├── 03_Baseline_Models.ipynb                  # Stage 5: 5 Tabular Baselines + 5-Fold GroupKFold
├── 04_Time_Series_Models.ipynb               # Stage 6: Sliding-window Deep Learning (LSTM, GRU, 1D-CNN, CNN-LSTM)
├── 05_Anomaly_Detection.ipynb                # Stage 7: Isolation Forest, One-Class SVM, Autoencoder
├── 06_Explainable_AI.ipynb                   # Stage 8: SHAP, Integrated Gradients, Occlusion & Audit
├── 07_Scientific_Evaluation_Benchmark.ipynb  # Stage 9: Final Scientific Benchmark & Leakage Audit
├── 08_Maintenance_Decision_System.ipynb      # Stage 10: Decision Engine & Maintenance Bay Scheduling
├── preprocessing_pipeline.py                 # Reusable leak-free scikit-learn pipeline
├── anomaly_detection.py                      # Standalone Anomaly Detection module
├── decision_engine.py                        # Standalone Decision Engine & EDF Scheduler
├── app.py                                    # Stage 11: Interactive Streamlit Dashboard
├── Problem_Definition.md                     # Stage 1: Bilingual problem formulation
├── Data_Dictionary.md                        # Stage 2: NASA C-MAPSS 26-column physical dictionary
├── Explainability_Report.md                  # Stage 8: XAI methodology & scientific caveats
├── Model_Benchmark_Report.md                 # Stage 9: Strengths/weaknesses & benchmark analysis
├── requirements.txt                          # Python dependencies
├── .gitignore                                # Excludes raw dataset, venv, cache & heavy binaries
├── LICENSE                                   # MIT License
└── README.md
```

---

## 4. Dataset Source & Terms of Use | منبع دیتاست و شرایط استفاده

- **Dataset:** NASA C-MAPSS (_Commercial Modular Aero-Propulsion System Simulation_) — Turbofan Engine Degradation Simulation Dataset (`FD001` primary benchmark, extensible to `FD002`–`FD004`).
- **Source:** NASA Prognostics Data Repository (public domain / open research dataset by NASA Ames Research Center).
- **Terms:** Raw dataset files (`data/*.txt`) are **not** committed to this repository. Follow [`data/README.md`](data/README.md) to download and place the files locally.

---

## 5. Preprocessing & Feature Engineering | روش‌های پیش‌پردازش و مهندسی ویژگی

To guarantee **zero data leakage**, all transformers in [`preprocessing_pipeline.py`](preprocessing_pipeline.py) are fitted strictly on the training split:

1. **Engine-Level Splitting:** `GroupShuffleSplit` on `unit_number` (80% Train / 20% Validation engines) — performed _before_ scaling and _before_ sliding-window construction.
2. **Statistical Constant-Feature Removal:** Drops 7 constant/quasi-constant sensors (`sensor_1, 5, 6, 10, 16, 18, 19`) and constant operational settings in `FD001`, retaining **14 informative sensors**.
3. **Piecewise Linear RUL Target:** $RUL = \min(T_{\text{failure}} - t,\ 125)$ to focus model capacity on the active degradation phase.
4. **Per-Engine Temporal Features (Tabular):** Rolling Mean & Std (windows 5, 15), EWMA (`span=10`), Sensor Differences (lags 1, 5), Initial Healthy Baseline Drift, and Cycle features.
5. **Sliding Windows (Deep Learning):** 30-cycle windows of shape `(N, 30, 14)` constructed strictly within each engine.
6. **Normalization:** `StandardScaler` (tabular) and `MinMaxScaler` (sequence models), fitted strictly on Train.

---

## 6. Evaluated Models | مدل‌های بررسی‌شده

| Paradigm                      | Models                                                                             | Purpose                                                             |
| :---------------------------- | :--------------------------------------------------------------------------------- | :------------------------------------------------------------------ |
| **Tabular Baselines**         | Linear Regression, Ridge Regression, Random Forest, Gradient Boosting, **XGBoost** | Establish reproducible benchmarks on engineered per-cycle features  |
| **Time-Series Deep Learning** | **LSTM**, **GRU**, **1D CNN**, **CNN-LSTM**                                        | Capture multi-cycle temporal degradation trajectories directly      |
| **Anomaly Detection**         | **Isolation Forest**, **One-Class SVM**, **PyTorch Autoencoder**                   | Unsupervised/novelty early-warning alerts trained on healthy cycles |

---

## 7. Benchmark Results | نتایج واقعی و مقایسه مدل‌ها

All 8 RUL models were evaluated on `NASA C-MAPSS FD001` under an identical leak-free protocol using **RMSE**, **MAE**, **$R^2$**, and the official asymmetric **NASA PHM Score** (which penalizes _late_ predictions more harshly than _early_ predictions).  
Complete machine-readable metrics are exported to [`artifacts/final_benchmark_results.csv`](artifacts/final_benchmark_results.csv) and analyzed in [`Model_Benchmark_Report.md`](Model_Benchmark_Report.md).

| Rank  | Model                 | Paradigm                 |  Val RMSE  | Test RMSE (True RUL) | Test MAE  | Test $R^2$ | Test NASA Score | Train Time (s) |
| :---: | :-------------------- | :----------------------- | :--------: | :------------------: | :-------: | :--------: | :-------------: | :------------: |
| **1** | **Gradient Boosting** | Tabular (Stage 5)        | **10.609** |      **12.671**      | **9.346** | **0.9070** |    **206.3**    |     244.94     |
| **2** | **Random Forest**     | Tabular (Stage 5)        |   11.316   |        13.553        |  10.064   |   0.8936   |      249.9      |     94.81      |
| **3** | **GRU**               | Time-Series DL (Stage 6) |   11.600   |        14.703        |  10.628   |   0.8748   |      408.8      |     433.95     |
| **4** | **LSTM**              | Time-Series DL (Stage 6) |   11.832   |        15.144        |  11.207   |   0.8672   |      416.8      |     196.37     |
| **5** | **CNN-LSTM**          | Time-Series DL (Stage 6) |   13.798   |        15.751        |  11.578   |   0.8563   |      328.3      |     46.37      |
| **6** | **Ridge Regression**  | Tabular (Stage 5)        |   15.233   |        17.279        |  13.993   |   0.8271   |      447.2      |      0.04      |
| **7** | **Linear Regression** | Tabular (Stage 5)        |   15.316   |        17.358        |  14.070   |   0.8255   |      454.4      |      0.26      |
| **8** | **1D CNN**            | Time-Series DL (Stage 6) |   16.795   |        19.288        |  14.965   |   0.7846   |      661.5      |     98.91      |

---

## 8. Comparison Charts & Explainability | نمودارهای مقایسه و توضیح‌پذیری

### 1. Model Benchmark Across 4 Metrics (RMSE, MAE, R², NASA PHM Score)

![Model Benchmark 4 Metrics](artifacts/benchmark_plots/02_final_benchmark_4metrics.png)

### 2. Risk–Accuracy Trade-off & Generalization Analysis

![RMSE vs NASA Score and Generalization](artifacts/benchmark_plots/03_rmse_vs_nasa_and_generalization.png)

### 3. Local SHAP Explanation (Critical Engine)

![SHAP Local Critical Engine](artifacts/xai_plots/03_shap_local_critical_engine.png)

### 4. 2D Integrated Gradients (`Time × Sensor` Attribution)

![2D Integrated Gradients](artifacts/xai_plots/04_integrated_gradients_2d.png)

### 5. Resource-Constrained Maintenance Bay Gantt Schedule

![Maintenance Bay Gantt Chart](artifacts/decision_plots/02_maintenance_gantt_chart.png)

<details>
<summary><b>📊 View Additional Diagnostic, XAI & Fleet Plots (6 More Charts)</b></summary>

#### NASA Asymmetric Scoring Curve

![NASA Asymmetric Score Curve](artifacts/benchmark_plots/01_nasa_asymmetric_score_curve.png)

#### Global Permutation Importance

![Permutation Importance](artifacts/xai_plots/01_permutation_importance.png)

#### Global SHAP Beeswarm Summary

![SHAP Global Beeswarm](artifacts/xai_plots/02_shap_global_beeswarm.png)

#### Feature & Temporal Occlusion Analysis

![Feature and Temporal Occlusion](artifacts/xai_plots/05_feature_and_temporal_occlusion.png)

#### XAI Faithfulness Audit

![XAI Faithfulness Audit](artifacts/xai_plots/06_xai_faithfulness_audit.png)

#### Fleet Maintenance Decision Summary

![Fleet Decision Summary](artifacts/decision_plots/01_fleet_decision_summary.png)

</details>

---

## 9. Interactive Dashboard | تصاویر Dashboard

The Streamlit dashboard ([`app.py`](app.py)) brings the entire pipeline into an interactive operational console:

- Real-time **Effective RUL Gauge**, risk score (`0–100`), and bilingual maintenance recommendation
- **Sensor Degradation Trends** & **Anomaly Detection Alert Timeline**
- **Local XAI Attribution Breakdown** explaining which sensors drove a low RUL prediction
- **Fleet Maintenance Gantt Scheduler** with adjustable maintenance bay capacity and cost-savings KPIs
- **3 Input Modes:** Fleet selector (`Test FD001`), Engine CSV/TXT upload, and Live What-If Sensor Simulator

### 1. Engine Health, RUL Gauge & Maintenance Decision (Critical Unit)

![Engine Health Dashboard](assets/dashboard_health.png)

### 2. Explainable AI (XAI) Local Sensor Attribution

![Explainable AI Dashboard](assets/dashboard_xai.png)

### 3. Fleet Overview & Resource-Constrained Maintenance Gantt Schedule

![Fleet Maintenance Scheduling](assets/dashboard_scheduling.png)

---

## 10. Installation & Usage | نحوه نصب و اجرا

```bash
# 1. Clone the repository
git clone https://github.com/DJ-darbar/Predictive-Maintenance.git
cd Predictive-Maintenance

# 2. Create and activate a virtual environment
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install ipykernel

# 4. Download NASA C-MAPSS data into data/ (see data/README.md)

# 5. Run notebooks in order (01 -> 08) to train models and regenerate artifacts

# 6. Launch the interactive Streamlit Dashboard
python -m streamlit run app.py
```

> **Note:** If trained `.joblib` artifacts are not yet present in `artifacts/`, `app.py` automatically launches in **Interactive Demo Mode** so the dashboard remains immediately runnable.

---

## 11. Project Limitations & Future Work | محدودیت‌های پروژه

1. **Simulated Benchmark Data:** NASA C-MAPSS is a high-fidelity simulation; real industrial telemetry often includes missing packets, sensor calibration drift, and unmodeled maintenance interventions.
2. **Single-Regime Primary Focus (`FD001`):** Core pipelines are validated on `FD001` (1 operating condition, 1 fault mode). Generalizing to `FD002`–`FD004` requires operating-regime clustering/normalization.
3. **Unlabeled Anomalies:** C-MAPSS lacks ground-truth per-cycle anomaly labels; Stage 7 evaluates anomaly detectors using degradation-proxy metrics rather than true fault-event labels.
4. **XAI $\neq$ Physical Causality:** SHAP and Integrated Gradients measure _model attribution_, not physical root cause—especially under strong sensor multicollinearity.
5. **Demo Decision Thresholds:** Default RUL thresholds (`<20`, `20–50`, `50–100`, `>100`) and cost figures in `decision_engine.py` are illustrative demo defaults and must be calibrated to real-world maintenance economics before production deployment.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
