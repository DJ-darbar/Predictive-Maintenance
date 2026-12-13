# ✈️ Intelligent Predictive Maintenance System (IPMS)
### سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه (تخمین RUL، تشخیص ناهنجاری و هوش مصنوعی توضیح‌پذیر)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-f7931e?logo=scikit-learn)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?logo=streamlit)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 1. Problem Statement | معرفی مسئله

**EN:**  
Unexpected industrial machinery failures cause costly downtime, safety hazards, and inefficient maintenance schedules. This project implements an end-to-end **Intelligent Predictive Maintenance System** for turbofan jet engines using the **NASA C-MAPSS** run-to-failure dataset. Beyond predicting **Remaining Useful Life (RUL)**, the system integrates **Anomaly Detection**, **Explainable AI (XAI)**, a **Resource-Constrained Maintenance Decision & Scheduling Engine**, and an interactive **Streamlit Dashboard**.

**FA:**  
خرابی ناگهانی تجهیزات صنعتی منجر به توقف‌های پرهزینه خط تولید و خطرات ایمنی می‌شود. این پروژه یک **سیستم جامع و هوشمند نگهداری پیش‌بینانه** برای موتورهای توربوفن (بر اساس دیتاست رسمی NASA C-MAPSS) پیاده‌سازی می‌کند که شامل پیش‌بینی عمر مفید باقی‌مانده (**RUL**)، **تشخیص ناهنجاری سنسورها**، **توضیح‌پذیری مدل (XAI)**، **موتور تصمیم‌گیری و زمان‌بندی تعمیرات** و **داشبورد تعاملی Streamlit** است.

---

## 2. System Architecture | معماری سیستم

```text
┌───────────────────────────┐      ┌──────────────────────────────────────────┐
│  Raw Multivariate Sensors │ ───► │  Leak-Free Preprocessing Pipeline (src/) │
│  (NASA C-MAPSS: 26 cols)  │      │  • Constant Sensor Removal               │
└───────────────────────────┘      │  • Per-Engine Rolling / EWMA / Drift     │
                                   │  • Piecewise RUL (cap = 125)             │
                                   │  • Engine-Grouped Split + Scaling        │
                                   └────────────────────┬─────────────────────┘
                                                        │
                         ┌──────────────────────────────┴──────────────────────────────┐
                         ▼                                                             ▼
      ┌─────────────────────────────────────┐                       ┌─────────────────────────────────────┐
      │   RUL Prediction Models             │                       │   Anomaly Detection Module          │
      │   • Tabular: Linear, Ridge, RF,     │                       │   • Isolation Forest                │
      │     Gradient Boosting, XGBoost      │                       │   • One-Class SVM                   │
      │   • Deep Learning (30-cycle window):│                       │   • PyTorch Autoencoder             │
      │     LSTM, GRU, 1D CNN, CNN-LSTM     │                       │   • 3-Cycle Persistence Filter      │
      └──────────────────┬──────────────────┘                       └──────────────────┬──────────────────┘
                         │                                                             │
                         ▼                                                             │
      ┌─────────────────────────────────────┐                                          │
      │   Explainable AI (XAI) Layer        │                                          │
      │   • SHAP & Permutation Importance   │                                          │
      │   • Integrated Gradients (2D Time×S)│                                          │
      │   • Feature/Temporal Occlusion      │                                          │
      │   • Faithfulness & Stability Audit  │                                          │
      └──────────────────┬──────────────────┘                                          │
                         │                                                             │
                         └──────────────────────────────┬──────────────────────────────┘
                                                        ▼
                                   ┌──────────────────────────────────────────┐
                                   │  Maintenance Decision & Scheduling Engine│
                                   │  • Risk Scoring & Anomaly Escalation     │
                                   │  • Priority-Weighted EDF Bay Scheduler   │
                                   └────────────────────┬─────────────────────┘
                                                        ▼
                                   ┌──────────────────────────────────────────┐
                                   │  Interactive Streamlit Dashboard (app/)  │
                                   │  • Live RUL Gauge, Trends, XAI & Gantt   │
                                   └──────────────────────────────────────────┘
```

---

## 3. Repository Structure | ساختار مخزن

```text
Predictive-Maintenance/
├── data/
│   └── README.md                         # Instructions to download NASA C-MAPSS (raw files ignored)
├── notebooks/
│   ├── 01_EDA.ipynb                      # Exploratory Data Analysis & statistical sensor screening
│   ├── 02_Preprocessing.ipynb            # Leak-free preprocessing, Piecewise RUL & feature engineering
│   ├── 03_Baseline_Models.ipynb          # 5 classical & ensemble tabular baselines + 5-fold GroupKFold
│   ├── 04_Time_Series_Models.ipynb       # Sliding-window Deep Learning (LSTM, GRU, 1D CNN, CNN-LSTM)
│   ├── 05_Anomaly_Detection.ipynb        # Healthy-baseline novelty detection & proxy evaluation
│   ├── 06_Explainable_AI.ipynb           # SHAP, Permutation Importance, Integrated Gradients & Audit
│   └── 07_Model_Evaluation.ipynb         # Scientific benchmark (MAE, RMSE, R2, NASA Score)
├── src/
│   ├── data/                             # Data loaders & engine-grouped splitters
│   ├── features/                         # Reusable scikit-learn preprocessing_pipeline.py
│   ├── models/                           # Anomaly detection module (anomaly_detection.py)
│   ├── evaluation/                       # NASA PHM asymmetric score & leakage checks
│   └── decision_engine/                  # Decision rules & EDF scheduler (decision_engine.py)
├── app/
│   └── dashboard.py                      # Interactive Streamlit Dashboard (app.py)
├── models/                               # Saved .joblib / .pt artifacts (git-ignored)
├── reports/
│   ├── Problem_Definition.md
│   ├── Data_Dictionary.md
│   ├── Explainability_Report.md
│   └── Model_Benchmark_Report.md
├── tests/                                # Unit tests for pipeline & decision engine
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## 4. Dataset Source & Terms of Use | منبع دیتاست و شرایط استفاده

* **Dataset:** NASA C-MAPSS (*Commercial Modular Aero-Propulsion System Simulation*) — Turbofan Engine Degradation Simulation Dataset (`FD001` primary benchmark, extensible to `FD002`–`FD004`).
* **Source:** NASA Prognostics Data Repository (public domain / open research dataset by NASA Ames Research Center).
* **Terms:** Raw dataset files are **not** committed to this repository. Please follow [`data/README.md`](data/README.md) to download and place the files locally.

---

## 5. Preprocessing & Feature Engineering | روش‌های پیش‌پردازش و مهندسی ویژگی

To guarantee **zero data leakage**, all transformers are fitted strictly on the training split:
1. **Engine-Level Splitting:** `GroupShuffleSplit` on `unit_number` (80% Train / 20% Validation engines) — performed *before* scaling and *before* sliding-window construction.
2. **Statistical Constant-Feature Removal:** Drops 7 constant/quasi-constant sensors (`sensor_1, 5, 6, 10, 16, 18, 19`) and constant settings in `FD001`, retaining **14 informative sensors**.
3. **Piecewise Linear RUL Target:** $RUL = \min(T_{\text{failure}} - t,\ 125)$ to focus model capacity on the active degradation phase.
4. **Per-Engine Temporal Features (Tabular):** Rolling Mean & Std (windows 5, 15), EWMA (`span=10`), Sensor Differences (lags 1, 5), Initial Healthy Baseline Drift, and Cycle features.
5. **Sliding Windows (Deep Learning):** 30-cycle windows of shape `(N, 30, 14)` constructed strictly within each engine.
6. **Normalization:** `StandardScaler` (tabular) and `MinMaxScaler` (sequence models), fitted strictly on Train.

---

## 6. Evaluated Models | مدل‌های بررسی‌شده

| Paradigm | Models | Purpose |
| :--- | :--- | :--- |
| **Tabular Baselines** | Linear Regression, Ridge Regression, Random Forest, Gradient Boosting, **XGBoost** | Establish reproducible benchmarks on engineered per-cycle features |
| **Time-Series Deep Learning** | **LSTM**, **GRU**, **1D CNN**, **CNN-LSTM** | Capture multi-cycle temporal degradation trajectories directly |
| **Anomaly Detection** | **Isolation Forest**, **One-Class SVM**, **PyTorch Autoencoder** | Unsupervised/novelty early-warning alerts trained on healthy cycles |

---

## 7. Benchmark Results | نتایج واقعی و مقایسه مدل‌ها

All 9 RUL models are evaluated under an identical protocol using **MAE**, **RMSE**, **$R^2$**, and the official asymmetric **NASA PHM Score** (which penalizes *late* predictions more harshly than *early* predictions).

> *Update the table below with your exact numbers exported to `artifacts/final_benchmark_results.csv` after running `03_Baseline_Models.ipynb`, `04_Time_Series_Models.ipynb`, and `07_Model_Evaluation.ipynb`.*

| Rank | Model | Paradigm | Val RMSE | Test RMSE (True RUL) | Test MAE | Test $R^2$ | Test NASA Score |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | *(Best Model)* | Time-Series / Tabular | — | — | — | — | — |
| 2 | XGBoost | Tabular | — | — | — | — | — |
| 3 | LSTM / GRU / CNN-LSTM | Time-Series DL | — | — | — | — | — |
| 4 | Random Forest | Tabular | — | — | — | — | — |
| 5 | Ridge / Linear Regression | Tabular | — | — | — | — | — |

---

## 8. Comparison Charts & Explainability | نمودارهای مقایسه و توضیح‌پذیری

*(Generated automatically in `artifacts/benchmark_plots/`, `artifacts/xai_plots/`, and `artifacts/decision_plots/` — commit selected PNGs to `reports/figures/` and link them here.)*

* **Model Benchmark (4 Metrics):** `reports/figures/02_final_benchmark_4metrics.png`
* **SHAP Local Critical Engine Explanation:** `reports/figures/03_shap_local_critical_engine.png`
* **2D Integrated Gradients (`Time × Sensor`):** `reports/figures/04_integrated_gradients_2d.png`
* **Maintenance Bay Gantt Schedule:** `reports/figures/02_maintenance_gantt_chart.png`

---

## 9. Interactive Dashboard | تصاویر Dashboard

The Streamlit dashboard (`app/dashboard.py` / `app.py`) provides:
* Real-time **Effective RUL Gauge**, risk score, and bilingual maintenance recommendation
* **Sensor Degradation Trends** & **Anomaly Detection Alert Timeline**
* **Local XAI Attribution Breakdown** explaining why a specific engine received a low RUL
* **Fleet Maintenance Gantt Scheduler** with adjustable bay capacity
* **3 Input Modes:** Fleet selector, Engine CSV/TXT upload, and Live What-If Sensor Simulator

*(Add screenshots or a short demo GIF of your running Streamlit app here, e.g.: `![Dashboard Overview](reports/figures/dashboard_overview.png)`)*

---

## 10. Installation & Usage | نحوه نصب و اجرا

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Predictive-Maintenance.git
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
python -m pip install jinja2 ipykernel

# 4. Download NASA C-MAPSS data into data/ (see data/README.md)

# 5. Run notebooks in order (01 -> 07) to generate trained models & reports

# 6. Launch the interactive Streamlit Dashboard
python -m streamlit run app.py
```

---

## 11. Project Limitations & Future Work | محدودیت‌های پروژه

1. **Simulated Benchmark Data:** NASA C-MAPSS is a high-fidelity simulation; real industrial telemetry often includes missing packets, sensor drift, and unmodeled maintenance interventions.
2. **Single-Regime Primary Focus (`FD001`):** Core pipelines are validated on `FD001` (1 operating condition, 1 fault mode). Generalizing to `FD002`–`FD004` requires operating-regime clustering/normalization.
3. **Unlabeled Anomalies:** C-MAPSS lacks ground-truth per-cycle anomaly labels; Stage 7 evaluates anomaly detectors using degradation-proxy metrics rather than true fault-event labels.
4. **XAI $\neq$ Physical Causality:** SHAP and Integrated Gradients measure *model attribution*, not physical root cause—especially under strong sensor multicollinearity.
5. **Demo Decision Thresholds:** Default RUL thresholds (`<20`, `20–50`, `50–100`, `>100`) and cost figures are illustrative demo defaults and must be calibrated to real-world maintenance economics before production use.

---

## License
This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.