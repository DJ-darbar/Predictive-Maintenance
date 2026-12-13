# Scientific Evaluation & Model Benchmark Report

# گزارش ارزیابی و مقایسه علمی مدل‌ها — Intelligent Predictive Maintenance System

**Dataset:** NASA C-MAPSS (`FD001` — Turbofan Engine Run-to-Failure)  
**Target Definition:** Piecewise Linear RUL ($RUL_{\max} = 125$ cycles)  
**Companion Notebook:** `07_Scientific_Evaluation_Benchmark.ipynb`  
**Exported Benchmark Table:** `artifacts/final_benchmark_results.csv`

---

## 1. Evaluation Metrics & Asymmetric Risk | معیارهای ارزیابی و ریسک نامتقارن

| Metric / معیار | Formula / فرمول                                               | Role in PHM / کاربرد علمی                                                                                         |
| :------------- | :------------------------------------------------------------ | :---------------------------------------------------------------------------------------------------------------- | --- | -------------------------------------------------------------- |
| **MAE**        | $\frac{1}{N}\sum                                              | \hat{y}\_i - y_i                                                                                                  | $   | Average absolute error in operating cycles (میانگین خطای مطلق) |
| **RMSE**       | $\sqrt{\frac{1}{N}\sum (\hat{y}_i - y_i)^2}$                  | Penalizes large errors more heavily; primary C-MAPSS benchmark metric (جریمه بیشتر خطاهای بزرگ)                   |
| **$R^2$**      | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Proportion of RUL variance explained by the model (میزان توضیح واریانس)                                           |
| **NASA Score** | $\sum_{i=1}^N s(d_i),\ d_i = \hat{y}_i - y_i$                 | Asymmetric risk metric penalizing **late** predictions ($d_i \ge 0$) more harshly than **early** ones ($d_i < 0$) |

### Why NASA Score Matters | چرا معیار NASA Score حیاتی است؟

$$s(d) = \begin{cases} e^{-d/13} - 1, & d < 0 \quad (\text{Early prediction — safer}) \\ e^{d/10} - 1, & d \ge 0 \quad (\text{Late prediction — riskier}) \end{cases}$$

**Concrete Example (True RUL = 10 cycles):**

- **Early Prediction ($\hat{y} = 5$, $d = -5$):** Triggers maintenance 5 cycles early $\rightarrow$ NASA Penalty = **`0.469`** _(conservative, safe)_.
- **Late Prediction ($\hat{y} = 15$, $d = +5$):** Delays maintenance 5 cycles past failure $\rightarrow$ NASA Penalty = **`0.649`** _(~1.38× harsher; at $d = \pm 30$, late penalty is **19.1** vs early **9.0** — more than 2× harsher!)_.

---

## 2. Data Splitting & Leakage-Prevention Protocol | پروتکل علمی تقسیم داده‌ها

To guarantee scientifically valid, non-inflated results, all models strictly followed 4 rules:

1. **Engine-Level Splitting (`GroupShuffleSplit` on `unit_number`):** An engine's cycles are never scattered randomly between Train (80 engines) and Validation (20 engines).
2. **Untouched Official Test Set:** `test_FD001.txt` and `RUL_FD001.txt` (100 engines) were held out completely during training, scaling, and model selection.
3. **Post-Split Sliding Windows:** For Deep Learning models (`LSTM`, `GRU`, `1D CNN`, `CNN-LSTM`), engine splitting occurred **first**, and 30-cycle sliding windows were constructed **afterward** strictly inside each engine.
4. **Leak-Free Preprocessing:** Constant-sensor removal and scaling (`StandardScaler` / `MinMaxScaler`) were fitted **only on Train** and transformed onto Validation and Test.

> **Why this matters:** Random row-level splitting or pre-split windowing leaks adjacent cycles of the same engine into Validation, causing artificially low RMSE that collapses on unseen engines in production.

---

## 3. Final Benchmark Table Template | جدول نهایی Benchmark

_(Run `07_Scientific_Evaluation_Benchmark.ipynb` after Stages 5 & 6 to populate exact numbers in `artifacts/final_benchmark_results.csv`.)_

|       | Rank                  | Model                    |  Paradigm  |  Val RMSE  | Test RMSE (True RUL) |  Test MAE  | Test $R^2$ | Test NASA Score | Train Time (s) |
| :---: | :-------------------- | :----------------------- | :--------: | :--------: | :------------------: | :--------: | :--------: | :-------------: | -------------- |
| **1** | **Gradient Boosting** | Tabular (Stage 5)        | **10.609** | **12.671** |      **9.346**       | **0.9070** | **206.3**  |     244.94      |
| **2** | **Random Forest**     | Tabular (Stage 5)        |   11.316   |   13.553   |        10.064        |   0.8936   |   249.9    |      94.81      |
| **3** | **GRU**               | Time-Series DL (Stage 6) |   11.600   |   14.703   |        10.628        |   0.8748   |   408.8    |     433.95      |
| **4** | **LSTM**              | Time-Series DL (Stage 6) |   11.832   |   15.144   |        11.207        |   0.8672   |   416.8    |     196.37      |
| **5** | **CNN-LSTM**          | Time-Series DL (Stage 6) |   13.798   |   15.751   |        11.578        |   0.8563   |   328.3    |      46.37      |
| **6** | **Ridge Regression**  | Tabular (Stage 5)        |   15.233   |   17.279   |        13.993        |   0.8271   |   447.2    |      0.04       |
| **7** | **Linear Regression** | Tabular (Stage 5)        |   15.316   |   17.358   |        14.070        |   0.8255   |   454.4    |      0.26       |
| **8** | **1D CNN**            | Time-Series DL (Stage 6) |   16.795   |   19.288   |        14.965        |   0.7846   |   661.5    |      98.91      |

---

## 4. Scientific Strengths & Weaknesses Analysis | تحلیل نقاط قوت و ضعف مدل‌ها

| Model / مدل           | Strengths / نقاط قوت                                                                                                                     | Weaknesses / نقاط ضعف                                                                                                              | Best Use Case / بهترین کاربرد                |
| :-------------------- | :--------------------------------------------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------- |
| **Linear Regression** | Instant training; 100% interpretable coefficients; transparent performance floor.                                                        | Cannot capture non-linear pre-failure acceleration; sensitive to sensor multicollinearity.                                         | Sanity check & baseline floor.               |
| **Ridge Regression**  | L2 regularization stabilizes weights under strong sensor multicollinearity (`sensor_9/14`, `sensor_8/13`).                               | Still restricted to linear relationships; underfits sharp degradation near `RUL < 30`.                                             | Fast, stable linear baseline.                |
| **Random Forest**     | Captures non-linear sensor interactions; robust to noise & outliers; easy parallelization; strong SHAP support.                          | Larger memory footprint; cannot extrapolate smoothly; relies on manual rolling features for temporal context.                      | Strong, low-tuning tabular benchmark.        |
| **Gradient Boosting** | High tabular accuracy via sequential residual correction; handles complex feature interactions well.                                     | Slow single-threaded training in standard `scikit-learn`; sensitive to overfitting without depth/learning-rate control.            | Medium-sized tabular datasets.               |
| **XGBoost**           | Fast, regularized, state-of-the-art tabular accuracy; native `TreeExplainer` SHAP; excels with Stage 4 engineered rolling/EWMA features. | Requires manual temporal feature engineering (rolling means, lags, baseline drift); does not natively read raw 3D sequences.       | Production tabular PHM & fast CPU inference. |
| **LSTM**              | Natively models long-range temporal dependencies across the 30-cycle sliding window without manual lag engineering.                      | Slower to train on CPU; more parameters than GRU; requires careful scaling, gradient clipping, and GPU for large-scale tuning.     | Sequential degradation tracking.             |
| **GRU**               | Fewer parameters than LSTM (faster convergence, lower overfitting risk on smaller fleets like FD001) with very competitive RMSE.         | Slightly less expressive memory gating on very long sequences compared to LSTM.                                                    | Efficient recurrent sequence modeling.       |
| **1D CNN**            | Very fast parallel training; excels at extracting local multi-sensor degradation motifs and denoising windows.                           | Limited receptive field for very long-term dependencies unless stacked deeply or combined with RNNs.                               | Low-latency edge/embedded inference.         |
| **CNN-LSTM**          | Combines local denoising & pattern extraction (CNN) with long-range temporal memory (LSTM); often achieves top RMSE & NASA Score.        | Highest architectural complexity; requires careful regularization (`Dropout`, `BatchNorm`, `Early Stopping`) to avoid overfitting. | Highest-accuracy sequence PHM system.        |

---

## 5. Key Takeaways for Deployment | جمع‌بندی و توصیه برای استقرار سیستم

- **Tabular (`XGBoost`) vs. Deep Learning (`LSTM` / `GRU` / `CNN-LSTM`):** On `FD001`, well-engineered tabular features + `XGBoost` are remarkably competitive in both RMSE and speed, while sequence models (`LSTM` / `CNN-LSTM`) shine by learning temporal dynamics directly from raw normalized windows—and scale more cleanly to multi-regime datasets (`FD002`–`FD004`).
- **Recommended Production Architecture:** Pair the winning **RUL Predictor** (lowest Validation RMSE & NASA Score) with the Stage 7 **Anomaly Detector** (`Isolation Forest` / `Autoencoder`) and Stage 8 **XAI Layer** (`SHAP` / `Integrated Gradients`) for a complete, trustworthy Predictive Maintenance system.
