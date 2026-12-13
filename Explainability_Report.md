# Explainability Report — Intelligent Predictive Maintenance System
# گزارش توضیح‌پذیری مدل — سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه

**Dataset:** NASA C-MAPSS (`FD001` — Turbofan Engine Degradation)  
**Companion Notebook:** `06_Explainable_AI.ipynb`  
**Generated Figures Directory:** `artifacts/xai_plots/`

---

## 1. Executive Summary | خلاصه مدیریتی

### English
When a Predictive Maintenance model outputs an alert such as **`Predicted RUL = 18 cycles`**, maintenance engineers need transparent evidence before grounding an asset or scheduling an overhaul. In Stage 8, we implemented a multi-method **Explainable AI (XAI)** framework covering both our **Stage 5 Tree-Based Tabular Model** (`SHAP`, `Permutation Importance`) and our **Stage 6 Time-Series Deep Learning Model** (`Integrated Gradients`, `Feature Ablation`, and `Temporal Block Occlusion`). We further audited explanation **faithfulness** and **stability** to ensure that the insights are reliable rather than noisy visual artifacts.

### فارسی
وقتی سیستم نگهداری پیش‌بینانه هشداری مانند **`Predicted RUL = 18 cycles`** صادر می‌کند، مهندسان نگهداری پیش از توقف تجهیز یا برنامه‌ریزی تعمیر اساسی نیاز به شواهد شفاف دارند. در مرحله ۸، یک چارچوب چندروشی **هوش مصنوعی توضیح‌پذیر (XAI)** برای هر دو دسته مدل پیاده‌سازی شد:
- **مدل‌های درختی جدولی (مرحله ۵):** با `SHAP` و `Permutation Importance`
- **مدل‌های سری زمانی عمیق (مرحله ۶):** با `Integrated Gradients` و `Feature / Temporal Occlusion`

علاوه بر تولید نمودارهای قابل ارائه، **وفاداری (Faithfulness)** و **پایداری (Stability)** توضیحات نیز به‌صورت کمی ارزیابی شده است.

---

## 2. XAI Methodology Matrix | ماتریس روش‌های توضیح‌پذیری

| Method / روش | Target Model / مدل هدف | Scope / سطح | Key Question Answered / سؤال کلیدی پاسخ‌داده‌شده | Output Figure / نمودار خروجی |
| :--- | :--- | :--- | :--- | :--- |
| **Permutation Importance** | Tree-Based Baseline | Global | Which engineered features cause the largest Validation RMSE jump when shuffled? | `01_permutation_importance.png` |
| **SHAP (`TreeExplainer`)** | Tree-Based Baseline | Global & Local | How do sensor values push RUL up or down across the fleet and for a single critical engine? | `02_shap_global_beeswarm.png`<br>`03_shap_local_critical_engine.png` |
| **Integrated Gradients (IG)** | Deep Learning (LSTM/GRU/CNN) | Local (2D: Time × Sensor) | Which **sensors** AND which **time steps** in the 30-cycle window drove the RUL prediction? | `04_integrated_gradients_2d.png` |
| **Feature Ablation & Temporal Occlusion** | Deep Learning (Sequence) | Local (Perturbation) | How much does predicted RUL recover when a sensor or 5-cycle block is replaced with a healthy baseline? | `05_feature_and_temporal_occlusion.png` |
| **Faithfulness & Stability Audit** | Deep Learning (Sequence) | Meta-Evaluation | Do top-attributed sensors truly change predictions more than bottom-attributed ones, and are rankings stable under small noise? | `06_xai_faithfulness_audit.png` |

---

## 3. Interpreting a Critical Prediction (`Predicted RUL ≈ 18 Cycles`)
## ۳. تفسیر یک پیش‌بینی بحرانی (مثال: `Predicted RUL ≈ 18 Cycles`)

### A. Tabular Model Explanation (SHAP Waterfall)
- **Base Value ($E[f(x)]$):** Average predicted RUL across the dataset.
- **Negative SHAP bars (Red/Blue pushing left):** Sensors whose elevated/degraded readings (e.g., HPC static pressure `sensor_11`, LPT outlet temperature `sensor_4`, bypass ratio `sensor_15`, and their EWMA / baseline-drift features) actively **reduce** the predicted RUL from the fleet average down to ~18 cycles.
- **Actionable Insight:** Instead of a raw number, the dashboard can report the **top 3 contributing sensors** for each alerted engine.

### B. Time-Series Model Explanation (Integrated Gradients & Occlusion)
- **Sensor Dimension:** Confirms which thermodynamic subsystems (pressure, temperature, bleed, speed) carry the highest attribution magnitude.
- **Temporal Dimension:** The 2D heatmap and 5-cycle block occlusion reveal **recency weighting**—typically, the most recent cycles (`t-4 .. t-0`) carry substantially higher attribution than early cycles (`t-29 .. t-25`), confirming that the sequence model tracks recent degradation acceleration rather than memorizing static offsets.

---

## 4. Crucial Scientific Caveats | نکات علمی و محدودیت‌های کلیدی

### 1. Attribution $
eq$ Physical Causality | اهمیت ویژگی به معنای علیت فیزیکی نیست
- **English:** High SHAP or Integrated Gradients values prove that a sensor strongly influenced **the model's prediction**, NOT that the sensor is the physical root cause of engine failure. Because turbofan sensors are thermodynamically coupled (multicollinearity—e.g., `sensor_9` & `sensor_14`, `sensor_8` & `sensor_13`), a model may split or shift attribution across correlated sensors.
- **فارسی:** بالا بودن امتیاز `SHAP` یا `Integrated Gradients` صرفاً نشان‌دهنده نقش آن سنسور در **پیش‌بینی مدل** است و به‌تنهایی اثبات نمی‌کند که آن سنسور علت فیزیکی خرابی است. به دلیل همبستگی شدید بین سنسورهای ترمودینامیکی موتور، مدل ممکن است وزن خود را بین سنسورهای همبسته تقسیم کند؛ بنابراین تحلیل XAI همیشه باید در کنار دانش مهندسی و فیزیک موتور تفسیر شود.

### 2. Explanation Quality Audit (Faithfulness & Stability) | ارزیابی کیفیت و پایداری توضیحات
In `06_Explainable_AI.ipynb` (Section 4), we verify explanation quality quantitatively across the 20 most critical test engines:
- **Faithfulness (Deletion Test):** Occluding the **Top-$k$** IG-ranked sensors (`k = 1, 2, 3, 5`) must produce a significantly larger shift in predicted RUL ($|\Delta \widehat{\text{RUL}}|$) than occluding the **Bottom-$k$** sensors.
- **Stability (Noise Robustness):** Adding small Gaussian noise ($\sigma = 0.01$) to the input window should preserve a high Spearman rank correlation ($\rho$) of sensor attributions.
- **Cross-Method Agreement:** Comparing Integrated Gradients against Feature Ablation confirms consistency between gradient-based and perturbation-based explanations.

---

## 5. Checklist for Presentation / GitHub Portfolio | چک‌لیست ارائه و گیت‌هاب
1. Run `06_Explainable_AI.ipynb` end-to-end after Stages 5 and 6.
2. Embed the saved PNGs from `artifacts/xai_plots/` into your main `README.md` or slide deck.
3. Highlight both **local explainability** (*"Why did Engine #X get RUL=18?"*) and **scientific rigor** (*Causality caveat + Faithfulness/Stability audit*).
