# Problem Definition — Intelligent Predictive Maintenance System (IPMS)
# تعریف مسئله — سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه

**Stage:** 1 — Problem Formulation & Domain Study  
**Dataset:** NASA C-MAPSS (Turbofan Engine Degradation Simulation — `FD001` to `FD004`)

---

## 1. Objective | هدف مسئله

### English
Industrial assets such as aircraft turbofan engines degrade gradually over operating cycles. Waiting for a breakdown (**Reactive Maintenance**) leads to catastrophic failures and expensive downtime, while replacing parts on rigid schedules (**Preventive Maintenance**) wastes remaining component life.

The goal of the **Intelligent Predictive Maintenance System (IPMS)** is to continuously analyze multivariate sensor telemetry to:
1. Estimate the **Remaining Useful Life (RUL)** in operating cycles before failure.
2. Detect **anomalous sensor behavior** that deviates from healthy operation.
3. Explain **which sensors and time windows** drove each prediction (**Explainable AI**).
4. Recommend prioritized **maintenance actions and schedules** under limited repair capacity.

### فارسی
تجهیزات صنعتی مانند موتورهای توربوفن به‌مرور زمان و در طول چرخه‌های کاری دچار فرسودگی می‌شوند. نگهداری واکنشی (تعمیر پس از خرابی) هزینه‌های سنگین توقف و خطرات ایمنی به همراه دارد و نگهداری پیشگیرانه زمان‌محور نیز باعث هدررفت عمر مفید قطعات سالم می‌شود.

هدف **سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه (IPMS)**، تحلیل مداوم داده‌های چندسنسوره برای موارد زیر است:
1. تخمین **عمر مفید باقی‌مانده (RUL)** بر حسب تعداد چرخه‌های کاری تا خرابی.
2. شناسایی **رفتار غیرعادی سنسورها (Anomaly Detection)** نسبت به الگوی عملکرد سالم.
3. ارائه **توضیح شفاف (Explainable AI)** درباره سنسورها و بازه‌های زمانی اثرگذار بر پیش‌بینی.
4. پیشنهاد **تصمیمات عملیاتی و زمان‌بندی بهینه تعمیرات** با محدودیت منابع تعمیراتی.

---

## 2. Core Concepts | مفاهیم کلیدی

| Concept / مفهوم | English Definition | توضیح فارسی |
| :--- | :--- | :--- |
| **Predictive Maintenance (PdM)** | Using sensor data and ML models to service equipment *just before* failure occurs. | نگهداری و تعمیر تجهیزات بر اساس وضعیت واقعی و پیش‌بینی زمان خرابی، پیش از وقوع شکست. |
| **Remaining Useful Life (RUL)** | Estimated number of operating cycles remaining before an asset fails: $RUL = T_{\text{failure}} - T_{\text{current}}$. | تعداد چرخه‌های کاری باقی‌مانده تا زمان خرابی تجهیز. |
| **Condition Monitoring** | Continuous real-time tracking of physical asset parameters (temperatures, pressures, speeds). | پایش مداوم وضعیت سلامت تجهیز از طریق سنسورها در طول عملکرد. |
| **Prognostics & Health Management (PHM)** | Engineering discipline combining diagnostics (fault detection) and prognostics (RUL estimation) for lifecycle decision-making. | حوزه مهندسی مدیریت سلامت و پیش‌بینی عمر تجهیزات برای تصمیم‌گیری هوشمند تعمیراتی. |
| **Sensor Degradation** | Gradual drift or trend shift in sensor measurements reflecting physical wear of internal components. | تغییر تدریجی الگوی خروجی سنسورها که نشان‌دهنده فرسودگی فیزیکی قطعات است. |
| **Run-to-Failure Data** | Historical sensor logs recorded from initial healthy operation all the way until equipment failure. | داده‌های تاریخی ثبت‌شده از شروع کار سالم تجهیز تا لحظه وقوع خرابی. |

---

## 3. Regression vs. Classification in Predictive Maintenance
## ۳. تفاوت Regression و Classification در نگهداری پیش‌بینانه

| Aspect / جنبه | Regression (Primary Approach in IPMS) | Classification (Complementary Approach) |
| :--- | :--- | :--- |
| **Question Answered** | *"How many operating cycles remain before failure?"* (تعداد چرخه‌های باقی‌مانده چقدر است؟) | *"Will the engine fail within the next $W$ cycles (e.g., 30 cycles)?"* (آیا موتور در $W$ چرخه آینده خراب می‌شود؟) |
| **Target Output** | Continuous value: $\widehat{\text{RUL}} \in [0, RUL_{\max}]$ | Discrete label: `Healthy` / `Warning` / `Critical` or `0 / 1` |
| **Evaluation Metrics** | `RMSE`, `MAE`, `$R^2$`, **NASA PHM Asymmetric Score** | `Precision`, `Recall`, `F1-Score`, `ROC-AUC` |
| **Operational Value** | Enables exact maintenance scheduling and prioritization across a fleet. | Useful for binary alarm triggers and threshold-based alerts. |

---

## 4. System Inputs & Outputs | ورودی‌ها و خروجی‌های سیستم

### Inputs (ورودی‌ها)
Multivariate time-series telemetry from each turbofan engine (**26 columns** in NASA C-MAPSS):
- **Engine Identifier & Cycle:** `unit_number`, `time_in_cycles`
- **Operational Settings (3):** `operational_setting_1` to `operational_setting_3`
- **Sensor Measurements (21):** `sensor_1` to `sensor_21` (temperatures, pressures, rotor speeds, bypass ratio, coolant bleed)

### Outputs (خروجی‌ها)
1. **Predicted RUL (Cycles):** Continuous estimate of remaining cycles (Piecewise Linear cap = 125 cycles).
2. **Anomaly Status:** `NORMAL`, `WATCH (Transient Spike)`, or `ALERT (Sustained Anomaly)`.
3. **Explainability (XAI):** Top contributing sensors and temporal windows behind the prediction.
4. **Operational Decision:** Prioritized maintenance recommendation and bay schedule.

---

## 5. Illustrative Output Example | نمونه نمایشی خروجی سیستم

*(Illustrative example only — not the output of a trained model / این صرفاً یک نمونه نمایشی است، نه خروجی مدل آموزش‌دیده.)*

Suppose an industrial turbofan engine has operated for **250 cycles**:

| Output Field / فیلد خروجی | Example Value / مقدار نمونه |
| :--- | :--- |
| **Operating Cycle** | `250 Cycles` |
| **Remaining Useful Life (RUL)** | `35 Cycles` |
| **Engine Status / وضعیت موتور** | `Needs Monitoring / Schedule Maintenance` (نیازمند پایش / برنامه‌ریزی تعمیر) |
| **Key Contributing Sensors** | `sensor_11 (Ps30)`, `sensor_4 (T50)`, `sensor_15 (BPR)` |
