# Intelligent Predictive Maintenance System (IPMS)

# سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه

## 1. Problem Statement | بیان مسئله

**EN:**

In modern industries, unexpected machinery failures lead to costly downtime, safety hazards, and reduced operational efficiency. Traditional maintenance strategies—such as *Reactive Maintenance* (fixing after failure) or *Preventive Maintenance* (scheduled maintenance regardless of actual condition)—are either too risky or unnecessarily expensive.

This project addresses this challenge by developing an **Intelligent Predictive Maintenance System** that continuously analyzes sensor data from industrial equipment (e.g., turbofan engines) to predict failures *before* they happen.

**FA:**

در صنایع مدرن، خرابی ناگهانی تجهیزات منجر به توقف‌های پرهزینه خط تولید، خطرات ایمنی و کاهش بهره‌وری می‌شود. روش‌های سنتی مانند *نگهداری واکنشی* (تعمیر پس از خرابی) یا *نگهداری پیشگیرانه* (تعمیرات دوره‌ای بدون توجه به وضعیت واقعی دستگاه) یا بسیار پرریسک هستند یا هزینه‌های اضافی تحمیل می‌کنند.

این پروژه با طراحی یک **سیستم هوشمند نگهداری پیش‌بینانه**، داده‌های سنسورهای تجهیزات صنعتی (مانند موتورهای صنعتی) را به صورت مداوم تحلیل می‌کند تا خرابی‌ها را *پیش از وقوع* پیش‌بینی کند.

## 2. Project Objectives | اهداف پروژه

**EN:**

* Continuously monitor the health state of industrial equipment (**Condition Monitoring**).

* Accurately estimate the **Remaining Useful Life (RUL)** of an asset in operational cycles.

* Provide actionable health alerts to schedule maintenance at the optimal time.

**FA:**

* پایش مداوم وضعیت سلامت تجهیزات صنعتی (**Condition Monitoring**).

* تخمین دقیق **عمر مفید باقی‌مانده (RUL)** تجهیزات بر حسب تعداد چرخه‌های کاری.

* ارائه هشدارهای هوشمند برای برنامه‌ریزی تعمیرات در بهینه‌ترین زمان ممکن.

## 3. Core Concepts | مفاهیم کلیدی

| Concept (مفهوم) | English Definition | توضیح فارسی | 
| ----- | ----- | ----- | 
| **Predictive Maintenance (PdM)** | Maintenance strategy that uses data analysis and ML to predict when equipment failure might occur. | نگهداری و تعمیرات تجهیزات پیش از وقوع خرابی با کمک تحلیل داده و یادگیری ماشین. | 
| **Condition Monitoring** | Continuous tracking of machine parameters (temperature, vibration, pressure) to identify significant changes. | بررسی و پایش مداوم پارامترهای دستگاه (دما، لرزش، فشار و...) برای تشخیص تغییرات غیرعادی. | 
| **Remaining Useful Life (RUL)** | The estimated number of operational cycles (or time) left before a machine fails. | تخمین تعداد چرخه‌های کاری (یا زمان) باقی‌مانده تا زمان خرابی کامل دستگاه. | 
| **PHM** *(Prognostics & Health Management)* | An engineering discipline focused on assessing system health, diagnosing faults, and predicting RUL. | شاخه‌ای مهندسی شامل پایش سلامت، عیب‌یابی و پیش‌بینی عمر باقی‌مانده سیستم‌ها. | 
| **Sensor Degradation** | The gradual decline in equipment performance captured as drifting trends in sensor readings over time. | افت تدریجی عملکرد تجهیزات که به صورت تغییر روند (افت یا افزایش) در داده‌های سنسورها دیده می‌شود. | 
| **Run-to-Failure Data** | Historical datasets recording sensor values from the start of a machine's operation until it completely fails. | داده‌های تاریخی که مقادیر سنسورها را از شروع کار یک دستگاه تا لحظه خرابی کامل ثبت کرده‌اند. | 

## 4. Machine Learning Formulation: Regression vs. Classification

## ۴. فرمول‌بندی یادگیری ماشین: تفاوت رگرسیون و طبقه‌بندی

In Predictive Maintenance, the problem can be framed in two main ways:

در نگهداری پیش‌بینانه، مسئله را می‌توان به دو شکل اصلی تعریف کرد:

1. **Regression (رگرسیون) — *Primary Focus of This Project***

   * **EN:** Predicts a continuous numerical value: *"How many cycles are left before failure?"* (e.g., `RUL = 35 cycles`).

   * **FA:** پیش‌بینی یک عدد پیوسته: *«دقیقاً چند چرخه تا خرابی باقی مانده است؟»* (مثلاً ۳۵ چرخه).

2. **Classification (طبقه‌بندی) — *Complementary / Alerting Layer***

   * **EN:** Predicts a discrete category or state: *"Will the machine fail within the next* $N$ *cycles?"* (e.g., `Healthy`, `Needs Monitoring`, `Critical`).

   * **FA:** پیش‌بینی یک دسته یا وضعیت مشخص: *«آیا دستگاه در* $N$ *چرخه آینده خراب می‌شود؟»* (مثلاً: سالم، نیازمند پایش، بحرانی).

## 5. System Inputs & Outputs | ورودی‌ها و خروجی‌های سیستم

### Inputs (ورودی‌ها)

* **Operational Settings (تنظیمات عملیاتی):** Ambient conditions, load, speed, etc.

* **Time-Series Sensor Data (داده‌های سری زمانی سنسورها):** Temperature, pressure, vibration, fan speed, etc., recorded at each operational cycle.

* **Asset Metadata (اطلاعات تجهیز):** Engine ID and current operational cycle.

### Outputs (خروجی‌ها)

* **Predicted RUL (عمر مفید باقی‌مانده):** Exact estimated number of remaining cycles.

* **Health Status (وضعیت سلامت):** Categorized risk level based on RUL thresholds.

## 6. Illustrative Example | نمونه فرضی خروجی سیستم

> **Note:** This is a conceptual example for demonstration purposes, not the output of a trained model.
>
> **توجه:** این صرفاً یک نمونه نمایشی جهت درک بهتر سیستم است و خروجی مدل آموزش‌دیده نیست.

**Scenario (سناریو):**

An industrial engine has been operating for **250 cycles**. Based on its latest sensor readings, the system generates the following report:

یک موتور صنعتی تاکنون **۲۵۰ چرخه** کار کرده است. سیستم بر اساس آخرین داده‌های سنسورها، گزارش زیر را تولید می‌کند:

```
=============================================
  EQUIPMENT HEALTH REPORT | گزارش وضعیت تجهیز
=============================================
  Engine ID (شناسه موتور)       : #ENG-042
  Current Cycle (چرخه فعلی)     : 250 Cycles
---------------------------------------------
  Remaining Useful Life (RUL)   : 35 Cycles
  Engine Status (وضعیت موتور)   : Needs Monitoring (نیازمند پایش)
=============================================

```