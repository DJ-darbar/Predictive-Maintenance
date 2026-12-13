# Dataset Overview & Data Dictionary (NASA C-MAPSS)
# شناخت دیتاست و فرهنگ لغت داده‌ها (NASA C-MAPSS)

## 1. Dataset Overview | معرفی دیتاست
**EN:**  
This project uses the official **NASA C-MAPSS** (*Commercial Modular Aero-Propulsion System Simulation*) dataset. It contains simulated run-to-failure sensor data from turbofan jet engines. Each engine starts with different degrees of initial wear and manufacturing variation, operating normally until a fault develops and grows in magnitude until system failure.

**FA:**  
در این پروژه از دیتاست رسمی **NASA C-MAPSS** (شبیه‌سازی سیستم پیشرانش هوایی تجاری) استفاده می‌کنیم. این دیتاست شامل داده‌های شبیه‌سازی‌شده‌ی چند موتور توربوفن است که از لحظه شروع فعالیت (با میزان استهلاک اولیه متفاوت) تا زمان وقوع خرابی کامل (Run-to-Failure) پایش شده‌اند.

> **Official Source (منبع رسمی):** NASA Prognostics Data Repository / Kaggle (CMAPSS Jet Engine Simulated Data).

---

## 2. Dataset Subsets & Strategy | زیرمجموعه‌های دیتاست و استراتژی اجرا

The dataset is divided into 4 subsets with varying levels of complexity:  
این دیتاست شامل ۴ زیرمجموعه با سطوح پیچیدگی متفاوت است:

| Subset (زیرمجموعه) | Operating Conditions (شرایط کاری) | Fault Modes (نوع خرابی) | Complexity (پیچیدگی) |
| :--- | :---: | :---: | :--- |
| **FD001** | 1 (Sea Level) | 1 (HPC Degradation) | Low (ساده - نقطه شروع) |
| **FD002** | 6 | 1 (HPC Degradation) | Medium (متوسط) |
| **FD003** | 1 (Sea Level) | 2 (HPC & Fan Degradation) | Medium (متوسط) |
| **FD004** | 6 | 2 (HPC & Fan Degradation) | High (پیچیده) |

### Project Strategy (استراتژی پیاده‌سازی)
* **EN:** We start with **FD001** because it has a single operating condition and a single fault mode. This allows us to build, validate, and debug our core ML pipeline cleanly before scaling up to the more complex subsets (`FD002`, `FD003`, `FD004`).
* **FA:** ابتدا **FD001** را انتخاب می‌کنیم؛ زیرا تنها یک شرایط کاری و یک نوع خرابی دارد. این کار باعث می‌شود منطق اصلی پروژه، پیش‌پردازش و مدل‌سازی را به درستی پیاده‌سازی کنیم و سپس مدل را روی زیرمجموعه‌های پیچیده‌تر (`FD002` تا `FD004`) آزمایش نماییم.

---

## 3. Core Files Structure | ساختار فایل‌های اصلی (FD001)

Each subset consists of three space-separated text files (without headers):  
هر زیرمجموعه شامل سه فایل متنی (جداشده با فاصله و بدون سرتیتر) است:

1. **`train_FD001.txt`**: Run-to-failure time-series data for training engines. The last cycle for each engine represents its failure point ($RUL = 0$).  
   *(داده‌های آموزشی از شروع کار تا لحظه خرابی کامل موتورها. آخرین چرخه هر موتور نشان‌دهنده لحظه خرابی است.)*
2. **`test_FD001.txt`**: Time-series data for test engines that ends *prior* to failure. Our goal is to predict the remaining cycles.  
   *(داده‌های تست که پیش از خرابی موتور متوقف شده‌اند. هدف مدل پیش‌بینی چرخه‌های باقی‌مانده آن‌هاست.)*
3. **`RUL_FD001.txt`**: The ground-truth Remaining Useful Life (RUL) values for each engine in the test set.  
   *(مقادیر واقعی عمر مفید باقی‌مانده برای هر موتور موجود در فایل تست جهت ارزیابی دقت مدل.)*

---

## 4. Data Dictionary (26 Columns) | فرهنگ لغت داده‌ها (۲۶ ستون)

Each row in the `train` and `test` files represents a snapshot of data taken during a single operational cycle and contains **26 columns**:  
هر ردیف در فایل‌های آموزش و تست نشان‌دهنده وضعیت موتور در یک چرخه کاری است و **۲۶ ستون** دارد:

### A. Identifiers & Time (شناسه و زمان — ۲ ستون)
| # | Column Name | Type | Description (EN) | توضیح (FA) |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `unit_number` | Integer | Unique ID for each engine unit | شناسه یکتای هر موتور |
| 2 | `time_in_cycles` | Integer | Operational cycle number (time step) | شماره چرخه کاری (گام زمانی) |

### B. Operational Settings (شرایط کاری — ۳ ستون)
| # | Column Name | Type | Description (EN) | توضیح (FA) |
| :-: | :--- | :--- | :--- | :--- |
| 3 | `operational_setting_1` | Float | Flight altitude / Operating condition 1 | ارتفاع پرواز / شرط کاری ۱ |
| 4 | `operational_setting_2` | Float | Mach number / Operating condition 2 | عدد ماخ (سرعت) / شرط کاری ۲ |
| 5 | `operational_setting_3` | Float | Throttle Resolver Angle (TRA) / Condition 3 | زاویه دریچه گاز / شرط کاری ۳ |

### C. Sensor Measurements (داده‌های سنسورها — ۲۱ ستون)
| # | Column Name | Symbol | Physical Meaning (EN) | معنای فیزیکی (FA) | Unit (واحد) |
| :-: | :--- | :---: | :--- | :--- | :--- |
| 6 | `sensor_1` | T2 | Total temperature at fan inlet | دمای کل ورودی فن | °R |
| 7 | `sensor_2` | T24 | Total temperature at LPC outlet | دمای کل خروجی کمپرسور کم‌فشار (LPC) | °R |
| 8 | `sensor_3` | T30 | Total temperature at HPC outlet | دمای کل خروجی کمپرسور پرفشار (HPC) | °R |
| 9 | `sensor_4` | T50 | Total temperature at LPT outlet | دمای کل خروجی توربین کم‌فشار (LPT) | °R |
| 10 | `sensor_5` | P2 | Pressure at fan inlet | فشار ورودی فن | psia |
| 11 | `sensor_6` | P15 | Total pressure in bypass-duct | فشار کل در مجرای بای‌پس | psia |
| 12 | `sensor_7` | P30 | Total pressure at HPC outlet | فشار کل خروجی کمپرسور پرفشار | psia |
| 13 | `sensor_8` | Nf | Physical fan speed | سرعت فیزیکی فن | rpm |
| 14 | `sensor_9` | Nc | Physical core speed | سرعت فیزیکی هسته موتور | rpm |
| 15 | `sensor_10` | epr | Engine pressure ratio (P50/P2) | نسبت فشار موتور | — |
| 16 | `sensor_11` | Ps30 | Static pressure at HPC outlet | فشار استاتیک خروجی کمپرسور پرفشار | psia |
| 17 | `sensor_12` | phi | Ratio of fuel flow to Ps30 | نسبت جریان سوخت به فشار Ps30 | pps/psi |
| 18 | `sensor_13` | NRf | Corrected fan speed | سرعت اصلاح‌شده فن | rpm |
| 19 | `sensor_14` | NRc | Corrected core speed | سرعت اصلاح‌شده هسته موتور | rpm |
| 20 | `sensor_15` | BPR | Bypass Ratio | نسبت بای‌پس | — |
| 21 | `sensor_16` | farB | Burner fuel-air ratio | نسبت سوخت به هوا در محفظه احتراق | — |
| 22 | `sensor_17` | htBleed | Bleed Enthalpy | آنتالپی هوای تخلیه (Bleed) | — |
| 23 | `sensor_18` | Nf_dmd | Demanded fan speed | سرعت درخواستی فن | rpm |
| 24 | `sensor_19` | PCNfR_dmd | Demanded corrected fan speed | سرعت اصلاح‌شده درخواستی فن | rpm |
| 25 | `sensor_20` | W31 | HPT coolant bleed | هوای خنک‌کننده توربین پرفشار (HPT) | lbm/s |
| 26 | `sensor_21` | W32 | LPT coolant bleed | هوای خنک‌کننده توربین کم‌فشار (LPT) | lbm/s |

---

## 5. Folder Structure Recommendation | ساختار پیشنهادی پوشه داده‌ها
```text
project_root/
├── data/
│   └── raw/
│       ├── train_FD001.txt
│       ├── test_FD001.txt
│       └── RUL_FD001.txt
├── docs/
│   ├── Problem_Definition.md
│   └── Data_Dictionary.md
```