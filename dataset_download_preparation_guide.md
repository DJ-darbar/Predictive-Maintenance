# Dataset Instructions — NASA C-MAPSS
# راهنمای دانلود و آماده‌سازی دیتاست NASA C-MAPSS

Raw dataset files are intentionally excluded from GitHub (via `.gitignore`) to keep the repository lightweight and clean.

## 1. Download Sources | منابع دانلود
You can download the official **NASA C-MAPSS Turbofan Engine Degradation Simulation Dataset** from either source:
1. **NASA Prognostics Data Repository (Official):** Search for *"Turbofan Engine Degradation Simulation Data Set"* on the NASA Open Data Portal / Prognostics Center of Excellence.
2. **Kaggle Mirror:** Search for *"NASA C-MAPSS Jet Engine Simulated Data"* (e.g., `behrad3d/nasa-cmaps`).

## 2. Expected Directory Structure | ساختار مورد انتظار پوشه `data/`
After downloading and extracting the archive, place the `.txt` files directly inside this `data/` folder:

```text
data/
├── README.md
├── train_FD001.txt
├── test_FD001.txt
├── RUL_FD001.txt
├── train_FD002.txt      # Optional (multi-condition extension)
├── test_FD002.txt       # Optional
├── RUL_FD002.txt        # Optional
├── train_FD003.txt      # Optional
├── test_FD003.txt       # Optional
├── RUL_FD003.txt        # Optional
├── train_FD004.txt      # Optional
├── test_FD004.txt       # Optional
└── RUL_FD004.txt        # Optional
```

## 3. Quick Verification | بررسی صحت فایل‌ها
For the primary `FD001` subset:
* `train_FD001.txt`: **20,631 rows × 26 columns** (100 run-to-failure engines)
* `test_FD001.txt`: **13,096 rows × 26 columns** (100 truncated test engines)
* `RUL_FD001.txt`: **100 rows × 1 column** (ground-truth RUL for each test engine)