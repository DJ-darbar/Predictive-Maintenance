"""
Intelligent Predictive Maintenance System — Reusable Preprocessing Pipeline
سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه — پایپ‌لاین قابل استفاده مجدد پیش‌پردازش و مهندسی ویژگی

This module provides a leak-free, scikit-learn compatible preprocessing and
feature engineering pipeline for the NASA C-MAPSS turbofan engine dataset.

Key Design Principles:
1. Zero Data Leakage: Constant-feature detection and scaling (StandardScaler /
   MinMaxScaler) are fitted ONLY on the training set.
2. Per-Engine Isolation: All rolling, EWMA, lag, and difference features are
   computed strictly within each `unit_number` group.
3. Reusability: Can be imported directly in modeling notebooks (Stage 5+) and
   persisted with `joblib`.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# Standard NASA C-MAPSS 26-column schema
INDEX_COLS = ["unit_number", "time_in_cycles"]
SETTING_COLS = ["operational_setting_1", "operational_setting_2", "operational_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS


# ==============================================================================
# Data Loading & Target (RUL) Construction Utilities
# ==============================================================================

def load_cmapss_subset(
    data_dir: str = "data",
    subset: str = "FD001",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and true RUL files for a NASA C-MAPSS subset."""
    train_path = os.path.join(data_dir, f"train_{subset}.txt")
    test_path = os.path.join(data_dir, f"test_{subset}.txt")
    rul_path = os.path.join(data_dir, f"RUL_{subset}.txt")

    for path in (train_path, test_path, rul_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"File not found: {path}. Place NASA C-MAPSS files inside '{data_dir}/'."
            )

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=ALL_COLS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=ALL_COLS)
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["RUL"])
    rul_df["unit_number"] = np.arange(1, len(rul_df) + 1)

    return train_df, test_df, rul_df


def add_rul_target(
    df: pd.DataFrame,
    rul_cap: Optional[int] = 125,
    keep_linear: bool = False,
) -> pd.DataFrame:
    """
    Compute Remaining Useful Life (RUL) for run-to-failure training data.

    Linear RUL:     RUL = T_failure - T_current
    Piecewise RUL:  RUL = min(T_failure - T_current, rul_cap)
    """
    out = df.copy()
    max_cycles = out.groupby("unit_number")["time_in_cycles"].transform("max")
    linear_rul = max_cycles - out["time_in_cycles"]

    if keep_linear:
        out["RUL_linear"] = linear_rul

    if rul_cap is not None:
        out["RUL"] = np.minimum(linear_rul, rul_cap)
    else:
        out["RUL"] = linear_rul

    return out


def engine_group_train_val_split(
    df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split training data into Train and Validation sets grouped by `unit_number`.
    Prevents data leakage by ensuring no engine appears in both Train and Val.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(df, groups=df["unit_number"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


# ==============================================================================
# Custom Scikit-Learn Compatible Transformers
# ==============================================================================

class ConstantFeatureDropper(BaseEstimator, TransformerMixin):
    """
    Identifies and drops constant or quasi-constant features based solely on
    training set statistics (std threshold and unique count).
    """

    def __init__(
        self,
        std_threshold: float = 1e-4,
        min_nunique: int = 3,
        drop_settings: bool = True,
        protected_cols: Optional[List[str]] = None,
    ):
        self.std_threshold = std_threshold
        self.min_nunique = min_nunique
        self.drop_settings = drop_settings
        self.protected_cols = protected_cols

    def fit(self, X: pd.DataFrame, y=None):
        protected = set(self.protected_cols or INDEX_COLS)
        self.dropped_columns_: List[str] = []

        for col in X.columns:
            if col in protected:
                continue
            if self.drop_settings and col in SETTING_COLS:
                self.dropped_columns_.append(col)
                continue
            std_val = X[col].std()
            nunique_val = X[col].nunique()
            if pd.isna(std_val) or std_val < self.std_threshold or nunique_val < self.min_nunique:
                self.dropped_columns_.append(col)

        self.kept_sensors_: List[str] = [
            c for c in X.columns if c.startswith("sensor_") and c not in self.dropped_columns_
        ]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        cols_to_drop = [c for c in self.dropped_columns_ if c in X.columns]
        return X.drop(columns=cols_to_drop).copy()


class CMAPSSFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Generates per-engine temporal and degradation features without cross-engine leakage:
    - Rolling Mean (windows, e.g., 5 & 15 cycles)
    - Rolling Standard Deviation (volatility / instability near failure)
    - Exponentially Weighted Moving Average (EWMA / smooth trend)
    - Sensor Difference (1-cycle & lag-cycle deltas + drift from initial baseline)
    - Temporal Features (cycle index, normalized cycle progress within observed window)
    """

    def __init__(
        self,
        rolling_windows: Tuple[int, ...] = (5, 15),
        ewma_span: int = 10,
        diff_lags: Tuple[int, ...] = (1, 5),
        include_baseline_drift: bool = True,
        include_temporal_features: bool = True,
        drop_id_cols: bool = True,
    ):
        self.rolling_windows = rolling_windows
        self.ewma_span = ewma_span
        self.diff_lags = diff_lags
        self.include_baseline_drift = include_baseline_drift
        self.include_temporal_features = include_temporal_features
        self.drop_id_cols = drop_id_cols

    def fit(self, X: pd.DataFrame, y=None):
        self.sensor_cols_ = [c for c in X.columns if c.startswith("sensor_")]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # Preserve original row order while sorting per engine and cycle
        df["_orig_order"] = np.arange(len(df))
        df = df.sort_values(["unit_number", "time_in_cycles"]).reset_index(drop=True)

        grouped = df.groupby("unit_number", sort=False)
        new_features = {}

        for col in self.sensor_cols_:
            g_col = grouped[col]

            # 1. Rolling Mean & Rolling Std
            for w in self.rolling_windows:
                new_features[f"{col}_roll_mean_{w}"] = g_col.transform(
                    lambda s: s.rolling(window=w, min_periods=1).mean()
                )
                new_features[f"{col}_roll_std_{w}"] = g_col.transform(
                    lambda s: s.rolling(window=w, min_periods=1).std()
                ).fillna(0.0)

            # 2. Moving Average (Exponentially Weighted Moving Average - EWMA)
            if self.ewma_span and self.ewma_span > 1:
                new_features[f"{col}_ewma_{self.ewma_span}"] = g_col.transform(
                    lambda s: s.ewm(span=self.ewma_span, adjust=False).mean()
                )

            # 3. Sensor Differences (Rate of change / Degradation velocity)
            for lag in self.diff_lags:
                new_features[f"{col}_diff_{lag}"] = g_col.diff(periods=lag).fillna(0.0)

            # 4. Drift from Initial Healthy Baseline (first 5 cycles average)
            if self.include_baseline_drift:
                baseline = g_col.transform(lambda s: s.iloc[: min(5, len(s))].mean())
                new_features[f"{col}_baseline_drift"] = df[col] - baseline

        # 5. Temporal Features
        if self.include_temporal_features:
            new_features["cycle_number"] = df["time_in_cycles"].astype(float)
            new_features["log_cycle_number"] = np.log1p(df["time_in_cycles"].astype(float))

        feat_df = pd.DataFrame(new_features, index=df.index)
        out = pd.concat([df, feat_df], axis=1)

        # Restore original row order
        out = out.sort_values("_orig_order").drop(columns=["_orig_order"]).reset_index(drop=True)

        if self.drop_id_cols:
            drop_cols = [c for c in INDEX_COLS if c in out.columns]
            out = out.drop(columns=drop_cols)

        self.feature_names_out_ = list(out.columns)
        return out


class DataFrameScaler(BaseEstimator, TransformerMixin):
    """
    Wrapper around StandardScaler or MinMaxScaler that preserves pandas DataFrame
    column names and index. Fitted strictly on Train and applied to Val/Test.
    """

    def __init__(self, method: str = "standard"):
        if method not in ("standard", "minmax"):
            raise ValueError("method must be either 'standard' or 'minmax'.")
        self.method = method

    def fit(self, X: pd.DataFrame, y=None):
        self.scaler_ = StandardScaler() if self.method == "standard" else MinMaxScaler()
        self.columns_ = list(X.columns)
        self.scaler_.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        scaled = self.scaler_.transform(X[self.columns_])
        return pd.DataFrame(scaled, columns=self.columns_, index=X.index)


# ==============================================================================
# Pipeline Factory & Persistence Helpers
# ==============================================================================

def build_preprocessing_pipeline(
    scaler_method: str = "standard",
    std_threshold: float = 1e-4,
    drop_settings: bool = True,
    rolling_windows: Tuple[int, ...] = (5, 15),
    ewma_span: int = 10,
    diff_lags: Tuple[int, ...] = (1, 5),
    include_baseline_drift: bool = True,
    include_temporal_features: bool = True,
) -> Pipeline:
    """
    Build a complete, reusable scikit-learn preprocessing pipeline for C-MAPSS.

    Steps:
        1. drop_constants  : Drop constant/quasi-constant sensors (learned on Train)
        2. feature_eng     : Per-engine rolling, EWMA, diff, drift & temporal features
        3. scaler          : StandardScaler or MinMaxScaler (fitted strictly on Train)
    """
    return Pipeline(
        steps=[
            (
                "drop_constants",
                ConstantFeatureDropper(
                    std_threshold=std_threshold,
                    drop_settings=drop_settings,
                ),
            ),
            (
                "feature_eng",
                CMAPSSFeatureEngineer(
                    rolling_windows=rolling_windows,
                    ewma_span=ewma_span,
                    diff_lags=diff_lags,
                    include_baseline_drift=include_baseline_drift,
                    include_temporal_features=include_temporal_features,
                    drop_id_cols=True,
                ),
            ),
            ("scaler", DataFrameScaler(method=scaler_method)),
        ]
    )


def save_pipeline(pipeline: Pipeline, filepath: str = "artifacts/preprocessing_pipeline.joblib") -> str:
    """Persist a fitted preprocessing pipeline to disk."""
    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    joblib.dump(pipeline, filepath)
    return filepath


def load_pipeline(filepath: str = "artifacts/preprocessing_pipeline.joblib") -> Pipeline:
    """Load a persisted preprocessing pipeline from disk."""
    return joblib.load(filepath)
