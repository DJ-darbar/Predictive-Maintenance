"""
Intelligent Predictive Maintenance System — Stage 7: Anomaly Detection Module
سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه — مرحله ۷: ماژول مستقل تشخیص رفتار غیرعادی (Anomaly Detection)

This module provides a standalone, semi-supervised (novelty detection) anomaly
detection engine for multivariate turbofan sensor streams (NASA C-MAPSS).

Methodological Design (Addressing the Lack of Ground-Truth Anomaly Labels):
-------------------------------------------------------------------------
NASA C-MAPSS does NOT provide independent per-cycle anomaly labels. Therefore,
this module treats anomaly detection as a **Healthy-Baseline Novelty Detection**
problem:
  1. Fit strictly on **Healthy Operating Cycles** (e.g., first N cycles of each
     training engine, where degradation has not yet manifested).
  2. Calibrate the decision threshold on a **Healthy Validation Holdout** using
     a target quantile (e.g., 95th or 99th percentile) to explicitly control
     the False Alarm Rate (FAR).
  3. Generate **Debounced / Persistent Alerts** (requiring K consecutive
     anomalous cycles) so isolated sensor noise spikes do not trigger false
     maintenance alarms.
  4. Evaluate using **Degradation-Proxy Metrics** (Healthy FAR, Pre-Failure
     Detection Rate at RUL <= 30, Mean Lead Time before failure, and Spearman
     correlation of anomaly score with degradation) — without conflating every
     statistical anomaly with a ground-truth failure event.

Supported Detectors:
  - Isolation Forest (`IsolationForestDetector`)
  - One-Class SVM (`OneClassSVMDetector`)
  - PyTorch Autoencoder (`AutoencoderDetector`)
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ==============================================================================
# Base Interface
# ==============================================================================

class BaseAnomalyDetector:
    """Common interface for all anomaly detectors (higher score = more anomalous)."""

    name: str = "BaseDetector"

    def __init__(self, threshold_quantile: float = 0.95):
        self.threshold_quantile = threshold_quantile
        self.scaler_ = StandardScaler()
        self.threshold_: Optional[float] = None
        self.is_fitted_: bool = False

    def _fit_model(self, X_scaled: np.ndarray) -> None:
        raise NotImplementedError

    def _raw_anomaly_score(self, X_scaled: np.ndarray) -> np.ndarray:
        """Return continuous anomaly score where HIGHER means MORE anomalous."""
        raise NotImplementedError

    def fit(self, X_healthy_train: np.ndarray, X_healthy_calib: Optional[np.ndarray] = None):
        """
        Fit scaler & detector strictly on healthy training data, then calibrate
        the alert threshold on `X_healthy_calib` (or `X_healthy_train` if None).
        """
        X_tr = np.asarray(X_healthy_train, dtype=np.float32)
        X_tr_scaled = self.scaler_.fit_transform(X_tr)
        self._fit_model(X_tr_scaled)

        if X_healthy_calib is not None and len(X_healthy_calib) > 0:
            X_cal_scaled = self.scaler_.transform(np.asarray(X_healthy_calib, dtype=np.float32))
            calib_scores = self._raw_anomaly_score(X_cal_scaled)
        else:
            calib_scores = self._raw_anomaly_score(X_tr_scaled)

        self.threshold_ = float(np.quantile(calib_scores, self.threshold_quantile))
        self.is_fitted_ = True
        return self

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Compute continuous anomaly scores (higher = more anomalous)."""
        if not self.is_fitted_:
            raise RuntimeError(f"{self.name} must be fitted before calling score_samples().")
        X_scaled = self.scaler_.transform(np.asarray(X, dtype=np.float32))
        return self._raw_anomaly_score(X_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return binary flags: 1 = Anomaly, 0 = Normal."""
        scores = self.score_samples(X)
        return (scores > self.threshold_).astype(int)

    def save(self, filepath: str) -> str:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        joblib.dump(self, filepath)
        return filepath

    @staticmethod
    def load(filepath: str) -> "BaseAnomalyDetector":
        return joblib.load(filepath)


# ==============================================================================
# 1. Isolation Forest Detector
# ==============================================================================

class IsolationForestDetector(BaseAnomalyDetector):
    """Tree-based isolation anomaly detector trained on healthy sensor data."""

    name = "Isolation Forest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_samples: str | int = "auto",
        contamination: str | float = "auto",
        threshold_quantile: float = 0.95,
        random_state: int = 42,
    ):
        super().__init__(threshold_quantile=threshold_quantile)
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.contamination = contamination
        self.random_state = random_state

    def _fit_model(self, X_scaled: np.ndarray) -> None:
        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model_.fit(X_scaled)

    def _raw_anomaly_score(self, X_scaled: np.ndarray) -> np.ndarray:
        # sklearn decision_function: higher = more normal -> negate so higher = more anomalous
        return -self.model_.decision_function(X_scaled)


# ==============================================================================
# 2. One-Class SVM Detector
# ==============================================================================

class OneClassSVMDetector(BaseAnomalyDetector):
    """Kernel-based boundary detector (RBF One-Class SVM) on healthy sensor data."""

    name = "One-Class SVM"

    def __init__(
        self,
        kernel: str = "rbf",
        nu: float = 0.05,
        gamma: str | float = "scale",
        threshold_quantile: float = 0.95,
    ):
        super().__init__(threshold_quantile=threshold_quantile)
        self.kernel = kernel
        self.nu = nu
        self.gamma = gamma

    def _fit_model(self, X_scaled: np.ndarray) -> None:
        self.model_ = OneClassSVM(kernel=self.kernel, nu=self.nu, gamma=self.gamma)
        self.model_.fit(X_scaled)

    def _raw_anomaly_score(self, X_scaled: np.ndarray) -> np.ndarray:
        # sklearn decision_function: positive inside healthy boundary -> negate
        return -self.model_.decision_function(X_scaled)


# ==============================================================================
# 3. PyTorch Autoencoder Detector
# ==============================================================================

class _AutoencoderNet(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 8),
            nn.ReLU(),
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


class AutoencoderDetector(BaseAnomalyDetector):
    """
    Deep Reconstruction-Error Anomaly Detector (PyTorch Autoencoder).
    Trained strictly on healthy sensor vectors; high MSE reconstruction error
    indicates deviation from the healthy manifold.
    """

    name = "Autoencoder"

    def __init__(
        self,
        latent_dim: int = 4,
        epochs: int = 50,
        batch_size: int = 64,
        lr: float = 1e-3,
        threshold_quantile: float = 0.95,
        random_state: int = 42,
    ):
        super().__init__(threshold_quantile=threshold_quantile)
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state

    def _fit_model(self, X_scaled: np.ndarray) -> None:
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_dim = X_scaled.shape[1]
        self.net_ = _AutoencoderNet(input_dim=input_dim, latent_dim=self.latent_dim).to(self.device_)

        dataset = TensorDataset(torch.tensor(X_scaled, dtype=torch.float32))
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.MSELoss()

        self.loss_history_: List[float] = []
        self.net_.train()
        for _ in range(self.epochs):
            epoch_loss = 0.0
            n = 0
            for (xb,) in loader:
                xb = xb.to(self.device_)
                optimizer.zero_grad()
                recon = self.net_(xb)
                loss = criterion(recon, xb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(xb)
                n += len(xb)
            self.loss_history_.append(epoch_loss / max(n, 1))

        # Move to CPU for clean serialization / inference portability
        self.net_.cpu()
        self.net_.eval()

    @torch.no_grad()
    def _raw_anomaly_score(self, X_scaled: np.ndarray) -> np.ndarray:
        self.net_.eval()
        x_t = torch.tensor(X_scaled, dtype=torch.float32)
        recon = self.net_(x_t)
        # Per-sample Mean Squared Reconstruction Error
        mse = torch.mean((x_t - recon) ** 2, dim=1).numpy()
        return mse


# ==============================================================================
# Healthy Baseline Extraction, Alert Engine & Proxy Evaluation Protocol
# ==============================================================================

def extract_healthy_cycles(
    df: pd.DataFrame,
    healthy_cycles_limit: int = 30,
) -> pd.DataFrame:
    """
    Extract early healthy operating cycles (time_in_cycles <= healthy_cycles_limit)
    from run-to-failure engine trajectories.
    """
    return df[df["time_in_cycles"] <= healthy_cycles_limit].reset_index(drop=True)


def apply_persistence_filter(flags: np.ndarray, min_consecutive: int = 3) -> np.ndarray:
    """
    Debounce single-cycle noise spikes: an alert is raised only when at least
    `min_consecutive` consecutive cycles are flagged as anomalous.
    """
    flags = np.asarray(flags, dtype=int)
    alerts = np.zeros_like(flags)
    streak = 0
    for i, f in enumerate(flags):
        if f == 1:
            streak += 1
            if streak >= min_consecutive:
                alerts[i] = 1
        else:
            streak = 0
    return alerts


def generate_engine_alerts(
    detector: BaseAnomalyDetector,
    engine_df: pd.DataFrame,
    sensor_cols: List[str],
    min_consecutive: int = 3,
) -> pd.DataFrame:
    """
    Run anomaly detection on a single engine's trajectory and produce:
      - anomaly_score      : continuous deviation score
      - is_anomaly_raw     : raw threshold exceedance (0/1)
      - alert_active       : debounced persistent alert (0/1)
      - status             : Normal / Watch / Alert
    """
    out = engine_df.sort_values("time_in_cycles").copy().reset_index(drop=True)
    scores = detector.score_samples(out[sensor_cols].values)
    raw_flags = (scores > detector.threshold_).astype(int)
    alerts = apply_persistence_filter(raw_flags, min_consecutive=min_consecutive)

    out["anomaly_score"] = scores
    out["threshold"] = detector.threshold_
    out["is_anomaly_raw"] = raw_flags
    out["alert_active"] = alerts
    out["status"] = np.where(
        alerts == 1,
        "ALERT (Sustained Anomaly)",
        np.where(raw_flags == 1, "WATCH (Transient Spike)", "NORMAL"),
    )
    return out


def evaluate_anomaly_detector_proxy(
    detector: BaseAnomalyDetector,
    val_df: pd.DataFrame,
    sensor_cols: List[str],
    healthy_cycles_limit: int = 30,
    critical_rul_threshold: int = 30,
    min_consecutive: int = 3,
) -> Dict[str, float]:
    """
    Proxy Evaluation Protocol for unlabeled run-to-failure datasets (C-MAPSS):
      1. Healthy_FAR (%)       : False Alarm Rate on unseen early healthy cycles (lower is better)
      2. Critical_Recall (%)   : % of pre-failure cycles (RUL <= 30) triggering alerts (higher is better)
      3. Engines_Alerted (%)   : % of failing engines that received a sustained alert before failure
      4. Mean_Lead_Time        : Average cycles before failure when the FIRST sustained alert fires
      5. Score_Degradation_Rho : Spearman correlation between anomaly_score and (-RUL) (higher = better tracking)
    """
    all_scores = []
    all_neg_rul = []
    healthy_alerts = []
    critical_alerts = []
    lead_times = []
    engines_with_alert = 0
    n_engines = val_df["unit_number"].nunique()

    for _, eng_df in val_df.groupby("unit_number", sort=True):
        res = generate_engine_alerts(detector, eng_df, sensor_cols, min_consecutive=min_consecutive)
        all_scores.append(res["anomaly_score"].values)
        all_neg_rul.append(-res["RUL"].values)

        healthy_mask = res["time_in_cycles"] <= healthy_cycles_limit
        critical_mask = res["RUL"] <= critical_rul_threshold

        healthy_alerts.append(res.loc[healthy_mask, "alert_active"].values)
        critical_alerts.append(res.loc[critical_mask, "alert_active"].values)

        alert_rows = res[res["alert_active"] == 1]
        if len(alert_rows) > 0:
            engines_with_alert += 1
            first_alert_rul = float(alert_rows.iloc[0]["RUL"])
            lead_times.append(first_alert_rul)

    scores_cat = np.concatenate(all_scores)
    neg_rul_cat = np.concatenate(all_neg_rul)
    rho, _ = spearmanr(scores_cat, neg_rul_cat)

    healthy_far = 100.0 * float(np.mean(np.concatenate(healthy_alerts)))
    critical_recall = 100.0 * float(np.mean(np.concatenate(critical_alerts)))
    engines_alerted_pct = 100.0 * engines_with_alert / max(n_engines, 1)
    mean_lead_time = float(np.mean(lead_times)) if lead_times else 0.0

    return {
        "Model": detector.name,
        "Threshold": round(float(detector.threshold_), 4),
        "Healthy_FAR (%)": round(healthy_far, 2),
        "Critical_Recall (%) [RUL<=30]": round(critical_recall, 2),
        "Engines_Alerted (%)": round(engines_alerted_pct, 1),
        "Mean_Lead_Time (Cycles)": round(mean_lead_time, 1),
        "Spearman_Rho (Score vs Degradation)": round(float(rho), 4),
    }
