"""
Intelligent Predictive Maintenance System — Stage 10: Maintenance Decision Engine
سیستم هوشمند نگهداری و تعمیرات پیش‌بینانه — مرحله ۱۰: موتور تصمیم‌گیری و زمان‌بندی تعمیرات

This standalone module bridges ML predictions (RUL from Stages 5/6 + Anomaly
Alerts from Stage 7 + XAI drivers from Stage 8) with actionable operational
maintenance decisions and resource-constrained fleet scheduling.

IMPORTANT CALIBRATION DISCLAIMER / نکته مهم کالیبراسیون:
---------------------------------------------------------
The default RUL thresholds (>100, 50-100, 20-50, <20 cycles) are **demo
defaults** designed for NASA C-MAPSS illustration. In real industrial
deployments, thresholds and scheduling weights MUST be calibrated using:
  - Preventive vs. corrective (unplanned failure) repair costs
  - Asset downtime cost per cycle/hour
  - Safety/regulatory failure risk tolerance
  - Spare-parts lead time and maintenance bay capacity
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ==============================================================================
# Configuration & Data Structures
# ==============================================================================

@dataclass
class DecisionConfig:
    """
    Configurable policy thresholds and economic parameters.
    Default thresholds are for DEMO purposes and should be calibrated per asset.
    """
    # Demo RUL thresholds (cycles)
    normal_min_rul: float = 100.0        # > 100  : Normal Monitoring
    enhanced_min_rul: float = 50.0       # 50-100 : Enhanced Monitoring
    schedule_min_rul: float = 20.0       # 20-50  : Schedule Maintenance
                                         # < 20   : Immediate Inspection

    # Anomaly escalation settings (integrating Stage 7 Anomaly Detection)
    anomaly_rul_penalty: float = 15.0    # Effective RUL reduction when sustained ALERT is active
    escalate_on_alert: bool = True

    # Economic / Cost parameters (USD — illustrative demo values)
    preventive_maintenance_cost: float = 15_000.0
    unplanned_failure_cost: float = 120_000.0
    downtime_cost_per_cycle: float = 2_500.0
    safety_buffer_cycles: int = 5


@dataclass
class MaintenanceRecommendation:
    """Structured operational decision for a single engine."""
    unit_number: int
    predicted_rul: float
    effective_rul: float
    anomaly_status: str
    priority_level: int          # 1 = Critical, 2 = High, 3 = Medium, 4 = Low
    severity_label: str          # CRITICAL / HIGH / MEDIUM / LOW
    action_en: str
    action_fa: str
    risk_score: float            # 0 to 100
    escalated_by_anomaly: bool
    top_sensors: List[str] = field(default_factory=list)
    rationale: str = ""

    def to_dict(self) -> Dict:
        return {
            "unit_number": self.unit_number,
            "predicted_rul": round(self.predicted_rul, 1),
            "effective_rul": round(self.effective_rul, 1),
            "anomaly_status": self.anomaly_status,
            "priority_level": self.priority_level,
            "severity_label": self.severity_label,
            "action_en": self.action_en,
            "action_fa": self.action_fa,
            "risk_score": round(self.risk_score, 1),
            "escalated_by_anomaly": self.escalated_by_anomaly,
            "top_sensors": ", ".join(self.top_sensors) if self.top_sensors else "-",
            "rationale": self.rationale,
        }


# ==============================================================================
# 1. Single-Engine & Fleet Decision Engine
# ==============================================================================

class MaintenanceDecisionEngine:
    """
    Translates predicted RUL + Anomaly Detection status into prioritized
    operational maintenance recommendations.
    """

    def __init__(self, config: Optional[DecisionConfig] = None):
        self.config = config or DecisionConfig()

    def _compute_risk_score(self, effective_rul: float, is_alert: bool) -> float:
        """Map effective RUL and anomaly state to a normalized [0, 100] risk index."""
        cfg = self.config
        # Exponentially rising risk as RUL approaches 0
        rul_clamped = max(0.0, min(effective_rul, cfg.normal_min_rul * 1.25))
        base_risk = 100.0 * np.exp(-rul_clamped / 35.0)
        if is_alert:
            base_risk = min(100.0, base_risk + 15.0)
        return float(np.clip(base_risk, 0.0, 100.0))

    def evaluate_engine(
        self,
        unit_number: int,
        predicted_rul: float,
        anomaly_status: str = "NORMAL",
        top_sensors: Optional[List[str]] = None,
    ) -> MaintenanceRecommendation:
        """Generate an operational recommendation for a single engine."""
        cfg = self.config
        pred_rul = float(max(0.0, predicted_rul))
        is_sustained_alert = "ALERT" in str(anomaly_status).upper()

        # Apply safety penalty if Stage 7 Anomaly Detector raised a sustained ALERT
        if cfg.escalate_on_alert and is_sustained_alert:
            effective_rul = max(0.0, pred_rul - cfg.anomaly_rul_penalty)
            escalated = True
        else:
            effective_rul = pred_rul
            escalated = False

        # Decision Tier Mapping
        if effective_rul < cfg.schedule_min_rul:
            priority, severity = 1, "CRITICAL"
            action_en = "Immediate Inspection & Grounding"
            action_fa = "بررسی فوری"
            rationale = f"Effective RUL ({effective_rul:.1f} cycles) is below critical threshold ({cfg.schedule_min_rul})."
        elif effective_rul < cfg.enhanced_min_rul:
            priority, severity = 2, "HIGH"
            action_en = "Schedule Preventive Maintenance"
            action_fa = "برنامه‌ریزی تعمیر"
            rationale = f"Effective RUL ({effective_rul:.1f} cycles) entered maintenance window ({cfg.schedule_min_rul}–{cfg.enhanced_min_rul})."
        elif effective_rul <= cfg.normal_min_rul:
            priority, severity = 3, "MEDIUM"
            action_en = "Enhanced Condition Monitoring"
            action_fa = "پایش دقیق‌تر"
            rationale = f"Effective RUL ({effective_rul:.1f} cycles) indicates early wear ({cfg.enhanced_min_rul}–{cfg.normal_min_rul})."
        else:
            priority, severity = 4, "LOW"
            action_en = "Normal Monitoring"
            action_fa = "پایش عادی"
            rationale = f"Effective RUL ({effective_rul:.1f} cycles) is comfortably above {cfg.normal_min_rul} cycles."

        if escalated:
            rationale += f" [Escalated by sustained Anomaly ALERT: -{cfg.anomaly_rul_penalty:.0f} cycles safety margin]"

        risk_score = self._compute_risk_score(effective_rul, is_sustained_alert)

        return MaintenanceRecommendation(
            unit_number=int(unit_number),
            predicted_rul=pred_rul,
            effective_rul=effective_rul,
            anomaly_status=anomaly_status,
            priority_level=priority,
            severity_label=severity,
            action_en=action_en,
            action_fa=action_fa,
            risk_score=risk_score,
            escalated_by_anomaly=escalated,
            top_sensors=top_sensors or [],
            rationale=rationale,
        )

    def evaluate_fleet(self, fleet_df: pd.DataFrame) -> pd.DataFrame:
        """
        Evaluate an entire fleet DataFrame.
        Required columns: ['unit_number', 'predicted_rul']
        Optional columns: ['anomaly_status', 'top_sensors']
        """
        records = []
        for _, row in fleet_df.iterrows():
            status = row["anomaly_status"] if "anomaly_status" in fleet_df.columns else "NORMAL"
            sensors = row["top_sensors"] if "top_sensors" in fleet_df.columns else []
            if isinstance(sensors, str):
                sensors = [s.strip() for s in sensors.split(",") if s.strip()]
            rec = self.evaluate_engine(
                unit_number=int(row["unit_number"]),
                predicted_rul=float(row["predicted_rul"]),
                anomaly_status=status,
                top_sensors=sensors,
            )
            records.append(rec.to_dict())

        out_df = pd.DataFrame(records).sort_values(
            by=["priority_level", "effective_rul", "risk_score"],
            ascending=[True, True, False],
        ).reset_index(drop=True)
        return out_df


# ==============================================================================
# 2. Resource-Constrained Maintenance Scheduling Algorithm
# ==============================================================================

class MaintenanceScheduler:
    """
    Resource-Constrained Fleet Maintenance Scheduling Algorithm.

    Assigns engines requiring maintenance (Priority 1 & 2, i.e., effective_rul
    <= schedule_horizon) to a limited number of parallel maintenance bays
    (repair teams/hangars), minimizing unplanned failure risk via a
    Priority-Weighted Earliest Deadline First (EDF) policy.

    Constraints modeled:
      - `max_bays`: Maximum number of engines that can be serviced simultaneously.
      - `repair_duration_cycles`: Number of cycles a bay is occupied per engine.
      - `safety_buffer_cycles`: Desired lead margin before predicted failure.
    """

    def __init__(
        self,
        max_bays: int = 3,
        repair_duration_cycles: int = 5,
        schedule_horizon_rul: float = 50.0,
        config: Optional[DecisionConfig] = None,
    ):
        if max_bays < 1:
            raise ValueError("max_bays must be >= 1.")
        if repair_duration_cycles < 1:
            raise ValueError("repair_duration_cycles must be >= 1.")
        self.max_bays = max_bays
        self.repair_duration_cycles = repair_duration_cycles
        self.schedule_horizon_rul = schedule_horizon_rul
        self.config = config or DecisionConfig()

    def schedule_fleet(
        self,
        decisions_df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, Dict[str, float]]:
        """
        Build a feasible maintenance schedule for all engines within the
        scheduling horizon (`effective_rul <= schedule_horizon_rul`).

        Returns:
            schedule_df : DataFrame with bay assignment, start/end cycle, slack,
                          on-time status, and estimated cost.
            kpis        : Dictionary of fleet-level operational & cost KPIs.
        """
        cfg = self.config
        candidates = decisions_df[
            decisions_df["effective_rul"] <= self.schedule_horizon_rul
        ].copy()

        if candidates.empty:
            empty_kpis = {
                "engines_scheduled": 0,
                "on_time_count": 0,
                "at_risk_count": 0,
                "on_time_rate (%)": 100.0,
                "total_estimated_cost ($)": 0.0,
                "avoided_failure_savings ($)": 0.0,
                "makespan_cycles": 0,
            }
            return pd.DataFrame(), empty_kpis

        # Compute deadline for each engine: must start maintenance before failure minus buffer
        candidates["deadline_cycle"] = np.maximum(
            0.0, candidates["effective_rul"] - cfg.safety_buffer_cycles
        )

        # Priority-Weighted Earliest Deadline First (EDF) ordering:
        # 1) Critical priority first, 2) Earliest deadline, 3) Highest risk score
        candidates = candidates.sort_values(
            by=["priority_level", "deadline_cycle", "risk_score"],
            ascending=[True, True, False],
        ).reset_index(drop=True)

        # Track when each maintenance bay becomes free (cycle index, starting at t = 0)
        bay_free_at = [0 for _ in range(self.max_bays)]

        schedule_rows = []
        for _, row in candidates.iterrows():
            # Pick the bay that becomes available earliest
            best_bay_idx = int(np.argmin(bay_free_at))
            earliest_start = bay_free_at[best_bay_idx]

            # Start as early as possible for Critical/High engines to maximize safety margin
            start_cycle = earliest_start
            end_cycle = start_cycle + self.repair_duration_cycles
            bay_free_at[best_bay_idx] = end_cycle

            deadline = float(row["deadline_cycle"])
            slack = deadline - start_cycle
            on_time = start_cycle <= float(row["effective_rul"])
            within_buffer = start_cycle <= deadline

            # Economic cost estimation
            if on_time:
                est_cost = cfg.preventive_maintenance_cost + (
                    self.repair_duration_cycles * cfg.downtime_cost_per_cycle
                )
                status_tag = "ON-TIME (Within Buffer)" if within_buffer else "ON-TIME (Tight Margin)"
            else:
                # Scheduled after predicted failure -> unplanned corrective failure penalty
                est_cost = cfg.unplanned_failure_cost + (
                    self.repair_duration_cycles * cfg.downtime_cost_per_cycle
                )
                status_tag = "AT RISK (Capacity Overflow)"

            schedule_rows.append({
                "unit_number": int(row["unit_number"]),
                "severity_label": row["severity_label"],
                "predicted_rul": float(row["predicted_rul"]),
                "effective_rul": float(row["effective_rul"]),
                "deadline_cycle": round(deadline, 1),
                "assigned_bay": f"Bay-{best_bay_idx + 1}",
                "start_cycle": int(start_cycle),
                "end_cycle": int(end_cycle),
                "duration_cycles": int(self.repair_duration_cycles),
                "slack_cycles": round(slack, 1),
                "schedule_status": status_tag,
                "estimated_cost ($)": round(est_cost, 0),
            })

        schedule_df = pd.DataFrame(schedule_rows)

        n_total = len(schedule_df)
        n_on_time = int((schedule_df["schedule_status"] != "AT RISK (Capacity Overflow)").sum())
        n_at_risk = n_total - n_on_time
        total_cost = float(schedule_df["estimated_cost ($)"].sum())

        # Baseline reactive strategy cost (run-to-failure for all scheduled engines)
        reactive_cost = n_total * (
            cfg.unplanned_failure_cost + self.repair_duration_cycles * cfg.downtime_cost_per_cycle
        )
        savings = reactive_cost - total_cost
        makespan = int(schedule_df["end_cycle"].max())

        kpis = {
            "engines_scheduled": n_total,
            "on_time_count": n_on_time,
            "at_risk_count": n_at_risk,
            "on_time_rate (%)": round(100.0 * n_on_time / max(n_total, 1), 1),
            "total_estimated_cost ($)": round(total_cost, 0),
            "reactive_baseline_cost ($)": round(reactive_cost, 0),
            "avoided_failure_savings ($)": round(savings, 0),
            "makespan_cycles": makespan,
        }

        return schedule_df, kpis
