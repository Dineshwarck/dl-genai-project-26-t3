from unittest.mock import DEFAULT
from app.config import BASE_DIR
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.getenv("TELEMETRY_DB_PATH", os.path.join(BASE_DIR, "logs", "telemetry.db"))

# Training baseline from EDA (11,393 images: 5,877 defective = 51.58%)
BASELINE_DEFECT_RATE = 0.5158
MIN_SAMPLES_FOR_DRIFT = 10

class TelemetryStore:
    """Thread-safe SQLite store for request tracing, drift monitoring, and QA feedback."""

    def __init__(self, db_path:str = DEFAULT_DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT UNIQUE NOT NULL,
                timestamp TEXT NOT NULL,
                mode TEXT NOT NULL,
                use_tta INTEGER NOT NULL,
                preprocess_ms REAL NOT NULL,
                model_ms REAL NOT NULL,
                postproc_ms REAL NOT NULL,
                total_ms REAL NOT NULL,
                brightness_mean REAL NOT NULL,
                contrast_std REAL NOT NULL,
                sharpness_var REAL NOT NULL,
                decision TEXT NOT NULL,
                has_defect INTEGER NOT NULL,
                prob_a REAL NOT NULL,
                prob_b REAL NOT NULL,
                prob_c REAL NOT NULL,
                prob_d REAL NOT NULL,
                total_area_px INTEGER NOT NULL,
                is_borderline INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                predicted_decision TEXT NOT NULL,
                operator_verdict TEXT NOT NULL,
                notes TEXT
                )
                """
            )        


    def log_prediction(self, record: Dict[str, Any]) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO predictions (
                request_id, timestamp, mode, use_tta,
                preprocess_ms, model_ms, postproc_ms, total_ms,
                brightness_mean, contrast_std, sharpness_var,
                decision, has_defect, prob_a, prob_b, prob_c, prob_d,
                total_area_px, is_borderline 
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["request_id"],
                    datetime.now(timezone.utc).isoformat(),
                    record["mode"],
                    int(record["use_tta"]),
                    record["preprocess_ms"],
                    record["model_ms"],
                    record["postproc_ms"],
                    record["total_ms"],
                    record["brightness_mean"],
                    record["contrast_std"],
                    record["sharpness_var"],
                    record["decision"],
                    int(record["has_defect"]),
                    record["prob_a"],
                    record["prob_b"],
                    record["prob_c"],
                    record["prob_d"],
                    record["total_area_px"],
                    int(record["is_borderline"]),
                ),
            )        

    def log_feedback(self, request_id: str, operator_verdict: str, notes: Optional[str] = None) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT decision FROM predictions WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Request ID '{request_id}' not found in telemetry store.")

            predicted_decision = row["decision"]
            ts = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO feedback (request_id, timestamp, predicted_decision, operator_verdict, notes)
                VALUES (?, ?, ?, ?, ?)
                """,
                (request_id, ts, predicted_decision, operator_verdict, notes or ""),
            )    
            return {
                "request_id": request_id,
                "predicted_decision": predicted_decision,
                "operator_verdict": operator_verdict,
                "agreement": predicted_decision == operator_verdict,
                "timestamp": ts,
            }

    def get_summary(self, recent_limit: int = 100) -> Dict[str, Any]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?",
                (recent_limit,),
            ).fetchall()
            fb_rows = conn.execute(
                "SELECT * FROM feedback ORDER BY id DESC LIMIT 50"
            ).fetchall()

        total = len(rows)
        if total == 0:
            return {
                "total_logged": 0,
                "defect_rate": 0.0,
                "baseline_defect_rate": BASELINE_DEFECT_RATE,
                "p50_ms": 0.0,
                "p95_ms": 0.0,
                "avg_preprocess_ms": 0.0,
                "avg_model_ms": 0.0,
                "avg_postproc_ms": 0.0,
                "avg_brightness": 0.0,
                "avg_contrast": 0.0,
                "borderline_count": 0,
                "feedback_count": 0,
                "qa_agreement_rate": 1.0,
                "drift_status": "INSUFFICIENT_DATA",
                "drift_alerts": ["Waiting for predictions to evaluate drift."],
                "recent_traces": [],
                "recent_feedback": [],
            }

        total_ms = np.array([r["total_ms"] for r in rows], dtype=np.float64)
        defect_rate = float(np.mean([r["has_defect"] for r in rows]))
        avg_brightness = float(np.mean([r["brightness_mean"] for r in rows]))
        avg_contrast = float(np.mean([r["contrast_std"] for r in rows]))
        borderline_count = int(sum(r["is_borderline"] for r in rows))

        # Drift checks
        alerts: List[str] = []
        if total < MIN_SAMPLES_FOR_DRIFT:
            drift_status = "COLLECTING_BASELINE"
            alerts.append(f"Need {MIN_SAMPLES_FOR_DRIFT - total} more requests for statistical drift check.")
        else:
            if abs(defect_rate - BASELINE_DEFECT_RATE) > 0.20:
                alerts.append(
                    f"Prediction Drift: Defect rate {defect_rate:.1%} vs training baseline {BASELINE_DEFECT_RATE:.1%}"
                ) 

            if avg_brightness < 50.0 or avg_brightness > 205.0:
                alerts.append(
                    f"Data Drift: Mean brightness {avg_brightness:.1f} outside normal [50, 205] range"
                )       
            drift_status = "DRIFT_WARNING" if alerts else "HEALTHY"
            if not alerts:
                alerts.append("No data or prediction drift detected.")

        fb_total = len(fb_rows)
        if fb_total > 0:
            agreements = sum(1 for f in fb_rows if f["predicted_decision"] == f["operator_verdict"])
            qa_agreement = round(agreements / fb_total, 4)
        else:
            qa_agreement = 1.0

        return {
            "total_logged": total,
            "defect_rate": round(defect_rate, 4),
            "baseline_defect_rate": BASELINE_DEFECT_RATE,
            "p50_ms": round(float(np.percentile(total_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(total_ms, 95)), 2),
            "avg_preprocess_ms": round(float(np.mean([r["preprocess_ms"] for r in rows])), 2),
            "avg_model_ms": round(float(np.mean([r["model_ms"] for r in rows])), 2),
            "avg_postproc_ms": round(float(np.mean([r["postproc_ms"] for r in rows])), 2),
            "avg_brightness": round(avg_brightness, 2),
            "avg_contrast": round(avg_contrast, 2),
            "borderline_count": borderline_count,
            "feedback_count": fb_total,
            "qa_agreement_rate": qa_agreement,
            "drift_status": drift_status,
            "drift_alerts": alerts,
            "recent_traces": [dict(r) for r in rows[:20]],
            "recent_feedback": [dict(f) for f in fb_rows[:20]],
        }                