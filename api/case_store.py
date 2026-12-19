"""
SQLite persistence for the 2-Way Patient & Doctor Clinical Decision Support Dashboard.
Stores patient metadata (for doctor reference only), AI visual predictions/XAI, and doctor sign-off.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class CaseStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_code TEXT UNIQUE NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',

                    -- Patient Metadata (reference only, 0.0 AI bias)
                    patient_name TEXT NOT NULL,
                    age INTEGER NOT NULL,
                    sex TEXT NOT NULL,
                    localization TEXT NOT NULL,
                    duration TEXT NOT NULL DEFAULT '',
                    symptoms_json TEXT NOT NULL DEFAULT '[]',
                    patient_notes TEXT NOT NULL DEFAULT '',

                    -- AI Outputs
                    model_mode TEXT NOT NULL DEFAULT 'clinical_9',
                    top1_class TEXT NOT NULL,
                    top1_name TEXT NOT NULL,
                    top1_prob REAL NOT NULL,
                    risk_tier TEXT NOT NULL,
                    review_recommended INTEGER NOT NULL DEFAULT 0,
                    top3_json TEXT NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    uncertainty_json TEXT NOT NULL,
                    review_flag_json TEXT NOT NULL,
                    abcde_cues_json TEXT NOT NULL,

                    -- Base64 Media
                    original_image_b64 TEXT NOT NULL,
                    roi_image_b64 TEXT NOT NULL,
                    gradcam_overlay_b64 TEXT NOT NULL,
                    segmentation_mask_b64 TEXT NOT NULL,

                    -- Doctor Review
                    doctor_name TEXT NOT NULL DEFAULT '',
                    doctor_diagnosis_code TEXT NOT NULL DEFAULT '',
                    doctor_diagnosis_name TEXT NOT NULL DEFAULT '',
                    doctor_action TEXT NOT NULL DEFAULT '',
                    doctor_notes TEXT NOT NULL DEFAULT '',
                    reviewed_at TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "case_code": row["case_code"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "status": row["status"],
            "patient_name": row["patient_name"],
            "age": row["age"],
            "sex": row["sex"],
            "localization": row["localization"],
            "duration": row["duration"],
            "symptoms": json.loads(row["symptoms_json"]),
            "patient_notes": row["patient_notes"],
            "model_mode": row["model_mode"],
            "top1_class": row["top1_class"],
            "top1_name": row["top1_name"],
            "top1_prob": row["top1_prob"],
            "risk_tier": row["risk_tier"],
            "review_recommended": bool(row["review_recommended"]),
            "top3": json.loads(row["top3_json"]),
            "probabilities": json.loads(row["probabilities_json"]),
            "uncertainty": json.loads(row["uncertainty_json"]),
            "review_flag": json.loads(row["review_flag_json"]),
            "abcde_cues": json.loads(row["abcde_cues_json"]),
            "original_image_b64": row["original_image_b64"],
            "roi_image_b64": row["roi_image_b64"],
            "gradcam_overlay_b64": row["gradcam_overlay_b64"],
            "segmentation_mask_b64": row["segmentation_mask_b64"],
            "doctor_name": row["doctor_name"],
            "doctor_diagnosis_code": row["doctor_diagnosis_code"],
            "doctor_diagnosis_name": row["doctor_diagnosis_name"],
            "doctor_action": row["doctor_action"],
            "doctor_notes": row["doctor_notes"],
            "reviewed_at": row["reviewed_at"],
        }

    def create_case(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO cases (
                    case_code, created_at, updated_at, status,
                    patient_name, age, sex, localization, duration, symptoms_json, patient_notes,
                    model_mode, top1_class, top1_name, top1_prob, risk_tier, review_recommended,
                    top3_json, probabilities_json, uncertainty_json, review_flag_json, abcde_cues_json,
                    original_image_b64, roi_image_b64, gradcam_overlay_b64, segmentation_mask_b64
                ) VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"TEMP-{datetime.now(timezone.utc).timestamp()}",
                    now,
                    now,
                    payload["patient_name"],
                    int(payload["age"]),
                    payload["sex"],
                    payload["localization"],
                    payload.get("duration", ""),
                    json.dumps(payload.get("symptoms", [])),
                    payload.get("patient_notes", ""),
                    payload["model_mode"],
                    payload["top1_class"],
                    payload["top1_name"],
                    float(payload["top1_prob"]),
                    payload["risk_tier"],
                    1 if payload.get("review_recommended") else 0,
                    json.dumps(payload["top3"]),
                    json.dumps(payload["probabilities"]),
                    json.dumps(payload["uncertainty"]),
                    json.dumps(payload["review_flag"]),
                    json.dumps(payload["abcde_cues"]),
                    payload["original_image_b64"],
                    payload["roi_image_b64"],
                    payload["gradcam_overlay_b64"],
                    payload["segmentation_mask_b64"],
                ),
            )
            row_id = cur.lastrowid
            case_code = f"CDSS-{datetime.now(timezone.utc).year}-{int(row_id):04d}"
            conn.execute("UPDATE cases SET case_code = ? WHERE id = ?", (case_code, row_id))
            conn.commit()
            row = conn.execute("SELECT * FROM cases WHERE id = ?", (row_id,)).fetchone()
            assert row is not None
            return self._row_to_dict(row)

    def list_cases(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM cases
                ORDER BY
                    CASE status WHEN 'pending' THEN 0 ELSE 1 END,
                    CASE risk_tier WHEN 'high' THEN 0 WHEN 'moderate' THEN 1 ELSE 2 END,
                    id DESC
                """
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_case(self, case_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM cases WHERE id = ?", (case_id,)).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def update_ai_analysis(self, case_id: int, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE cases SET
                    updated_at = ?,
                    model_mode = ?,
                    top1_class = ?,
                    top1_name = ?,
                    top1_prob = ?,
                    risk_tier = ?,
                    review_recommended = ?,
                    top3_json = ?,
                    probabilities_json = ?,
                    uncertainty_json = ?,
                    review_flag_json = ?,
                    abcde_cues_json = ?,
                    roi_image_b64 = ?,
                    gradcam_overlay_b64 = ?,
                    segmentation_mask_b64 = ?
                WHERE id = ?
                """,
                (
                    now,
                    payload["model_mode"],
                    payload["top1_class"],
                    payload["top1_name"],
                    float(payload["top1_prob"]),
                    payload["risk_tier"],
                    1 if payload.get("review_recommended") else 0,
                    json.dumps(payload["top3"]),
                    json.dumps(payload["probabilities"]),
                    json.dumps(payload["uncertainty"]),
                    json.dumps(payload["review_flag"]),
                    json.dumps(payload["abcde_cues"]),
                    payload["roi_image_b64"],
                    payload["gradcam_overlay_b64"],
                    payload["segmentation_mask_b64"],
                    case_id,
                ),
            )
            conn.commit()
        return self.get_case(case_id)

    def submit_doctor_review(
        self,
        case_id: int,
        doctor_name: str,
        doctor_diagnosis_code: str,
        doctor_diagnosis_name: str,
        doctor_action: str,
        doctor_notes: str,
    ) -> Optional[Dict[str, Any]]:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE cases SET
                    status = 'reviewed',
                    updated_at = ?,
                    doctor_name = ?,
                    doctor_diagnosis_code = ?,
                    doctor_diagnosis_name = ?,
                    doctor_action = ?,
                    doctor_notes = ?,
                    reviewed_at = ?
                WHERE id = ?
                """,
                (
                    now,
                    doctor_name,
                    doctor_diagnosis_code,
                    doctor_diagnosis_name,
                    doctor_action,
                    doctor_notes,
                    now,
                    case_id,
                ),
            )
            conn.commit()
        return self.get_case(case_id)

    def delete_case(self, case_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM cases WHERE id = ?", (case_id,))
            conn.commit()
            return cur.rowcount > 0
