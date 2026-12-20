"""
SQLite persistence for the 2-Way Patient & Doctor Clinical Decision Support Dashboard.
Supports individual patient accounts (isolated per-patient dashboards), a unified
Skin Cancer Department doctor queue, AI visual predictions/XAI, and doctor sign-off.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    salt_val = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt_val.encode("utf-8"),
        120_000,
    ).hex()
    return digest, salt_val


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
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL CHECK(role IN ('patient', 'doctor')),
                    full_name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    phone TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_code TEXT UNIQUE NOT NULL,
                    patient_user_id INTEGER,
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
            # Safe migration if DB was created before patient_user_id existed
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(cases)").fetchall()
            }
            if "patient_user_id" not in cols:
                conn.execute("ALTER TABLE cases ADD COLUMN patient_user_id INTEGER")

            # Seed default Skin Cancer Department doctor account if none exists
            existing_doc = conn.execute(
                "SELECT id FROM users WHERE role = 'doctor' LIMIT 1"
            ).fetchone()
            if existing_doc is None:
                pw_hash, salt = _hash_password("Doctor@2026")
                conn.execute(
                    """
                    INSERT INTO users (role, full_name, email, phone, password_hash, salt, created_at)
                    VALUES ('doctor', 'Skin Cancer Dept. Specialist', 'doctor@dermacdss.org', '', ?, ?, ?)
                    """,
                    (pw_hash, salt, _utc_now()),
                )
            conn.commit()

    def _user_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "role": row["role"],
            "full_name": row["full_name"],
            "email": row["email"],
            "phone": row["phone"],
            "created_at": row["created_at"],
        }

    def register_patient(
        self,
        full_name: str,
        email: str,
        password: str,
        phone: str = "",
    ) -> Dict[str, Any]:
        norm_email = email.strip().lower()
        pw_hash, salt = _hash_password(password)
        now = _utc_now()
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM users WHERE email = ?", (norm_email,)
            ).fetchone()
            if existing is not None:
                raise ValueError("An account with this email already exists.")
            cur = conn.execute(
                """
                INSERT INTO users (role, full_name, email, phone, password_hash, salt, created_at)
                VALUES ('patient', ?, ?, ?, ?, ?, ?)
                """,
                (full_name.strip(), norm_email, phone.strip(), pw_hash, salt, now),
            )
            assert cur.lastrowid is not None
            user_id = cur.lastrowid
            token = secrets.token_urlsafe(32)
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_id, now),
            )
            conn.commit()
            user_row = conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            assert user_row is not None
            return {"token": token, "user": self._user_to_dict(user_row)}

    def login(
        self,
        email: str,
        password: str,
        required_role: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        norm_email = email.strip().lower()
        with self._connect() as conn:
            user_row = conn.execute(
                "SELECT * FROM users WHERE email = ?", (norm_email,)
            ).fetchone()
            if user_row is None:
                return None
            if required_role and user_row["role"] != required_role:
                return None
            expected_hash, _ = _hash_password(password, salt=user_row["salt"])
            if not hmac.compare_digest(expected_hash, user_row["password_hash"]):
                return None
            token = secrets.token_urlsafe(32)
            conn.execute(
                "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
                (token, user_row["id"], _utc_now()),
            )
            conn.commit()
            return {"token": token, "user": self._user_to_dict(user_row)}

    def get_user_by_token(self, token: str) -> Optional[Dict[str, Any]]:
        if not token:
            return None
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT u.* FROM sessions s
                JOIN users u ON u.id = s.user_id
                WHERE s.token = ?
                """,
                (token,),
            ).fetchone()
            return self._user_to_dict(row) if row is not None else None

    def logout(self, token: str) -> None:
        if not token:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": row["id"],
            "case_code": row["case_code"],
            "patient_user_id": row["patient_user_id"],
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
                    case_code, patient_user_id, created_at, updated_at, status,
                    patient_name, age, sex, localization, duration, symptoms_json, patient_notes,
                    model_mode, top1_class, top1_name, top1_prob, risk_tier, review_recommended,
                    top3_json, probabilities_json, uncertainty_json, review_flag_json, abcde_cues_json,
                    original_image_b64, roi_image_b64, gradcam_overlay_b64, segmentation_mask_b64
                ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    f"TEMP-{datetime.now(timezone.utc).timestamp()}",
                    payload.get("patient_user_id"),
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
            assert cur.lastrowid is not None
            row_id = cur.lastrowid
            case_code = f"CDSS-{datetime.now(timezone.utc).year}-{row_id:04d}"
            conn.execute("UPDATE cases SET case_code = ? WHERE id = ?", (case_code, row_id))
            conn.commit()
            row = conn.execute("SELECT * FROM cases WHERE id = ?", (row_id,)).fetchone()
            assert row is not None
            return self._row_to_dict(row)

    def list_cases(self, patient_user_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if patient_user_id is not None:
                rows = conn.execute(
                    """
                    SELECT * FROM cases
                    WHERE patient_user_id = ?
                    ORDER BY id DESC
                    """,
                    (patient_user_id,),
                ).fetchall()
            else:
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
