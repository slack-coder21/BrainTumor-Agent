from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Union

from config import CASE_DB_PATH


DB_PATH = CASE_DB_PATH


class CaseMemory:
    def __init__(self, db_path: Union[str, Path] = DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT NOT NULL,
                    tumor_type TEXT,
                    confidence REAL,
                    bbox TEXT,
                    mask_area INTEGER,
                    metrics_json TEXT,
                    report TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save_case(self, metrics: Dict[str, Any], report: str) -> int:
        first = metrics.get("detections", [{}])[0] if metrics.get("detections") else {}
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO cases (
                    image_path, tumor_type, confidence, bbox, mask_area,
                    metrics_json, report, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metrics.get("image_path", ""),
                    first.get("label"),
                    first.get("confidence"),
                    json.dumps(first.get("box"), ensure_ascii=False),
                    first.get("mask_area"),
                    json.dumps(metrics, ensure_ascii=False),
                    report,
                    datetime.now().isoformat(timespec="seconds"),
                ),
            )
            return int(cursor.lastrowid)

    def recent_cases(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM cases ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def search_by_type(self, tumor_type: str, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM cases
                WHERE tumor_type LIKE ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (f"%{tumor_type}%", limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def low_confidence_cases(self, threshold: float = 0.7, limit: int = 20) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM cases
                WHERE confidence IS NOT NULL AND confidence < ?
                ORDER BY confidence ASC, id DESC
                LIMIT ?
                """,
                (threshold, limit),
            ).fetchall()
        return [dict(row) for row in rows]


def format_cases(cases: List[Dict[str, Any]], lang: str = "en") -> str:
    if not cases:
        if lang == "zh":
            return "未找到匹配病例。"
        return "No matching cases found."
    lines = []
    for case in cases:
        confidence = case.get("confidence")
        confidence_text = f"{confidence:.2%}" if isinstance(confidence, (int, float)) else "-"
        lines.append(
            f"#{case['id']} {case.get('created_at')} | "
            f"{case.get('tumor_type') or '-'} | {confidence_text} | "
            f"{Path(case.get('image_path', '')).name}"
        )
    return "\n".join(lines)
