"""SQLite persistence: attempt history, mastery badges and SM-2 spaced repetition.

Schema follows ``SPEC.md`` §5 (``attempts`` + ``mastery``) with two additive
columns on ``mastery`` (``repetitions``, ``last_reviewed_at``) that the SM-2
algorithm needs to compute the next interval.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

from .curriculum import DATA_DIR

DB_PATH = Path(os.environ.get("HCLK_DB_PATH", DATA_DIR / "progress.db"))

ATTEMPT_VERDICTS = (
    "PASSED",
    "FORBIDDEN_API",
    "SHAPE_ERROR",
    "NUMERICAL_FAIL",
    "GRAD_FAIL",
    "RUNTIME_ERROR",
    "TIMEOUT",
    "SKIPPED_CUDA",
    "ASSET_ERROR",
)

MODES = ("handcraft", "bug_hunt_1", "bug_hunt_2", "mock")

#: SM-2 quality mapping used by the whiteboard "熟练度打卡" buttons.
QUALITY_MAP = {"rusty": 2, "normal": 4, "fluent": 5}
QUALITY_LABELS = {"rusty": "生疏", "normal": "一般", "fluent": "熟练"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    problem_id TEXT NOT NULL,
    mode TEXT NOT NULL,               -- 'handcraft' | 'bug_hunt_1' | 'bug_hunt_2' | 'mock'
    verdict TEXT NOT NULL,            -- 'PASSED' | 'FORBIDDEN_API' | 'SHAPE_ERROR' | 'NUMERICAL_FAIL' | 'GRAD_FAIL' | 'RUNTIME_ERROR' | 'TIMEOUT'
    duration_sec INTEGER NOT NULL,
    max_abs_diff REAL,
    error_summary TEXT,
    submitted_code TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS mastery (
    problem_id TEXT PRIMARY KEY,
    handcraft_passed INTEGER DEFAULT 0,
    bughunt_passed INTEGER DEFAULT 0,
    best_time_sec INTEGER,
    efactor REAL DEFAULT 2.5,         -- SM-2 记忆曲线因子
    interval_days INTEGER DEFAULT 0,
    next_review_at TIMESTAMP,
    repetitions INTEGER DEFAULT 0,    -- SM-2 additive column
    last_reviewed_at TIMESTAMP,       -- SM-2 additive column
    last_grade TEXT
);

CREATE INDEX IF NOT EXISTS idx_attempts_problem ON attempts(problem_id, created_at);
CREATE INDEX IF NOT EXISTS idx_attempts_created ON attempts(created_at);
CREATE INDEX IF NOT EXISTS idx_mastery_next_review ON mastery(next_review_at);

-- 学习中心：每道学习题目的阅读 / 收藏进度（kernel / hot100 / vlm / tutorials 共用）
CREATE TABLE IF NOT EXISTS learn_progress (
    item_id TEXT PRIMARY KEY,
    learned INTEGER DEFAULT 0,
    favorite INTEGER DEFAULT 0,
    view_count INTEGER DEFAULT 0,
    last_viewed_at TIMESTAMP
);

-- 学习中心「答疑 / 我的提问」本地笔记
CREATE TABLE IF NOT EXISTS qa_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    item_id TEXT,
    category TEXT,
    question TEXT NOT NULL,
    note TEXT,
    resolved INTEGER DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_qa_notes_updated ON qa_notes(updated_at);
"""

_MASTERY_ADDITIVE_COLUMNS = {
    "repetitions": "INTEGER DEFAULT 0",
    "last_reviewed_at": "TIMESTAMP",
    "last_grade": "TEXT",
}

_INIT_LOCK = threading.Lock()
_INITIALISED = False


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.replace(microsecond=0).isoformat()


def _parse_timestamp(value: Any) -> datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
            try:
                parsed = datetime.strptime(text, fmt)
                break
            except ValueError:
                continue
        else:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def sm2_update(efactor: float, interval_days: int, repetitions: int, quality: int) -> tuple[float, int, int]:
    """Classic SM-2 update.

    quality: 0..5 (``生疏=2``, ``一般=4``, ``熟练=5``).
    Returns ``(new_efactor, new_interval_days, new_repetitions)``.
    """
    quality = max(0, min(5, int(quality)))
    new_ef = float(efactor) + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
    new_ef = max(1.3, round(new_ef, 4))
    if quality < 3:
        return new_ef, 1, 0
    repetitions = int(repetitions) + 1
    if repetitions == 1:
        interval = 1
    elif repetitions == 2:
        interval = 6
    else:
        interval = max(1, int(round(max(1, float(interval_days)) * new_ef)))
    return new_ef, interval, repetitions


class Database:
    """Thread-safe-enough SQLite facade (one short-lived connection per call)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else DB_PATH
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.init_schema()

    # ---- plumbing --------------------------------------------------------
    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def init_schema(self) -> None:
        global _INITIALISED
        with _INIT_LOCK:
            with self.connect() as connection:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(SCHEMA)
                existing = {row["name"] for row in connection.execute("PRAGMA table_info(mastery)")}
                for column, ddl in _MASTERY_ADDITIVE_COLUMNS.items():
                    if column not in existing:
                        connection.execute(f"ALTER TABLE mastery ADD COLUMN {column} {ddl}")
            _INITIALISED = True

    # ---- attempts --------------------------------------------------------
    def record_attempt(
        self,
        problem_id: str,
        mode: str,
        verdict: str,
        duration_sec: int,
        submitted_code: str,
        max_abs_diff: float | None = None,
        error_summary: str | None = None,
    ) -> int:
        mode = mode if mode in MODES else "handcraft"
        verdict = verdict if verdict in ATTEMPT_VERDICTS else "RUNTIME_ERROR"
        with self._lock, self.connect() as connection:
            cursor = connection.execute(
                """INSERT INTO attempts
                   (problem_id, mode, verdict, duration_sec, max_abs_diff, error_summary, submitted_code)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    problem_id,
                    mode,
                    verdict,
                    int(max(0, duration_sec)),
                    None if max_abs_diff is None else float(max_abs_diff),
                    error_summary,
                    submitted_code,
                ),
            )
            attempt_id = int(cursor.lastrowid)
        if verdict == "PASSED":
            self.mark_passed(problem_id, mode, duration_sec)
        return attempt_id

    # ---- mastery ---------------------------------------------------------
    def _ensure_mastery(self, connection: sqlite3.Connection, problem_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM mastery WHERE problem_id = ?", (problem_id,)).fetchone()
        if row is None:
            connection.execute("INSERT INTO mastery (problem_id) VALUES (?)", (problem_id,))
            row = connection.execute("SELECT * FROM mastery WHERE problem_id = ?", (problem_id,)).fetchone()
        assert row is not None
        return row

    def mark_passed(self, problem_id: str, mode: str, duration_sec: int) -> None:
        handcraft = 1 if mode in ("handcraft", "mock") else 0
        bughunt = 1 if mode.startswith("bug_hunt") else 0
        with self._lock, self.connect() as connection:
            self._ensure_mastery(connection, problem_id)
            row = connection.execute("SELECT * FROM mastery WHERE problem_id = ?", (problem_id,)).fetchone()
            assert row is not None
            best = row["best_time_sec"]
            best_time = int(duration_sec) if best is None else min(int(best), int(duration_sec))
            connection.execute(
                """UPDATE mastery
                   SET handcraft_passed = MAX(handcraft_passed, ?),
                       bughunt_passed = MAX(bughunt_passed, ?),
                       best_time_sec = ?
                   WHERE problem_id = ?""",
                (handcraft, bughunt, best_time, problem_id),
            )

    def mastery_row(self, problem_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM mastery WHERE problem_id = ?", (problem_id,)).fetchone()
        return dict(row) if row else None

    def all_mastery(self) -> dict[str, dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM mastery").fetchall()
        return {row["problem_id"]: dict(row) for row in rows}

    def schedule_review(self, problem_id: str, grade: str | int) -> dict[str, Any]:
        """Apply SM-2 for one proficiency self-assessment.

        ``grade`` accepts ``"rusty" | "normal" | "fluent"`` or an int 0..5.
        """
        if isinstance(grade, str):
            quality = QUALITY_MAP.get(grade.lower(), 4)
            grade_label = grade.lower()
        else:
            quality = max(0, min(5, int(grade)))
            grade_label = next((k for k, v in QUALITY_MAP.items() if v == quality), "custom")
        with self._lock, self.connect() as connection:
            row = self._ensure_mastery(connection, problem_id)
            efactor, interval, repetitions = sm2_update(
                float(row["efactor"] or 2.5),
                int(row["interval_days"] or 0),
                int(row["repetitions"] or 0),
                quality,
            )
            now = utcnow()
            next_review = now + timedelta(days=interval)
            connection.execute(
                """UPDATE mastery
                   SET efactor = ?, interval_days = ?, repetitions = ?,
                       next_review_at = ?, last_reviewed_at = ?, last_grade = ?
                   WHERE problem_id = ?""",
                (efactor, interval, repetitions, _iso(next_review), _iso(now), grade_label, problem_id),
            )
            updated = connection.execute("SELECT * FROM mastery WHERE problem_id = ?", (problem_id,)).fetchone()
        result = dict(updated) if updated else {}
        result["quality"] = quality
        result["grade"] = grade_label
        result["interval_days"] = interval
        result["efactor"] = efactor
        result["next_review_at"] = _iso(next_review)
        return result

    def due_reviews(self, now: datetime | None = None) -> list[str]:
        now = now or utcnow()
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT problem_id, next_review_at FROM mastery WHERE next_review_at IS NOT NULL"
            ).fetchall()
        due: list[str] = []
        for row in rows:
            moment = _parse_timestamp(row["next_review_at"])
            if moment is not None and moment <= now:
                due.append(row["problem_id"])
        return sorted(due)

    # ---- reporting -------------------------------------------------------
    def recent_attempts(self, limit: int = 50, problem_id: str | None = None) -> list[dict[str, Any]]:
        query = (
            "SELECT id, problem_id, mode, verdict, duration_sec, max_abs_diff, error_summary, created_at "
            "FROM attempts "
        )
        params: list[Any] = []
        if problem_id:
            query += "WHERE problem_id = ? "
            params.append(problem_id)
        query += "ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        with self.connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def attempt_detail(self, attempt_id: int) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        return dict(row) if row else None

    def stats(self) -> dict[str, Any]:
        with self.connect() as connection:
            total = connection.execute("SELECT COUNT(*) AS c FROM attempts").fetchone()["c"]
            passed = connection.execute("SELECT COUNT(*) AS c FROM attempts WHERE verdict='PASSED'").fetchone()["c"]
            per_verdict = {
                row["verdict"]: row["c"]
                for row in connection.execute(
                    "SELECT verdict, COUNT(*) AS c FROM attempts GROUP BY verdict ORDER BY c DESC"
                )
            }
            per_mode = {
                row["mode"]: row["c"]
                for row in connection.execute("SELECT mode, COUNT(*) AS c FROM attempts GROUP BY mode")
            }
            solved_handcraft = connection.execute(
                "SELECT COUNT(*) AS c FROM mastery WHERE handcraft_passed = 1"
            ).fetchone()["c"]
            solved_bughunt = connection.execute(
                "SELECT COUNT(*) AS c FROM mastery WHERE bughunt_passed = 1"
            ).fetchone()["c"]
            avg_time = connection.execute(
                "SELECT AVG(duration_sec) AS a FROM attempts WHERE verdict='PASSED'"
            ).fetchone()["a"]
            last = connection.execute("SELECT MAX(created_at) AS t FROM attempts").fetchone()["t"]
        return {
            "total_attempts": int(total or 0),
            "total_passed": int(passed or 0),
            "pass_rate": round((passed / total) * 100, 1) if total else 0.0,
            "verdicts": per_verdict,
            "modes": per_mode,
            "solved_handcraft": int(solved_handcraft or 0),
            "solved_bughunt": int(solved_bughunt or 0),
            "due_reviews": len(self.due_reviews()),
            "avg_pass_duration_sec": round(float(avg_time), 1) if avg_time else None,
            "last_attempt_at": last,
        }

    def reset(self) -> None:
        with self._lock, self.connect() as connection:
            connection.execute("DELETE FROM attempts")
            connection.execute("DELETE FROM mastery")
            connection.execute("DELETE FROM learn_progress")
            connection.execute("DELETE FROM qa_notes")

    # ---- learning center: progress --------------------------------------
    def learn_progress_all(self) -> dict[str, dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM learn_progress").fetchall()
        return {
            row["item_id"]: {
                "learned": bool(row["learned"]),
                "favorite": bool(row["favorite"]),
                "view_count": int(row["view_count"] or 0),
                "last_viewed_at": row["last_viewed_at"],
            }
            for row in rows
        }

    def _ensure_learn_row(self, connection: sqlite3.Connection, item_id: str) -> sqlite3.Row:
        row = connection.execute("SELECT * FROM learn_progress WHERE item_id = ?", (item_id,)).fetchone()
        if row is None:
            connection.execute("INSERT INTO learn_progress (item_id) VALUES (?)", (item_id,))
            row = connection.execute("SELECT * FROM learn_progress WHERE item_id = ?", (item_id,)).fetchone()
        assert row is not None
        return row

    def record_learn_view(self, item_id: str) -> dict[str, Any]:
        now = _iso(utcnow())
        with self._lock, self.connect() as connection:
            self._ensure_learn_row(connection, item_id)
            connection.execute(
                "UPDATE learn_progress SET view_count = view_count + 1, last_viewed_at = ? WHERE item_id = ?",
                (now, item_id),
            )
            row = connection.execute("SELECT * FROM learn_progress WHERE item_id = ?", (item_id,)).fetchone()
        return {
            "item_id": item_id,
            "learned": bool(row["learned"]),
            "favorite": bool(row["favorite"]),
            "view_count": int(row["view_count"] or 0),
            "last_viewed_at": row["last_viewed_at"],
        }

    def set_learn_progress(
        self,
        item_id: str,
        learned: bool | None = None,
        favorite: bool | None = None,
    ) -> dict[str, Any]:
        with self._lock, self.connect() as connection:
            row = self._ensure_learn_row(connection, item_id)
            new_learned = row["learned"] if learned is None else int(bool(learned))
            new_favorite = row["favorite"] if favorite is None else int(bool(favorite))
            connection.execute(
                "UPDATE learn_progress SET learned = ?, favorite = ? WHERE item_id = ?",
                (new_learned, new_favorite, item_id),
            )
            updated = connection.execute("SELECT * FROM learn_progress WHERE item_id = ?", (item_id,)).fetchone()
        return {
            "item_id": item_id,
            "learned": bool(updated["learned"]),
            "favorite": bool(updated["favorite"]),
            "view_count": int(updated["view_count"] or 0),
            "last_viewed_at": updated["last_viewed_at"],
        }

    # ---- learning center: Q&A notes --------------------------------------
    @staticmethod
    def _note_row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "item_id": row["item_id"],
            "category": row["category"],
            "question": row["question"],
            "note": row["note"],
            "resolved": bool(row["resolved"]),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def add_qa_note(
        self,
        question: str,
        note: str | None = None,
        item_id: str | None = None,
        category: str | None = None,
    ) -> dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise ValueError("question must not be empty")
        now = _iso(utcnow())
        with self._lock, self.connect() as connection:
            cursor = connection.execute(
                """INSERT INTO qa_notes (item_id, category, question, note, resolved, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 0, ?, ?)""",
                (item_id, category or "我的提问", question, note, now, now),
            )
            note_id = int(cursor.lastrowid)
            row = connection.execute("SELECT * FROM qa_notes WHERE id = ?", (note_id,)).fetchone()
        return self._note_row(row)

    def list_qa_notes(self, limit: int = 200) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM qa_notes ORDER BY resolved ASC, updated_at DESC, id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._note_row(row) for row in rows]

    def get_qa_note(self, note_id: int) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM qa_notes WHERE id = ?", (int(note_id),)).fetchone()
        return self._note_row(row) if row else None

    def update_qa_note(
        self,
        note_id: int,
        *,
        question: str | None = None,
        note: str | None = None,
        resolved: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._lock, self.connect() as connection:
            row = connection.execute("SELECT * FROM qa_notes WHERE id = ?", (int(note_id),)).fetchone()
            if row is None:
                return None
            new_question = row["question"] if question is None else question.strip()
            if not new_question:
                raise ValueError("question must not be empty")
            new_note = row["note"] if note is None else note
            new_resolved = row["resolved"] if resolved is None else int(bool(resolved))
            connection.execute(
                "UPDATE qa_notes SET question = ?, note = ?, resolved = ?, updated_at = ? WHERE id = ?",
                (new_question, new_note, new_resolved, _iso(utcnow()), int(note_id)),
            )
            updated = connection.execute("SELECT * FROM qa_notes WHERE id = ?", (int(note_id),)).fetchone()
        return self._note_row(updated)

    def delete_qa_note(self, note_id: int) -> bool:
        with self._lock, self.connect() as connection:
            cursor = connection.execute("DELETE FROM qa_notes WHERE id = ?", (int(note_id),))
            return cursor.rowcount > 0


_default_db: Database | None = None
_default_lock = threading.Lock()


def get_db(path: str | Path | None = None) -> Database:
    """Process-wide database singleton (FastAPI friendly)."""
    global _default_db
    if path is not None:
        return Database(path)
    with _default_lock:
        if _default_db is None:
            _default_db = Database()
        return _default_db
