import sqlite3
import json
from datetime import datetime, timezone


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id           INTEGER PRIMARY KEY AUTOINCREMENT,
    runtime          TEXT NOT NULL,
    model            TEXT NOT NULL,
    batch_size       INTEGER NOT NULL,
    resize_px        INTEGER NOT NULL,
    prompt_version   TEXT NOT NULL,
    image_folder     TEXT NOT NULL,
    base_url         TEXT,
    started_at       TEXT NOT NULL,
    ended_at         TEXT,
    total_images     INTEGER,
    success_count    INTEGER DEFAULT 0,
    fail_count       INTEGER DEFAULT 0,
    notes            TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS image_results (
    result_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER NOT NULL REFERENCES runs(run_id),
    file_path        TEXT NOT NULL,
    file_hash        TEXT NOT NULL,
    batch_index      INTEGER NOT NULL,
    batch_position   INTEGER NOT NULL,
    batch_latency_ms INTEGER,
    latency_ms       INTEGER,
    tags             TEXT,
    category         TEXT,
    description      TEXT,
    raw_response     TEXT NOT NULL,
    parse_success    INTEGER NOT NULL,
    parse_error      TEXT,
    processed_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_results_run   ON image_results(run_id);
CREATE INDEX IF NOT EXISTS idx_results_hash  ON image_results(file_hash);
CREATE INDEX IF NOT EXISTS idx_results_parse ON image_results(parse_success);

PRAGMA journal_mode = WAL;
PRAGMA synchronous  = NORMAL;
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def write_run(conn: sqlite3.Connection, params: dict) -> int:
    cur = conn.execute(
        """INSERT INTO runs
           (runtime, model, batch_size, resize_px, prompt_version,
            image_folder, base_url, started_at, notes)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            params["runtime"], params["model"], params["batch_size"],
            params["resize_px"], params["prompt_ver"], params["images"],
            params.get("base_url"), now_iso(), params.get("notes", ""),
        ),
    )
    conn.commit()
    return cur.lastrowid


def write_results(conn: sqlite3.Connection, rows: list[dict]):
    conn.executemany(
        """INSERT INTO image_results
           (run_id, file_path, file_hash, batch_index, batch_position,
            batch_latency_ms, latency_ms, tags, category, description,
            raw_response, parse_success, parse_error, processed_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                r["run_id"], r["file_path"], r["file_hash"],
                r["batch_index"], r["batch_position"],
                r["batch_latency_ms"], r["latency_ms"],
                json.dumps(r["tags"]) if r["tags"] is not None else None,
                r["category"], r["description"],
                r["raw_response"], r["parse_success"], r["parse_error"],
                now_iso(),
            )
            for r in rows
        ],
    )
    conn.commit()


def finish_run(conn: sqlite3.Connection, run_id: int, total: int, success: int, fail: int):
    conn.execute(
        """UPDATE runs SET ended_at=?, total_images=?, success_count=?, fail_count=?
           WHERE run_id=?""",
        (now_iso(), total, success, fail, run_id),
    )
    conn.commit()
