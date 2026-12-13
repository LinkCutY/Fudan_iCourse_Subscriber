"""Repair data shifted by the review-column reassembly regression.

Before this fix, ``sharder.reassemble_database`` copied shards with
``INSERT INTO main.lectures SELECT * FROM shard.lectures``.  SQLite maps
``SELECT *`` by *position*, but old shards gained the new review columns
through ``ALTER TABLE`` (at the end), while a freshly created table has
them in the middle.  Reassembling an old shard therefore shifted nine
``lectures`` columns:

    review        <- processed_at
    review_model  <- emailed_at
    review_at     <- error_msg
    processed_at  <- error_count
    emailed_at    <- error_stage
    error_msg     <- summary_model
    error_count   <- review        (NULL)
    error_stage   <- review_model (NULL)
    summary_model <- review_at     (NULL)

Two user-visible symptoms followed:

* the frontend showed an ISO timestamp as the "review" text;
* ``processed_at`` became ``0``/``1``, so every lecture looked already
  processed and the crawler stopped picking up new recordings.

``repair_shifted_review_columns`` reverses that permutation.  It is
idempotent and only touches rows that still show the signature: an ISO
timestamp in ``review`` or a non-ISO value in ``processed_at``.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime


def _is_iso_timestamp(value) -> bool:
    if not isinstance(value, str):
        return False
    text = value.strip()
    if len(text) < 19 or text[4:5] != "-" or text[7:8] != "-" or text[10:11] != "T":
        return False
    try:
        datetime.fromisoformat(text)
    except ValueError:
        return False
    return True


def _as_int(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def repair_shifted_review_columns(db_path: str) -> int:
    """Undo the positional shift for rows that still exhibit it.

    Returns the number of lecture rows repaired.  Also drops course-level
    review sheets when any row was repaired — those sheets were built from
    the timestamp-only inputs and are not trustworthy.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(lectures)")
        }
        required = {
            "review", "review_model", "review_at", "processed_at",
            "emailed_at", "error_msg", "error_count", "error_stage",
            "summary_model",
        }
        if not required <= columns:
            return 0

        repaired = 0
        rows = conn.execute("SELECT * FROM lectures").fetchall()
        for row in rows:
            review = row["review"]
            processed_at = row["processed_at"]
            review_is_timestamp = _is_iso_timestamp(review)
            processed_is_shifted = (
                not _is_missing(processed_at)
                and not _is_iso_timestamp(processed_at)
            )
            if not (review_is_timestamp or processed_is_shifted):
                continue
            if not review_is_timestamp and not _is_missing(review):
                # Non-timestamp review text means this row already has real
                # content; never run the destructive reverse on it.
                continue

            if review_is_timestamp and not processed_is_shifted:
                # This row was (re)processed after the shift, so its real
                # fields are already valid; only the stale timestamp in
                # ``review`` remains.  Don't resurrect old error state.
                conn.execute(
                    """UPDATE lectures
                       SET review = NULL, review_model = NULL, review_at = NULL
                       WHERE sub_id = ?""",
                    (row["sub_id"],),
                )
                repaired += 1
                continue

            # Full reverse of the column permutation.  SQLite evaluates all
            # right-hand sides against the old row, but we read the values
            # into Python anyway so the mapping is explicit.
            orig_processed_at = review if review_is_timestamp else None
            orig_error_count = _as_int(processed_at)
            if orig_error_count is None:
                orig_error_count = row["error_count"] or 0

            # error_msg currently holds the old summary_model.
            orig_summary_model = row["error_msg"] or row["summary_model"]
            # review_at currently holds the old error_msg.
            orig_error_msg = row["review_at"]

            current_emailed_at = row["emailed_at"]
            if _is_iso_timestamp(current_emailed_at):
                # A real email timestamp written after the shift — keep it.
                orig_emailed_at = current_emailed_at
                orig_error_stage = row["error_stage"]
            else:
                # emailed_at currently holds the old error_stage.
                orig_error_stage = current_emailed_at or row["error_stage"]
                orig_emailed_at = (
                    row["review_model"]
                    if _is_iso_timestamp(row["review_model"]) else None
                )

            conn.execute(
                """UPDATE lectures SET
                       review = NULL,
                       review_model = NULL,
                       review_at = NULL,
                       processed_at = ?,
                       error_count = ?,
                       summary_model = ?,
                       error_msg = ?,
                       emailed_at = ?,
                       error_stage = ?
                   WHERE sub_id = ?""",
                (
                    orig_processed_at, orig_error_count, orig_summary_model,
                    orig_error_msg, orig_emailed_at, orig_error_stage,
                    row["sub_id"],
                ),
            )
            repaired += 1

        if repaired:
            has_course_reviews = conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='course_reviews'"
            ).fetchone()
            if has_course_reviews:
                conn.execute("DELETE FROM course_reviews")

        conn.commit()
        return repaired
    finally:
        conn.close()
