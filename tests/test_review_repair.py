"""Regressions for the shard-reassembly column shift and its repair."""

import gzip
import os
import sqlite3
import tempfile
import unittest

from src.data import crypto_box, sharder
from src.data.crypto_box import derive_new_password
from src.data.database import Database
from src.data.repair import repair_shifted_review_columns
from src.ai import reviewer


OLD_SCHEMA = """
CREATE TABLE courses (
    course_id TEXT PRIMARY KEY, title TEXT, teacher TEXT
);
CREATE TABLE lectures (
    sub_id TEXT PRIMARY KEY, course_id TEXT NOT NULL,
    sub_title TEXT, date TEXT, transcript TEXT, summary TEXT,
    processed_at TEXT, emailed_at TEXT,
    error_msg TEXT, error_count INTEGER DEFAULT 0,
    error_stage TEXT, summary_model TEXT
);
CREATE TABLE ppt_pages (
    sub_id TEXT NOT NULL, page_num INTEGER NOT NULL,
    created_sec INTEGER NOT NULL, pptimgurl TEXT, text TEXT,
    ocr_status TEXT NOT NULL DEFAULT 'pending', ocr_at TEXT, dhash TEXT,
    PRIMARY KEY (sub_id, page_num)
);
CREATE TABLE all_courses (
    course_id TEXT NOT NULL, term TEXT NOT NULL, title TEXT,
    teacher TEXT, dept TEXT, last_seen_at TEXT,
    PRIMARY KEY (course_id, term)
);
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
"""


def _encrypt_old_shard(tmp: str, db_path: str, password: str,
                       course_ids: list[str]) -> dict:
    shards_dir = os.path.join(tmp, "shards")
    os.makedirs(shards_dir, exist_ok=True)
    with open(db_path, "rb") as f:
        raw = f.read()
    blob = crypto_box.encrypt(
        gzip.compress(raw, mtime=0), password, deterministic=True,
    )
    name = "shard-cold-0000.db.gz.enc"
    with open(os.path.join(shards_dir, name), "wb") as f:
        f.write(blob)
    return {
        "shards": [{
            "name": name, "sha256": "x", "size": len(blob),
            "bin": "cold", "courses": course_ids,
        }],
    }


class ReassembleColumnOrderTests(unittest.TestCase):
    def test_old_shard_without_review_columns_maps_by_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_path = os.path.join(tmp, "old.db")
            conn = sqlite3.connect(old_path)
            conn.executescript(OLD_SCHEMA)
            conn.execute("INSERT INTO courses VALUES ('1','线代','张老师')")
            conn.execute(
                """INSERT INTO lectures VALUES
                   ('101','1','2026-01-01第1-2节','2026-01-01',
                    '转录正文','摘要正文',
                    '2026-01-02T03:04:05','2026-01-03T04:05:06',
                    'error detail',2,'summarize','deepseek/v4')"""
            )
            conn.execute(
                """INSERT INTO ppt_pages VALUES
                   ('101',1,60,'http://img','PPT 文字','done',
                    '2026-01-02T03:04:06','abc')"""
            )
            conn.execute(
                "INSERT INTO all_courses VALUES "
                "('1','2025-20262','线代','张老师','数学','2026-01-01')"
            )
            conn.execute("INSERT INTO meta VALUES ('course_ids','1')")
            conn.commit()
            conn.close()

            password = derive_new_password("sid", "psw")
            index = _encrypt_old_shard(tmp, old_path, password, ["1"])
            out_path = os.path.join(tmp, "out.db")
            sharder.reassemble_database(
                index, os.path.join(tmp, "shards"), out_path, password,
            )

            conn = sqlite3.connect(out_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM lectures WHERE sub_id='101'"
            ).fetchone()
            self.assertEqual(row["transcript"], "转录正文")
            self.assertEqual(row["summary"], "摘要正文")
            self.assertIsNone(row["review"])
            self.assertIsNone(row["review_model"])
            self.assertIsNone(row["review_at"])
            self.assertEqual(row["processed_at"], "2026-01-02T03:04:05")
            self.assertEqual(row["emailed_at"], "2026-01-03T04:05:06")
            self.assertEqual(row["error_msg"], "error detail")
            self.assertEqual(row["error_count"], 2)
            self.assertEqual(row["error_stage"], "summarize")
            self.assertEqual(row["summary_model"], "deepseek/v4")
            ppt = conn.execute(
                "SELECT text, dhash FROM ppt_pages WHERE sub_id='101'"
            ).fetchone()
            self.assertEqual(ppt["text"], "PPT 文字")
            self.assertEqual(ppt["dhash"], "abc")
            conn.close()


class RepairShiftedColumnsTests(unittest.TestCase):
    def _db(self, tmp: str) -> Database:
        return Database(os.path.join(tmp, "test.db"))

    def _insert(self, db: Database, sub_id="101", summary="长摘要"):
        db.upsert_course("1", "线代", "张老师")
        db.insert_lecture(sub_id, "1", "2026-01-01第1-2节", "2026-01-01")
        if summary is not None:
            db.update_summary(sub_id, summary, "deepseek/v4")
            db.mark_processed(sub_id)
            db.conn.execute(
                "UPDATE lectures SET processed_at=? WHERE sub_id=?",
                ("2026-01-02T03:04:05", sub_id),
            )
        db.conn.commit()

    def _corrupt(self, db: Database, sub_id="101", unprocessed=False):
        """Apply the exact positional shift to a row."""
        if unprocessed:
            db.conn.execute(
                """UPDATE lectures SET
                       review=NULL, review_model=NULL,
                       review_at='no playable video URL',
                       processed_at='0', emailed_at='no_video',
                       error_msg=NULL, error_count=NULL,
                       error_stage=NULL, summary_model=NULL
                   WHERE sub_id=?""",
                (sub_id,),
            )
        else:
            db.conn.execute(
                """UPDATE lectures SET
                       review='2026-01-02T03:04:05',
                       review_model='2026-01-03T04:05:06',
                       review_at='error detail',
                       processed_at='2', emailed_at='summarize',
                       error_msg='deepseek/v4', error_count=NULL,
                       error_stage=NULL, summary_model=NULL
                   WHERE sub_id=?""",
                (sub_id,),
            )
        db.conn.commit()

    def test_full_reverse_restores_fields_and_drops_course_sheet(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            self._insert(db)
            db.upsert_course_review("1", "garbage", "hash", "deepseek/v4")
            self._corrupt(db)
            db.conn.close()

            repaired = repair_shifted_review_columns(db.db_path)
            self.assertEqual(repaired, 1)

            conn = sqlite3.connect(db.db_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM lectures WHERE sub_id='101'"
            ).fetchone()
            self.assertIsNone(row["review"])
            self.assertIsNone(row["review_model"])
            self.assertIsNone(row["review_at"])
            self.assertEqual(row["processed_at"], "2026-01-02T03:04:05")
            self.assertEqual(row["emailed_at"], "2026-01-03T04:05:06")
            self.assertEqual(row["error_msg"], "error detail")
            self.assertEqual(row["error_count"], 2)
            self.assertEqual(row["error_stage"], "summarize")
            self.assertEqual(row["summary_model"], "deepseek/v4")
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM course_reviews").fetchone()[0],
                0,
            )
            conn.close()

    def test_unprocessed_row_gets_processed_at_back_to_null(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            self._insert(db, summary=None)
            self._corrupt(db, unprocessed=True)
            db.conn.close()

            self.assertEqual(repair_shifted_review_columns(db.db_path), 1)

            conn = sqlite3.connect(db.db_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM lectures WHERE sub_id='101'"
            ).fetchone()
            self.assertIsNone(row["processed_at"])
            self.assertEqual(row["error_count"], 0)
            self.assertEqual(row["error_stage"], "no_video")
            self.assertEqual(row["error_msg"], "no playable video URL")
            self.assertIsNone(row["review"])
            conn.close()

    def test_real_review_is_left_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            self._insert(db)
            db.update_review("101", "### 真正的复习", "deepseek/v4")
            db.upsert_course_review("1", "### 提纲", "hash", "deepseek/v4")
            db.conn.commit()
            db.conn.close()

            self.assertEqual(repair_shifted_review_columns(db.db_path), 0)

            conn = sqlite3.connect(db.db_path)
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                "SELECT * FROM lectures WHERE sub_id='101'"
            ).fetchone()
            self.assertEqual(row["review"], "### 真正的复习")
            self.assertEqual(row["processed_at"], "2026-01-02T03:04:05")
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM course_reviews").fetchone()[0],
                1,
            )
            conn.close()

    def test_timestamp_review_is_treated_as_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            self._insert(db)
            db.conn.execute(
                "UPDATE lectures SET review='2026-12-13T05:00:58' "
                "WHERE sub_id='101'"
            )
            db.conn.commit()
            ids = [r["sub_id"] for r in db.get_lectures_missing_review()]
            self.assertEqual(ids, ["101"])
            db.conn.close()

    def test_timestamp_review_is_not_sent_to_course_prompt(self):
        self.assertTrue(
            reviewer.is_timestamp_review("2026-12-13T05:00:58")
        )
        self.assertFalse(reviewer.is_timestamp_review("### 复习速览"))
        self.assertFalse(reviewer.is_timestamp_review(None))


if __name__ == "__main__":
    unittest.main()
