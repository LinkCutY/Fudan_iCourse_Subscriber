"""Tests for condensed exam-review generation and review persistence."""

import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from src.ai import reviewer
from src.data.database import Database


class FakeSummarizer:
    """Deterministic stand-in for Summarizer's review methods."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.lecture_calls = []
        self.course_calls = []

    def review_lecture(self, course_title, sub_title, summary, target):
        self.lecture_calls.append((sub_title, target))
        if self.fail:
            raise RuntimeError("model unavailable")
        return (f"### {sub_title}\n\n约 {target} 字的复习速览。", "fake/model")

    def review_course(self, course_title, lectures, target):
        self.course_calls.append((course_title, len(lectures), target))
        if self.fail:
            raise RuntimeError("model unavailable")
        return (f"### 知识地图\n\n整合 {len(lectures)} 个课次，约 {target} 字。",
                "fake/model")


class ReviewTargetTests(unittest.TestCase):
    def test_lecture_target_is_one_fifth_with_clamps(self):
        self.assertEqual(reviewer.lecture_review_target_chars(5000), 1000)
        self.assertEqual(reviewer.lecture_review_target_chars(1000), 300)
        self.assertEqual(reviewer.lecture_review_target_chars(30000), 2000)

    def test_course_target_is_one_fifth_with_clamps(self):
        self.assertEqual(reviewer.course_review_target_chars(10000), 2000)
        self.assertEqual(reviewer.course_review_target_chars(2000), 800)
        self.assertEqual(reviewer.course_review_target_chars(50000), 4000)


class ReviewGenerationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db = Database(os.path.join(self.tmp.name, "test.db"))
        self.db.upsert_course("1", "测试课程", "老师")

    def tearDown(self):
        self.db.conn.close()
        self.tmp.cleanup()

    def _lecture(self, sub_id, summary, review=None):
        self.db.insert_lecture(sub_id, "1", f"2026-01-0{sub_id[-1]}第1-2节",
                               "2026-01-01")
        self.db.update_summary(sub_id, summary, "summary/model")
        if review is not None:
            self.db.update_review(sub_id, review, "summary/model")
        self.db.mark_processed(sub_id)

    def test_backfills_lectures_then_builds_course_sheet(self):
        self._lecture("101", "详" * 5000)
        self._lecture("102", "细" * 4000)

        summarizer = FakeSummarizer()
        stats = reviewer.generate_reviews(self.db, summarizer)

        self.assertEqual(stats["lecture_reviews"], 2)
        self.assertEqual(stats["course_reviews"], 1)
        self.assertEqual(stats["failed"], 0)
        self.assertEqual(len(summarizer.lecture_calls), 2)
        self.assertEqual(summarizer.lecture_calls[-1][1], 1000)

        self.assertTrue(self.db.get_lecture("101")["review"].startswith("### "))
        course = self.db.get_course_review("1")
        self.assertIsNotNone(course)
        self.assertIn("知识地图", course["content"])
        self.assertEqual(len(course["source_hash"]), 64)

        # Second run: nothing to backfill, course sheet unchanged.
        stats2 = reviewer.generate_reviews(self.db, summarizer)
        self.assertEqual(stats2["lecture_reviews"], 0)
        self.assertEqual(stats2["course_reviews"], 0)
        self.assertEqual(stats2["course_skipped"], 1)

    def test_changed_review_invalidates_course_sheet(self):
        self._lecture("101", "详" * 5000)
        summarizer = FakeSummarizer()
        reviewer.generate_reviews(self.db, summarizer)
        first_hash = self.db.get_course_review("1")["source_hash"]

        self.db.update_review("101", "### 修改后的复习", "summary/model")
        stats = reviewer.generate_reviews(self.db, summarizer)

        self.assertEqual(stats["course_reviews"], 1)
        self.assertNotEqual(
            self.db.get_course_review("1")["source_hash"], first_hash
        )

    def test_course_sheet_waits_for_complete_review_set(self):
        self._lecture("101", "详" * 5000)
        self._lecture("102", "细" * 4000)

        summarizer = FakeSummarizer()
        stats = reviewer.generate_reviews(self.db, summarizer, max_lectures=1)

        self.assertEqual(stats["lecture_reviews"], 1)
        self.assertEqual(stats["course_pending"], 1)
        self.assertEqual(stats["course_reviews"], 0)
        self.assertIsNone(self.db.get_course_review("1"))

        # Next run finishes the backfill and then builds the sheet.
        stats2 = reviewer.generate_reviews(self.db, summarizer, max_lectures=1)
        self.assertEqual(stats2["lecture_reviews"], 1)
        self.assertEqual(stats2["course_reviews"], 1)

    def test_repeated_failures_abort_the_pass(self):
        self._lecture("101", "详" * 5000)
        self._lecture("102", "细" * 4000)
        self._lecture("103", "略" * 3000)

        stats = reviewer.generate_reviews(self.db, FakeSummarizer(fail=True))

        self.assertTrue(stats["aborted"])
        self.assertEqual(stats["failed"], reviewer.MAX_CONSECUTIVE_FAILURES)
        self.assertEqual(stats["lecture_reviews"], 0)
        self.assertEqual(stats["course_reviews"], 0)

    def test_lectures_missing_review_are_newest_first(self):
        self._lecture("101", "a" * 1000)
        self._lecture("102", "b" * 1000)
        ids = [r["sub_id"] for r in self.db.get_lectures_missing_review()]
        self.assertEqual(ids, ["102", "101"])


class ReviewSchemaTests(unittest.TestCase):
    def test_schema_has_review_columns_and_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(os.path.join(tmp, "test.db"))
            cols = {
                row[1] for row in
                db.conn.execute("PRAGMA table_info(lectures)").fetchall()
            }
            self.assertTrue({"review", "review_model", "review_at"} <= cols)
            table = db.conn.execute(
                "SELECT 1 FROM sqlite_master "
                "WHERE type='table' AND name='course_reviews'"
            ).fetchone()
            self.assertIsNotNone(table)
            db.conn.close()

    def test_shard_roundtrip_preserves_review_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.db")
            db = Database(db_path)
            db.upsert_course("1", "课程A", "T")
            db.insert_lecture("101", "1", "2026-01-01第1-2节", "2026-01-01")
            db.update_summary("101", "详" * 2000, "m")
            db.update_review("101", "### 复习 A", "m")
            db.upsert_course_review("1", "### 课程提纲 A", "h" * 64, "m")
            db.conn.commit()
            db.conn.close()

            from src.data import sharder

            out_dir = os.path.join(tmp, "out")
            with patch.dict(os.environ, {"SUBSCRIBED_COURSE_IDS": ""}):
                index = sharder.shard_database(db_path, out_dir, "password")

            restored_path = os.path.join(tmp, "restored.db")
            sharder.reassemble_database(
                index, os.path.join(out_dir, "shards"),
                restored_path, "password",
            )

            conn = sqlite3.connect(restored_path)
            conn.row_factory = sqlite3.Row
            try:
                row = conn.execute(
                    "SELECT review FROM lectures WHERE sub_id='101'"
                ).fetchone()
                self.assertEqual(row["review"], "### 复习 A")
                course = conn.execute(
                    "SELECT content FROM course_reviews WHERE course_id='1'"
                ).fetchone()
                self.assertEqual(course["content"], "### 课程提纲 A")
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
