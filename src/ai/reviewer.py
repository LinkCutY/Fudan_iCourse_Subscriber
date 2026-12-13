"""Condensed exam-review generation for iCourse Subscriber.

The pipeline stores two kinds of review content, both derived from the
detailed lecture summaries so they stay consistent with what was emailed:

    ``lectures.review``
        A per-lecture "复习速览", compressed to roughly 1/5 of the detailed
        summary.  Rendered by the frontend's 复习 tab and used by the
        review export.

    ``course_reviews``
        One course-level exam sheet merged from the per-lecture reviews.
        ``source_hash`` records the exact inputs, so the sheet is only
        regenerated when a lecture review actually changes.

This module deliberately does not import the LLM client: the caller passes
a ``Summarizer``-like object exposing ``review_lecture`` /
``review_course``.  That keeps prompt construction, hashing, and the
orchestration loop unit-testable without network access or API keys.
"""

from __future__ import annotations

import hashlib
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.ai.summarizer import Summarizer
    from src.data.database import Database
    from src.runtime.reporter import Reporter

# Target ~1/5 of the source length, with floors/ceilings so a very short
# lecture still gets a usable note and a 3-hour lecture doesn't blow up
# the review page (or the LLM bill).
REVIEW_RATIO = 5
LECTURE_REVIEW_MIN_CHARS = 300
LECTURE_REVIEW_MAX_CHARS = 2000
COURSE_REVIEW_MIN_CHARS = 800
COURSE_REVIEW_MAX_CHARS = 4000

# If the LLM endpoint is down, don't spend the whole workflow timeout
# retrying every lecture.  Three consecutive all-provider failures is
# enough to stop this pass; the next scheduled run tries again.
MAX_CONSECUTIVE_FAILURES = 3

# A review should start with Markdown, never with an ISO timestamp.  A
# timestamp here is the signature of the old shard-reassembly column shift;
# treat it as "no review" so it can never reach the course-review prompt.
_TIMESTAMP_REVIEW_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")


def is_timestamp_review(text: str | None) -> bool:
    return bool(_TIMESTAMP_REVIEW_RE.match((text or "").strip()))


LECTURE_REVIEW_SYSTEM_PROMPT = r"""你是一位擅长考前突击的课程助教。用户会给你一份课堂详细笔记，请把它压缩成一份用于期末复习的“复习速览”。

要求：
1. **只输出 Markdown**：不要任何客套话、开场白或“以下是”之类的引导语，不要重复课程名大标题，直接开始。
2. **长度约为原文的 1/5**：用户消息中会给出目标字数，请严格控制，宁可精炼也不要超长。
3. **只保留考前真正有用的内容**：核心定义、关键公式、推导思路、方法步骤、重要结论、典型例题/案例、易错点与概念对比。删除口语、重复、无关例子和过渡性解释。
4. **结构**：只使用 `###`、`####` 或 `#####` 分级标题，禁止使用 `#` 和 `##`。优先使用短段落，适量使用 bullet，每个知识点 1–3 句。
5. **公式**：所有数学公式必须使用规范的 LaTeX（行内 `$...$`，行间 `$$...$$`），公式中不要出现中文。
6. **不要捏造**：只能压缩、重组、提炼原文内容，不得补充原文没有的知识。
7. **课程事项**：如果原文开头有【课程事项提醒】，保留并放在最前面；没有则不要添加。
8. **开头一行**：用引用格式写 `> 复习速览｜约 N 字`，N 使用用户给出的目标字数。"""


COURSE_REVIEW_SYSTEM_PROMPT = r"""你是一位期末复习辅导老师。用户会给你一门课各课次的“复习速览”，请把它们整合成一份课程级期末复习提纲。

要求：
1. **按知识模块组织，不要按课次流水账**：合并重复内容，建立跨课次的知识地图，让学生能按主题复习。
2. **建议结构**（可按课程特点调整）：
   - `### 知识地图`：用一小段话或树状列表说明课程主线与模块关系。
   - `### 核心考点与公式`：分模块列出必背定义、公式、定理、方法步骤。
   - `### 易错点与对比`：容易混淆的概念、适用条件、常见错误。
   - `### 考前提醒`：仅当输入中出现作业、考试、签到等信息时保留。
3. **长度约为输入的 1/5**：用户消息会给出目标字数，请严格控制，宁精勿长。
4. **公式**：LaTeX 行内 `$...$`，行间 `$$...$$`，公式中不要出现中文。
5. **只输出 Markdown**：不要客套话；只使用 `###` 及以下标题，禁止 `#`、`##`。
6. **不要捏造**：只能整合输入中已有的内容；不同课次表述冲突时，以更具体、更可靠的表述为准，并可在易错点中指出差异。"""


def lecture_review_target_chars(summary_chars: int) -> int:
    """Target length for one lecture review (~1/5, clamped)."""
    target = max(0, int(summary_chars)) // REVIEW_RATIO
    return max(LECTURE_REVIEW_MIN_CHARS,
               min(LECTURE_REVIEW_MAX_CHARS, target))

def course_review_target_chars(total_chars: int) -> int:
    """Target length for the course-level sheet (~1/5, clamped)."""
    target = max(0, int(total_chars)) // REVIEW_RATIO
    return max(COURSE_REVIEW_MIN_CHARS,
               min(COURSE_REVIEW_MAX_CHARS, target))


def build_lecture_review_input(course_title: str, sub_title: str,
                               summary: str, target_chars: int) -> str:
    return (
        f"课程：《{course_title}》\n"
        f"课次：{sub_title}\n"
        f"原文约 {len(summary)} 字，请压缩为约 {target_chars} 字的复习速览。\n\n"
        f"{summary}"
    )


def build_course_review_input(course_title: str, lectures: list[dict],
                              target_chars: int) -> str:
    parts = [
        f"课程：《{course_title}》",
        f"输入共 {len(lectures)} 个课次的复习速览，"
        f"请整合为约 {target_chars} 字的期末复习提纲。",
        "",
    ]
    for lec in lectures:
        title = lec.get("sub_title") or lec.get("sub_id") or "未命名课次"
        parts.append(f"=== 课次：{title} ===")
        parts.append(str(lec.get("review") or ""))
        parts.append("")
    return "\n".join(parts)


def review_source_hash(lectures: list[dict]) -> str:
    """Stable digest of the review inputs for one course.

    Includes sub_id, sub_title, and review text so renaming a lecture or
    editing its review both invalidate the cached course sheet.
    """
    digest = hashlib.sha256()
    for lec in sorted(lectures, key=lambda item: str(item.get("sub_id", ""))):
        for field in ("sub_id", "sub_title", "review"):
            digest.update(str(lec.get(field) or "").encode("utf-8"))
            digest.update(b"\x00")
        digest.update(b"\n")
    return digest.hexdigest()


def _log(reporter: "Reporter | None", message: str) -> None:
    if reporter is not None and hasattr(reporter, "info"):
        reporter.info(message)
    else:
        print(message)


def generate_reviews(db: "Database", summarizer: "Summarizer",
                     reporter: "Reporter | None" = None,
                     max_lectures: int | None = 60) -> dict:
    """Backfill per-lecture reviews, then refresh stale course sheets.

    Runs after the main lecture pipeline and email step, so review
    generation never delays the day's email.  Failures are isolated: a
    failed lecture review is retried next run and does not block other
    lectures or courses.

    Args:
        max_lectures: cap on per-lecture LLM calls this run (newest
            lectures first).  ``None`` or a non-positive value means no
            cap.

    Returns a stats dict for logging/tests.
    """
    stats = {
        "missing_before": 0,
        "lecture_reviews": 0,
        "course_reviews": 0,
        "course_pending": 0,
        "course_skipped": 0,
        "failed": 0,
        "aborted": False,
    }

    limit = max_lectures if max_lectures and max_lectures > 0 else None
    missing = db.get_lectures_missing_review(limit=limit)
    stats["missing_before"] = len(missing)

    if missing:
        _log(reporter, f"[Review] {len(missing)} lecture(s) need a review note.")

    consecutive_failures = 0
    for lec in missing:
        sub_id = str(lec["sub_id"])
        sub_title = lec.get("sub_title") or sub_id
        summary = lec.get("summary") or ""
        target = lecture_review_target_chars(len(summary))
        try:
            review, model = summarizer.review_lecture(
                lec.get("course_title") or "", sub_title, summary, target,
            )
            review = (review or "").strip()
            if not review:
                raise ValueError("empty review returned")
            db.update_review(sub_id, review, model)
            stats["lecture_reviews"] += 1
            consecutive_failures = 0
            _log(
                reporter,
                f"[Review] 课次《{sub_title}》→ {len(review)} 字 "
                f"(目标 {target}, {model})",
            )
        except Exception as e:
            stats["failed"] += 1
            consecutive_failures += 1
            _log(
                reporter,
                f"[Review] 课次《{sub_title}》生成失败: "
                f"{type(e).__name__}: {e}",
            )
            if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                stats["aborted"] = True
                _log(
                    reporter,
                    f"[Review] 连续 {consecutive_failures} 次失败，"
                    "跳过本次剩余复习生成（下次运行重试）。",
                )
                break

    if stats["aborted"]:
        return stats

    for course in db.get_courses_with_summaries():
        course_id = str(course["course_id"])
        course_title = course.get("title") or course_id
        lectures = db.get_course_review_lectures(course_id)
        reviewed = [
            lec for lec in lectures
            if (lec.get("review") or "").strip()
            and not is_timestamp_review(lec.get("review"))
        ]
        if not reviewed:
            continue
        if len(reviewed) < len(lectures):
            # Backfill is still in progress (per-run cap or failures).
            # Generating now would produce a partial sheet that changes
            # again next run, so wait for a complete set of inputs.
            stats["course_pending"] += 1
            continue

        digest = review_source_hash(reviewed)
        existing = db.get_course_review(course_id)
        if (existing and existing.get("content")
                and existing.get("source_hash") == digest):
            stats["course_skipped"] += 1
            continue

        total = sum(len(lec.get("review") or "") for lec in reviewed)
        target = course_review_target_chars(total)
        try:
            content, model = summarizer.review_course(
                course_title, reviewed, target,
            )
            content = (content or "").strip()
            if not content:
                raise ValueError("empty course review returned")
            db.upsert_course_review(course_id, content, digest, model)
            stats["course_reviews"] += 1
            _log(
                reporter,
                f"[Review] 课程《{course_title}》复习提纲 → "
                f"{len(content)} 字 (目标 {target}, {model})",
            )
        except Exception as e:
            stats["failed"] += 1
            _log(
                reporter,
                f"[Review] 课程《{course_title}》提纲生成失败: "
                f"{type(e).__name__}: {e}",
            )

    return stats
