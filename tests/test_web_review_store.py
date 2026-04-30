from __future__ import annotations

from pathlib import Path

from coast.web.review_store import SQLiteReviewStore


def test_review_store_initializes_schema_and_returns_default_record(tmp_path: Path) -> None:
    store = SQLiteReviewStore(tmp_path / "web-data" / "reviews.sqlite3")

    record = store.get("paper/mevis_v1_main/stage2_eval_0428", "mevis/vid1/0")

    assert record.run_path == "paper/mevis_v1_main/stage2_eval_0428"
    assert record.sample_key == "mevis/vid1/0"
    assert record.review_status == "待审查"
    assert record.tags == []
    assert record.note == ""
    assert record.bookmarked is False
    assert record.queued_for_review is False


def test_review_store_creates_and_updates_review_records(tmp_path: Path) -> None:
    store = SQLiteReviewStore(tmp_path / "web-data" / "reviews.sqlite3")
    run_path = "paper/mevis_v1_main/stage2_eval_0428"
    sample_key = "mevis/vid1/0"

    created = store.upsert(
        run_path=run_path,
        sample_key=sample_key,
        review_status="已审查",
        tags=["mask", "good"],
        note="stable result",
        bookmarked=True,
        queued_for_review=True,
    )
    updated = store.upsert(
        run_path=run_path,
        sample_key=sample_key,
        review_status="待复查",
        tags=["mask", "needs-check"],
        note="needs revisit",
        bookmarked=False,
        queued_for_review=True,
    )

    assert created.review_status == "已审查"
    assert created.tags == ["mask", "good"]
    assert created.bookmarked is True
    assert updated.review_status == "待复查"
    assert updated.tags == ["mask", "needs-check"]
    assert updated.note == "needs revisit"
    assert updated.bookmarked is False
    assert updated.queued_for_review is True

    reloaded = store.get(run_path, sample_key)
    assert reloaded.review_status == "待复查"
    assert reloaded.tags == ["mask", "needs-check"]
    assert reloaded.note == "needs revisit"
    assert reloaded.bookmarked is False
    assert reloaded.queued_for_review is True
    assert reloaded.updated_at
