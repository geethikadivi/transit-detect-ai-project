"""Automated unit tests for Phase 6 SQLite detection history database."""

import csv
from datetime import date, datetime, timedelta

import pytest

from src.database import DetectionDatabase


def test_database_record_and_retrieve_detection(tmp_path):
    """Inserting a validated plate persists normalized text, timestamp, source, and scores."""
    db_file = tmp_path / "nested" / "transit_detect.db"
    db = DetectionDatabase(db_file)
    ts = datetime(2026, 12, 15, 19, 30, 15)

    row_id = db.record_detection(
        registration_number="KA 01-FA-1762",
        raw_text="KA 01-FA-1762",
        source="data/indian_bus_bmtc_2014.jpg",
        bus_confidence=0.95,
        plate_confidence=0.79,
        ocr_confidence=0.96,
        detected_at=ts,
    )

    assert row_id is not None
    assert db_file.is_file()

    rec = db.get_detection(row_id)
    assert rec is not None
    assert rec.registration_number == "KA01FA1762"
    assert rec.detected_date == "2026-12-15"
    assert rec.detected_time == "19:30:15"
    assert rec.detected_at == "2026-12-15 19:30:15"
    assert rec.source == "data/indian_bus_bmtc_2014.jpg"
    assert rec.bus_confidence == pytest.approx(0.95)
    assert rec.plate_confidence == pytest.approx(0.79)
    assert rec.ocr_confidence == pytest.approx(0.96)


def test_database_prevents_duplicate_entries_within_cooldown(tmp_path):
    """Equivalent plate within cooldown is suppressed; distinct or expired plates insert."""
    db = DetectionDatabase(tmp_path / "transit.db")
    t0 = datetime(2026, 12, 15, 10, 0, 0)

    first_id = db.record_detection(
        registration_number="KA-01 FA-1762",
        source="0",
        ocr_confidence=0.95,
        detected_at=t0,
        cooldown_seconds=30.0,
    )
    dup_id = db.record_detection(
        registration_number="KA01FA1762",
        source="0",
        ocr_confidence=0.96,
        detected_at=t0 + timedelta(seconds=12),
        cooldown_seconds=30.0,
    )
    other_bus_id = db.record_detection(
        registration_number="KL154290",
        source="0",
        ocr_confidence=0.99,
        detected_at=t0 + timedelta(seconds=12),
        cooldown_seconds=30.0,
    )
    after_cooldown_id = db.record_detection(
        registration_number="KA01FA1762",
        source="0",
        ocr_confidence=0.97,
        detected_at=t0 + timedelta(seconds=31),
        cooldown_seconds=30.0,
    )

    assert first_id is not None
    assert dup_id is None
    assert other_bus_id is not None
    assert after_cooldown_id is not None
    assert db.count_detections() == 3


def test_database_search_date_filter_and_wildcard_safety(tmp_path):
    """Search query, date range, and source filters work safely with parameterized SQL."""
    db = DetectionDatabase(tmp_path / "transit.db")
    db.record_detection(
        "KA01FA1762",
        source="cam0",
        ocr_confidence=0.96,
        detected_at=datetime(2026, 12, 10, 9, 0, 0),
    )
    db.record_detection(
        "KL154290",
        source="data/ksrtc.jpg",
        ocr_confidence=0.99,
        detected_at=datetime(2026, 12, 14, 14, 15, 0),
    )
    db.record_detection(
        "KA01FA2281",
        source="cam0",
        ocr_confidence=0.97,
        detected_at=datetime(2026, 12, 15, 18, 0, 0),
    )

    ka_rows = db.list_detections(search_query="ka01")
    assert [r.registration_number for r in ka_rows] == ["KA01FA2281", "KA01FA1762"]

    date_rows = db.list_detections(start_date="2026-12-14", end_date="2026-12-15")
    assert [r.registration_number for r in date_rows] == ["KA01FA2281", "KL154290"]

    src_rows = db.list_detections(source="ksrtc")
    assert [r.registration_number for r in src_rows] == ["KL154290"]

    # SQL LIKE wildcard characters in search must not match unrelated plates
    assert db.list_detections(search_query="%") == []


def test_database_delete_retention_and_csv_export(tmp_path):
    """Record deletion, retention pruning, clear_all, and CSV export behave reliably."""
    db = DetectionDatabase(tmp_path / "transit.db")
    id_old = db.record_detection(
        "KA01FA1762",
        source="cam0",
        ocr_confidence=0.96,
        detected_at=datetime(2026, 11, 1, 8, 0, 0),
    )
    id_recent = db.record_detection(
        "KA01FA2281",
        source="cam0",
        ocr_confidence=0.98,
        detected_at=datetime(2026, 12, 15, 8, 0, 0),
    )
    assert id_old is not None and id_recent is not None

    csv_path = tmp_path / "exports" / "history.csv"
    exported = db.export_csv(csv_path)
    assert exported == 2
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert rows[0][1] == "registration_number"
    assert len(rows) == 3

    removed_old = db.delete_older_than(days=30, reference_date=date(2026, 12, 15))
    assert removed_old == 1
    assert db.get_detection(id_old) is None
    assert db.get_detection(id_recent) is not None

    assert db.delete_detection(id_recent) is True
    assert db.delete_detection(id_recent) is False
    assert db.count_detections() == 0

    db.record_detection("KL154290", source="cam0", ocr_confidence=0.99)
    assert db.clear_all() == 1
    assert db.count_detections() == 0


def test_database_validation_errors(tmp_path):
    """Invalid parameters raise ValueError rather than corrupting database state."""
    db = DetectionDatabase(tmp_path / "transit.db")
    with pytest.raises(ValueError, match="registration_number"):
        db.record_detection("  ---  ", source="0", ocr_confidence=0.9)
    with pytest.raises(ValueError, match="ocr_confidence"):
        db.record_detection("KA01FA1762", source="0", ocr_confidence=1.2)
    with pytest.raises(ValueError, match="cooldown_seconds"):
        db.record_detection("KA01FA1762", source="0", ocr_confidence=0.9, cooldown_seconds=-1)
    with pytest.raises(ValueError, match="days"):
        db.delete_older_than(-1)
