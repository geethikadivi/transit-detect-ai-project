"""Automated unit tests for Phase 5 offline pyttsx3 audio announcer (engine mocked)."""

import threading
import time
from unittest.mock import MagicMock

import pytest

from src.audio import AudioAnnouncer, format_plate_for_speech


def test_format_plate_for_speech_spells_characters_individually():
    """Plate strings are normalized and spaced so TTS reads every letter and digit."""
    assert format_plate_for_speech("KA-01 FA-1762") == "Bus K A 0 1 F A 1 7 6 2"
    assert format_plate_for_speech("KL-15 4290") == "Bus K L 1 5 4 2 9 0"
    assert format_plate_for_speech("  --- ") == ""


def test_audio_announcer_validates_init_params():
    """Out-of-range rate, volume, or queue size raises ValueError."""
    with pytest.raises(ValueError, match="rate"):
        AudioAnnouncer(rate=20)
    with pytest.raises(ValueError, match="volume"):
        AudioAnnouncer(volume=1.5)
    with pytest.raises(ValueError, match="max_queue_size"):
        AudioAnnouncer(max_queue_size=0)


def test_audio_announcer_non_blocking_queue_and_clean_shutdown():
    """Worker initializes engine, speaks queued plates non-blockingly, and stops cleanly."""
    spoken_phrases: list[str] = []
    done_event = threading.Event()
    mock_engine = MagicMock()

    def _say(text):
        spoken_phrases.append(text)

    def _run_and_wait():
        done_event.set()

    mock_engine.say.side_effect = _say
    mock_engine.runAndWait.side_effect = _run_and_wait

    announcer = AudioAnnouncer(
        rate=165,
        volume=0.8,
        muted=False,
        engine_factory=lambda: mock_engine,
    )
    assert announcer.start() is True
    assert announcer.is_running is True
    assert announcer.is_available is True

    assert announcer.enqueue_plate("KA01FA1762") is True
    assert done_event.wait(timeout=2.0) is True
    assert announcer.flush(timeout=2.0) is True

    assert spoken_phrases == ["Bus K A 0 1 F A 1 7 6 2"]
    assert announcer.announced_count == 1
    mock_engine.setProperty.assert_any_call("rate", 165)
    mock_engine.setProperty.assert_any_call("volume", 0.8)

    announcer.stop(wait=True, timeout=2.0)
    assert announcer.is_running is False
    mock_engine.stop.assert_called_once()


def test_audio_announcer_mute_and_queue_full_drop_safely():
    """Muted announcer skips queueing; full queue drops without blocking."""
    block_event = threading.Event()
    mock_engine = MagicMock()
    mock_engine.runAndWait.side_effect = lambda: block_event.wait(timeout=2.0)

    announcer = AudioAnnouncer(
        max_queue_size=1,
        muted=False,
        engine_factory=lambda: mock_engine,
    )
    with announcer:
        announcer.set_muted(True)
        assert announcer.enqueue_plate("KA01FA1762") is False
        assert announcer.announced_count == 0

        announcer.set_muted(False)
        assert announcer.enqueue_plate("KA01FA1762") is True
        # Give worker a brief moment if needed, or fill queue beyond max_queue_size=1
        enqueued = [announcer.enqueue_plate(f"KA01FA176{i}") for i in range(5)]
        assert False in enqueued
        block_event.set()


def test_audio_announcer_handles_init_and_playback_failures_gracefully():
    """Engine initialization or synthesis errors never crash the caller pipeline."""
    def broken_factory():
        raise RuntimeError("No SAPI5 voice available")

    unavail = AudioAnnouncer(engine_factory=broken_factory)
    assert unavail.start() is False
    assert unavail.is_available is False
    assert "No SAPI5 voice available" in (unavail.last_error or "")
    assert unavail.enqueue_plate("KA01FA1762") is False
    unavail.stop()

    mock_engine = MagicMock()
    mock_engine.runAndWait.side_effect = RuntimeError("Audio device disconnected")
    flaky = AudioAnnouncer(engine_factory=lambda: mock_engine)
    with flaky:
        assert flaky.is_available is True
        assert flaky.enqueue_plate("KL154290") is True
        deadline = time.monotonic() + 2.0
        while flaky.last_error is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert "Audio device disconnected" in (flaky.last_error or "")
        assert flaky.announced_count == 0
