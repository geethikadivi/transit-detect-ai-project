"""Non-blocking offline text-to-speech announcer using pyttsx3 (Phase 5)."""

from __future__ import annotations

import logging
import queue
import sys
import threading
from typing import Any, Callable

from src.validator import normalize_plate_text

logger = logging.getLogger(__name__)

_STOP_SENTINEL = object()


def format_plate_for_speech(plate_text: str) -> str:
    """Format a validated plate so TTS speaks every letter and digit individually."""
    normalized = normalize_plate_text(plate_text)
    if not normalized:
        return ""
    spaced = " ".join(normalized)
    return f"Bus {spaced}"


def _default_engine_factory() -> Any:
    """Initialize a local pyttsx3 TTS engine."""
    import pyttsx3

    return pyttsx3.init()


class AudioAnnouncer:
    """Thread-safe background TTS worker that never blocks the detection loop."""

    def __init__(
        self,
        rate: int = 165,
        volume: float = 1.0,
        muted: bool = False,
        max_queue_size: int = 16,
        engine_factory: Callable[[], Any] | None = None,
    ) -> None:
        if not 50 <= rate <= 400:
            raise ValueError("rate must be between 50 and 400 words per minute.")
        if not 0.0 <= volume <= 1.0:
            raise ValueError("volume must be between 0.0 and 1.0.")
        if max_queue_size < 1:
            raise ValueError("max_queue_size must be at least 1.")

        self.rate = int(rate)
        self.volume = float(volume)
        self._muted = bool(muted)
        self.max_queue_size = int(max_queue_size)
        self._engine_factory = engine_factory or _default_engine_factory

        self._queue: queue.Queue[object] = queue.Queue(maxsize=self.max_queue_size)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._stop_requested = False
        self._available = False
        self._announced_count = 0
        self._last_error: str | None = None

    @property
    def is_running(self) -> bool:
        """Return True when the background audio worker thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_available(self) -> bool:
        """Return True if the offline TTS engine initialized without errors."""
        with self._lock:
            return self._available

    @property
    def muted(self) -> bool:
        """Return True when audio announcements are muted."""
        with self._lock:
            return self._muted

    @property
    def queued_count(self) -> int:
        """Return current approximate number of queued utterances."""
        return self._queue.qsize()

    @property
    def announced_count(self) -> int:
        """Return total utterances completed by the audio worker."""
        with self._lock:
            return self._announced_count

    @property
    def last_error(self) -> str | None:
        """Return the most recent TTS error message, if any."""
        with self._lock:
            return self._last_error

    def set_muted(self, muted: bool) -> None:
        """Enable or disable muting safely at runtime."""
        with self._lock:
            self._muted = bool(muted)

    def start(self, wait_ready_timeout: float = 5.0) -> bool:
        """Start the background TTS worker thread idempotently."""
        if self.is_running:
            return self.is_available

        self._stop_requested = False
        self._ready_event.clear()
        with self._lock:
            self._available = False
            self._last_error = None

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="TransitDetectAudioWorker",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=wait_ready_timeout)
        return self.is_available

    def _init_com_if_windows(self) -> Any:
        """Initialize Windows COM apartment inside the dedicated worker thread."""
        if sys.platform != "win32":
            return None
        try:
            import pythoncom

            pythoncom.CoInitialize()
            return pythoncom
        except Exception as exc:
            logger.debug("pythoncom.CoInitialize unavailable or skipped: %s", exc)
            return None

    def _worker_loop(self) -> None:
        """Background loop owning the pyttsx3 engine instance exclusively."""
        pythoncom_mod = self._init_com_if_windows()
        engine: Any = None
        try:
            engine = self._engine_factory()
            engine.setProperty("rate", self.rate)
            engine.setProperty("volume", self.volume)
            with self._lock:
                self._available = True
            logger.info(
                "Offline audio worker ready (rate=%d, volume=%.2f, muted=%s).",
                self.rate,
                self.volume,
                self._muted,
            )
        except Exception as exc:
            with self._lock:
                self._available = False
                self._last_error = str(exc)
            logger.warning(
                "Offline TTS unavailable (%s); detection pipeline will continue silently.",
                exc,
            )
            self._ready_event.set()
            if pythoncom_mod is not None:
                try:
                    pythoncom_mod.CoUninitialize()
                except Exception:
                    pass
            return

        self._ready_event.set()
        try:
            while not self._stop_requested:
                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                try:
                    if item is _STOP_SENTINEL:
                        break
                    if self._stop_requested or self.muted:
                        continue

                    phrase = str(item)
                    engine.setProperty("rate", self.rate)
                    engine.setProperty("volume", self.volume)
                    engine.say(phrase)
                    engine.runAndWait()
                    with self._lock:
                        self._announced_count += 1
                except Exception as exc:
                    with self._lock:
                        self._last_error = str(exc)
                    logger.warning("TTS playback failed (%s); continuing detection.", exc)
                finally:
                    self._queue.task_done()
        finally:
            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass
            if pythoncom_mod is not None:
                try:
                    pythoncom_mod.CoUninitialize()
                except Exception:
                    pass

    def enqueue_text(self, text: str) -> bool:
        """Queue a spoken phrase without blocking the caller."""
        phrase = text.strip()
        if not phrase or self.muted or self._stop_requested:
            return False
        if not self.is_running or not self.is_available:
            return False

        try:
            self._queue.put_nowait(phrase)
            return True
        except queue.Full:
            logger.warning("Audio announcement queue is full; dropping %r.", phrase)
            return False

    def enqueue_plate(self, plate_text: str) -> bool:
        """Format a validated registration plate and queue it non-blockingly."""
        spoken = format_plate_for_speech(plate_text)
        if not spoken:
            return False
        return self.enqueue_text(spoken)

    def flush(self, timeout: float = 10.0) -> bool:
        """Wait up to ``timeout`` seconds for queued utterances to finish playing."""
        import time

        deadline = time.monotonic() + max(0.0, timeout)
        while self.is_running and self._queue.unfinished_tasks > 0:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.02)
        return self._queue.unfinished_tasks == 0

    def stop(self, wait: bool = True, timeout: float = 5.0, clear_pending: bool = True) -> None:
        """Signal the audio worker to shut down cleanly and release resources."""
        self._stop_requested = True

        if clear_pending:
            while True:
                try:
                    item = self._queue.get_nowait()
                    self._queue.task_done()
                    if item is _STOP_SENTINEL:
                        break
                except queue.Empty:
                    break

        try:
            self._queue.put_nowait(_STOP_SENTINEL)
        except queue.Full:
            pass

        thread = self._thread
        if wait and thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        if thread is not None and not thread.is_alive():
            self._thread = None

    def __enter__(self) -> AudioAnnouncer:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
