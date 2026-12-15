"""Cooldown-based duplicate bus registration filter for Transit Detect AI."""

from __future__ import annotations

import threading
import time
from typing import Callable, Sequence

from src.validator import normalize_plate_text


class DuplicateDetectionFilter:
    """Suppresses repeated announcements/events for the same plate within a cooldown window."""

    def __init__(
        self,
        cooldown_seconds: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be non-negative.")

        self.cooldown_seconds = float(cooldown_seconds)
        self._clock = clock
        self._last_seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def _current_time(self, now: float | None) -> float:
        return self._clock() if now is None else float(now)

    def remaining_cooldown(self, plate_text: str, now: float | None = None) -> float:
        """Return remaining cooldown seconds for ``plate_text`` (0.0 if ready)."""
        normalized = normalize_plate_text(plate_text)
        if not normalized or self.cooldown_seconds == 0.0:
            return 0.0

        current = self._current_time(now)
        with self._lock:
            last_ts = self._last_seen.get(normalized)
            if last_ts is None:
                return 0.0
            elapsed = current - last_ts
            if elapsed >= self.cooldown_seconds:
                return 0.0
            return max(0.0, self.cooldown_seconds - elapsed)

    def is_in_cooldown(self, plate_text: str, now: float | None = None) -> bool:
        """Return True if ``plate_text`` is currently suppressed by cooldown."""
        return self.remaining_cooldown(plate_text, now=now) > 0.0

    def should_accept(self, plate_text: str, now: float | None = None) -> bool:
        """Return True and record timestamp if ``plate_text`` is not in cooldown."""
        normalized = normalize_plate_text(plate_text)
        if not normalized:
            return False

        current = self._current_time(now)
        with self._lock:
            last_ts = self._last_seen.get(normalized)
            if last_ts is not None and (current - last_ts) < self.cooldown_seconds:
                return False
            self._last_seen[normalized] = current
            return True

    def filter_new(
        self,
        plate_texts: Sequence[str],
        now: float | None = None,
    ) -> list[str]:
        """Return normalized plates from ``plate_texts`` that pass cooldown once."""
        accepted: list[str] = []
        current = self._current_time(now)
        for text in plate_texts:
            normalized = normalize_plate_text(text)
            if normalized and self.should_accept(normalized, now=current):
                accepted.append(normalized)
        return accepted

    def prune_expired(self, now: float | None = None) -> int:
        """Remove entries whose cooldown has elapsed and return removed count."""
        current = self._current_time(now)
        with self._lock:
            expired = [
                plate
                for plate, ts in self._last_seen.items()
                if (current - ts) >= self.cooldown_seconds
            ]
            for plate in expired:
                del self._last_seen[plate]
            return len(expired)

    def reset(self) -> None:
        """Clear all recorded plate timestamps."""
        with self._lock:
            self._last_seen.clear()
