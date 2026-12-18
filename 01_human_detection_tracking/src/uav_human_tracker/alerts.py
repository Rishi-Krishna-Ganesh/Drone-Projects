"""Operator alert manager with cooldown deduplication and active HUD banner tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import time
from typing import Deque, Dict, List

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlertEvent:
    timestamp: float
    iso_utc: str
    level: str  # "INFO", "WARNING", "CRITICAL"
    code: str
    message: str


class AlertManager:
    """Manages operator alerts, HUD notifications, and structured alert history."""

    def __init__(self, banner_duration_s: float = 4.0, max_history: int = 500) -> None:
        self.banner_duration_s = banner_duration_s
        self._history: Deque[AlertEvent] = deque(maxlen=max_history)
        self._last_emitted_by_code: Dict[str, float] = {}
        self._pending_for_log: List[AlertEvent] = []

    def emit(
        self,
        level: str,
        code: str,
        message: str,
        cooldown_s: float = 2.0,
        now: float | None = None,
    ) -> bool:
        """Emit an alert if ``code`` is not within its cooldown window."""
        ts = time.time() if now is None else now
        last_ts = self._last_emitted_by_code.get(code, -1e9)
        if (ts - last_ts) < cooldown_s:
            return False

        self._last_emitted_by_code[code] = ts
        iso = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds")
        evt = AlertEvent(timestamp=ts, iso_utc=iso, level=level.upper(), code=code, message=message)
        self._history.append(evt)
        self._pending_for_log.append(evt)

        log_fn = (
            logger.error
            if evt.level == "CRITICAL"
            else (logger.warning if evt.level == "WARNING" else logger.info)
        )
        log_fn("[ALERT:%s] %s - %s", evt.level, evt.code, evt.message)
        return True

    def active_banners(self, now: float | None = None, max_items: int = 3) -> List[AlertEvent]:
        """Return recent alerts still within display duration for the operator HUD."""
        ts = time.time() if now is None else now
        recent = [e for e in reversed(self._history) if (ts - e.timestamp) <= self.banner_duration_s]
        return list(reversed(recent[:max_items]))

    def pop_pending_for_log(self) -> List[AlertEvent]:
        items = list(self._pending_for_log)
        self._pending_for_log.clear()
        return items

    @property
    def history(self) -> List[AlertEvent]:
        return list(self._history)
