"""Session calendars: ``expected_last_close`` and the session scalars.

Built-in, deterministic, tz-aware (``zoneinfo``) calendars:

* ``CRYPTO_24X7``: always open.
* ``FX_24X5``: Sunday 17:00 to Friday 17:00 America/New_York.
* ``XNYS`` / ``XNAS``: 09:30-16:00 America/New_York, weekdays, rule-based NYSE full-day holidays (New Year, MLK, Presidents,
  Good Friday, Memorial, Juneteenth from 2022, Independence, Labor, Thanksgiving, Christmas; Saturday -> Friday and
  Sunday -> Monday observance). Early closes are not modelled (the session is the full one).
* ``XIST``: 10:00-18:00 Europe/Istanbul, weekdays, the fixed national holidays (1 Jan, 23 Apr, 1 May, 19 May, 15 Jul,
  30 Aug, 29 Oct). The lunar religious holidays are NOT built in: pass them through a custom calendar
  (``load_calendar``) when they matter.

Any other id is ``UNKNOWN``: the caller keeps its stream-gap fallback and the ``CALENDAR_UNKNOWN`` warning.
A custom calendar is a JSON mapping ``{"id", "tz", "open": "HH:MM", "close": "HH:MM", "weekdays": [0..6],
"holidays": ["YYYY-MM-DD", ...]}`` registered with :func:`register_calendar`.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

UNKNOWN = "UNKNOWN"
SESSION_STATES = ("open", "closed", "continuous", "unknown")
_NS = 1_000_000_000
_UTC = dt.timezone.utc


@dataclass(frozen=True)
class SessionCalendar:
    id: str
    tz: str
    open: dt.time | None = None              # None = continuous (24x7)
    close: dt.time | None = None
    weekdays: tuple[int, ...] = (0, 1, 2, 3, 4)
    holidays: frozenset = field(default_factory=frozenset)
    holiday_rule: str | None = None          # "nyse" adds the rule-based NYSE holidays

    @property
    def continuous(self) -> bool:
        return self.open is None

    def is_holiday(self, day: dt.date) -> bool:
        return day in self.holidays or (self.holiday_rule == "nyse" and day in _nyse_holidays(day.year))

    def is_session_day(self, day: dt.date) -> bool:
        return day.weekday() in self.weekdays and not self.is_holiday(day)

    def session(self, day: dt.date) -> tuple[int, int]:
        """(open_ns, close_ns) of the session that starts on ``day`` (local date)."""
        z = ZoneInfo(self.tz)
        o = dt.datetime.combine(day, self.open, z)
        c = dt.datetime.combine(day if self.close > self.open else day + dt.timedelta(days=1), self.close, z)
        return int(o.timestamp()) * _NS, int(c.timestamp()) * _NS


def _observed(d: dt.date) -> dt.date:
    return d - dt.timedelta(days=1) if d.weekday() == 5 else d + dt.timedelta(days=1) if d.weekday() == 6 else d


def _nth_weekday(year, month, weekday, n):
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def _last_weekday(year, month, weekday):
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1) if month < 12 else dt.date(year, 12, 31)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def _easter(year: int) -> dt.date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    return dt.date(year, month, (h + l_ - 7 * m + 114) % 31 + 1)


@lru_cache(maxsize=256)
def _nyse_holidays(year: int) -> frozenset:
    days = {_nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3), _easter(year) - dt.timedelta(days=2),
            _last_weekday(year, 5, 0), _observed(dt.date(year, 7, 4)), _nth_weekday(year, 9, 0, 1),
            _nth_weekday(year, 11, 3, 4), _observed(dt.date(year, 12, 25))}
    ny = dt.date(year, 1, 1)
    if ny.weekday() != 5:                     # a Saturday New Year is not observed on the Friday before (NYSE rule)
        days.add(_observed(ny))
    if year >= 2022:
        days.add(_observed(dt.date(year, 6, 19)))
    return frozenset(days)


_XIST_FIXED = ((1, 1), (4, 23), (5, 1), (5, 19), (7, 15), (8, 30), (10, 29))


class _XistHolidays(frozenset):
    def __contains__(self, day):              # fixed-date national holidays of every year
        return isinstance(day, dt.date) and (day.month, day.day) in _XIST_FIXED


_REGISTRY: dict[str, SessionCalendar] = {
    "CRYPTO_24X7": SessionCalendar("CRYPTO_24X7", "UTC", weekdays=tuple(range(7))),
    "FX_24X5": SessionCalendar("FX_24X5", "America/New_York", dt.time(17, 0), dt.time(17, 0), weekdays=(6, 0, 1, 2, 3)),
    "XNYS": SessionCalendar("XNYS", "America/New_York", dt.time(9, 30), dt.time(16, 0), holiday_rule="nyse"),
    "XNAS": SessionCalendar("XNAS", "America/New_York", dt.time(9, 30), dt.time(16, 0), holiday_rule="nyse"),
    "XIST": SessionCalendar("XIST", "Europe/Istanbul", dt.time(10, 0), dt.time(18, 0), holidays=_XistHolidays()),
}


def register_calendar(spec) -> SessionCalendar:
    """Register a custom calendar from a mapping or a JSON file path; returns it."""
    if isinstance(spec, (str, Path)):
        spec = json.loads(Path(spec).read_text(encoding="utf-8"))
    hm = lambda s: None if s is None else dt.time(*map(int, str(s).split(":")))
    cal = SessionCalendar(str(spec["id"]), str(spec.get("tz", "UTC")), hm(spec.get("open")), hm(spec.get("close")),
                          tuple(int(w) for w in spec.get("weekdays", (0, 1, 2, 3, 4))),
                          frozenset(dt.date.fromisoformat(d) for d in spec.get("holidays", ())))
    if cal.id == UNKNOWN or (cal.open is None) != (cal.close is None):
        raise ValueError("a calendar needs an id other than UNKNOWN and both or neither of open / close")
    ZoneInfo(cal.tz)
    _REGISTRY[cal.id] = cal
    return cal


load_calendar = register_calendar


def get_calendar(calendar_id) -> SessionCalendar | None:
    return _REGISTRY.get(str(calendar_id)) if calendar_id else None


def _sessions_back(cal: SessionCalendar, asof_ns: int, max_days: int = 15):
    """Sessions (open_ns, close_ns) that started on or before the as-of local date, newest first."""
    day = dt.datetime.fromtimestamp(asof_ns / _NS, ZoneInfo(cal.tz)).date()
    for back in range(max_days + 1):
        d = day - dt.timedelta(days=back)
        if cal.is_session_day(d):
            yield cal.session(d)


def expected_last_close(calendar_id, bar_seconds: float, asof_ns: int) -> int | None:
    """Close time (UTC ns) of the latest bar of ``bar_seconds`` that should be complete at ``asof_ns``; ``None`` for an
    unknown calendar. Intraday bars are aligned to the session open (continuous calendars to the UTC epoch); a daily or
    longer bar closes with its session."""
    cal = get_calendar(calendar_id)
    if cal is None:
        return None
    bar_ns = int(round(float(bar_seconds) * _NS))
    if bar_ns <= 0:
        raise ValueError("bar_seconds must be positive")
    asof_ns = int(asof_ns)
    if cal.continuous:
        return (asof_ns // bar_ns) * bar_ns
    for o, c in _sessions_back(cal, asof_ns):
        if o > asof_ns:
            continue
        if bar_ns >= min(c - o, 86_400 * 10**9):   # one bar per session (a daily bar too on a 25 h DST session)
            if c <= asof_ns:
                return c
            continue
        end = min(asof_ns, c)
        n = (end - o) // bar_ns
        if end == c and (c - o) % bar_ns:     # a short last bar closes with the session
            return c
        if n >= 1:
            return o + n * bar_ns
    return None


def session_scalars(calendar_id, asof_ns: int) -> np.ndarray:
    """The 5 session scalars of ``feature.session_scalars``: ``session_phase`` in [0, 1] (0 outside a session) and the
    one-hot ``session_state`` over ``SESSION_STATES``."""
    cal = get_calendar(calendar_id)
    out = np.zeros(5, dtype=np.float32)
    if cal is None:
        out[4] = 1.0
        return out
    if cal.continuous:
        out[3] = 1.0
        return out
    for o, c in _sessions_back(cal, int(asof_ns), 2):
        if o <= asof_ns < c:
            out[0] = (asof_ns - o) / (c - o)
            out[1] = 1.0
            return out
    out[2] = 1.0
    return out
